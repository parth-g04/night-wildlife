"""Read-only exploratory dataset expansion and camera strip geometry trial."""

from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image

from gan_geometry import bottom_crop
from gan_layout_review import capture_metadata, crop_only_rows, group_of, read_screen
from gan_priority_review import filter_duplicates, fits
from gan_v2_audit import CROP_FRACTIONS
from gan_v2_data import pool_index, read_csv
from gan_v2_screening import RULESET, key_of, verify_sources
from src.scene_generation.storage import assert_file, checksum, digest, publish, read_json, stage_input, write_csv, write_json

POLICY = dict(version="repeat_strip_exploratory_v1", minimum_capture_days=4, max_witnesses=8, min_width=160,
              minimum_seam_signal=22.0, maximum_template_mae=14.0, minimum_scene_mae=15.0,
              maximum_strip_median=70., min_highlight_fraction=.004, max_highlight_fraction=.32)


def photometry_fails(row):
    domain = "day" if row["split"] == "train_day" else "night_color"
    features = row["features"]
    return [name for name, (low, high) in RULESET["thresholds"][domain].items()
            if name in features and not low <= features[name] <= high]


def capture(row, captures):
    return captures[Path(row["filename"]).stem.casefold()]


def capture_day(meta):
    # Dates are conservative independent-session proxies. Unknown dates are withheld here.
    try:
        return datetime.fromisoformat(meta["capture_datetime"].replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        return ""


def strip_signal(gray, fraction):
    height, width = gray.shape
    cut = bottom_crop((width, height), fraction).crop[-1]
    slack = max(2, round(height*.015))
    region = gray[:, width//10:width-width//10].astype(np.int16)
    steps = np.median(region[:-1]-region[1:], axis=1)
    search = steps[cut-1:min(height-2, cut+slack)]
    crossings = np.flatnonzero(search >= POLICY["minimum_seam_signal"])
    if not crossings.size:
        return None
    first = int(crossings[0])
    seam = cut+first
    strip = region[seam:]
    high = float((strip >= 175).mean())
    if (np.median(strip) > POLICY["maximum_strip_median"]
            or not POLICY["min_highlight_fraction"] <= high <= POLICY["max_highlight_fraction"]):
        return None
    shape = (128, 12)
    tile = np.asarray(Image.fromarray(strip.astype(np.uint8)).resize(shape, Image.Resampling.BILINEAR), dtype=np.float32)
    scene = np.asarray(Image.fromarray(region[height//5:height*3//4].astype(np.uint8)).resize((48, 24),
                                                                                              Image.Resampling.BILINEAR), dtype=np.float32)
    return dict(seam=seam, strength=float(search[first]), strip=tile, scene=scene)


def source_gray(row, pool):
    entry = pool[key_of(row)]
    assert_file(entry.image, row["image_sha256"])
    assert_file(entry.label, row["label_sha256"])
    with Image.open(entry.image) as image:
        if image.size != tuple(row["dimensions"]):
            raise ValueError(f"Source dimensions changed: {entry.image}")
        return np.asarray(image.convert("L").resize((POLICY["min_width"], image.height), Image.Resampling.BILINEAR))


def witness_set(group, captures):
    # Never choose witnesses by whether they look like the desired strip.
    by_date = {}
    sequences = set()
    for row in sorted(group, key=lambda item: (digest(key_of(item)), item["filename"])):
        meta = capture(row, captures)
        date = capture_day(meta)
        sequence = meta["session"] if meta["session_source"] == "sequence" else None
        if date and date not in by_date and (sequence is None or sequence not in sequences):
            by_date[date] = row
            if sequence is not None:
                sequences.add(sequence)
    return list(by_date.values())[:POLICY["max_witnesses"]]


def shared_geometry(witnesses):
    for fraction in CROP_FRACTIONS:
        signals = [strip_signal(gray, fraction) for gray in witnesses]
        if any(signal is None for signal in signals):
            continue
        signatures = [signal["strip"] for signal in signals]
        template = np.median(signatures, axis=0)
        if (max(float(np.abs(signature-template).mean()) for signature in signatures) > POLICY["maximum_template_mae"]
                or min(float(np.abs(a["scene"]-b["scene"]).mean()) for a, b in combinations(signals, 2)) < POLICY["minimum_scene_mae"]):
            continue
        seams = [signal["seam"] for signal in signals]
        if max(seams)-min(seams) > max(2, round(witnesses[0].shape[0]*.005)):
            continue
        return fraction, template, seams
    return None


def quantify(rows, captures, geometry_only=(), proposals=(), recovered=()):
    counts = defaultdict(Counter)
    geometry_only, proposals, recovered = map(set, (geometry_only, proposals, recovered))
    for row in rows:
        info = capture(row, captures)
        enforced = "day" if row["split"] == "train_day" else "night_color"
        confidence = "no_measurement" if not row["features"] else "passes_target" if row["domain"] == enforced else "abstain_or_other_domain"
        key = (row["split"], row["domain"] or row["heuristic_domain"], row["reason"] or "eligible", row["location"],
               row["layout"] or "", "x".join(map(str, row["dimensions"] or ())), info["session_source"], info["session"],
               confidence, "|".join(photometry_fails(row)))
        counts[key]["images"] += 1
        source = key_of(row)
        counts[key]["crop_only_upper"] += source in geometry_only
        counts[key]["strip_proposals"] += source in proposals
        counts[key]["recovered_after_duplicates"] += source in recovered
    columns = ("split", "domain_or_queue", "reason", "camera", "layout", "dimensions", "session_source", "session",
               "illumination_confidence", "failed_target_measurements", "images", "crop_only_upper", "strip_proposals",
               "recovered_after_duplicates")
    return columns, [{**dict(zip(columns, key)), **counts[key]} for key in sorted(counts)]


def counterfactual(pool, dry, baseline, proposals):
    verified = list(read_csv(dry / "verified_validation/illumination_review.csv", ("split", "filename", "domain")))
    quarantined = [key_of(row) for row in baseline if row["reason"] == "audit_quarantine" and row["features"]]
    existing = [row for row in baseline if row["reason"] is None]
    kept, duplicates = filter_duplicates(pool, [*existing, *proposals, *verified], quarantine=quarantined)
    exact = {key_of(row) for row in kept if row["split"].startswith("val_")}
    if exact != {key_of(row) for row in verified}:
        raise ValueError("Counterfactual changed the verified validation inventory")
    return [row for row in kept if row["split"].startswith("train_")], duplicates


def describe_preprocessing(pool, dry, path, mode):
    records = read_json(path)
    records = records["generated"]+records["reference"] if mode == "matched_validation" else records["A"]+records["B"]
    assets = {key_of(row): row for row in read_json(dry / "source_inventory.json")}
    counts = Counter()
    for row in records:
        key = key_of(row)
        geom = row["geometry"]
        native = source_gray({**assets[key], "dimensions": geom["original"]}, pool)
        left, top, right, bottom = geom["crop"]
        if (left, top, right) != (0, 0, geom["original"][0]):
            raise ValueError("Unexpected non-bottom crop in comparison protocol")
        counts[f"{row['split']}:{'bottom_crop' if bottom < native.shape[0] else 'full_frame'}"] += 1
        for kind, gray in (("original", native), ("approved_crop", native[:bottom])):
            counts[f"{row['split']}:{kind}_strip_signal"] += any(strip_signal(gray, f) is not None for f in CROP_FRACTIONS)
    return dict(path=str(path), sha256=checksum(path), rows=len(records), counts=dict(counts),
                note="Per-image strip signal is a heuristic, not timestamp identification")


def run_inventory(cfg, dry, output, baseline_manifest=None, validation_manifest=None):
    started = monotonic()
    token, report, baseline = read_screen(cfg, dry)
    pool = pool_index(cfg)
    captures = capture_metadata(cfg["paths"]["subset"])
    eligible = defaultdict(list)
    geometry_witnesses = defaultdict(list)
    for row in crop_only_rows(baseline):
        if row["domain"] in {"day", "night_color"}:
            eligible[group_of(row)].append(row)
    for row in baseline:
        if row["dimensions"] and row["features"] and row["reason"] != "audit_quarantine" and group_of(row) in eligible:
            geometry_witnesses[group_of(row)].append(row)
    proposals, groups = [], []
    for key, rows in sorted(eligible.items()):
        camera, layout, dimensions = key
        witnesses = witness_set(geometry_witnesses[key], captures)
        note = dict(camera=camera, layout=layout, dimensions=dimensions,
                    pre_geometry_upper_bounds=dict(Counter(row["domain"] for row in rows)),
                    witnesses=[dict(split=row["split"], filename=row["filename"], image_sha256=row["image_sha256"],
                                    label_sha256=row["label_sha256"], **capture(row, captures)) for row in witnesses])
        outcome = shared_geometry([source_gray(row, pool) for row in witnesses]) if len(witnesses) >= POLICY["minimum_capture_days"] else None
        if outcome is None:
            note["status"] = "insufficient_independent_capture_days" if len(witnesses) < POLICY["minimum_capture_days"] else "inconsistent_strip_or_scene"
            groups.append(note)
            continue
        fraction, template, seams = outcome
        decisions = Counter()
        for row in rows:
            signal = strip_signal(source_gray(row, pool), fraction)
            if signal is None or float(np.abs(signal["strip"]-template).mean()) > POLICY["maximum_template_mae"]:
                decisions["per_image_strip_mismatch"] += 1
            elif not fits(dimensions, row["boxes"], fraction, RULESET["box_retention"]):
                decisions["crop_clips_box"] += 1
            else:
                decisions[f"proposed_{row['domain']}"] += 1
                geo = bottom_crop(dimensions, fraction)
                proposals.append(dict(split=row["split"], filename=row["filename"], domain=row["domain"], camera=camera,
                                      layout=layout, dimensions=list(dimensions), fraction=fraction, geometry=geo.as_dict(),
                                      image_sha256=row["image_sha256"], label_sha256=row["label_sha256"],
                                      session=capture(row, captures), seam=signal["seam"], verification=POLICY["version"]))
        groups.append({**note, "status": "consistent_machine_hypothesis", "fraction": fraction, "witness_seams": seams,
                       "outcomes": dict(decisions)})
    kept, duplicates = counterfactual(pool, dry, baseline, proposals)
    before = {key_of(row): row for row in baseline if row["reason"] is None}
    after = {key_of(row): row for row in kept}
    displaced = sorted(before.keys()-after.keys())
    added = [after[key] for key in sorted(after.keys()-before.keys())]
    count = Counter(row["domain"] for row in kept)
    preprocessing = {}
    for label, path in (("prepared_training", baseline_manifest), ("matched_validation", validation_manifest)):
        if path is not None:
            preprocessing[label] = describe_preprocessing(pool, dry, path, label)
    verify_sources(cfg, dry)
    summary = dict(protocol=POLICY["version"], baseline_screen_sha256=token, scope="cpu_read_only_counterfactual",
                   human_crop_approval_issued=False, training_admission_issued=False, policy=POLICY,
                   baseline_eligible=report["eligible_images"], recorded_rejection_reasons=dict(Counter(
                       row["reason"] for row in baseline if row["reason"])),
                   crop_only_upper_bound=dict(Counter(row["domain"] for group in eligible.values() for row in group)),
                   supported_before_duplicate=dict(Counter(row["domain"] for row in proposals)),
                   recovered_after_duplicate=dict(Counter(row["domain"] for row in added)),
                   counterfactual_eligible=dict(count), balanced_color_pairs=min(count["day"], count["night_color"]),
                   displaced_baseline_frames=len(displaced), preprocessing=preprocessing, elapsed_seconds=monotonic()-started,
                   interpretation="Repeated low-light strip geometry is evidence for a candidate crop, not proof of timestamp semantics or an approval")
    columns, exclusions = quantify(baseline, captures, (key_of(row) for group in eligible.values() for row in group),
                                   map(key_of, proposals), map(key_of, added))
    with publish(output, digest([token, POLICY, proposals, displaced, preprocessing])) as stage:
        write_json(stage / "summary.json", summary)
        write_csv(stage / "exclusions.csv", exclusions, columns)
        write_json(stage / "layout-hypotheses.json", groups)
        write_json(stage / "recovered.json", added)
        write_json(stage / "proposal-inventory.json", proposals)
        write_json(stage / "duplicate-and-displacement.json", dict(duplicates=duplicates, displaced=displaced))
    return summary
