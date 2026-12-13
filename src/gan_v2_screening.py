"""CPU-only screening, targeted audit, and preparation for a distinct GAN cohort."""

from collections import Counter, defaultdict, deque
import json
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image
import yaml

from gan_geometry import Geometry, bottom_crop, read_boxes, write_boxes
from gan_priority_review import FRAME_FIELDS, filter_duplicates
from gan_v2_audit import annotate
from gan_v2_cycle import diverse_sample
from gan_v2_data import CLASSES, candidate_index, layout_for, layouts, pool_index, read_csv, write_csv
from prepare_gan_v2 import crop_rules, verify_prepared
from src.demo_artifacts import published_document
from src.gan_illumination import illumination_metrics
from src.scene_generation.storage import assert_file, checksum, digest, publish, read_json, stage_input, write_json

COHORT = "automatically_screened"
DOMAINS = ("day", "night_color", "night_ir")
RULESET = {
    "version": 1,
    "thresholds": {
        "day": {"mean_saturation": [20, 255], "mean_brightness": [72, 220],
                "dark_pixel_pct": [0, 30], "bright_pixel_pct": [0, 45]},
        "night_ir": {"mean_saturation": [0, 3], "low_saturation_pct": [98, 100],
                     "mean_brightness": [20, 95], "dark_pixel_pct": [40, 98], "bright_pixel_pct": [0, 20]},
        "night_color": {"mean_saturation": [22, 255], "mean_brightness": [20, 95],
                        "dark_pixel_pct": [42, 98], "bright_pixel_pct": [0, 20]},
    },
    "crop": "Published human layout crop with an exact source witness for the camera, layout and dimensions",
    "box_retention": 1.0,
    "minimum_native_box_side_px": 2,
    "audit_small_box_area_fraction": .01,
    "audit_edge_margin_fraction": .02,
    "audit_crowded_box_count": 10,
    "duplicate_screen": "Source pHash Hamming <=3 and 32px RGB mean absolute difference <=3",
}
AUDIT_CHECKS = ("illumination", "annotations", "crop")


def classify(split, metrics):
    domains = ("day",) if split == "train_day" else ("night_color", "night_ir")
    return next((domain for domain in domains if all(
        low <= metrics[name] <= high for name, (low, high) in RULESET["thresholds"][domain].items())), None)


def key_of(row):
    return row["split"], row["filename"]


def geometry_key(entry, layout, dimensions):
    return entry.location, layout, tuple(dimensions)


def inventory_hashes(pool):
    # Cover every image that can affect the leakage decision, including unused validation/test.
    return [dict(split=key[0], filename=key[1], location=entry.location, image=str(entry.image),
                 image_sha256=checksum(entry.image), label=str(entry.label),
                 label_sha256=checksum(entry.label) if not key[0].startswith("test_") else None)
            for key, entry in sorted(pool.items()) if key[0] in {"train_day", "train_night"}
            or key[0].startswith(("val_", "test_"))]


def source_contract(cfg):
    paths = cfg["paths"]
    sources = [paths["subset"], *sorted(paths["candidates"].glob("*.csv"))]
    if (assigned := paths.get("camera_layouts")) and assigned.is_file():
        sources.append(assigned)
    return dict(files={str(path): checksum(path) for path in sources},
                classes=list(CLASSES), seed=cfg["seed"], cycle_gan_commit=cfg["cycle_gan"]["commit"],
                min_verified_retention=float(cfg.get("min_retained_box_area", .8)))


def verify_sources(cfg, dry):
    if source_contract(cfg) != read_json(dry / "source_contract.json"):
        raise ValueError("Split, layout, candidate, or protocol inputs changed since the CPU screen")
    if inventory_hashes(pool_index(cfg)) != read_json(dry / "source_inventory.json"):
        raise ValueError("Source inventory or bytes changed since duplicate screening. Publish a new dry run.")


def approvals_snapshot(roots, pool, assets, assigned, minimum):
    rules, observations, labels, sources = {}, {}, {}, []
    ignored = Counter()
    for root in roots:
        receipt = stage_input(root)
        bundle = root.parent / "review"
        link = read_json(root / "review_receipt.json")
        if checksum(bundle / "_complete.json") != link["bundle_sha256"]:
            raise ValueError(f"Review bundle does not match approvals receipt: {root}")
        marker = read_json(bundle / "_complete.json")
        witnesses = {key_of(row): row for row in published_document(bundle, "inventory.json", marker)}
        approved = crop_rules(root / "crop_rules.yaml")
        original_rules = yaml.safe_load((root / "crop_rules.yaml").read_text(encoding="utf-8"))["layouts"]
        sources.append(dict(path=str(root), approvals_sha256=receipt, bundle_sha256=link["bundle_sha256"]))
        matching = {}
        for key, row in witnesses.items():
            source = assets.get(key)
            if source is None or any(row[field] != source[field] for field in ("image_sha256", "label_sha256")):
                ignored["stale_layout_witness"] += 1
                continue
            entry = pool[key]
            try:
                with Image.open(entry.image) as image:
                    dimensions = image.size
            except OSError:
                ignored["unreadable_layout_witness"] += 1
                continue
            layout = layout_for(entry, dimensions, assigned)
            fraction = approved.get(layout)
            if row["layout"] != layout or fraction not in (0., row["proposed_crop"]):
                ignored["missing_or_changed_crop_evidence"] += 1
                continue
            group = geometry_key(entry, layout, dimensions)
            if group in rules and rules[group]["fraction"] != fraction:
                raise ValueError(f"Conflicting reviewed fractions for camera/layout/size {group}")
            rules[group] = dict(fraction=fraction, witness=list(key), approvals_sha256=receipt,
                                image_sha256=row["image_sha256"], label_sha256=row["label_sha256"])
            matching[key] = (group, fraction)

        for row in read_csv(root / "illumination_review.csv", (*FRAME_FIELDS, "image_sha256", "label_sha256")):
            key = key_of(row)
            if key not in matching or any(row[field] != assets[key][field] for field in ("image_sha256", "label_sha256")):
                ignored["unbound_frame_decision"] += 1
                continue
            allowed = ("day",) if key[0].endswith("_day") else ("night_ir", "night_color")
            if row["domain"] not in allowed or not row["reviewer"].strip() or row["annotations_complete"] != "yes":
                ignored["invalid_frame_decision"] += 1
                continue
            group, fraction = matching[key]
            boxes = read_boxes(pool[key].label, len(CLASSES))
            geometry = bottom_crop(group[2], fraction)
            if not boxes or any(ratio + 1e-9 < minimum for _, ratio in map(geometry.box, boxes)):
                ignored["reviewed_box_retention_failed"] += 1
                continue
            if key in labels and (labels[key]["domain"], observations[key][1]) != (row["domain"], fraction):
                raise ValueError(f"Conflicting verified illumination or crop for {key}")
            labels[key] = {field: row[field] for field in (*FRAME_FIELDS, "image_sha256", "label_sha256")}
            observations[key] = (group, fraction, original_rules[group[1]])
    return rules, labels, observations, sources, dict(ignored)


def candidate_row(entry, source, queue, assigned, rules, verified):
    row = {**source, "heuristic_domain": queue, "domain": None, "layout": None, "dimensions": None,
           "geometry": None, "features": {}, "boxes": [], "projected_boxes": [], "flags": [],
           "reason": None, "duplicate_reference": None, "cohort": COHORT,
           "annotation_status": "existing_source_labels_unverified_for_completeness"}
    try:
        with Image.open(entry.image) as image:
            row["dimensions"] = list(image.size)
            row["layout"] = layout_for(entry, image.size, assigned)
            row["features"] = illumination_metrics(np.asarray(image.convert("RGB")), rgb=True)
    except (OSError, ValueError, Image.DecompressionBombError):
        return {**row, "reason": "unreadable_image"}
    row["domain"] = classify(entry.pool, row["features"])
    group = geometry_key(entry, row["layout"], row["dimensions"])
    crop = rules.get(group)
    if crop:
        geometry = bottom_crop(group[2], crop["fraction"])
        row.update(geometry=geometry.as_dict(), crop_evidence=crop)
    try:
        boxes = read_boxes(entry.label, len(CLASSES))
    except (OSError, ValueError):
        return {**row, "reason": "invalid_label"}
    row["boxes"] = boxes
    if boxes and crop:
        projected = list(map(geometry.box, boxes))
        row.update(projected_boxes=[box for box, _ in projected], retained_by_box=[r for _, r in projected])
    else:
        projected = []
    flags = row["flags"]
    if any(w*h < RULESET["audit_small_box_area_fraction"] for _, _, _, w, h in boxes):
        flags.append("small_box")
    margin = RULESET["audit_edge_margin_fraction"]
    if any(min(x-w/2, y-h/2, 1-x-w/2, 1-y-h/2) < margin for _, x, y, w, h in boxes):
        flags.append("edge_box")
    if len(boxes) >= RULESET["audit_crowded_box_count"]:
        flags.append("crowded_frame")
    if verified is not None:
        row["exact_verified_domain"] = verified["domain"]
    if not boxes:
        row["reason"] = "empty_label"
    elif not row["domain"]:
        row["reason"] = "ambiguous_illumination"
    elif verified and row["domain"] != verified["domain"]:
        row["reason"] = "verified_illumination_disagreement"
    elif row["domain"] != queue:
        row["reason"] = "candidate_queue_disagreement"
    elif not crop:
        row["reason"] = "unverified_camera_crop"
    elif any(box is None or ratio + 1e-9 < RULESET["box_retention"] for box, ratio in projected):
        row["reason"] = "crop_clips_box"
    elif any(min(w*group[2][0], h*group[2][1]) < RULESET["minimum_native_box_side_px"]
             for _, _, _, w, h in boxes):
        row["reason"] = "subpixel_animal_risk"
    return row


def screen_inventory(pool, assets, candidates, assigned, rules, verified, observations, quarantine=None):
    rows = [candidate_row(pool[key], assets[key], queue, assigned, rules, verified.get(key))
            for key, queue in sorted(candidates.items())]
    night_styles = defaultdict(set)
    for row in rows:
        if row["dimensions"] and row["split"] == "train_night":
            group = geometry_key(pool[key_of(row)], row["layout"], row["dimensions"])
            night_styles[group].update(domain for domain in (
                row["domain"], row["heuristic_domain"], row.get("exact_verified_domain")) if domain in DOMAINS[1:])
    for row in rows:
        if row["reason"] is None and row["domain"] in DOMAINS[1:]:
            group = geometry_key(pool[key_of(row)], row["layout"], row["dimensions"])
            if len(night_styles[group]) > 1:
                row["reason"] = "mixed_style_layout"
    reference = [row for key, row in sorted(verified.items()) if key[0].startswith("val_")]
    # The shared evaluation protocol has one rule per layout name, so refuse ambiguous geometry.
    val_rules = defaultdict(set)
    for row in reference:
        group, fraction, _ = observations[key_of(row)]
        val_rules[group[1]].add(fraction)
    if any(len(values) > 1 for values in val_rules.values()):
        raise ValueError("A verified validation layout has multiple crop fractions. Disambiguate its camera layouts.")
    index = {key_of(row): row for row in rows}
    for key, evidence in (quarantine or {}).items():
        row = index[key]
        if any(row[field] != evidence[field] for field in ("image_sha256", "label_sha256")):
            raise ValueError(f"Audit quarantine no longer matches the source asset: {key}")
        row.update(pre_quarantine_reason=row["reason"], reason="audit_quarantine", quarantine=evidence["triggers"])
    decisions = [row for row in rows if row["reason"] is None] + reference
    retained, duplicates = filter_duplicates(pool, decisions, quarantine=[key for key in (quarantine or {}) if index[key]["features"]])
    for duplicate in duplicates:
        if key_of(duplicate) in index:
            source = tuple(duplicate["reference"].split("/", 1))
            reason = "near_duplicate_of_quarantine" if source in (quarantine or {}) else "near_duplicate"
            index[key_of(duplicate)].update(reason=reason, duplicate_reference=duplicate["reference"])
    return rows, [row for row in retained if row["split"].startswith("val_")], duplicates


def statistics(rows):
    counts = Counter()
    for row in rows:
        domain = row["domain"] or row["heuristic_domain"]
        if row["reason"]:
            counts[(domain, "rejected", row["reason"])] += 1
            continue
        counts[(domain, "images", "")] += 1
        counts[(domain, "locations", row["location"])] += 1
        counts[(domain, "layouts", row["layout"])] += 1
        for cls in {box[0] for box in row["boxes"]}:
            counts[(domain, "class_images", CLASSES[cls])] += 1
        for cls, _, _, width, height in row["boxes"]:
            area = width*height
            size = "under_0.1%" if area < .001 else "0.1_to_1%" if area < .01 else "1_to_10%" if area < .1 else "10%_or_more"
            counts[(domain, "class_boxes", CLASSES[cls])] += 1
            counts[(domain, "native_normalized_box_area", size)] += 1
            counts[(domain, "class_box_area", f"{CLASSES[cls]}:{size}")] += 1
    return [dict(domain=d, measure=m, category=c, count=n) for (d, m, c), n in sorted(counts.items())]


def layout_coverage(rows):
    coverage = defaultdict(Counter)
    for row in rows:
        identity = row["location"], row["layout"] or "", tuple(row["dimensions"] or ()), row["domain"] or row["heuristic_domain"]
        coverage[identity][row["reason"] or "eligible"] += 1
    ranked = sorted(coverage.items(), key=lambda pair: (-pair[1]["unverified_camera_crop"], -sum(pair[1].values()), pair[0]))
    return [dict(camera=camera, layout=layout, dimensions="x".join(map(str, dimensions)), domain=domain,
                 reason=reason, count=count) for (camera, layout, dimensions, domain), decisions in ranked
            for reason, count in sorted(decisions.items())]


def audit_card(row, outcome, domain, scope=None):
    binding = [RULESET, key_of(row), row["image_sha256"], row["label_sha256"], row["location"],
               row["layout"], domain, row["geometry"], row["reason"]]
    if scope is not None:
        binding.append(scope)
    return {**row, "stratum": outcome, "audit_domain": domain, "id": digest(binding)[:20]}


def audit_sample(rows, seed, per_stratum, *, scope=None):
    borderline = {"ambiguous_illumination", "candidate_queue_disagreement", "verified_illumination_disagreement",
                  "mixed_style_layout", "unverified_camera_crop", "crop_clips_box", "subpixel_animal_risk"}
    strata = defaultdict(list)
    for row in rows:
        group = ("accepted" if not row["reason"] else "borderline" if row["reason"] in borderline else "rejected",
                 row["domain"] or row["heuristic_domain"])
        strata[group].append(row)
    selections = []
    for (outcome, domain), candidates in sorted(strata.items()):
        lanes = defaultdict(list)
        for row in candidates:
            classes = tuple(sorted({CLASSES[box[0]] for box in row["boxes"]}))
            lanes[(row["location"], row["reason"], classes, tuple(row["flags"]))].append(row)
        queues = deque(deque(sorted(lane, key=lambda row: (
            bool(row.get("exact_verified_domain")), digest([seed, key_of(row)])))) for _, lane in
            sorted(lanes.items(), key=lambda pair: (-len(pair[0][-1]), digest([seed, pair[0]]))))
        used = set()
        while queues and len(used) < per_stratum:
            # Try a different camera before repeating one in this stratum.
            pick = min(range(len(queues)), key=lambda i: sum(selections[j]["location"] == queues[i][0]["location"]
                       for j in used))
            queues.rotate(-pick)
            lane = queues.popleft()
            row = lane.popleft()
            if lane:
                queues.append(lane)
            used.add(len(selections))
            selections.append(audit_card(row, outcome, domain, scope))
    return selections


def remediation_sample(rows, seed, size, plan):
    scope = plan["scope"]
    sample = {row["id"]: row for row in audit_sample(rows, digest([seed, scope]), size, scope=scope)}
    peers = defaultdict(list)
    for row in rows:
        if row["reason"] is None and row["location"] in plan["affected_cameras"]:
            peers[(row["location"], row["domain"])].append(row)
    for candidates in peers.values():
        ranked = sorted(candidates, key=lambda row: (not bool(row["flags"]), digest([scope, key_of(row)])))
        first = ranked[0]
        session = lambda row: plan["sessions"].get("/".join(key_of(row)))
        chosen = [first]
        if len(ranked) > 1:
            chosen.append(next((row for row in ranked[1:] if session(row) != session(first)), ranked[1]))
        for row in chosen:
            card = audit_card(row, "accepted", row["domain"], scope)
            sample[card["id"]] = {**card, "flags": [*card["flags"], "remediation_same_camera_peer"]}
    return list(sample.values())


def write_audit(stage, sample, pool, template):
    root = stage / "targeted_audit"
    thumbs = root / "frames"
    thumbs.mkdir(parents=True)
    cards = []
    for row in sample:
        previews = {}
        if row["dimensions"]:
            entry = pool[key_of(row)]
            assert_file(entry.image, row["image_sha256"])
            assert_file(entry.label, row["label_sha256"])
            with Image.open(entry.image) as image:
                source = image.convert("RGB")
            images = {"original": source, "boxes": annotate(source, row["boxes"])}
            if row["geometry"]:
                geometry = Geometry(**row["geometry"])
                images["crop"] = annotate(geometry.apply(source), [b for b in row["projected_boxes"] if b])
            for kind, image in images.items():
                target = thumbs / f"{row['id']}-{kind}.jpg"
                image.thumbnail((720, 480), Image.Resampling.LANCZOS)
                image.save(target, quality=89)
                previews[kind] = target.relative_to(root).as_posix()
        cards.append({**{field: row[field] for field in ("id", "filename", "location", "layout", "audit_domain",
                       "stratum", "reason", "flags", "features")}, "previews": previews})
    write_json(root / "sample.json", cards)
    body = json.dumps(cards, ensure_ascii=True).replace("<", "\\u003c")
    (root / "index.html").write_text(template.read_text(encoding="utf-8").replace("__AUDIT_DATA__", body), encoding="utf-8")


def dry_run(cfg, out, approval_roots, audit_per_stratum, template, repository, *, remediation=None):
    if audit_per_stratum < 1:
        raise ValueError("Audit must sample at least one frame per available stratum")
    started = monotonic()
    pool = pool_index(cfg)
    candidates, assigned = candidate_index(cfg, pool), layouts(cfg, pool)
    sources = source_contract(cfg)
    inventory = inventory_hashes(pool)
    assets = {key_of(row): row for row in inventory}
    rules, verified, observations, approvals, ignored = approvals_snapshot(
        approval_roots, pool, assets, assigned, sources["min_verified_retention"])
    quarantine = {key_of(row): row for row in remediation["quarantine"]} if remediation else None
    rows, validation, duplicates = screen_inventory(pool, assets, candidates, assigned, rules, verified, observations, quarantine)
    training_counts = Counter(row["domain"] for row in rows if row["reason"] is None)
    train_cameras = {domain: sorted({r["location"] for r in rows if r["domain"] == domain and r["reason"] is None})
                     for domain in DOMAINS}
    ref_counts = Counter(row["domain"] for row in validation)
    signed_train = Counter(row["domain"] for key, row in verified.items() if key[0].startswith("train_"))
    reviewed_overlap = Counter((r["exact_verified_domain"], r["domain"] or "abstain") for r in rows
                               if "exact_verified_domain" in r)
    sample = (remediation_sample(rows, cfg["seed"], audit_per_stratum, remediation) if remediation
              else audit_sample(rows, cfg["seed"], audit_per_stratum))
    report = dict(cohort=COHORT, rules=RULESET, candidate_images=len(rows),
                  candidate_queues=dict(Counter(candidates.values())), approved_camera_layout_sizes=len(rules),
                  eligible_images={domain: training_counts[domain] for domain in DOMAINS},
                  eligible_cameras=train_cameras, rejections=dict(Counter(r["reason"] for r in rows if r["reason"])),
                  balanced_pairs={style: dict(automatically_screened_train=min(training_counts["day"], training_counts[f"night_{style}"]),
                                              signed_train_before_duplicate_screen=min(signed_train["day"], signed_train[f"night_{style}"]),
                                              human_verified_validation=min(ref_counts["day"], ref_counts[f"night_{style}"]))
                                  for style in ("color", "ir")},
                  validation_images={domain: ref_counts[domain] for domain in DOMAINS},
                  leakage_inventory_counts=dict(Counter(key[0] for key in assets)),
                  verified_decision_diagnostics=[dict(human=h, automatic=a, count=n) for (h, a), n in sorted(reviewed_overlap.items())],
                  ignored_review_records=ignored, audit_examples=len(sample), approvals=approvals,
                  repository=repository, audit_selection="Purposive diagnostic sample, not a population error estimate",
                  illumination_note="IR refers to an IR-like image appearance, not sensor metadata",
                  annotation_note="Box format and retention checks do not establish annotation completeness")
    if remediation:
        report["remediation"] = dict(scope=remediation["scope"], quarantined_frames=len(quarantine),
                                     affected_cameras=remediation["affected_cameras"],
                                     mandatory_peer_examples=sum("remediation_same_camera_peer" in row["flags"] for row in sample))
    fields = ("split", "filename", "location", "layout", "heuristic_domain", "domain", "reason", "duplicate_reference",
              "image_sha256", "label_sha256", "flags")
    wit_rules = {}
    for row in validation:
        group, _, original_rule = observations[key_of(row)]
        wit_rules[group[1]] = original_rule
    signature = [RULESET, sources, inventory, approvals, repository, audit_per_stratum]
    if remediation:
        signature.append(remediation)
    with publish(out, digest(signature)) as stage:
        if remediation:
            write_json(stage / "remediation.json", remediation)
        write_json(stage / "source_contract.json", sources)
        write_json(stage / "source_inventory.json", inventory)
        write_json(stage / "decisions.json", rows)
        write_csv(stage / "decisions.csv", ({field: row.get(field) for field in fields} for row in rows), fields)
        write_csv(stage / "statistics.csv", statistics(rows), ("domain", "measure", "category", "count"))
        write_csv(stage / "layout_coverage.csv", layout_coverage(rows), ("camera", "layout", "dimensions", "domain", "reason", "count"))
        write_csv(stage / "duplicate_rejections.csv", duplicates, ("split", "filename", "reason", "reference"))
        references = stage / "verified_validation"
        references.mkdir()
        write_csv(references / "illumination_review.csv", validation, (*FRAME_FIELDS, "image_sha256", "label_sha256"))
        (references / "crop_rules.yaml").write_text(yaml.safe_dump({"layouts": wit_rules}), encoding="utf-8")
        write_audit(stage, sample, pool, template)
        if inventory_hashes(pool_index(cfg)) != inventory or source_contract(cfg) != sources:
            raise ValueError("Source inputs changed during screening. Rerun from a stable snapshot.")
        report["cpu_elapsed_seconds"] = round(monotonic()-started, 3)
        write_json(stage / "summary.json", report)
    return report


def ingest_audit(dry, observations, output):
    dry_hash = stage_input(dry)
    sample = read_json(dry / "targeted_audit" / "sample.json")
    cards = {row["id"]: row for row in sample}
    document = read_json(observations)
    reviewer = document["reviewer"].strip()
    if not reviewer or not document["observations"]:
        raise ValueError("A named observer and actual audit observations are required")
    rows = {}
    counts = Counter()
    for row in document["observations"]:
        identifier = row["id"]
        if identifier in rows or identifier not in cards or any(
                row.get(check) not in ("pass", "fail", "uncertain", "not_observable") for check in AUDIT_CHECKS):
            raise ValueError(f"Invalid audit observation {identifier}")
        rows[identifier] = row
        card = cards[identifier]
        counts[(card["stratum"], card["audit_domain"], "reviewed")] += 1
        for check in AUDIT_CHECKS:
            counts[(card["stratum"], card["audit_domain"], f"{check}:{row[check]}")] += 1
    clearance = {}
    for domain in DOMAINS:
        accepted = [row["id"] for row in sample if row["stratum"] == "accepted" and row["audit_domain"] == domain]
        complete = sum(identifier in rows and all(rows[identifier][check] == "pass" for check in AUDIT_CHECKS)
                       for identifier in accepted)
        clearance[domain] = dict(passed=bool(accepted) and complete == len(accepted), passed_examples=complete,
                                 sampled_accepted=len(accepted))
    summary = dict(cohort=COHORT, dry_run_sha256=dry_hash, observer=reviewer, cleared_domains=clearance,
                   sample_count=len(sample), observed_count=len(rows),
                   counts=[dict(stratum=s, domain=d, measure=m, count=n) for (s, d, m), n in sorted(counts.items())],
                   unobserved_by_stratum=[dict(stratum=s, domain=d, count=n) for (s, d), n in sorted(Counter(
                       (r["stratum"], r["audit_domain"]) for r in sample if r["id"] not in rows).items())],
                   note="Diagnostic audit observations only. No frame, detector translation, or annotation approvals issued.")
    with publish(output, digest([dry_hash, document])) as stage:
        write_json(stage / "observations.json", document)
        write_json(stage / "summary.json", summary)
    return summary


def audit_clearance(dry, audit, style):
    receipt = stage_input(audit)
    summary = read_json(audit / "summary.json")
    if summary["cohort"] != COHORT or summary["dry_run_sha256"] != stage_input(dry):
        raise ValueError("Targeted audit belongs to a different CPU screen")
    for domain in ("day", f"night_{style}"):
        if not summary["cleared_domains"][domain]["passed"]:
            raise ValueError(f"Targeted audit has pending or adverse accepted-frame observations for {domain}")
    return receipt


def prepare_dataset(cfg, dry, style, limit, output):
    dry_hash = stage_input(dry)
    verify_sources(cfg, dry)
    rows = read_json(dry / "decisions.json")
    domains = ("day", f"night_{style}")
    eligible = {domain: [r for r in rows if r["domain"] == domain and r["reason"] is None] for domain in domains}
    actual = min(limit, *(len(group) for group in eligible.values()))
    if actual < 2:
        raise ValueError(f"Need at least two eligible images per domain for {style}; found {actual}")
    manifest = []
    with publish(output, digest([dry_hash, style, limit, cfg["seed"]])) as stage:
        for domain in domains:
            candidates = [{**r, "source_image": r["image"], "image": f"{domain}/images/{Path(r['filename']).stem}.png",
                           "class_ids": [box[0] for box in r["boxes"]]} for r in eligible[domain]]
            for row in diverse_sample(candidates, actual, cfg["seed"], rank_all=True):
                source, label = Path(row["image"]), Path(row["label"])
                # Preserve the native crop and apply the recorded projection before writing labels.
                image_path = Path(row["source_image"])
                assert_file(image_path, row["image_sha256"])
                assert_file(label, row["label_sha256"])
                geometry = Geometry(**row["geometry"])
                (stage / source).parent.mkdir(parents=True, exist_ok=True)
                with Image.open(image_path) as image:
                    geometry.apply(image.convert("RGB")).save(stage / source)
                image_label = f"{domain}/labels/{source.stem}.txt"
                write_boxes(stage / image_label, row["projected_boxes"])
                manifest.append({**row, "source_label": str(label), "label": image_label})
        verify_prepared(stage, manifest, required=domains)
        write_json(stage / "manifest.json", manifest)
        write_json(stage / "screening.json", dict(cohort=COHORT, dry_run=str(dry), dry_run_sha256=dry_hash,
                   style=style, requested_limit=limit, actual_pairs=actual,
                   eligible_per_domain={domain: len(group) for domain, group in eligible.items()}))
        write_csv(stage / "statistics.csv", statistics(manifest), ("domain", "measure", "category", "count"))
    return actual
