"""Rank and review exact camera/layout/size groups from an existing GAN screen."""

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image
import yaml

from gan_geometry import bottom_crop
from gan_priority_review import FRAME_FIELDS, fits
from gan_v2_audit import CROP_FRACTIONS, annotate, sheet
from gan_v2_data import CLASSES, layout_for, layouts, pool_index, read_csv
from gan_v2_screening import COHORT, DOMAINS, RULESET, key_of, verify_sources
from src.scene_generation.storage import (assert_file, checksum, csv_rows, digest, publish, read_json, stage_input,
                                          write_csv, write_json)

DECISION_FIELDS = ("group_id", "decision", "bottom_fraction", "reviewer", "evidence")
SIGNED_FIELDS = (*FRAME_FIELDS, "image_sha256", "label_sha256")
FRACTIONS = (0., *CROP_FRACTIONS)


def group_of(row):
    return row["location"], row["layout"], tuple(row["dimensions"])


def read_screen(cfg, dry):
    token = stage_input(dry)
    report = read_json(dry / "summary.json")
    if report["cohort"] != COHORT or report["rules"] != RULESET:
        raise ValueError("Layout review needs a completed screen with the current, unchanged screening rules")
    verify_sources(cfg, dry)
    return token, report, read_json(dry / "decisions.json")


def mixed_night_groups(rows):
    styles = defaultdict(set)
    for row in rows:
        if row["split"] == "train_night" and row["dimensions"]:
            styles[group_of(row)].update(domain for domain in (
                row["domain"], row["heuristic_domain"], row.get("exact_verified_domain")) if domain in DOMAINS[1:])
    return {key for key, domains in styles.items() if len(domains) > 1}


def crop_only_rows(rows):
    mixed = mixed_night_groups(rows)
    for row in rows:
        if row["reason"] != "unverified_camera_crop":
            continue
        width, height = row["dimensions"]
        if row["domain"] in DOMAINS[1:] and group_of(row) in mixed:
            continue
        if any(min(w*width, h*height) < RULESET["minimum_native_box_side_px"] for _, _, _, w, h in row["boxes"]):
            continue
        yield row


def rank_layouts(rows, review_limit):
    baseline = Counter(row["domain"] for row in rows if row["reason"] is None)
    cameras = {domain: {r["location"] for r in rows if r["reason"] is None and r["domain"] == domain} for domain in DOMAINS}
    crop_rejections = Counter(group_of(row) for row in rows if row["reason"] == "unverified_camera_crop")
    groups = {group: [] for group in crop_rejections}
    all_frames = defaultdict(list)
    for row in crop_only_rows(rows):
        groups[group_of(row)].append(row)
    for row in rows:
        if row["dimensions"] and (key := group_of(row)) in groups and row["reason"] != "unreadable_image":
            all_frames[key].append(row)
    pending = []
    for key, candidates in groups.items():
        projections = {fraction: Counter(r["domain"] for r in candidates if fits(key[2], r["boxes"], fraction,
                        RULESET["box_retention"])) for fraction in FRACTIONS}
        totals = {str(fraction): {domain: counts[domain] for domain in DOMAINS} for fraction, counts in projections.items()}
        pending.append(dict(group_id=digest(key)[:20], camera=key[0], layout=key[1], dimensions=list(key[2]),
                            available_frames=len(all_frames[key]), crop_rejections=crop_rejections[key],
                            blocked_by_other_rules=crop_rejections[key]-len(candidates), potential=totals, candidate_rows=candidates,
                            frames=all_frames[key]))

    def marginal(group):
        counts = group["potential"]["0.0"]
        gains = {style: min(current["day"]+counts["day"], current[style]+counts[style])-min(current["day"], current[style])
                 for style in DOMAINS[1:]}
        new = sum(bool(counts[domain]) and group["camera"] not in cameras[domain] for domain in DOMAINS)
        return gains, new, (sum(gains.values()), new, counts["night_color"]+counts["night_ir"], sum(counts.values()))

    ranked, current = [], baseline.copy()
    while pending and len(ranked) < review_limit:
        # Recompute marginal contribution after each shortlisted group to reward complementary day/night coverage.
        group = min(pending, key=lambda item: (*(-score for score in marginal(item)[2]), item["group_id"]))
        if not any(group["potential"]["0.0"].values()):
            break
        pending.remove(group)
        gains, novelty, _ = marginal(group)
        ranked.append({**group, "rank": len(ranked)+1, "shortlisted": True, "marginal_pairs": gains,
                       "new_camera_domains": novelty})
        counts = group["potential"]["0.0"]
        current.update(counts)
        for domain in DOMAINS:
            if counts[domain]:
                cameras[domain].add(group["camera"])
    for group in sorted(pending, key=lambda item: (*(-score for score in marginal(item)[2]), item["group_id"])):
        gains, novelty, _ = marginal(group)
        ranked.append({**group, "rank": len(ranked)+1, "shortlisted": False, "marginal_pairs": gains,
                       "new_camera_domains": novelty})
    return ranked


def capture_metadata(path):
    result = {}
    for row in read_csv(path, ("file_name",)):
        stem = Path(row["file_name"].replace("\\", "/")).stem.casefold()
        season = (row.get("season") or "").strip()
        capture = (row.get("datetime") or "").strip()
        sequence = next((row[column].strip() for column in ("sequence_id", "seq_id", "sequence") if row.get(column)), "")
        try:
            day = datetime.fromisoformat(capture.replace("Z", "+00:00")).date().isoformat()
        except ValueError:
            day = ""
        session = ("sequence", f"{season}/{sequence}") if sequence else ("capture_day_proxy", f"{season}/{day}") if day else ("unknown", "")
        result[stem] = dict(session_source=session[0], session=session[1], capture_datetime=capture)
    return result


def representative(group, meta, limit, seed):
    candidates = {key_of(row) for row in group["candidate_rows"]}
    available = [{**row, **meta[Path(row["filename"]).stem.casefold()]} for row in group["frames"]]
    used_sessions, used_styles, selected = set(), set(), []
    while available and len(selected) < limit:
        def priority(row):
            domain = row["domain"] or row["heuristic_domain"]
            session = row["session_source"], row["session"]
            return (not selected and key_of(row) not in candidates,
                    not row["session"] or session in used_sessions, domain in used_styles,
                    key_of(row) not in candidates, not bool(row["flags"]), digest([seed, key_of(row)]))

        row = min(available, key=priority)
        available.remove(row)
        used_sessions.add((row["session_source"], row["session"]))
        used_styles.add(row["domain"] or row["heuristic_domain"])
        selected.append(row)
    return selected


def focused_witnesses(group, meta, limit, seed, fraction):
    def survives(row):
        return fits(group["dimensions"], row["boxes"], fraction, RULESET["box_retention"])

    recoverable = [row for row in group["candidate_rows"] if survives(row)]
    clipped = [row for row in group["frames"] if row["boxes"] and not survives(row)]
    safe_limit = min(len(recoverable), max((limit+1)//2, limit-len(clipped)))
    return {
        "recoverable": representative({**group, "frames": recoverable}, meta, safe_limit, seed),
        "crop_clips_box": representative({**group, "frames": clipped}, meta, limit-safe_limit, seed),
    }


def verified_preview_source(witness, pool, assigned):
    entry = pool[key_of(witness)]
    if not entry.pool.startswith("train_") or entry.location != witness["location"]:
        raise ValueError(f"Invalid layout review witness: {entry.image}")
    assert_file(entry.image, witness["image_sha256"])
    assert_file(entry.label, witness["label_sha256"])
    with Image.open(entry.image) as decoded:
        if list(decoded.size) != witness["dimensions"] or layout_for(entry, decoded.size, assigned) != witness["layout"]:
            raise ValueError(f"Layout review framing or assignment changed: {entry.image}")
        return decoded.convert("RGB")


def approval_roots(report):
    roots = []
    for source in report["approvals"]:
        root = Path(source["path"])
        if stage_input(root) != source["approvals_sha256"]:
            raise ValueError(f"The source study approval publication changed: {root}")
        roots.append(root)
    return roots


def ir_diagnosis(dry, report, rows, extra_approvals):
    baseline = {key_of(row): row for row in rows}
    assets = {key_of(row): row for row in read_json(dry / "source_inventory.json")}
    refs = {key_of(row) for row in read_csv(dry / "verified_validation" / "illumination_review.csv", SIGNED_FIELDS)
            if row["domain"] == "night_ir"}
    duplicates = {key_of(row): row["reference"] for row in read_csv(dry / "duplicate_rejections.csv",
                                                                   ("split", "filename", "reference"))}
    signed = defaultdict(list)
    for root in dict.fromkeys([*approval_roots(report), *extra_approvals]):
        token = stage_input(root)
        for row in read_csv(root / "illumination_review.csv", SIGNED_FIELDS):
            if row["domain"] == "night_ir" and row["reviewer"].strip() and row["annotations_complete"] == "yes":
                signed[key_of(row)].append((row, str(root), token))
    mixed = mixed_night_groups(rows)
    queued, exact, all_rows = Counter(), Counter(), []
    for key in sorted(baseline.keys() | signed.keys()):
        row = baseline.get(key, {})
        queue, auto = row.get("heuristic_domain"), row.get("domain")
        if "night_ir" not in (queue, auto, row.get("exact_verified_domain")) and key not in signed:
            continue
        signed_rows = signed.get(key, [])
        matches = [path for decision, path, _ in signed_rows if key in assets and all(
                   decision[field] == assets[key][field] for field in ("image_sha256", "label_sha256"))]
        applied = row.get("exact_verified_domain") == "night_ir" or key in refs
        if row:
            fate = row["reason"] or "eligible"
        elif key in refs:
            fate = "verified_validation_reference"
        elif key in duplicates and matches:
            fate = "verified_validation_near_duplicate"
        else:
            fate = "outside_training_inventory" if not key[0].startswith("val_") else "not_retained_as_verified_reference"
        if queue == "night_ir":
            queued[fate] += 1
        if signed_rows:
            exact[(key[0], "hash_match" if matches else "hash_unbound", fate)] += 1
        features = row.get("features", {})
        failed = [name for name, (low, high) in RULESET["thresholds"]["night_ir"].items()
                  if name in features and not low <= features[name] <= high]
        all_rows.append(dict(split=key[0], filename=key[1], camera=assets.get(key, {}).get("location"),
                             layout=row.get("layout"), original_queue=queue, fresh_domain=auto, screening_fate=fate,
                             ir_threshold_failures=failed, illumination_features=features,
                             mixed_style_layout=bool(row.get("dimensions") and group_of(row) in mixed),
                             duplicate_reference=duplicates.get(key), matching_signed_sources=matches,
                             all_signed_sources=[{"path": path, "sha256": token} for _, path, token in signed_rows],
                             ir_decision_applied_or_reference=applied))
    possible_ir = [row for row in crop_only_rows(rows) if row["domain"] == "night_ir"]
    return dict(ir_queue_fates=dict(queued), fresh_ir_classification_fates=dict(Counter(
                    row["screening_fate"] for row in all_rows if row["fresh_domain"] == "night_ir")),
                verified_ir_fates=[dict(split=split, binding=binding, fate=fate, count=count)
                                   for (split, binding, fate), count in sorted(exact.items())],
                queued_ir_threshold_failures=dict(Counter(check for row in all_rows if row["original_queue"] == "night_ir"
                                                         for check in row["ir_threshold_failures"])),
                queued_ir_in_mixed_layouts=sum(row["original_queue"] == "night_ir" and row["mixed_style_layout"] for row in all_rows),
                ir_candidates_blocked_only_by_crop_before_duplicate_screen=len(possible_ir),
                verified_ir_validation_pairs=report["balanced_pairs"]["ir"]["human_verified_validation"],
                note="Recorded fates are from the source screen. Mixed styles are checked separately because earlier crop rejections can mask them. Threshold failures can co-occur."), all_rows


def build_review(cfg, dry, output, limit, per_group, extra_approvals=(), *, focus_crop=None):
    if not 1 <= limit <= 30 or not 2 <= per_group <= 8:
        raise ValueError("Choose 1–30 layouts and 2–8 example frames per layout")
    if focus_crop is not None and focus_crop not in CROP_FRACTIONS:
        raise ValueError("Focus crop must be one of the displayed nonzero crops")
    token, report, rows = read_screen(cfg, dry)
    pool = pool_index(cfg)
    assigned, meta = layouts(cfg, pool), capture_metadata(cfg["paths"]["subset"])
    ranked = rank_layouts(rows, limit)
    diagnosis, ir_rows = ir_diagnosis(dry, report, rows, extra_approvals)
    signature = digest([token, limit, per_group, focus_crop, [stage_input(path) for path in extra_approvals]])
    with publish(output, signature) as stage:
        write_json(stage / "source.json", dict(cpu_screen=str(dry), sha256=token))
        write_json(stage / "ir_diagnosis.json", diagnosis)
        write_json(stage / "ir_frames.json", ir_rows)
        fields = ("split", "filename", "camera", "layout", "original_queue", "fresh_domain", "screening_fate",
                  "ir_threshold_failures", "mixed_style_layout", "duplicate_reference", "matching_signed_sources",
                  "ir_decision_applied_or_reference")
        write_csv(stage / "ir_frames.csv", ({field: row[field] for field in fields} for row in ir_rows), fields)
        inventory, scores, sample_index = [], [], []
        for group in ranked:
            identifier = group["group_id"]
            summary = {key: value for key, value in group.items() if key not in {"frames", "candidate_rows"}}
            counts, gains = summary["potential"]["0.0"], group["marginal_pairs"]
            scores.append(dict(rank=group["rank"], group_id=identifier, shortlisted=group["shortlisted"],
                               camera=group["camera"], layout=group["layout"], dimensions="x".join(map(str, group["dimensions"])),
                               crop_rejections=group["crop_rejections"], blocked_by_other_rules=group["blocked_by_other_rules"],
                               potential_day=counts["day"], potential_color=counts["night_color"], potential_ir=counts["night_ir"],
                               marginal_color_pairs=gains["night_color"], marginal_ir_pairs=gains["night_ir"],
                               new_camera_domains=group["new_camera_domains"]))
            if not group["shortlisted"]:
                continue
            samples = ({"all": representative(group, meta, per_group, cfg["seed"])} if focus_crop is None
                       else focused_witnesses(group, meta, per_group, cfg["seed"], focus_crop))
            cards = defaultdict(list)
            group_witnesses = []
            witnesses = ((role, row) for role, examples in samples.items() for row in examples)
            for index, (role, row) in enumerate(witnesses, 1):
                original = verified_preview_source(row, pool, assigned)
                sample = {field: row[field] for field in ("split", "filename", "location", "layout", "dimensions",
                          "image_sha256", "label_sha256", "session_source", "session", "capture_datetime")}
                sample.update(group_id=identifier, example=index, previous_fate=row["reason"],
                              sample_role=role, focus_crop=focus_crop)
                sample_index.append(sample)
                group_witnesses.append(sample)
                caption = f"{index}. Original"
                if focus_crop is not None:
                    outcome = "retains boxes" if role == "recoverable" else "clips box"
                    caption += f" | {outcome} at {focus_crop:.0%}"
                cells = [(caption, original), ("Source boxes", annotate(original, row["boxes"], True))]
                for fraction in CROP_FRACTIONS:
                    geo = bottom_crop(original.size, fraction)
                    projected = [box for box, _ in map(geo.box, row["boxes"]) if box is not None]
                    risk = " | clips box" if row["boxes"] and not fits(original.size, row["boxes"], fraction, 1.) else ""
                    cells.append((f"Bottom {fraction:.0%}{risk}", annotate(geo.apply(original), projected)))
                for _, image in cells:
                    image.thumbnail((400, 245), Image.Resampling.LANCZOS)
                cards[role].append(cells)
            for role, examples in cards.items():
                name = identifier if role == "all" else f"{identifier}_{role}"
                sheet(stage / "sheets" / f"{name}.png", examples, 6, tile=(285, 205), page_size=per_group)
            inventory.append({**summary, "witnesses": group_witnesses, "focus_crop": focus_crop,
                              "sample_counts": {role: len(examples) for role, examples in samples.items()}})
        write_json(stage / "inventory.json", inventory)
        rank_fields = ("rank", "group_id", "shortlisted", "camera", "layout", "dimensions", "crop_rejections", "blocked_by_other_rules", "potential_day", "potential_color",
                       "potential_ir", "marginal_color_pairs", "marginal_ir_pairs", "new_camera_domains")
        write_csv(stage / "ranked_layouts.csv", scores, rank_fields)
        write_csv(stage / "witnesses.csv", sample_index, ("split", "filename", "location", "layout", "dimensions", "image_sha256",
                  "label_sha256", "session_source", "session", "capture_datetime", "group_id", "example", "previous_fate",
                  "sample_role", "focus_crop"))
        write_csv(stage / "layout-decisions.template.csv", ({"group_id": row["group_id"]} for row in inventory), DECISION_FIELDS)
    return len(ranked), len(inventory)


def ingest_layouts(cfg, dry, review, decisions, output):
    old_token, _, _ = read_screen(cfg, dry)
    review_token = stage_input(review)
    source = read_json(review / "source.json")
    if source != {"cpu_screen": str(dry), "sha256": old_token}:
        raise ValueError("Layout decisions belong to a different source screen")
    by_id = {row["group_id"]: row for row in read_json(review / "inventory.json")}
    selected = {}
    supplied = checksum(decisions)
    for row in csv_rows(decisions, DECISION_FIELDS):
        identifier = row["group_id"]
        decision = row["decision"]
        if identifier not in by_id or identifier in selected:
            raise ValueError(f"Unknown or duplicate reviewed layout {identifier}")
        selected[identifier] = {field: row[field] for field in DECISION_FIELDS}
        if not any(row[field] for field in DECISION_FIELDS[1:]):
            continue
        if decision not in {"approve", "reject"} or not row["reviewer"] or not row["evidence"]:
            raise ValueError(f"A named reviewer and evidence must accompany the decision for {identifier}")
        if decision == "approve":
            if not row["bottom_fraction"] or float(row["bottom_fraction"]) not in FRACTIONS:
                raise ValueError(f"Choose a displayed crop fraction for {identifier}")
        elif row["bottom_fraction"]:
            raise ValueError(f"Leave the crop fraction blank when rejecting {identifier}")
    assert_file(decisions, supplied)
    pool = pool_index(cfg)
    assigned = layouts(cfg, pool)
    approvals = []
    with publish(output, digest([old_token, review_token, supplied])) as stage:
        write_csv(stage / "decisions.csv", selected.values(), DECISION_FIELDS)
        for identifier, row in selected.items():
            if row["decision"] != "approve":
                continue
            group = by_id[identifier]
            fraction = float(row["bottom_fraction"])
            witnesses = group["witnesses"]
            if not witnesses or any(group_of(w) != (group["camera"], group["layout"], tuple(group["dimensions"])) for w in witnesses):
                raise ValueError(f"Crop approval witnesses do not match the reviewed camera, layout and size: {identifier}")
            relative = Path("groups") / identifier
            lineage = dict(cpu_screen_sha256=old_token, layout_bundle_sha256=review_token,
                           crop_decisions_sha256=supplied, group_id=identifier)
            # One legacy-compatible package per exact group prevents a reused layout name from widening approval scope.
            with publish(stage / relative / "review", digest([lineage, witnesses, fraction])) as bundle:
                write_json(bundle / "inventory.json", [{**w, "proposed_crop": fraction} for w in witnesses])
                write_json(bundle / "layout_lineage.json", lineage)
            bundle_hash = checksum(stage / relative / "review" / "_complete.json")
            with publish(stage / relative / "approvals", digest([lineage, row, bundle_hash])) as approval:
                for witness in witnesses:
                    verified_preview_source(witness, pool, assigned)
                rules = {group["layout"]: dict(bottom_fraction=fraction, reviewer=row["reviewer"], evidence=row["evidence"])}
                (approval / "crop_rules.yaml").write_text(yaml.safe_dump({"layouts": rules}), encoding="utf-8")
                write_csv(approval / "illumination_review.csv", [], SIGNED_FIELDS)
                write_json(approval / "review_receipt.json", {**lineage, "bundle_sha256": bundle_hash})
            approvals.append((relative / "approvals").as_posix())
        summary = dict(source_screen_sha256=old_token, review_sha256=review_token, approvals=approvals,
                       approved_layouts=len(approvals), rejected_layouts=sum(row["decision"] == "reject" for row in selected.values()),
                       pending_layouts=len(by_id)-sum(bool(row["decision"]) for row in selected.values()), frame_approvals=0)
        write_json(stage / "summary.json", summary)
    return summary


def rescreen_inputs(cfg, dry, review, publication):
    old_token, report, _ = read_screen(cfg, dry)
    revision = stage_input(publication)
    summary = read_json(publication / "summary.json")
    review_token = stage_input(review)
    if summary["source_screen_sha256"] != old_token or summary["review_sha256"] != review_token or not summary["approvals"]:
        raise ValueError("A matching layout review with at least one approved group is required")
    roots = [publication / relative for relative in summary["approvals"]]
    for root in roots:
        if not root.resolve().is_relative_to(publication.resolve()):
            raise ValueError("Layout approval path escapes its publication")
    return [*approval_roots(report), *roots], dict(cpu_screen_sha256=old_token, layout_review_sha256=review_token,
                                                  layout_approvals_sha256=revision)
