"""Prioritize a compact CycleGAN V2 audit and ingest explicit human decisions."""

from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
import yaml

from gan_geometry import bottom_crop, read_boxes
from gan_v2_audit import CROP_FRACTIONS, annotate, sheet
from gan_v2_data import (CLASSES, candidate_index, layout_for, layouts, pool_index, read_csv,
                         reviewed_illumination, write_csv)
from src.demo_artifacts import published_document
from src.scene_generation.storage import checksum, digest, publish, read_json, write_json


FRAME_FIELDS = ("split", "filename", "domain", "reviewer", "annotations_complete")
CROP_FIELDS = ("layout", "bottom_fraction", "reviewer", "evidence")
QUEUES = ("day", "night_ir", "night_color", "val_day", "val_night")


def fits(dimensions, boxes, fraction, minimum):
    geometry = bottom_crop(dimensions, fraction)
    return bool(boxes) and all(ratio + 1e-9 >= minimum for _, ratio in map(geometry.box, boxes))


def inventory(cfg, pool):
    candidates, assigned = candidate_index(cfg, pool), layouts(cfg, pool)
    prior = cfg["paths"].get("illumination_review")
    reviewed = reviewed_illumination(cfg, pool) if prior and prior.is_file() else {}
    grouped = defaultdict(list)
    minimum = float(cfg.get("min_retained_box_area", .8))
    if not 0 < minimum <= 1:
        raise ValueError("Invalid minimum retained box area")
    for key, entry in sorted(pool.items()):
        if key not in candidates and key[0] not in {"val_day", "val_night"}:
            continue
        with Image.open(entry.image) as image:
            dimensions = image.size
        layout = layout_for(entry, dimensions, assigned)
        domain = reviewed.get(key, candidates.get(key, key[0]))
        invalid_label = False
        try:
            boxes = read_boxes(entry.label, len(CLASSES))
        except ValueError:
            boxes, invalid_label = [], True
        grouped[layout].append(dict(key=key, domain=domain, verified=key in reviewed and domain != "exclude",
                                    boxes=boxes, invalid_label=invalid_label,
                                    safe=[f for f in (0., *CROP_FRACTIONS) if fits(dimensions, boxes, f, minimum)]))
    return grouped


def shortlist(groups, seed, train, validation, per_group):
    ranks, selected = [], []
    for layout, frames in sorted(groups.items()):
        valid = [r for r in frames if r["safe"] and r["domain"] != "exclude"]
        fraction = max((f for f in (0., *CROP_FRACTIONS) if valid and all(f in r["safe"] for r in valid)), default=0.)
        for queue in QUEUES:
            split = "train_day" if queue == "day" else "train_night" if queue.startswith("night_") else queue
            members = [r for r in frames if r["key"][0] == split]
            if not members:
                continue
            matching = [r for r in members if (queue == r["domain"] or
                        queue.startswith("val_") and r["domain"] != "exclude")]
            usable = [r for r in matching if fraction in r["safe"]]
            known = sum(r["verified"] for r in usable)
            agreement = len(matching)/len(members)
            if queue == "val_night":
                domains = Counter(r["domain"] for r in matching if r["verified"])
                agreement = max(domains.values()) / sum(domains.values()) if domains else None
            scores = dict(layout=layout, queue=queue, group_size=len(members), usable=len(usable), already_verified=known,
                          labeled=sum(bool(r["boxes"]) for r in members),
                          invalid_labels=sum(r["invalid_label"] for r in members), illumination_agreement=agreement,
                          proposed_crop=fraction, shortlisted=0,
                          reason=("eligible for review" if usable else "no usable frames for this queue"))
            ranks.append((scores, usable))
    output = []
    for queue in QUEUES:
        budget = validation if queue.startswith("val_") else train
        ranked = sorted(((report, frames) for report, frames in ranks if report["queue"] == queue),
                        key=lambda pair: (-pair[0]["already_verified"], -pair[0]["usable"],
                                          -pair[0]["labeled"]/pair[0]["group_size"],
                                          -(pair[0]["illumination_agreement"] or 0),
                                          -pair[0]["proposed_crop"], pair[0]["layout"]))
        for index, (report, frames) in enumerate(ranked, 1):
            take = min(budget, per_group, len(frames))
            ranked_frames = sorted(frames, key=lambda r: (not r["verified"], digest([seed, queue, r["key"]])))
            selected.extend((report["layout"], report["proposed_crop"], queue, row) for row in ranked_frames[:take])
            budget -= take
            report.update(rank=index, shortlisted=take)
            if frames and not take:
                report["reason"] = "outside review budget"
            elif take:
                report["reason"] = "parseable positive labels and proposed crop retains every box"
            output.append(report)
    return output, selected


def build_review(cfg, output, train, validation, per_group):
    pool = pool_index(cfg)
    ranks, selected = shortlist(inventory(cfg, pool), cfg["seed"], train, validation, per_group)
    rows = []
    previews = defaultdict(list)
    for layout, fraction, queue, row in selected:
        entry = pool[row["key"]]
        previews[layout].append((entry, row["boxes"], fraction))
        rows.append(dict(split=entry.pool, filename=entry.image.name, layout=layout, suggested_domain=row["domain"],
                         queue=queue, proposed_crop=fraction, image_sha256=checksum(entry.image),
                         label_sha256=checksum(entry.label)))
    if not rows:
        raise ValueError("The audit has no crop-safe positive candidates")
    with publish(output, digest([ranks, rows])) as stage:
        fields = tuple(ranks[0])
        write_csv(stage / "groups.csv", ranks, fields)
        write_csv(stage / "frames.csv", rows, tuple(rows[0]))
        write_csv(stage / "frame-decisions.template.csv", (
            dict(split=row["split"], filename=row["filename"]) for row in rows), FRAME_FIELDS)
        write_csv(stage / "crop-decisions.template.csv", (
            dict(layout=layout) for layout in sorted(previews)), CROP_FIELDS)
        for layout, images in sorted(previews.items()):
            def cards():
                for entry, boxes, fraction in images:
                    with Image.open(entry.image) as decoded:
                        original = decoded.convert("RGB")
                    geo = bottom_crop(original.size, fraction)
                    yield [(f"{entry.pool} {entry.image.name}", original), ("Original boxes", annotate(original, boxes, True)),
                           (f"Proposed crop {fraction:.0%}", annotate(geo.apply(original), [geo.box(b)[0] for b in boxes]))]

            sheet(stage / "sheets" / f"{digest(layout)[:12]}.png", cards(), 3)
        write_csv(stage / "sheet-index.csv", (dict(layout=layout, sheet_prefix=digest(layout)[:12], frames=len(images))
                  for layout, images in sorted(previews.items())), ("layout", "sheet_prefix", "frames"))
        write_json(stage / "inventory.json", rows)
    return output


def ingest(cfg, review, frames_file, crop_file, output):
    marker = read_json(review / "_complete.json")
    inventory_rows = published_document(review, "inventory.json", marker)
    indexed = {(r["split"], r["filename"]): r for r in inventory_rows}
    proposed = {row["layout"]: row["proposed_crop"] for row in inventory_rows}
    rules = {}
    for row in read_csv(crop_file, CROP_FIELDS):
        layout = row["layout"]
        if not row["bottom_fraction"].strip():
            continue
        fraction = float(row["bottom_fraction"])
        if (layout not in proposed or layout in rules or fraction not in (0., proposed[layout])
                or not row["reviewer"].strip() or not row["evidence"].strip()):
            raise ValueError(f"Invalid reviewed crop decision: {row}")
        rules[layout] = dict(bottom_fraction=fraction, reviewer=row["reviewer"], evidence=row["evidence"])

    pool = pool_index(cfg)
    assigned = layouts(cfg, pool)
    decisions, counts, locations, seen = [], Counter(), defaultdict(set), set()
    for row in read_csv(frames_file, FRAME_FIELDS):
        domain = row["domain"].strip()
        if not domain:
            continue
        key = row["split"], row["filename"]
        if key not in indexed or key not in pool or key in seen or not row["reviewer"].strip():
            raise ValueError(f"Invalid or duplicate reviewed frame decision: {key}")
        seen.add(key)
        if domain == "exclude":
            continue
        allowed = {"day"} if key[0].endswith("_day") else {"night_ir", "night_color"}
        if domain not in allowed or row["annotations_complete"].strip() != "yes":
            raise ValueError(f"Confirm illumination and target annotation completeness for {key}")
        entry, audited = pool[key], indexed[key]
        if (checksum(entry.image), checksum(entry.label)) != (audited["image_sha256"], audited["label_sha256"]):
            raise ValueError(f"Frame or annotations changed after review packaging: {key}")
        with Image.open(entry.image) as image:
            layout = layout_for(entry, image.size, assigned)
            if layout != audited["layout"] or layout not in rules:
                raise ValueError(f"Missing or changed crop approval for {key}")
            if not fits(image.size, read_boxes(entry.label, len(CLASSES)), rules[layout]["bottom_fraction"],
                        float(cfg.get("min_retained_box_area", .8))):
                raise ValueError(f"Approved crop fails annotation retention: {key}")
        counts[f"{key[0]}:{domain}"] += 1
        locations[f"{key[0]}:{domain}"].add(entry.location)
        decisions.append({**row, "domain": domain, **{k: audited[k] for k in ("image_sha256", "label_sha256")}})

    evidence = {}
    for style in ("ir", "color"):
        train_key, val_key = f"train_night:night_{style}", f"val_night:night_{style}"
        evidence[style] = dict(train_pairs=min(counts["train_day:day"], counts[train_key]),
                               validation_pairs=min(counts["val_day:day"], counts[val_key]),
                               train_night_locations=len(locations[train_key]))
    eligible = [style for style, row in evidence.items() if row["train_pairs"] >= 2 and row["validation_pairs"] >= 2]
    preferred = max(eligible, key=lambda key: (evidence[key]["train_pairs"], evidence[key]["validation_pairs"],
                                                evidence[key]["train_night_locations"], key == "ir"), default=None)
    summary = dict(approved_counts=dict(counts), approved_locations={key: len(v) for key, v in locations.items()},
                   domains=evidence, preferred_domain=preferred,
                   selection="Most verified balanced training pairs, then validation pairs and night camera locations; IR breaks ties")
    with publish(output, digest([marker, decisions, rules])) as stage:
        write_csv(stage / "illumination_review.csv", decisions, (*FRAME_FIELDS, "image_sha256", "label_sha256"))
        (stage / "crop_rules.yaml").write_text(yaml.safe_dump({"layouts": rules}), encoding="utf-8")
        write_json(stage / "summary.json", summary)
        write_json(stage / "review_receipt.json", dict(bundle_sha256=checksum(review / "_complete.json"),
                   frame_decisions_sha256=checksum(frames_file), crop_decisions_sha256=checksum(crop_file)))
    return summary
