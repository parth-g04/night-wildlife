"""Read-only registration, approval verification and leakage checks."""
from collections import defaultdict
from pathlib import Path

from ..common import resolve_repo_path
from ..gan_geometry import Geometry, images_in, read_boxes, unique_stems
from ..scene_generation.datasets import checked_record, load_sources, overlap_audit
from ..scene_generation.review import decisions
from ..scene_generation.storage import (assert_file, checksum, csv_rows, read_json, safe_id,
                                         stage_input)
from .sampling import distribution


def source_identity(record):
    return [f"{record['dataset']}/{record['image_id'].casefold()}",
            f"pixels/{record['pixel_sha256']}"]


def hydrate(row):
    metadata = row["metadata"]
    row["period"] = metadata.get("condition", "unknown").casefold()
    if row["period"] == "twilight":
        row["period"] = "dusk"
    row["kind"] = "real"
    row["source_keys"] = source_identity(row)
    return row


def real_inventory(name, spec, settings, progress=None):
    rows = [hydrate(row) for row in load_sources(name, spec, progress=progress)]
    if name == "serengeti":
        periods = {row["image_id"].casefold(): row["period"] for row in
                   csv_rows(spec["split_manifest"], ("image_id", "period"))}
        for row in rows:
            row["period"] = periods.get(row["image_id"].casefold(),
                                        "night" if row["illumination"] in {"ir", "rgb"} else "unknown")
    approved = settings.get("reviewed_illumination")
    if approved:
        by_id = {row["image_id"]: row for row in rows}
        seen = set()
        for review in csv_rows(resolve_repo_path(approved), ("image_id", "sha256", "style", "reviewer", "decision")):
            key = review["image_id"]
            row = by_id.get(key)
            if (row is None or key in seen or review["sha256"] != row["source_sha256"]
                    or not review["reviewer"] or review["decision"] not in {"accept", "reject"}):
                raise ValueError(f"Invalid or stale reviewed illumination for {key}")
            seen.add(key)
            if review["decision"] == "accept":
                if row["period"] != "night" or review["style"] not in {"ir", "rgb"}:
                    raise ValueError(f"Invalid reviewed nighttime domain for {key}")
                row["reviewed_illumination"] = review["style"]
    return rows


def source_lookup(rows):
    return {(row["dataset"], row["image_id"].casefold()): row for row in rows}


def verify_source(source, lookup):
    row = lookup.get((source["dataset"], source["image_id"].casefold()))
    if (not row or row["split"] != "train" or source["split"] != "train"
            or row["location"] != source["location"] or row["source_sha256"] != source["source_sha256"]
            or row["label_sha256"] != source["label_sha256"]):
        raise ValueError(f"Synthetic provenance is stale or outside established training: {source['image_id']}")
    return row


def pair_index(root, nested=False):
    parts = ("train",) if nested else ()
    images = unique_stems(images_in(root.joinpath("images", *parts)))
    labels = unique_stems(p for p in root.joinpath("labels", *parts).iterdir()
                          if p.is_file() and p.suffix.lower() == ".txt")
    if images.keys() != labels.keys():
        raise ValueError(f"Image/label mismatch in {root}")
    return images, labels


def synthetic_record(dataset, spec, image_id, image, label, kind, source_rows, style, **extra):
    row = checked_record(dataset, spec, image_id=image_id, image=image, label=label,
                         location="synthetic", split="train", style=style, empty=False)
    row.update(extra, period="night", kind=kind,
               source_ids=sorted({src["id"] for src in source_rows}),
               source_keys=sorted({key for src in source_rows for key in source_identity(src)}))
    return row


def verify_scene_stage(root):
    stage_input(root)
    recipe = read_json(root / "_complete.json")["recipe"]["inputs"]
    all_approvals = {}
    for kind in ("masks", "backgrounds", "scenes"):
        bundle = root.parent / f"review-{kind}"
        if stage_input(bundle) != recipe[f"review-{kind}"]:
            raise ValueError(f"Changed {kind} review artifact")
        approvals, fingerprint = decisions(bundle, root.parent / "approvals" / f"{kind}.csv", kind)
        if fingerprint != recipe[f"{kind}_approval_sha256"]:
            raise ValueError(f"Changed {kind} approval records")
        all_approvals[kind] = approvals
    return all_approvals


def approved_scenes(dataset, spec, root, lookup, allow_fixture=False):
    approval = verify_scene_stage(root)
    manifest = read_json(root / "provenance.json")
    mapping = read_json(root / "class_mapping.json")
    names = {int(key): entry["name"] for key, entry in mapping["yolo"].items()}
    if (mapping["source_dataset"] != dataset or names != spec["classes"] or manifest["split"] != "train"
            or manifest["method"] != "controlled_mask_based_copy_paste"
            or manifest["fixture_only"] and not allow_fixture):
        raise ValueError("Scene export has incompatible classes, dataset, approval provenance or fixture status")
    images, labels = pair_index(root, True)
    result, found = [], set()
    for item in manifest["scenes"]:
        key = safe_id(item["scene_id"])
        scene = item["scene"]
        if key in found or approval["scenes"].get(key) != item["approval"] or key != scene["id"]:
            raise ValueError(f"Missing, duplicate or stale scene approval: {key}")
        found.add(key)
        assert_file(images[key.casefold()], item["image_sha256"])
        assert_file(labels[key.casefold()], item["label_sha256"])
        bg = scene["background"]
        if approval["backgrounds"].get(bg["id"]) != bg["approval"]:
            raise ValueError(f"Missing background approval in {key}")
        sources = [verify_source(bg["source"], lookup)]
        asset_ids, visibility = [], []
        for obj in scene["instances"]:
            if (approval["masks"].get(obj["asset_id"]) != obj["asset_approval"]
                    or obj["source"]["dataset"] != dataset or not 0 < obj["visible_area"] <= obj["original_area"]):
                raise ValueError(f"Invalid mask approval or visible area in {key}")
            sources.append(verify_source(obj["source"], lookup))
            asset_ids.append(obj["asset_id"])
            visibility.append(obj["visible_area"] / obj["original_area"])
        row = synthetic_record(dataset, spec, key, images[key.casefold()], labels[key.casefold()], "scenes", sources,
                               scene["illumination"], visible_fractions=visibility, asset_ids=asset_ids,
                               background_id=bg["id"],
                               augmentation_condition=manifest.get("augmentation_condition", "unspecified"))
        from ..scene_generation.composition import yolo_row
        expected = [yolo_row(obj["category_id"], obj["bbox"], scene["size"]) for obj in scene["instances"]]
        if row["size"] != scene["size"] or not same_boxes(row["boxes"], expected):
            raise ValueError(f"Scene boxes disagree with approved annotations: {key}")
        result.append(row)
    if {key.casefold() for key in found} != images.keys() or found != approval["scenes"].keys():
        raise ValueError("Scene export and accepted review inventory disagree")
    return result


def same_boxes(actual, expected):
    return len(actual) == len(expected) and all(
        abs(a - b) < 2e-7 for first, second in zip(actual, expected) for a, b in zip(first, second))


def approved_translations(dataset, spec, root, lookup):
    real = {Path(row["image"]).resolve(): row for row in lookup.values()
            if row["dataset"] == dataset and row["split"] == "train" and row["period"] == "day"}
    images, labels = pair_index(root)
    found, sources, rows = set(), set(), []
    for item in read_json(root / "manifest.json"):
        key = Path(item["generated_name"]).stem.casefold()
        source = real.get(Path(item["source_image"]).resolve())
        if (key in found or not item["reviewer"].strip() or not source or item["split"] != "train_day"
                or Path(item["source_label"]).resolve() != Path(source["label"]).resolve()
                or source["id"] in sources):
            raise ValueError(f"Invalid reviewed translation provenance: {key}")
        found.add(key)
        sources.add(source["id"])
        assert_file(images[key], item["sha256"])
        for field, original in (("source_sha256", "source_sha256"), ("source_label_sha256", "label_sha256")):
            if field in item and item[field] != source[original]:
                raise ValueError(f"Reviewed translation source has changed: {key}")
        if "label_sha256" in item:
            assert_file(labels[key], item["label_sha256"])
        shape = Geometry(**item["geometry"])
        row = synthetic_record(dataset, spec, key, images[key], labels[key], "translation", [source],
                               "unknown", reviewer=item["reviewer"])
        boxes = [box for src in source["boxes"] if (box := shape.box(src)[0]) is not None]
        if (list(shape.original) != source["size"] or list(shape.output) != row["size"]
                or not boxes or not same_boxes(row["boxes"], boxes)):
            raise ValueError(f"Reviewed translation geometry disagrees with provenance: {key}")
        rows.append(row)
    if found != images.keys():
        raise ValueError("Translation manifest and image pool disagree")
    return rows


def approved_reviewed(dataset, spec, root, lookup):
    """Generic reviewed export for methods that supply newly validated annotations."""
    images, labels = pair_index(root)
    manifest = read_json(root / "manifest.json")
    if (manifest["dataset"] != dataset
            or {int(k): v for k, v in manifest["class_names"].items()} != spec["classes"]):
        raise ValueError("Generic reviewed export has incompatible native classes")
    from ..scene_generation.storage import digest
    approvals = {}
    for row in csv_rows(root / "review.csv", ("id", "checksum", "decision", "reviewer")):
        key = safe_id(row["id"])
        if key in approvals or row["decision"] not in {"accept", "reject"} or not row["reviewer"]:
            raise ValueError(f"Unresolved generic review: {key}")
        approvals[key] = row
    verified, result = set(), []
    for raw in manifest["items"]:
        key = safe_id(raw["id"])
        if key in verified or raw["split"] != "train" or not raw["sources"]:
            raise ValueError(f"Invalid generic manifest entry: {key}")
        verified.add(key)
        sha_image, sha_label = checksum(images[key.casefold()]), checksum(labels[key.casefold()])
        review = approvals.get(key)
        if not review or review["checksum"] != digest([dataset, raw, sha_image, sha_label]):
            raise ValueError(f"Missing or stale generic review token: {key}")
        sources = [verify_source(source, lookup) for source in raw["sources"]]
        if review["decision"] == "accept":
            result.append(synthetic_record(dataset, spec, key, images[key.casefold()], labels[key.casefold()], "reviewed",
                                           sources, raw["illumination"], approval=review))
    if {key.casefold() for key in verified} != images.keys() or verified != approvals.keys():
        raise ValueError("Generic reviewed manifest, decisions and image pool disagree")
    return result


def simulated(dataset, spec, real):
    root = spec["root"] / "train_simnight"
    images, labels = pair_index(root)
    sources = {Path(row["image"]).stem.casefold(): row for row in real
               if row["split"] == "train" and row["period"] == "day"}
    result = []
    for key, image in images.items():
        if key not in sources:
            raise ValueError(f"Simulated image has no established train-day source: {image}")
        source = sources[key]
        row = synthetic_record(dataset, spec, key, image, labels[key], "simnight", [source], "unknown")
        if row["size"] != source["size"] or not same_boxes(row["boxes"], source["boxes"]):
            raise ValueError(f"Simulated labels mismatch source geometry: {image}")
        result.append(row)
    return result


def synthetic_inventory(name, dataset, spec, settings, lookup, real, allow_fixture=False):
    if name == "simnight":
        if dataset != "serengeti":
            raise ValueError("Simulated-night pool is configured only for Serengeti")
        return simulated(dataset, spec, real)
    source = settings["reviewed_sources"].get(name)
    if source is None:
        raise KeyError(f"Reviewed source {name} is not registered for {dataset}")
    path = resolve_repo_path(source["path"])
    if source["kind"] == "scenes":
        return approved_scenes(dataset, spec, path, lookup, allow_fixture)
    if source["kind"] == "translation":
        return approved_translations(dataset, spec, path, lookup)
    if source["kind"] == "reviewed":
        return approved_reviewed(dataset, spec, path, lookup)
    raise ValueError(f"Unsupported synthetic registry kind: {source['kind']}")


def training_eligibility(real, synthetic, sources, held, distance, classes):
    """Apply train-only exclusions with complete held-out evidence before sampling."""
    if not 0 <= distance <= 7:
        raise ValueError("Image duplicate distance must be 0 to 7")
    held_ids, held_keys, locations, bands = {}, defaultdict(list), defaultdict(list), defaultdict(set)
    hashes = defaultdict(list)
    for row in held:
        held_ids[row["id"]] = row
        for key in source_identity(row):
            held_keys[key].append(row["id"])
        locations[row["dataset"], row["location"]].append(row["id"])
        code = row["phash"]
        hashes[code].append(row["id"])
        for shift in range(0, 64, 8):
            bands[shift, (code >> shift) & 255].add(code)

    def matches(row):
        reasons = defaultdict(set)
        if row["id"] in held_ids:
            reasons["held_out_record_id"].add(row["id"])
        identity, pixels = source_identity(row)
        reasons["held_out_source_identity"].update(held_keys[identity])
        reasons["exact_decoded_image"].update(held_keys[pixels])
        if row["kind"] == "real":
            reasons["held_out_location"].update(locations[row["dataset"], row["location"]])
        code = row["phash"]
        nearby = set().union(*(bands.get((shift, (code >> shift) & 255), ()) for shift in range(0, 64, 8)))
        for other in nearby:
            if (code ^ other).bit_count() <= distance:
                reasons["near_duplicate"].update(key for key in hashes[other]
                                                  if held_ids[key]["pixel_sha256"] != row["pixel_sha256"])
        for key in row["source_keys"]:
            reasons["held_out_provenance"].update(held_keys[key])
        return {reason: sorted(ids) for reason, ids in sorted(reasons.items()) if ids}

    def evidence(row):
        return {key: row.get(key) for key in ("id", "dataset", "image_id", "image", "label", "location", "split",
                                              "source_sha256", "label_sha256", "pixel_sha256", "phash", "kind")}

    by_id = {row["id"]: row for row in sources.values()}
    referenced = {key for row in synthetic for key in row["source_ids"]}
    source_matches = {key: found for key in sorted(referenced)
                      if (found := matches(by_id[key]))}
    excluded, eligible_real, eligible_synthetic = [], [], []
    used = {}
    for rows, eligible in ((real, eligible_real), (synthetic, eligible_synthetic)):
        for row in sorted(rows, key=lambda item: item["id"]):
            direct = matches(row)
            derivatives = [{"source": evidence(by_id[key]), "matches": source_matches[key]}
                           for key in row.get("source_ids", ()) if key in source_matches]
            held_matches = set().union(*direct.values(),
                                       *(ids for prior in derivatives for ids in prior["matches"].values()))
            reasons = list(direct)
            if derivatives:
                reasons.append("derivative_of_contaminated_source")
            previous = used.get(row["pixel_sha256"])
            if previous:
                reasons.append("duplicate_training_pixels")
            if reasons:
                excluded.append({**evidence(row), "reasons": reasons, "matches": direct,
                                 "matched_held_out_ids": sorted(held_matches), "contaminated_sources": derivatives,
                                 "retained_training_duplicate": evidence(previous) if previous else None})
            else:
                used[row["pixel_sha256"]] = row
                eligible.append(row)
    matched_ids = {key for row in excluded for key in row["matched_held_out_ids"]}
    return eligible_real, eligible_synthetic, {
        "before": {"real": distribution(real, classes), "synthetic": distribution(synthetic, classes)},
        "after": {"real": distribution(eligible_real, classes),
                  "synthetic": distribution(eligible_synthetic, classes)},
        "excluded": excluded, "matched_held_out": [evidence(held_ids[key]) for key in sorted(matched_ids)],
    }


def validate_shift(train, held, distance):
    identifiers = {row["id"] for row in train}
    if len(identifiers) != len(train) or identifiers & {row["id"] for row in held}:
        raise ValueError("Duplicate detector image ID")
    # Exact in-training images from independent augmentation paths would bias image counts.
    pixel_ids = {row["pixel_sha256"] for row in train}
    if len(pixel_ids) != len(train):
        raise ValueError("Duplicate pixels in detector training data")
    held_keys = {key for row in held for key in source_identity(row)}
    if any(held_keys.intersection(row["source_keys"]) for row in train):
        raise ValueError("Detector training references held-out source imagery")
    blocked = overlap_audit([*train, *held], distance)["blocked_training_ids"]
    if blocked:
        raise ValueError(f"Train/held-out decoded-image overlap ({len(blocked)} records): {blocked[:5]}")


def validate_stress(train, diagnostic, distance=3):
    used = {key for row in train for key in [*row["source_keys"], *source_identity(row)]}
    held = {key for row in diagnostic for key in [*row["source_keys"], *source_identity(row)]}
    if not diagnostic or used & held:
        raise ValueError("Synthetic diagnostic blocked: reserved training-independent sources are unavailable")
    comparison = [{**row, "split": "test"} for row in diagnostic]
    if overlap_audit([*train, *comparison], distance)["blocked_training_ids"]:
        raise ValueError("Synthetic diagnostic blocked: image resemblance to training data")
