"""Read-only dataset adapters and cross-source inspection."""
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import random

import numpy as np
from PIL import Image

from ..common import resolve_repo_path
from ..gan_geometry import images_in, read_boxes, unique_stems
from .storage import assert_file, checksum, csv_rows, digest

SPLITS = {"train", "val", "test"}
STYLES = {"ir", "rgb"}
NORMALIZED_FIELDS = ("image_id", "image", "label", "location", "split", "illumination",
                     "empty", "width", "height", "annotation_provenance")


def stem(path):
    return Path(path.replace("\\", "/")).stem.casefold()


def split_index(spec):
    columns = spec.get("split_columns", {"id": "image_id", "location": "location", "split": "split"})
    by_id, by_location = {}, defaultdict(set)
    for row in csv_rows(spec["split_manifest"], columns.values()):
        image_id, location, split = (row[columns[key]] for key in ("id", "location", "split"))
        if not image_id or not location or split not in SPLITS or image_id.casefold() in by_id:
            raise ValueError(f"Invalid or duplicate split record: {image_id}, {location}, {split}")
        by_id[image_id.casefold()] = (location, split)
        by_location[location].add(split)
    if not by_id:
        raise ValueError("Established split manifest is empty")
    expected = spec.get("expected_split_rows")
    if expected is not None and len(by_id) != expected:
        raise ValueError(f"Expected {expected} established split rows, found {len(by_id)}")
    conflicts = [site for site, splits in by_location.items() if len(splits) != 1]
    if conflicts:
        raise ValueError(f"Locations cross train/validation/test: {conflicts[:10]}")
    return by_id, {site: next(iter(splits)) for site, splits in by_location.items()}


def phash(image):
    pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes(), "big")


def image_details(path):
    with Image.open(path) as image:
        width, height = image.size
        if width * height > 24_000_000:
            raise ValueError(f"Source image exceeds 24 MP: {path}")
        rgb = image.convert("RGB")
        return (width, height), phash(rgb), digest([image.size, hashlib.sha256(rgb.tobytes()).hexdigest()])


def checked_record(dataset, spec, *, image_id, image, label, location, split, style,
                   empty, dims=None, confidence=None, species_hint=None):
    image_sha = checksum(image)
    size, perceptual, pixels = image_details(image)
    if dims is not None and size != dims:
        raise ValueError(f"Dimensions differ from source manifest: {image} {size} != {dims}")
    before = checksum(label) if label else None
    boxes = read_boxes(label, len(spec["classes"])) if label else []
    assert_file(image, image_sha)
    if label:
        assert_file(label, before)
    if boxes and empty:
        raise ValueError(f"Boxes contradict explicit image-level empty annotation: {image}")
    return {
        "id": f"{dataset}_{digest(image_id.casefold())[:24]}", "dataset": dataset,
        "image_id": image_id, "image": str(image), "label": str(label) if label else None,
        "source_sha256": image_sha, "label_sha256": before, "size": list(size),
        "phash": perceptual, "pixel_sha256": pixels, "location": location, "split": split,
        "illumination": style, "illumination_status": "candidate" if style in STYLES else "unclassified",
        "image_level_empty": empty, "megadetector_confidence": confidence,
        "species_hint": species_hint, "annotation_provenance": spec["provenance"],
        "boxes": boxes,
    }


def serengeti_rows(spec, by_id):
    metadata = {}
    for row in csv_rows(spec["split_manifest"], ("image_id", "file_name", "period", "split", "location")):
        key = stem(row["file_name"])
        if key in metadata or row["period"] not in {"day", "night", "dusk"}:
            raise ValueError(f"Duplicate filename or invalid period in Serengeti metadata: {row}")
        metadata[key] = row
    illumination = {}
    for domain, style in (("night_ir", "ir"), ("night_color", "rgb")):
        for row in csv_rows(spec["illumination_dir"] / f"{domain}.csv", ("path",)):
            key = stem(row["path"])
            if key in illumination or key not in metadata or (
                metadata[key]["split"], metadata[key]["period"]) != ("train", "night"):
                raise ValueError(f"Duplicate or invalid nighttime candidate: {row['path']}")
            illumination[key] = style
    expected_pools = {f"{r['split']}_{r['period']}" for r in metadata.values()}
    if not expected_pools or not spec["root"].is_dir():
        raise FileNotFoundError(f"Missing Serengeti pool: {spec['root']}")
    seen = set()
    for pool in sorted(expected_pools):
        directory = spec["root"] / pool
        images = unique_stems(images_in(directory / "images"))
        labels = unique_stems(p for p in (directory / "labels").iterdir() if p.suffix.lower() == ".txt")
        if images.keys() != labels.keys():
            raise ValueError(f"{pool}: missing labels {sorted(images.keys() - labels.keys())[:10]}, "
                             f"orphan labels {sorted(labels.keys() - images.keys())[:10]}")
        for key, image in images.items():
            row = metadata.get(key)
            if not row or pool != f"{row['split']}_{row['period']}" or key in seen:
                raise ValueError(f"Unknown, duplicate or misassigned pool image: {image}")
            seen.add(key)
            yield dict(image_id=row["image_id"], image=image, label=labels[key],
                       location=row["location"], split=row["split"],
                       style=illumination.get(key, "unknown"),
                       empty=row.get("image_level_empty", "").lower() == "true",
                       species_hint=row.get("species"))
    missing = metadata.keys() - seen
    if missing:
        raise FileNotFoundError(f"Missing processed Serengeti images: {sorted(missing)[:10]}")


def source_path(root, value):
    path = Path(value).expanduser()
    return (root / path).resolve()


def normalized_rows(spec, by_id, locations):
    for row in csv_rows(spec["manifest"], NORMALIZED_FIELDS):
        image_id, location, split = (row[key] for key in ("image_id", "location", "split"))
        empty = row["empty"].lower()
        style = row["illumination"]
        if (not image_id or not row["image"] or empty not in {"true", "false", "unknown"}
                or style not in STYLES | {"unknown", "day"}):
            raise ValueError(f"Invalid normalized manifest row: {row}")
        if locations.get(location) != split or by_id.get(image_id.casefold(), (location, split)) != (location, split):
            raise ValueError(f"Unverified or conflicting location/split for {image_id}: {location}/{split}")
        if (spec["adapter"] == "iwildcam" and empty != "true" and image_id.casefold() not in by_id):
            raise ValueError(f"iWildCam animal is outside the established subset: {image_id}")
        provenance = row["annotation_provenance"]
        if not provenance or (empty != "true" and provenance != spec["provenance"]):
            raise ValueError(f"Missing or inconsistent annotation provenance: {image_id}")
        if spec["adapter"] == "serengeti" and (empty != "true" or style not in STYLES):
            raise ValueError("Supplemental Serengeti rows must be nighttime empty candidates")
        label = row["label"]
        if not label and empty != "true":
            raise ValueError(f"Missing label: {image_id}")
        value = row.get("megadetector_confidence", "")
        confidence = float(value) if value else None
        if confidence is not None and not 0 <= confidence <= 1:
            raise ValueError(f"Invalid MegaDetector confidence: {image_id}")
        yield dict(image_id=image_id, image=source_path(spec["root"], row["image"]),
                   label=source_path(spec["root"], label) if label else None, location=location,
                   split=split, style=style, empty=empty == "true",
                   dims=(int(row["width"]), int(row["height"])), confidence=confidence,
                   species_hint=row.get("species_hint"), provenance=provenance)


def load_sources(name, spec, output=None):
    by_id, locations = split_index(spec)
    if spec["adapter"] not in {"serengeti", "iwildcam"}:
        raise ValueError(f"Unknown adapter: {spec['adapter']}")
    from itertools import chain
    groups = []
    if spec["adapter"] == "serengeti":
        groups.append(serengeti_rows(spec, by_id))
    if spec.get("manifest"):
        groups.append(normalized_rows(spec, by_id, locations))
    if not groups:
        raise ValueError(f"{name} needs an inspected normalized manifest")
    found, paths, entries = set(), set(), []
    for source in chain.from_iterable(groups):
        key = source["image_id"].casefold()
        image = source["image"].resolve()
        if key in found or image in paths:
            raise ValueError(f"Duplicate dataset ID or image: {name}/{key}")
        if output and any(output == path or output in path.parents for path in
                          (image, source["label"].resolve() if source["label"] else image)):
            raise ValueError(f"Source path points into generated output: {image}")
        found.add(key)
        paths.add(image)
        provenance = source.pop("provenance", spec["provenance"])
        row = checked_record(name, {**spec, "provenance": provenance}, **source)
        entries.append(row)
    if spec["adapter"] == "iwildcam" and by_id.keys() - found:
        raise ValueError(f"Normalized iWildCam manifest omits established subset IDs: {sorted(by_id.keys() - found)[:10]}")
    return entries


def source_image(row):
    path = Path(row["image"])
    assert_file(path, row["source_sha256"])
    if row["label"]:
        assert_file(Path(row["label"]), row["label_sha256"])
    with Image.open(path) as image:
        if list(image.size) != row["size"]:
            raise ValueError(f"Source dimensions changed: {path}")
        return image.convert("RGB")


def training(row):
    if row["split"] != "train" or not row["location"] or not row["annotation_provenance"]:
        raise ValueError(f"Ineligible source: {row['id']}")


def overlap_audit(entries, distance):
    if not 0 <= distance <= 7:
        raise ValueError("Image duplicate distance must be 0 to 7")
    exact, bands = defaultdict(list), defaultdict(list)
    blocked, samples, counts = set(), [], Counter()
    for row in entries:
        code = row["phash"]
        keys = [(band, (code >> (band * 8)) & 255) for band in range(8)]
        matches = {candidate["id"]: candidate for candidate in exact[row["pixel_sha256"]]}
        for key in keys:
            for candidate in bands[key]:
                if ((candidate["dataset"] != row["dataset"] or candidate["split"] != row["split"])
                        and (candidate["phash"] ^ code).bit_count() <= distance):
                    matches[candidate["id"]] = candidate
        for other in matches.values():
            kind = "exact" if other["pixel_sha256"] == row["pixel_sha256"] else "near"
            counts[kind] += 1
            if len(samples) < 100:
                samples.append({"kind": kind, "left": other["id"], "right": row["id"],
                                "datasets": [other["dataset"], row["dataset"]],
                                "splits": [other["split"], row["split"]]})
            if {other["split"], row["split"]} & {"val", "test"}:
                blocked.update(record["id"] for record in (other, row) if record["split"] == "train")
        exact[row["pixel_sha256"]].append(row)
        for key in keys:
            bands[key].append(row)
    return {"pairs": dict(counts), "examples": samples, "blocked_training_ids": sorted(blocked),
            "datasets_checked": sorted({r["dataset"] for r in entries})}


def metadata_headers(spec):
    result = {}
    for path in map(resolve_repo_path, [*spec.get("metadata_to_inspect", []), spec["split_manifest"]]):
        if not path.is_file():
            result[str(path)] = {"missing": True}
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            result[str(path)] = {"columns": next(reader, []), "rows": sum(1 for _ in reader),
                                 "sha256": checksum(path)}
    return result


def select_candidates(cfg, entries, blocked):
    rng = random.Random(cfg["seed"])
    eligible = [r for r in entries if r["split"] == "train" and r["id"] not in blocked
                and r["illumination"] in cfg["layout"]["styles"]]
    rng.shuffle(eligible)
    assets, empty, inpaint = [], [], []
    counts = Counter()
    seen_backgrounds = set()
    for row in eligible:
        if row["dataset"] == cfg["animal_dataset"]:
            prompts = []
            for number, box in enumerate(row["boxes"]):
                cls = box[0]
                if counts[cls] < cfg["selection"]["per_class"]:
                    prompts.append(number)
                    counts[cls] += 1
            if prompts:
                assets.append({"source": row, "indices": prompts})
        if row["dataset"] != cfg["background_dataset"] or row["pixel_sha256"] in seen_backgrounds:
            continue
        if row["image_level_empty"]:
            empty.append(row)
        elif cfg["backgrounds"]["allow_inpaint"] and row["boxes"]:
            inpaint.append(row)
        else:
            continue
        seen_backgrounds.add(row["pixel_sha256"])
    backgrounds = (empty + inpaint)[:cfg["selection"]["backgrounds"]]
    return {"animals": assets, "backgrounds": backgrounds, "class_counts": dict(counts),
            "background_shortfall": max(0, cfg["selection"]["min_backgrounds_target"] - len(backgrounds))}
