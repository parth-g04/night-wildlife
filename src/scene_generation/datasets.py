"""Read-only dataset adapters and cross-source inspection."""
from collections import Counter, defaultdict, deque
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
    by_id, by_location, by_sequence = {}, defaultdict(set), defaultdict(set)
    for row in csv_rows(spec["split_manifest"], columns.values()):
        image_id, location, split = (row[columns[key]] for key in ("id", "location", "split"))
        if not image_id or not location or split not in SPLITS or image_id.casefold() in by_id:
            raise ValueError(f"Invalid or duplicate split record: {image_id}, {location}, {split}")
        by_id[image_id.casefold()] = (location, split)
        by_location[location].add(split)
        sequence = row.get(columns.get("sequence", "sequence_id"), "")
        if sequence:
            by_sequence[sequence].add(split)
    if not by_id:
        raise ValueError("Established split manifest is empty")
    expected = spec.get("expected_split_rows")
    if expected is not None and len(by_id) != expected:
        raise ValueError(f"Expected {expected} established split rows, found {len(by_id)}")
    conflicts = [site for site, splits in by_location.items() if len(splits) != 1]
    if conflicts:
        raise ValueError(f"Locations cross train/validation/test: {conflicts[:10]}")
    sequence_conflicts = [key for key, splits in by_sequence.items() if len(splits) > 1]
    if sequence_conflicts:
        raise ValueError(f"Sequences cross train/validation/test: {sequence_conflicts[:10]}")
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
                   empty, dims=None, confidence=None, species_hint=None, metadata=None):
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
        "boxes": boxes, "metadata": metadata or {},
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
                   species_hint=row.get("species_hint"), provenance=provenance,
                   metadata={key: row[key] for key in ("condition", "source_image", "source_width",
                             "source_height", "sequence_id", "illumination_type", "review_status",
                             "metadata_source") if row.get(key)})


def load_sources(name, spec, output=None, progress=None):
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
    total = len(by_id) if spec["adapter"] == "serengeti" else 0
    if spec.get("manifest"):
        total += sum(1 for _ in csv_rows(spec["manifest"], NORMALIZED_FIELDS))
    if progress:
        progress(name, 0, total)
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
        if progress and len(entries) % 500 == 0:
            progress(name, len(entries), total)
    if progress:
        progress(name, len(entries), total)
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
    exact, domains = defaultdict(list), defaultdict(lambda: defaultdict(list))
    blocked, samples, counts = set(), [], Counter()

    def record(kind, one, two, count):
        counts[kind] += count
        if len(samples) < 100:
            a, b = one[0], two[0]
            samples.append({"kind": kind, "left": a["id"], "right": b["id"],
                            "datasets": [a["dataset"], b["dataset"]],
                            "splits": [a["split"], b["split"]]})
        if one[0]["split"] != two[0]["split"]:
            for group in (one, two):
                blocked.update(row["id"] for row in group if row["split"] == "train")

    for row in entries:
        exact[row["pixel_sha256"]].append(row)
        domains[(row["dataset"], row["split"])][row["phash"]].append(row)
    for records in exact.values():
        if len(records) < 2:
            continue
        count = len(records) * (len(records) - 1) // 2
        record("exact", records[:1], records[1:], count)
        if any(row["split"] != "train" for row in records):
            blocked.update(row["id"] for row in records if row["split"] == "train")
    # Index unique hashes by byte, and compare only across dataset/split boundaries.
    # At distance <= 7, two qualifying hashes must share at least one of eight bytes.
    bands = defaultdict(set)
    for hashes in domains.values():
        for code in hashes:
            for shift in range(0, 64, 8):
                bands[(shift, (code >> shift) & 255)].add(code)
    prior = {}
    for domain, hashes in domains.items():
        for code, one in hashes.items():
            candidates = set().union(*(bands[(shift, (code >> shift) & 255)] for shift in range(0, 64, 8)))
            for other in sorted(candidates):
                if (code ^ other).bit_count() > distance:
                    continue
                for two in prior.get(other, ()):
                    count = len(one) * len(two)
                    if code == other:
                        pixels = Counter(row["pixel_sha256"] for row in two)
                        count -= sum(pixels[row["pixel_sha256"]] for row in one)
                    if count:
                        record("near", one, two, count)
        for code, group in hashes.items():
            prior.setdefault(code, []).append(group)
    return {"pairs": dict(counts), "examples": samples, "blocked_training_ids": sorted(blocked),
            "datasets_checked": sorted({r["dataset"] for r in entries})}


def diverse_backgrounds(rows, styles, limit):
    # Round-robin styles and sites, then revisit sites with still-unselected images.
    by_style = {style: defaultdict(deque) for style in styles}
    for row in rows:
        by_style[row["illumination"]][row["location"]].append(row)
    selected, used_locations = [], set()
    for prefer_new in (True, False):
        while len(selected) < limit:
            previous = len(selected)
            for sites in by_style.values():
                for site, candidates in sites.items():
                    if candidates and (not prefer_new or site not in used_locations):
                        selected.append(candidates.popleft())
                        used_locations.add(site)
                        break
                if len(selected) == limit:
                    break
            if len(selected) == previous:
                break
    return selected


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
    limit = cfg["selection"]["backgrounds"]
    backgrounds = diverse_backgrounds(empty, cfg["layout"]["styles"], limit)
    backgrounds += diverse_backgrounds(inpaint, cfg["layout"]["styles"], limit - len(backgrounds))
    return {"animals": assets, "backgrounds": backgrounds, "class_counts": dict(counts),
            "background_styles": dict(Counter(row["illumination"] for row in backgrounds)),
            "background_locations": len({row["location"] for row in backgrounds}),
            "excluded_ids": sorted(row["id"] for row in entries if row["id"] in blocked),
            "background_shortfall": max(0, cfg["selection"]["min_backgrounds_target"] - len(backgrounds))}
