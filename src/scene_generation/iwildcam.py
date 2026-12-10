"""Normalize the teammate iWildCam inventory and audited supplemental empties."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
from time import monotonic, time_ns

from PIL import Image
import yaml

from ..common import ROOT, resolve_repo_path
from ..gan_geometry import IMAGE_EXTENSIONS, read_boxes
from .datasets import NORMALIZED_FIELDS, split_index, stem
from .storage import checksum, csv_rows, digest, publish, stage_ready, write_csv, write_json

CLASSES = ("deer", "elephant", "ocelot", "puma", "jaguar", "zebra")
PROVENANCE = "megadetector_boxes_with_image_level_species"
FIELDS = (*NORMALIZED_FIELDS, "megadetector_confidence", "species_hint", "condition",
          "source_image", "source_width", "source_height", "illumination_type", "sequence_id",
          "review_status", "metadata_source")
SPLIT_FIELDS = ("image_id", "location", "split", "sequence_id")
REQUIRED = ("species", "condition", "location", "image_path")


def headers(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return next(csv.reader(stream), [])


def split_name(value):
    return {"validation": "val", "valid": "val"}.get(value.casefold(), value.casefold())


def materialized_images(root):
    images = defaultdict(set)
    for base in (root / "images", *(root / split / "images" for split in ("train", "val", "test"))):
        for path in base.rglob("*"):
            if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
                continue
            parts = [split_name(value) for value in path.relative_to(root).parts[:-1]]
            splits = {value for value in parts if value in {"train", "val", "test"}}
            if len(splits) == 1:
                images[(next(iter(splits)), path.stem.casefold())].add(path)
    return images


def existing_path(value, roots):
    path = Path(value).expanduser()
    matches = {candidate.resolve() for candidate in (root / path for root in roots) if candidate.is_file()}
    if len(matches) != 1:
        raise ValueError(f"{'Ambiguous' if matches else 'Missing'} source image path: {value}")
    return next(iter(matches))


def label_for(image, yolo):
    parts = list(image.relative_to(yolo).parts)
    if parts.count("images") != 1:
        raise ValueError(f"Cannot locate YOLO label for {image}")
    parts[parts.index("images")] = "labels"
    return yolo.joinpath(*parts).with_suffix(".txt")


def normalized_style(row):
    value, condition = row.get("illumination_type", "").casefold(), row["condition"].casefold()
    if condition == "night":
        return {"night_ir_like": "ir", "night_rgb": "rgb"}.get(value, "unknown")
    return "day" if condition == "day" else "unknown"


def field_value(row, explicit, candidates):
    if explicit:
        return row.get(explicit, "")
    return next((row[key] for key in candidates if row.get(key)), "")


def identity(row, options):
    image_id = field_value(row, options.id_column, ("image_id", "id"))
    return image_id or stem(row["image_path"])


def sequence_of(row, options):
    return field_value(row, options.sequence_column, ("sequence_id", "seq_id", "sequence", "seqid"))


def dimensions(path):
    with Image.open(path) as image:
        size = image.size
        image.load()
        return size


def matching_metadata(index, row, options):
    key = identity(row, options).casefold()
    path_key = stem(row["image_path"])
    return [*index.get(("id", key), ()), *index.get(("stem", path_key), ())]


def build(options, report):
    data = {}
    for name in ("subset", "master", "illumination"):
        path = getattr(options, name)
        keys = [*REQUIRED]
        if name == "subset":
            keys.append("split")
            keys.extend(key for key in (options.id_column, options.sequence_column,
                                        options.yolo_stem_column) if key)
        if name == "illumination":
            keys.append("illumination_type")
        report["inputs"][name] = {"path": str(path), "columns": headers(path), "sha256": checksum(path)}
        data[name] = list(csv_rows(path, keys))
    established, metadata = {}, defaultdict(list)
    for name in ("master", "illumination"):
        for row in data[name]:
            record = (name, row)
            metadata[("id", identity(row, options).casefold())].append(record)
            metadata[("stem", stem(row["image_path"]))].append(record)
    roots = [options.raw_root, *options.subset.parents[:3], options.yolo_root]
    yolo_config = options.yolo_root / "dataset.yaml"
    if yolo_config.is_file():
        names = yaml.safe_load(yolo_config.read_text(encoding="utf-8-sig"))["names"]
        if isinstance(names, dict):
            names = [name for _, name in sorted((int(key), name) for key, name in names.items())]
        if tuple(name.casefold() for name in names) != CLASSES:
            report["errors"].append({"reason": "YOLO dataset.yaml class map disagrees with the six native IDs"})
        report["inputs"]["yolo_dataset"] = {"path": str(yolo_config), "sha256": checksum(yolo_config)}
    for row in data["subset"]:
        key = identity(row, options).casefold()
        if not key or key in established:
            report["errors"].append({"id": key, "reason": "duplicate_or_missing_established_id"})
        established[key] = row
    counts = Counter(split_name(row["split"]) for row in established.values())
    expected = dict(zip(("train", "val", "test"), options.split_counts))
    if counts != expected:
        report["errors"].append({"reason": "established_split_counts", "expected": expected, "actual": dict(counts)})
    split_rows, locations, sequences = [], {}, {}
    for key, row in sorted(established.items()):
        location, split = row["location"], split_name(row["split"])
        candidates = matching_metadata(metadata, row, options)
        sequence_values = {value for other in [row, *(other for _, other in candidates)]
                           if (value := sequence_of(other, options))}
        if len(sequence_values) > 1:
            report["errors"].append({"id": key, "reason": "ambiguous_sequence", "values": sorted(sequence_values)})
        sequence = next(iter(sequence_values), "")
        if (not location or locations.setdefault(location, split) != split
                or sequence and sequences.setdefault(sequence, split) != split):
            report["errors"].append({"id": key, "reason": "location_or_sequence_crosses_splits"})
        split_rows.append({"image_id": identity(row, options), "split": split,
                           "location": location, "sequence_id": sequence})
    if report["errors"]:
        return [], split_rows

    prepared = materialized_images(options.yolo_root)
    output, completed, used_paths = [], set(), set()
    started = monotonic()

    def record(row, key, split, source, image, label, seq, metadata_name):
        species = row["species"].casefold()
        empty = species == "empty"
        width, height = dimensions(image)
        with Image.open(source) as original:
            source_width, source_height = original.size
        raw_confidences = {value for _, other in [(metadata_name, row), *matching_metadata(metadata, row, options)]
                           if (value := field_value(other, options.confidence_column,
                                                   ("megadetector_confidence", "md_confidence")))}
        confidences = {float(value) for value in raw_confidences}
        if any(not 0 <= value <= 1 for value in confidences):
            raise ValueError("Invalid MegaDetector confidence")
        # Multiple detection confidences are summarized as the maximum supplied confidence.
        confidence = max(confidences, default="")
        return {"image_id": key, "image": str(image), "label": str(label) if label else "",
                "location": row["location"], "split": split, "illumination": normalized_style(row),
                "empty": str(empty).lower(), "width": width, "height": height,
                "annotation_provenance": ("iwildcam_image_level_empty_metadata" if empty else PROVENANCE),
                "megadetector_confidence": confidence, "species_hint": species,
                "condition": row["condition"], "source_image": str(source),
                "source_width": source_width, "source_height": source_height,
                "illumination_type": row.get("illumination_type", ""), "sequence_id": seq,
                "review_status": "pending", "metadata_source": metadata_name}

    for number, split_row in enumerate(split_rows, 1):
        key = split_row["image_id"]
        row = established[key.casefold()]
        split = split_row["split"]
        try:
            path = existing_path(row["image_path"], roots)
            name = row[options.yolo_stem_column] if options.yolo_stem_column else path.stem
            name_key = stem(name) if Path(name).suffix.lower() in IMAGE_EXTENSIONS else name.casefold()
            choices = prepared[(split, name_key)] | prepared[(split, key.casefold())]
            if len(choices) != 1:
                raise ValueError(f"Expected one materialized YOLO image, found {len(choices)} for {name}")
            image = next(iter(choices))
            label = label_for(image, options.yolo_root)
            species = row["species"].casefold()
            if species not in {*CLASSES, "empty"}:
                raise ValueError(f"Unsupported established species: {species}")
            boxes = read_boxes(label, len(CLASSES)) if label.is_file() else []
            if species == "empty" and boxes:
                raise ValueError("Positive YOLO boxes contradict empty metadata")
            if species != "empty" and (not label.is_file() or not boxes
                                       or any(box[0] != CLASSES.index(species) for box in boxes)):
                raise ValueError("Missing or incompatible native-class YOLO boxes")
            related = matching_metadata(metadata, row, options)
            styles = {normalized_style(r) for name, r in related
                      if name == "illumination" and r["location"] == row["location"]} - {"unknown"}
            if len(styles) > 1:
                raise ValueError("Ambiguous illumination for established image")
            item = record(row, key, split, path, image, label if label.is_file() else None,
                          split_row["sequence_id"], "subset")
            if item["illumination"] == "unknown" and styles:
                item["illumination"] = styles.pop()
            if image.resolve() in used_paths or path in completed:
                raise ValueError("Repeated source image path in established inventory")
            output.append(item)
            used_paths.add(image.resolve())
            completed.add(path)
        except (OSError, ValueError) as exc:
            report["errors"].append({"id": key, "reason": str(exc)})
        if number % 500 == 0 or number == len(split_rows):
            print(json.dumps({"stage": "normalize_iwildcam", "processed": number, "total": len(split_rows),
                              "elapsed_seconds": round(monotonic() - started, 1)}), flush=True)

    candidates = {}
    for row in data["illumination"]:
        if row["species"].casefold() != "empty" or row["condition"].casefold() != "night":
            continue
        key = identity(row, options)
        style = normalized_style(row)
        if locations.get(row["location"]) != "train" or style not in {"ir", "rgb"}:
            report["excluded"].append({"id": key, "reason": "unverified_training_location_or_style"})
            continue
        try:
            path = existing_path(row["image_path"], roots)
            related = matching_metadata(metadata, row, options)
            if (any(r["species"].casefold() not in {"", "empty"} for _, r in related)
                    or any(r["location"] and r["location"] != row["location"] for _, r in related)):
                raise ValueError("Conflicting positive or camera metadata")
            split = split_name(row.get("split", ""))
            if split and split != "train":
                raise ValueError("Supplemental record supplied a held-out split")
            sequence_values = {value for other in [row, *(r for _, r in related)]
                               if (value := sequence_of(other, options))}
            if len(sequence_values) > 1 or any(sequences.get(seq, "train") != "train" for seq in sequence_values):
                raise ValueError("Supplemental sequence conflicts with established split")
            for (split_key, stem_key) in [(v, path.stem.casefold()) for v in ("train", "val", "test")]:
                for image in prepared[(split_key, stem_key)]:
                    label = label_for(image, options.yolo_root)
                    if label.is_file() and read_boxes(label, len(CLASSES)):
                        raise ValueError("Existing YOLO label has positive objects")
            candidates.setdefault((key.casefold(), path), []).append((row, key, sequence_values))
        except (OSError, ValueError) as exc:
            report["excluded"].append({"id": key, "reason": str(exc)})

    keys = Counter(key for key, path in candidates)
    paths = Counter(path for key, path in candidates)
    verified = []
    for (key, path), duplicates in sorted(candidates.items(), key=lambda item: (item[0][0], str(item[0][1]))):
        row, image_id, seq = duplicates[0]
        claims = {(r["location"], normalized_style(r), next(iter(q), "")) for r, _, q in duplicates}
        if keys[key] != 1 or paths[path] != 1 or len(claims) != 1:
            report["excluded"].append({"id": image_id, "reason": "ambiguous_supplemental_identity"})
            continue
        try:
            if key in established and established[key]["species"].casefold() != "empty":
                raise ValueError("Established image ID has positive evidence")
            if key in established and existing_path(established[key]["image_path"], roots) != path:
                raise ValueError("Established ID points to a different source path")
            item = record(row, image_id, "train", path, path, None, next(iter(seq), ""), "illumination")
            verified.append(item)
            if key not in established and path not in completed:
                output.append(item)
        except (OSError, ValueError) as exc:
            report["excluded"].append({"id": image_id, "reason": str(exc)})
    report["backgrounds"] = {"eligible_unique_records": len(verified),
                             "locations": len({row["location"] for row in verified}),
                             "styles": dict(Counter(row["illumination"] for row in verified)),
                             "supplemental_records": len(output) - len(split_rows)}
    report["established_counts"] = dict(counts)
    report["sequence_ids_present"] = len(sequences)
    return sorted(output, key=lambda row: row["image_id"].casefold()), split_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for argument, default in {
        "subset": "~/wildlife_15k/data/metadata/subset_15000.csv",
        "master": "~/wildlife_15k/data/metadata/master_metadata.csv",
        "illumination": "~/wildlife_15k/data/metadata/illumination_metadata.csv",
        "raw-root": "~/wildlife_project/data/iwildcam2022/iwildcam-2022",
        "yolo-root": "~/wildlife_15k/data/yolo",
        "output": "data/scene_generation/iwildcam_v1",
    }.items():
        parser.add_argument(f"--{argument}", default=default, type=resolve_repo_path)
    parser.add_argument("--split-counts", nargs=3, type=int, default=(10500, 2250, 2250))
    for column in ("id", "sequence", "yolo-stem", "confidence"):
        parser.add_argument(f"--{column}-column")
    args = parser.parse_args(argv)
    if not any(args.output.is_relative_to(ROOT / name) for name in ("data", "results")):
        parser.error("Manifest output must be under this repository's data/ or results/")
    if any(args.output == source or args.output in source.parents or source in args.output.parents
           for source in (args.raw_root, args.yolo_root, args.subset.parent, args.illumination.parent, args.master.parent)):
        parser.error("Output overlaps a teammate source")
    report = {"inputs": {}, "errors": [], "excluded": []}
    try:
        items, split = build(args, report)
        if report["errors"]:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            failure = args.output.with_name(f"{args.output.name}_failed_{time_ns()}.json")
            write_json(failure, report)
            raise ValueError(f"{len(report['errors'])} established inventory errors. See {failure}")
        signature = digest([checksum(Path(__file__)), report, items, split])
        if not stage_ready(args.output, signature):
            with publish(args.output, signature) as temp:
                write_csv(temp / "normalized.csv", items, FIELDS)
                write_csv(temp / "established.csv", split, SPLIT_FIELDS)
                split_index({"split_manifest": temp / "established.csv"})
                write_json(temp / "report.json", report)
        print(json.dumps({"manifest": str(args.output / "normalized.csv"), "backgrounds": report["backgrounds"],
                          "established_counts": report["established_counts"]}, indent=2))
        return 0
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
