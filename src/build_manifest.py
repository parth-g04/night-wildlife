"""Build the Snapshot Serengeti boxed-image manifest."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from common import get_logger, main_config, seed_everything


def period_from_hour(hour: int) -> str:
    if 7 <= hour <= 17:
        return "day"
    if hour in (6, 18):
        return "dusk"
    return "night"


def normalize_id(value) -> str:
    return str(value).replace("\\", "/").strip()


def normalize_file_name(value) -> str:
    return str(value).replace("\\", "/").lstrip("./")


def parse_datetime(value) -> tuple[int | None, str | None]:
    if not value:
        return None, None
    try:
        return datetime.strptime(str(value), "%Y-%m-%d %H:%M:%S").hour, str(value)
    except ValueError:
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00")).hour, str(value)
        except ValueError:
            return None, None


def species_join(season_doc: dict) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    category_names = {
        str(category["id"]): str(category["name"]).lower()
        for category in season_doc.get("categories", [])
    }
    image_by_id: dict[str, dict] = {}
    image_by_name: dict[str, dict] = {}
    for image in season_doc.get("images", []):
        image_by_id[normalize_id(image["id"])] = image
        image_by_name[normalize_file_name(image["file_name"])] = image

    species_by_id: dict[str, set[str]] = defaultdict(set)
    species_by_name: dict[str, set[str]] = defaultdict(set)
    for annotation in season_doc.get("annotations", []):
        species = category_names.get(str(annotation.get("category_id")))
        if not species:
            continue
        if "image_id" in annotation:
            norm_id = normalize_id(annotation["image_id"])
            species_by_id[norm_id].add(species)
            image = image_by_id.get(norm_id)
            if image is not None:
                species_by_name[normalize_file_name(image["file_name"])].add(species)
    return (
        {key: sorted(values) for key, values in species_by_id.items()},
        {key: sorted(values) for key, values in species_by_name.items()},
    )


def convert_bbox_if_needed(bbox: list, image_width: int, image_height: int, log) -> tuple[list, str]:
    x, y, w, h = map(float, bbox)
    if 0 <= x <= 1.5 and 0 <= y <= 1.5 and 0 <= w <= 1.5 and 0 <= h <= 1.5:
        case = "normalized"
        log.warning(
            "Detected normalized bbox [%.6g, %.6g, %.6g, %.6g]; converting using %dx%d",
            x, y, w, h, image_width, image_height,
        )
        converted = [x * image_width, y * image_height, w * image_width, h * image_height]
        cx, cy, cw, ch = converted
        if cx < 0 or cy < 0 or cx + cw > image_width or cy + ch > image_height:
            raise ValueError(
                f"Normalized bbox [{x}, {y}, {w}, {h}] lies outside image {image_width}x{image_height}"
            )
        return converted, case
    if x < 0 or y < 0 or x + w > image_width or y + h > image_height:
        raise ValueError(
            f"Absolute bbox [{x}, {y}, {w}, {h}] lies outside image {image_width}x{image_height}"
        )
    return [x, y, w, h], "absolute"


def build_manifest(cfg: dict) -> dict:
    log = get_logger("build_manifest", cfg)
    raw = cfg["_paths"]["raw"]
    processed = cfg["_paths"]["processed"]
    processed.mkdir(parents=True, exist_ok=True)
    bbox_path = raw / "SnapshotSerengetiBboxes_20190903.json"
    splits_path = raw / "SnapshotSerengetiSplits_v0.json"
    if not bbox_path.is_file():
        raise FileNotFoundError(f"Bounding-box JSON not found: {bbox_path}")

    log.info("Loading box JSON: %s", bbox_path)
    with bbox_path.open("r", encoding="utf-8") as f:
        bbox_doc = json.load(f)
    for required in ("info", "categories", "annotations", "images"):
        if required not in bbox_doc:
            raise ValueError(f"Bounding-box JSON missing required key: {required}")
    category_names = {
        str(category["id"]): str(category["name"]).lower()
        for category in bbox_doc["categories"]
    }
    unexpected = set(category_names.values()) - {"animal", "person", "group", "vehicle"}
    if unexpected:
        raise ValueError(f"Unexpected box category names: {sorted(unexpected)}")

    images_by_id = {}
    for image in bbox_doc["images"]:
        images_by_id[normalize_id(image["id"])] = image
    annotations_by_image = defaultdict(list)
    bbox_case = Counter()
    for annotation in bbox_doc["annotations"]:
        image_id = normalize_id(annotation["image_id"])
        image = images_by_id.get(image_id)
        if not image:
            continue
        category = category_names.get(str(annotation.get("category_id")))
        if category not in ("animal", "person", "group", "vehicle"):
            raise ValueError(
                f"Unknown bbox category_id={annotation.get('category_id')} for image {image_id}"
            )
        try:
            bbox, case = convert_bbox_if_needed(
                annotation["bbox"], int(image["width"]), int(image["height"]), log
            )
        except (KeyError, TypeError, ValueError):
            # tolerant fallback: clip boxes that overshoot the image by <= 2 px, skip the rest
            bbox, case = None, None
            try:
                bx, by, bw, bh = [float(v) for v in annotation["bbox"]]
                W, H = float(image["width"]), float(image["height"])
                tol = 2.0
                if (bw > 0 and bh > 0 and bx >= -tol and by >= -tol
                        and bx + bw <= W + tol and by + bh <= H + tol):
                    x0, y0 = max(0.0, bx), max(0.0, by)
                    x1, y1 = min(W, bx + bw), min(H, by + bh)
                    if x1 > x0 and y1 > y0:
                        bbox, case = [x0, y0, x1 - x0, y1 - y0], "absolute_clipped"
            except (KeyError, TypeError, ValueError):
                pass
            if bbox is None:
                bbox_case["skipped_invalid"] += 1
                continue
        bbox_case[case] += 1
        annotations_by_image[image_id].append({
            "category": category,
            "bbox": bbox,
        })
    log.info("Bounding-box coordinate cases: %s", dict(bbox_case))

    if not splits_path.is_file():
        raise FileNotFoundError(f"Splits JSON not found: {splits_path}")
    with splits_path.open("r", encoding="utf-8") as f:
        splits_doc = json.load(f)
    if "splits" not in splits_doc or not isinstance(splits_doc["splits"], dict):
        raise ValueError("Splits JSON must have {'splits': {'train': [...], 'val': [...]}}")
    split_groups = splits_doc["splits"]
    if set(split_groups) != {"train", "val"}:
        raise ValueError(
            f"Splits JSON structure differs: expected exactly train and val, got {sorted(split_groups)}"
        )
    if not isinstance(split_groups["train"], list) or not isinstance(split_groups["val"], list):
        raise ValueError("Splits train and val values must be lists of location IDs")

    dropped = Counter()
    rows = []
    missing_images = 0
    image_root = raw / "images"
    for season in ("S1", "S2", "S3", "S4", "S5", "S6"):
        season_path = raw / f"SnapshotSerengetiS{int(str(season).lstrip('S')):02d}.json"
        if not season_path.is_file():
            log.warning("Season metadata missing: %s", season_path)
            continue
        log.info("Loading season metadata: %s", season_path)
        with season_path.open("r", encoding="utf-8") as f:
            season_doc = json.load(f)
        for required in ("info", "categories", "images", "annotations"):
            if required not in season_doc:
                raise ValueError(f"{season_path.name} missing required key: {required}")
        species_by_id, species_by_name = species_join(season_doc)

        season_images = []
        images_by_file_name = {
            normalize_file_name(item["file_name"]): item
            for item in bbox_doc["images"]
            if item.get("file_name")
        }
        for image in season_doc["images"]:
            image_id = normalize_id(image["id"])
            boxed = images_by_id.get(image_id)
            if boxed is None:
                boxed = images_by_file_name.get(normalize_file_name(image["file_name"]))
            if boxed is not None:
                season_images.append((image_id, normalize_file_name(image["file_name"]), image, boxed))

        for image_id, file_name, metadata, boxed in season_images:
            box_annotations = annotations_by_image.get(normalize_id(boxed["id"]), [])
            if not box_annotations:
                continue
            if any(box["category"] in ("person", "group", "vehicle") for box in box_annotations):
                dropped["person_or_group_box"] += 1
                continue
            labels = species_by_id.get(image_id)
            if labels is None:
                labels = species_by_name.get(file_name)
            labels = labels or []
            unique_labels = sorted(set(labels))
            if not unique_labels:
                dropped["no_species_label"] += 1
                continue
            if len(unique_labels) > 1:
                dropped["multiple_species_labels"] += 1
                continue
            species = unique_labels[0].lower()
            if species in ("empty", "human", "fire"):
                dropped["excluded_species"] += 1
                continue

            datetime_value = metadata.get("datetime") or boxed.get("datetime")
            hour, normalized_datetime = parse_datetime(datetime_value)
            if hour is None:
                dropped["missing_or_invalid_datetime"] += 1
                continue
            location = str(metadata.get("location") or boxed.get("location") or "").strip()
            if not location:
                dropped["missing_location"] += 1
                continue
            raw_image = image_root / file_name
            if not raw_image.is_file():
                missing_images += 1

            animal_boxes = sum(
                box["category"] == "animal" for box in box_annotations
            )
            rows.append({
                "image_id": normalize_id(boxed["id"]),
                "file_name": normalize_file_name(boxed["file_name"]),
                "season": str(metadata.get("season") or season),
                "location": location,
                "datetime": normalized_datetime,
                "hour": hour,
                "period": period_from_hour(hour),
                "species": species,
                "n_animal_boxes": animal_boxes,
            })

    manifest_path = processed / "serengeti_manifest.csv"
    fields = [
        "image_id", "file_name", "season", "location", "datetime", "hour",
        "period", "species", "n_animal_boxes",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["species"], row["image_id"])))

    summary = defaultdict(lambda: Counter())
    locations = defaultdict(set)
    for row in rows:
        summary[row["species"]][row["period"]] += 1
        locations[row["species"]].add(row["location"])
    summary_path = processed / "serengeti_manifest_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["species", "day", "dusk", "night", "distinct_locations"])
        for species in sorted(summary):
            writer.writerow([
                species,
                summary[species]["day"],
                summary[species]["dusk"],
                summary[species]["night"],
                len(locations[species]),
            ])
    print(f"\nManifest rows: {len(rows)}")
    print(f"Missing raw image files: {missing_images}")
    print(f"Manifest: {manifest_path}")
    print(f"Summary: {summary_path}")
    (processed / "serengeti_manifest_drops.json").write_text(
        json.dumps(dict(sorted(dropped.items()))), encoding="utf-8"
    )
    log.info("Manifest complete: rows=%d missing_files=%d dropped=%s", len(rows), missing_images, dict(dropped))
    return {"rows": len(rows), "missing_images": missing_images, "dropped": dict(dropped)}


def main() -> None:
    cfg = main_config()
    seed_everything(cfg.get("seed", 42))
    build_manifest(cfg)


if __name__ == "__main__":
    main()
