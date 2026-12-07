"""Resize subset images and create YOLO labels and pool file lists."""
from __future__ import annotations

import csv
import json
import multiprocessing as mp
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image
import yaml

from common import get_logger, main_config, seed_everything


def normalize_id(value) -> str:
    return str(value).replace("\\", "/").strip()


def normalize_name(value) -> str:
    return str(value).replace("\\", "/").lstrip("./")


def resize_image(source: Path, target: Path, store_size: int) -> bool:
    if target.is_file():
        return True
    try:
        with Image.open(source) as image:
            image = image.convert("RGB")
            image.thumbnail((store_size, store_size), Image.Resampling.LANCZOS)
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(target.suffix + ".tmp.jpg")
            image.save(temp, format="JPEG", quality=92, optimize=False)
            temp.replace(target)
        return True
    except (OSError, ValueError):
        return False


def bbox_to_yolo(bbox: list, original_width: int, original_height: int, class_id: int) -> str | None:
    if len(bbox) != 4:
        return None
    x, y, w, h = map(float, bbox)
    if 0 <= x <= 1.5 and 0 <= y <= 1.5 and 0 <= w <= 1.5 and 0 <= h <= 1.5:
        x *= original_width
        y *= original_height
        w *= original_width
        h *= original_height
    x1 = max(0.0, min(float(original_width), x))
    y1 = max(0.0, min(float(original_height), y))
    x2 = max(0.0, min(float(original_width), x + w))
    y2 = max(0.0, min(float(original_height), y + h))
    if x2 <= x1 or y2 <= y1:
        return None
    xc = ((x1 + x2) / 2.0) / original_width
    yc = ((y1 + y2) / 2.0) / original_height
    nw = (x2 - x1) / original_width
    nh = (y2 - y1) / original_height
    if not all(0 <= value <= 1 for value in (xc, yc, nw, nh)):
        return None
    if nw <= 0 or nh <= 0:
        return None
    return f"{class_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}"


def prepare_one(args: tuple) -> dict:
    row, source, pool_dir, store_size, class_name_to_id, class_path = args
    stem = Path(row["file_name"]).stem
    target = pool_dir / "images" / f"{stem}.jpg"
    label_path = pool_dir / "labels" / f"{stem}.txt"
    with open(class_path, "r", encoding="utf-8") as f:
        _ = f.read()

    original_width = int(row["_width"])
    original_height = int(row["_height"])
    if not resize_image(source, target, store_size):
        return {"missing_or_unreadable": 1, "removed": 0, "boxes": 0}

    lines = []
    removed = 0
    class_id = class_name_to_id[row["detector_class"]]
    for bbox in row["_boxes"]:
        line = bbox_to_yolo(bbox, original_width, original_height, class_id)
        if line is None:
            removed += 1
        else:
            lines.append(line)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {
        "missing_or_unreadable": 0,
        "removed": removed,
        "boxes": len(lines),
    }


def prepare_yolo(cfg: dict) -> dict:
    log = get_logger("prepare_yolo", cfg)
    raw = cfg["_paths"]["raw"]
    processed = cfg["_paths"]["processed"]
    subset_path = processed / "serengeti_subset.csv"
    if not subset_path.is_file():
        raise FileNotFoundError(f"Subset CSV not found: {subset_path}")
    with subset_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    bbox_path = raw / "SnapshotSerengetiBboxes_20190903.json"
    if not bbox_path.is_file():
        raise FileNotFoundError(f"Bounding-box JSON not found: {bbox_path}")
    log.info("Loading box JSON for original image dimensions: %s", bbox_path)
    with bbox_path.open("r", encoding="utf-8") as f:
        bbox_doc = json.load(f)

    category_names = {
        str(category["id"]): str(category["name"]).lower()
        for category in bbox_doc["categories"]
    }
    images_by_id = {
        normalize_id(image["id"]): image for image in bbox_doc["images"]
    }
    images_by_name = {
        normalize_name(image["file_name"]): image for image in bbox_doc["images"]
    }
    animal_annotations = {}
    for annotation in bbox_doc["annotations"]:
        if category_names.get(str(annotation.get("category_id"))) != "animal":
            continue
        image_id = normalize_id(annotation["image_id"])
        animal_annotations.setdefault(image_id, []).append(annotation["bbox"])

    classes_path = cfg.get("subset", {}).get("classes_file", "configs/classes.yaml")
    if not Path(classes_path).is_absolute():
        classes_path = cfg["_root"] / classes_path
    with Path(classes_path).open("r", encoding="utf-8") as f:
        class_doc = yaml.safe_load(f) or {}
    class_names = sorted(str(name) for name in class_doc if isinstance(class_doc[name], list))
    class_name_to_id = {name: index for index, name in enumerate(class_names)}

    store_size = int(cfg.get("store_size", cfg.get("prepare", {}).get("store_size", 1024)))
    pool_root = processed / "serengeti" / "pool"
    pool_root.mkdir(parents=True, exist_ok=True)
    workers = min(4, int(cfg.get("workers", 4)))
    if workers < 1:
        raise ValueError("workers must be at least 1")

    work = []
    pool_dirs = {}
    missing_before = 0
    for row in rows:
        period = row["period"]
        pool_name = f"{row['split']}_{period}"
        pool_dir = pool_root / pool_name
        pool_dirs.setdefault(pool_name, pool_dir)
        image_id = normalize_id(row["image_id"])
        image = images_by_id.get(image_id)
        if image is None:
            image = images_by_name.get(normalize_name(row["file_name"]))
        if not image:
            missing_before += 1
            continue
        source = raw / "images" / normalize_name(row["file_name"])
        if not source.is_file():
            missing_before += 1
            continue
        expanded = dict(row)
        expanded["_width"] = int(image["width"])
        expanded["_height"] = int(image["height"])
        expanded["_boxes"] = animal_annotations.get(image_id, [])
        work.append((expanded, source, pool_dir, store_size, class_name_to_id, str(classes_path)))

    ctx = mp.get_context("spawn")
    if work:
        with ctx.Pool(processes=workers) as pool:
            results = pool.map(prepare_one, work)
    else:
        results = []
    stats = Counter()
    for result in results:
        stats.update(result)

    empty_labels = 0
    prepared_images = 0
    for pool_name, pool_dir in sorted(pool_dirs.items()):
        image_files = list((pool_dir / "images").glob("*")) if (pool_dir / "images").exists() else []
        label_files = list((pool_dir / "labels").glob("*")) if (pool_dir / "labels").exists() else []
        prepared_images += len(image_files)
        empty_labels += sum(label.stat().st_size == 0 for label in label_files)
        list_path = processed / "serengeti" / f"{pool_name}_images.txt"
        list_path.write_text(
            "\n".join(path.resolve().as_posix() for path in sorted(image_files)) + "\n",
            encoding="utf-8",
        )
        yaml_path = processed / "serengeti" / f"{pool_name}.yaml"
        yaml_path.write_text(
            yaml.safe_dump({
                "path": str(pool_root.resolve()),
                "train": f"../pool/{pool_name}/images" if pool_name.startswith("train") else [],
                "val": f"../pool/{pool_name}/images",
                "names": class_names,
            }, sort_keys=False),
            encoding="utf-8",
        )

    box_count = int(stats["boxes"])
    removed_count = int(stats["removed"])
    unreadable_count = int(stats["missing_or_unreadable"])
    log.info(
        "YOLO pools complete: images=%d boxes=%d removed=%d unreadable=%d empty_labels=%d",
        prepared_images, box_count, removed_count, unreadable_count, empty_labels,
    )
    print(
        f"Prepared images={prepared_images}, boxes={box_count}, removed={removed_count}, "
        f"missing_or_unreadable={unreadable_count + missing_before}, "
        f"empty_label_files={empty_labels}"
    )
    return {
        "images": prepared_images,
        "boxes": box_count,
        "removed": removed_count,
        "missing": unreadable_count + missing_before,
        "empty_labels": empty_labels,
    }


def main() -> None:
    cfg = main_config()
    seed_everything(cfg.get("seed", 42))
    prepare_yolo(cfg)


if __name__ == "__main__":
    main()
