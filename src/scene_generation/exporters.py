"""YOLO detection and COCO instance exports from approved visible masks."""
from pathlib import Path
import shutil

import yaml

from ..gan_geometry import write_boxes
from .composition import coco_rle, yolo_row
from .library import load_mask
from .storage import checksum, write_json


def export_scenes(cfg, scenes, approvals, scene_root, output):
    classes = cfg["datasets"][cfg["animal_dataset"]]["classes"]
    names = {key: {"name": name, "coco_id": key + 1} for key, name in classes.items()}
    image_dir = output / "images" / "train"
    image_dir.mkdir(parents=True)
    coco = {"images": [], "annotations": [],
            "categories": [{"id": entry["coco_id"], "name": entry["name"]} for entry in names.values()]}
    manifest = []
    for image_id, scene in enumerate(scenes, start=1):
        source = scene_root / scene["id"]
        filename = f"{scene['id']}.png"
        shutil.copyfile(source / scene["image"], image_dir / filename)
        width, height = scene["size"]
        coco["images"].append({"id": image_id, "width": width, "height": height,
                               "file_name": f"images/train/{filename}"})
        label_rows = []
        for item in scene["instances"]:
            category = item["category_id"]
            mask = load_mask(source / item["mask"], scene["size"])
            label_rows.append(yolo_row(category, item["bbox"], scene["size"]))
            coco["annotations"].append({
                "id": len(coco["annotations"]) + 1, "image_id": image_id,
                "category_id": names[category]["coco_id"], "bbox": item["bbox"],
                "area": item["visible_area"], "original_area": item["original_area"],
                "segmentation": coco_rle(mask), "iscrowd": 0, "asset_id": item["asset_id"],
            })
        label_path = output / "labels" / "train" / f"{scene['id']}.txt"
        write_boxes(label_path, label_rows)
        manifest.append({"scene_id": scene["id"], "coco_image_id": image_id,
                         "image_sha256": checksum(image_dir / filename), "label_sha256": checksum(label_path),
                         "layout": str(source / scene["layout"]), "scene": scene,
                         "approval": approvals[scene["id"]]})
    write_json(output / "instances_train.json", coco)
    write_json(output / "class_mapping.json", {"source_dataset": cfg["animal_dataset"], "yolo": names})
    write_json(output / "provenance.json", {
        "fixture_only": cfg.get("fixture_mode", False), "scenes": manifest,
        "method": "controlled_mask_based_copy_paste", "split": "train",
        "augmentation_condition": ("cross_dataset_backgrounds"
                                   if cfg["animal_dataset"] != cfg["background_dataset"]
                                   else "within_dataset_backgrounds"),
    })
    (output / "train_fragment.yaml").write_text(
        yaml.safe_dump({"train": str(cfg["output"] / "export" / "images" / "train"),
                        "names": classes}), encoding="utf-8")

