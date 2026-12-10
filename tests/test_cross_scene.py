"""Regression fixtures for the cross-dataset pilot prerequisites."""
from argparse import Namespace
from pathlib import Path

from PIL import Image
import pytest

from src.hardware import check_gpu
from src.scene_generation.datasets import diverse_backgrounds
from src.scene_generation.iwildcam import build
from src.scene_generation.storage import load_config, write_csv


def test_correct_sam_config_and_busy_gpu():
    for name in ("scene_generation", "scene_generation_cross_dataset"):
        cfg = load_config(f"configs/{name}.yaml")
        assert cfg["segmentation"]["model_config"] == "configs/sam2.1/sam2.1_hiera_t.yaml"
    assert cfg["animal_dataset"] == "serengeti" and cfg["background_dataset"] == "iwildcam"
    assert cfg["datasets"]["serengeti"]["classes"][0] == "antelope"
    assert cfg["datasets"]["iwildcam"]["classes"][0] == "deer"
    resources = {"torch": {"cuda_available": True},
                 "devices": [{"utilization_pct": 90, "used_mib": 98000}],
                 "compute_jobs": {"exit_code": 0, "stdout": ""}}
    with pytest.raises(RuntimeError, match="busy"):
        check_gpu("cuda", resources)
    check_gpu("cuda", resources, allow_busy=True)


def test_iwildcam_normalization(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    yolo = tmp_path / "yolo"
    keys = ("image_id", "species", "location", "split", "image_path", "condition",
            "illumination_type", "sequence_id", "megadetector_confidence")
    subset, illumination = [], []
    for i, (split, species, site) in enumerate((
            ("train", "deer", "A"), ("val", "deer", "B"), ("test", "deer", "C"),
            ("", "empty", "A"), ("", "empty", "B"), ("", "empty", "A"), ("", "empty", "A"))):
        ident = f"image{i}"
        path = raw / f"{ident}.jpg"
        Image.new("RGB", (51, 41), (i, 0, 0)).save(path)
        row = dict(zip(keys, (ident, species, site, split, str(path), "night",
                               "night_ir_like" if i % 2 else "night_rgb",
                               "held_out_sequence" if i in (1, 6) else f"seq{i}", ".2")))
        if split:
            image = yolo / "images" / split / path.name
            label = yolo / "labels" / split / f"{ident}.txt"
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 24)).save(image)
            label.write_text("0 .5 .5 .2 .2\n")
            subset.append(row)
        illumination.append(row)
    illumination.append(dict(illumination[3]))
    master = [*subset, {**illumination[5], "species": "ocelot"}]
    options = Namespace(raw_root=raw, yolo_root=yolo, split_counts=(1, 1, 1), id_column=None,
                        sequence_column=None, yolo_stem_column=None, confidence_column=None)
    for name, rows in (("subset", subset), ("master", master), ("illumination", illumination)):
        path = tmp_path / f"{name}.csv"
        write_csv(path, rows, keys)
        setattr(options, name, path)
    report = {"inputs": {}, "errors": [], "excluded": []}
    items, split = build(options, report)
    assert not report["errors"]
    assert [item["image_id"] for item in items] == ["image0", "image1", "image2", "image3"]
    assert [(item["split"], item["sequence_id"]) for item in split] == [
        ("train", "seq0"), ("val", "held_out_sequence"), ("test", "seq2")]
    first, *_, background = items
    assert (first["width"], first["source_width"]) == (32, 51)
    assert background["empty"] == "true" and background["review_status"] == "pending"
    assert background["illumination"] == "ir" and background["megadetector_confidence"] == .2
    assert report["backgrounds"]["eligible_unique_records"] == 1
    assert {item["id"] for item in report["excluded"]} == {"image4", "image5", "image6"}


def test_background_sampling_uses_both_styles_and_distinct_locations():
    rows = [{"id": i, "illumination": style, "location": site}
            for i, (style, site) in enumerate([("ir", "a"), ("ir", "a"), ("ir", "b"), ("rgb", "c")])]
    assert [row["id"] for row in diverse_backgrounds(rows, ["ir", "rgb"], 3)] == [0, 3, 2]
