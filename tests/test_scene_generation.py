"""CPU-only fixture coverage for reviewed scene generation."""
import builtins
import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import yaml

from src.gan_geometry import read_boxes
from src.scene_generation.__main__ import main
from src.scene_generation.composition import Rejected, coco_rle, geometry, index, random_layouts, transform
from src.scene_generation.datasets import NORMALIZED_FIELDS, load_sources, overlap_audit
from src.scene_generation.diffusion import backend
from src.scene_generation.library import load_mask, mask_box, save_mask, segmentation_identity, yolo_xyxy
from src.scene_generation.review import FIELDS
from src.scene_generation.storage import csv_rows, load_config, read_json, write_csv

ROOT = Path(__file__).resolve().parents[1]


def photo(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(seed).integers(10, 150, (96, 128, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)


@pytest.fixture
def pilot(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs/scene_generation.yaml").read_text())
    cfg["output"] = str(tmp_path / "pilot")
    cfg["fixture_mode"] = True
    cfg["segmentation"].update(backend="fixture", device="cpu")
    cfg["layout"].update(count=8, negatives=2, max_animals=3, min_visible_pixels=20)
    cfg["review"]["near_duplicate_distance"] = 1
    pool = tmp_path / "pool"
    subset = tmp_path / "subset.csv"
    candidates = tmp_path / "candidates"
    candidates.mkdir()
    supplemental = tmp_path / "empty.csv"
    spec = cfg["datasets"]["serengeti"]
    spec.update(root=str(pool), split_manifest=str(subset), illumination_dir=str(candidates),
                manifest=str(supplemental))
    rows, ir, rgb = [], [], []
    for i, split in enumerate(["train"] * 6 + ["val", "test"]):
        image_id = f"a{i}"
        group = pool / f"{split}_night"
        file = group / "images" / f"{image_id}.png"
        photo(file, i)
        label = group / "labels" / f"{image_id}.txt"
        label.parent.mkdir(exist_ok=True)
        label.write_text(f"{i % 2} .50 .50 .1875 .25\n", encoding="utf-8")
        if i == 0:
            label.write_text("0 .35 .50 .1875 .25\n1 .72 .50 .1875 .25\n", encoding="utf-8")
        location = "station-a" if split == "train" else f"station-{split}"
        rows.append({"image_id": image_id, "file_name": f"original/{image_id}.jpg",
                     "location": location, "split": split, "period": "night"})
        if split == "train":
            (rgb if i >= 4 else ir).append({"path": str(file)})
    write_csv(subset, rows, rows[0].keys())
    write_csv(candidates / "night_ir.csv", ir, ("path",))
    write_csv(candidates / "night_color.csv", rgb, ("path",))
    rows = []
    for i in range(3):
        file = tmp_path / f"empty{i}.png"
        photo(file, 10 + i)
        rows.append({"image_id": f"empty{i}", "location": "station-a", "split": "train",
                     "width": 128, "height": 96, "illumination": "rgb" if i == 2 else "ir",
                     "empty": "true", "image": str(file), "label": "",
                     "annotation_provenance": "fixture_empty_annotation"})
    write_csv(supplemental, rows, NORMALIZED_FIELDS)
    config = tmp_path / "pilot.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return config, Path(cfg["output"])


def call(config, *stages):
    return main(["--config", str(config), *stages])


def accept(output, kind, change=None):
    review = output / f"review-{kind}"
    rows = list(csv_rows(review / "template.csv", FIELDS))
    assert rows and all(row["decision"] == "pending" for row in rows)
    assert (review / "index.html").is_file()
    assert (review / "sheet_001.jpg").is_file()
    for row in rows:
        row.update(decision="accept", reviewer="Fixture reviewer", confirmed="yes")
    if change:
        change(rows)
    write_csv(output / "approvals" / f"{kind}.csv", rows, FIELDS)


def test_fixture_end_to_end(pilot):
    config, output = pilot
    assert call(config, "preflight", "inspect-datasets", "select-candidates", "segment",
                "review-masks", "backgrounds", "review-backgrounds") == 0
    assert call(config, "assets") == 3
    accept(output, "masks", lambda rows: rows[0].update(checksum="wrong"))
    assert call(config, "assets") == 1
    accept(output, "masks")
    assert call(config, "assets", "layouts") == 3
    accept(output, "backgrounds", lambda rows: rows[0].update(ground="0.18,0.56,0.82,0.93"))
    assert call(config, "layouts", "compose", "validate", "review-scenes") == 0
    assert call(config, "export") == 3
    accept(output, "scenes")
    assert call(config, "export", "status") == 0
    from src.detector_experiments.registry import approved_scenes, source_lookup
    spec = load_config(config)["datasets"]["serengeti"]
    sources = source_lookup(load_sources("serengeti", spec))
    with pytest.raises(ValueError, match="fixture"):
        approved_scenes("serengeti", spec, output / "export", sources)
    assert len(approved_scenes("serengeti", spec, output / "export", sources, allow_fixture=True)) == 8
    from src.detector_experiments.__main__ import main as detector_main
    detector = yaml.safe_load((ROOT / "configs/detector_experiments.yaml").read_text())
    detector_output = output.parent / "detector"
    detector.update(output=str(detector_output), scene_config=str(config), link_mode="copy", fixture_mode=True)
    detector["experiments"]["E"]["real"] = ["night"]
    detector["datasets"]["serengeti"]["reviewed_sources"]["copy_paste"]["path"] = str(output / "export")
    detector_config = output.parent / "detector.yaml"
    detector_config.write_text(yaml.safe_dump(detector), encoding="utf-8")
    assert detector_main(["--config", str(detector_config), "--experiment", "E", "--profile", "full",
                          "prepare"]) == 0
    prepared = detector_output / "serengeti/E/seed_42/full/prepared"
    assert read_json(prepared / "exclusions.json")["sampled_synthetic"] == 8
    coco = read_json(output / "export" / "instances_train.json")
    assert len(coco["images"]) == 8
    manifest = read_json(output / "export" / "provenance.json")
    assert manifest["fixture_only"]
    assert any(len(item["scene"]["instances"]) > 1 for item in manifest["scenes"])
    assert any(len({inst["class"] for inst in item["scene"]["instances"]}) > 1 for item in manifest["scenes"])
    by_image = {entry["id"]: [] for entry in coco["images"]}
    for annotation in coco["annotations"]:
        by_image[annotation["image_id"]].append(annotation)
        assert sum(annotation["segmentation"]["counts"][1::2]) == annotation["area"]
        height, width = annotation["segmentation"]["size"]
        assert sum(annotation["segmentation"]["counts"]) == height * width
        assert annotation["original_area"] >= annotation["area"] > 0
        assert annotation["category_id"] in {1, 2}
    for entry in coco["images"]:
        label = output / "export" / "labels" / "train" / f"{Path(entry['file_name']).stem}.txt"
        rows = read_boxes(label, 5)
        assert len(rows) == len(by_image[entry["id"]])
        for (cls, x, y, w, h), ann in zip(rows, by_image[entry["id"]]):
            bx, by, bw, bh = ann["bbox"]
            assert cls + 1 == ann["category_id"]
            assert (x, y, w, h) == pytest.approx(((bx + bw / 2) / entry["width"],
                                                (by + bh / 2) / entry["height"],
                                                bw / entry["width"], bh / entry["height"]))
    assert sum(not instances for instances in by_image.values()) == 2
    work_marker = next((output / "scene-work").glob("*/_complete.json"))
    before = work_marker.stat().st_mtime_ns
    # Simulate interruption before the aggregate marker was published by moving the finished stage aside.
    (output / "compose").rename(output / "compose_saved")
    assert call(config, "compose", "validate", "review-scenes", "export") == 0
    assert work_marker.stat().st_mtime_ns == before
    accept(output, "masks", lambda rows: rows[0].update(decision="reject"))
    assert call(config, "export") == 3
    accept(output, "masks")
    (work_marker.parent / "image.png").write_bytes(b"invalid image fixture")
    assert call(config, "export") == 1


def test_manual_layout_reflection_partial_and_complete_occlusion(pilot):
    config, output = pilot
    assert call(config, "inspect-datasets", "select-candidates", "segment", "review-masks",
                "backgrounds", "review-backgrounds") == 0
    accept(output, "masks")
    accept(output, "backgrounds")
    assert call(config, "assets") == 0
    assets = index(read_json(output / "assets" / "items.json"))
    backgrounds = index([{**item, "review_status": "accept", "approval": {"reviewer": "fixture"}}
                         for item in read_json(output / "backgrounds" / "items.json")])
    asset_ids = [key for key, asset in assets.items() if asset["illumination"] == "ir"][:2]
    background_id = next(key for key, item in backgrounds.items() if item["illumination"] == "ir")
    layout = {"id": "manual", "seed": 7, "background_id": background_id,
              "illumination": "ir", "expected_count": 2,
              "objects": [{"asset_id": key, "category_id": assets[key]["source_class_id"],
                           "position": [x, .8], "scale": 1, "depth": depth, "reflect": depth == 1}
                          for depth, (key, x) in enumerate(zip(asset_ids, (.40, .54)))]}
    cfg = load_config(config)
    backgrounds_lookup, asset_path = backgrounds, output / "assets"
    args = cfg, backgrounds_lookup, assets, asset_path
    first = random_layouts(*args)
    assert first == random_layouts(*args)
    _, _, full, visible, _ = geometry(cfg, layout, backgrounds_lookup, assets, asset_path)
    assert 0 < visible[0].sum() < full[0].sum()
    assert not (visible[0] & visible[1]).any()
    assert np.array_equal(full[1], visible[1])
    layout_path = config.parent / "manual.json"
    layout_path.write_text(json.dumps([layout]), encoding="utf-8")
    assert call(config, "--manual-layouts", str(layout_path), "layouts", "compose", "validate") == 0
    scene = read_json(output / "scene-work" / "manual" / "scene.json")
    assert scene["instances"][0]["visible_area"] < scene["instances"][0]["original_area"]
    mask = load_mask(output / "scene-work" / "manual" / "visible_0.png", scene["size"])
    assert mask_box(mask)[0] < 128 * .40
    hidden = copy.deepcopy(layout)
    hidden["objects"][1]["position"] = list(hidden["objects"][0]["position"])
    with pytest.raises(Rejected, match="overlap|occlusion"):
        geometry(cfg, hidden, backgrounds_lookup, assets, asset_path)
    invalid = copy.deepcopy(layout)
    invalid["expected_count"] = 3
    with pytest.raises(Rejected, match="Incorrect object count"):
        geometry(cfg, invalid, backgrounds_lookup, assets, asset_path)
    asset = assets[asset_ids[0]]
    asset["source"]["split"] = "test"
    with pytest.raises(ValueError, match="Ineligible"):
        geometry(cfg, layout, backgrounds_lookup, assets, asset_path)


def test_sources_and_iwildcam_conflicting_native_ids(pilot):
    config, _ = pilot
    cfg = load_config(config)
    serengeti = load_sources("serengeti", cfg["datasets"]["serengeti"])
    assert {r["split"] for r in serengeti} == {"train", "val", "test"}
    assert cfg["datasets"]["serengeti"]["classes"][0] == "antelope"
    assert cfg["datasets"]["iwildcam"]["classes"][0] == "deer"
    spec = cfg["datasets"]["iwildcam"]
    spec["expected_split_rows"] = 2
    spec["root"] = config.parent
    spec["split_manifest"] = config.parent / "established.csv"
    spec["manifest"] = config.parent / "iwildcam.csv"
    train = next(r for r in serengeti if r["split"] == "train")
    held = next(r for r in serengeti if r["split"] == "val")
    rows = [{"image_id": "deer", "location": "site-a", "split": "train"},
            {"image_id": "held", "location": "site-b", "split": "test"}]
    write_csv(spec["split_manifest"], rows, rows[0].keys())
    normalized = [dict(rows[0], image=train["image"], label=train["label"], empty="false",
                       width=128, height=96, illumination="ir", annotation_provenance=spec["provenance"]),
                  dict(rows[1], image=held["image"], label=held["label"], empty="false",
                       width=128, height=96, illumination="unknown", annotation_provenance=spec["provenance"])]
    write_csv(spec["manifest"], normalized, NORMALIZED_FIELDS)
    iwildcam = load_sources("iwildcam", spec)
    assert len(iwildcam) == 2 and all(r["dataset"] == "iwildcam" for r in iwildcam)
    audit = overlap_audit(serengeti + iwildcam, 0)
    assert audit["pairs"]["exact"] >= 2
    normalized[0]["image"] = held["image"]
    normalized[1]["image"] = train["image"]
    write_csv(spec["manifest"], normalized, NORMALIZED_FIELDS)
    changed = load_sources("iwildcam", spec)
    assert changed[0]["id"] in overlap_audit(serengeti + changed, 0)["blocked_training_ids"]
    normalized[0]["location"] = "site-b"
    write_csv(spec["manifest"], normalized, NORMALIZED_FIELDS)
    with pytest.raises(ValueError, match="Unverified or conflicting"):
        load_sources("iwildcam", spec)
    raw = yaml.safe_load(config.read_text())
    raw["background_dataset"] = "iwildcam"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="explicit configuration approval"):
        load_config(config)
    Path(train["label"]).unlink()
    with pytest.raises(ValueError, match="missing labels"):
        load_sources("serengeti", cfg["datasets"]["serengeti"])
    Path(train["image"]).unlink()
    with pytest.raises(FileNotFoundError, match="Missing processed"):
        load_sources("serengeti", cfg["datasets"]["serengeti"])


def test_geometry_and_optional_dependencies(pilot, monkeypatch):
    config, _ = pilot
    assert yolo_xyxy((0, .5, .5, .25, .5), (80, 40)) == (30., 10., 50., 30.)
    assert coco_rle(np.array([[True, False], [True, True]])) == {"size": [2, 2], "counts": [0, 2, 1, 1]}
    with pytest.raises(ValueError, match="Empty"):
        mask_box(np.zeros((2, 2), bool))
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        segmentation_identity({"backend": "sam2", "checkpoint": config.parent / "missing.pt"})
    original_import = builtins.__import__

    def without_diffusers(name, *args, **kwargs):
        if name == "diffusers":
            raise ImportError("fixture")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_diffusers)
    with pytest.raises(RuntimeError, match="Optional diffusion dependencies"):
        backend()


def test_reflection_scale_and_translation_of_asymmetric_mask(tmp_path):
    mask = np.array([[True, False, False], [True, True, False]])
    save_mask(tmp_path / "mask.png", mask)
    asset = {"size": [3, 2], "mask": "mask.png"}
    background = {"size": [12, 8], "ground": [.1, .5, .9, .9]}
    settings = {"scale": [.5, 2], "height_fraction": [.1, .6]}
    obj = {"scale": 2, "position": [.5, .75], "reflect": True}
    actual, _ = transform(asset, obj, background, settings, tmp_path, False)
    expected = np.zeros((8, 12), dtype=bool)
    expected[2:6, 3:9] = mask[:, ::-1].repeat(2, axis=0).repeat(2, axis=1)
    assert np.array_equal(actual, expected)
