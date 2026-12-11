"""V2 CPU fixtures and existing detector contract checks."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import yaml

from src.detector_experiments.registry import approved_scenes, source_lookup
from src.gan_geometry import read_boxes
from src.scene_generation import storage
from src.scene_generation.composition import Rejected
from src.scene_generation.datasets import image_details, load_sources
from src.scene_generation.library import save_mask
from src.scene_generation.review import FIELDS
from src.scene_generation.v2 import load_generator
from src.scene_generation.v2.__main__ import DEFAULT, main, settings
from src.scene_generation.v2.assets import measure
from src.scene_generation.v2.quality import assess, proposals, screen
from src.scene_generation.v2.render import harmonize, perspective_height

from test_scene_generation import accept, call, pilot


def test_config_isolation_and_perspective():
    cfg, smoke = settings(DEFAULT, "pilot"), settings(DEFAULT, "smoke")
    assert cfg["source_run"] != cfg["output"] != smoke["output"]
    assert cfg["pilot"]["budget"] == 300 and smoke["smoke"]["target"] == 12
    with pytest.raises(ValueError, match="overlaps"):
        settings(DEFAULT, "pilot", cfg["source_run"] / "assets")
    with pytest.raises(ValueError, match="overlaps"):
        settings(DEFAULT, "pilot", cfg["source_run"])
    ground = [.1, .5, .9, .9]
    p = cfg["placement"]
    assert perspective_height(.6, ground, p, 1) < perspective_height(.8, ground, p, 1)
    assert perspective_height(.7, ground, p, 2) == 2 * perspective_height(.7, ground, p, 1)


def test_asset_boundary_and_fragment_defects(tmp_path):
    mask = np.zeros((42, 52), bool)
    mask[3:36, :38] = True
    mask[11:26, 10:22] = False
    mask[40:, 40:] = True
    mask[0, 5] = True
    rgba = np.random.default_rng(1).integers(20, 220, (*mask.shape, 4), dtype=np.uint8)
    rgba[:, :, 3] = mask.astype(np.uint8)*255
    save_mask(tmp_path / "mask.png", mask)
    Image.fromarray(rgba).save(tmp_path / "asset.png")
    asset = dict(id="elephant1", source={"image_id": "frame"}, species=None, **{"class": "elephant"},
                 illumination="ir", approval={"reviewer": "Fixture"}, size=[52, 42],
                 crop_box=[0, 10, 52, 52], original_size=[110, 80], rgba="asset.png", mask="mask.png")
    result = measure(asset, tmp_path, settings(DEFAULT, "pilot")["asset_quality"])
    assert not result["eligible"]
    assert "source_boundary_truncation" in result["reasons"]
    assert "possible_anatomical_incompleteness" in result["warnings"]
    assert result["measurements"]["holes"] > .10 and result["measurements"]["fragments"] > 0


def test_local_ir_and_rgb_harmonization():
    cfg = settings(DEFAULT, "pilot")["appearance"]
    patch = np.random.default_rng(8).integers(125, 220, (20, 20, 3), dtype=np.uint8)
    background = np.zeros((40, 40, 3), dtype=np.uint8)
    background[:] = [35, 52, 75]
    use = np.ones((40, 40), bool)
    use[:15] = False
    background[:15] = 250
    mask = np.ones((20, 20), bool)
    ir, ir_stats = harmonize(patch, mask, background, use, "ir", cfg, 42)
    rgb, rgb_stats = harmonize(patch, mask, background, use, "rgb", cfg, 42)
    assert np.array_equal(ir[:, :, 0], ir[:, :, 2])
    assert not np.array_equal(rgb[:, :, 0], rgb[:, :, 2])
    assert ir_stats["local_luma"] < 70
    assert ir_stats["matched_luma"] < ir_stats["original_luma"] and ir.std() > 4
    assert rgb_stats["channel_delta"] != [0, 0, 0]
    assert ir.min() > 0 and rgb.max() < 255


@pytest.fixture
def reviewed_v2(pilot, tmp_path):
    base, old = pilot
    assert call(base, "inspect-datasets", "select-candidates", "segment", "review-masks", "backgrounds",
                "review-backgrounds") == 0
    accept(old, "masks")
    accept(old, "backgrounds")
    assert call(base, "assets", "layouts", "compose", "validate", "review-scenes") == 0
    sources = {p: storage.checksum(p) for p in old.rglob("*") if p.is_file()}
    config = yaml.safe_load(Path(DEFAULT).read_text())
    output = tmp_path / "v2"
    path = tmp_path / "v2.yaml"
    config.update(base_config=str(base), source_run=str(old), output=str(output),
                  pilot=dict(target=8, budget=24), fixture_mode=True)
    # V1 fixtures intentionally produce rectangular masks and noisy 128x96 images.
    config["asset_quality"].update(min_side=8, min_pixels=60, max_crop_edge_run=1, max_fill=1)
    config["placement"].update(min_dimensions=[4, 6], max_ground_edge=255)
    config["screening"].update(near_duplicate_distance=0, near_duplicate_mae=0)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    args = ["--config", str(path)]
    assert main([*args, "pilot"]) == 0
    return path, output, old, args, sources


def test_scene_geometry_determinism_negative_and_budget(reviewed_v2):
    path, output, _, _, _ = reviewed_v2
    engine = load_generator(path)
    bg = next(bg for bg in engine.backgrounds.values() if bg["illumination"] == "ir")
    cat = "antelope"
    data = dict(categories=[cat], background_id=bg["id"], seed=15, style="ir", placements=[[.50, .73]])
    a, b = engine.generate(**data), engine.generate(**data)
    assert a["layout"] == b["layout"] and a["image"].tobytes() == b["image"].tobytes()
    obj = a["scene"]["instances"][0]
    cx, cy = obj["placement"]["contact_px"]
    assert (cx, cy) == (round((a["image"].width-1)*.50), round((a["image"].height-1)*.73))
    assert obj["bbox"] == a["coco"][0]["bbox"]
    assert a["yolo"][0][-2] == pytest.approx(obj["bbox"][2] / a["image"].width)
    with pytest.raises(Rejected, match="ground"):
        engine.generate(**{**data, "placements": [[.5, .3]]})
    with pytest.raises(Rejected, match="overlap"):
        engine.generate(**{**data, "categories": ["antelope", "big_cat"],
                           "placements": [[.5, .84], [.555, .84]]})
    negative = engine.generate(categories=[], background_id=bg["id"])
    assert not negative["coco"] and not negative["yolo"]
    assert np.array_equal(negative["image"], engine.background(bg["id"]))
    library = storage.read_json(output / "asset-quality/report.json")
    assert "elephant" in library["missing_classes"]
    layouts, failures = proposals(engine, 36)
    assert len(layouts) + len(failures) == 36
    assert any(row["reason"] == "No compatible distinct approved background" for row in failures)
    report = storage.read_json(output / "screen/report.json")
    assert report["aggregate"]["attempted"] == 24
    assert sum(report["aggregate"]["statuses"].values()) == 24
    assert proposals(engine, 36) == (layouts, failures)


def test_partial_review_export_provenance_leakage_and_resume(reviewed_v2):
    path, root, old, args, checks = reviewed_v2
    assert main([*args, "export"]) == 3
    reviewed = storage.read_json(root / "validate/items.json")
    positives = [s for s in reviewed if s["instances"]]
    negatives = [s for s in reviewed if not s["instances"]]
    assert positives and negatives
    pos, neg = positives[0], negatives[0]
    engine = load_generator(path)
    _, phash, pixel = image_details(root / "scene-work" / neg["id"] / neg["image"])
    held = dict(id="held", pixel_sha256=pixel, phash=phash, split="test", dataset="fixture")
    remaining, screened = screen(engine, [neg], root / "scene-work", [held], 12)
    assert remaining == []
    assert screened[0]["exclusion_reasons"] == ["held_out_pixel_or_perceptual_overlap"]
    template = storage.read_json(root / "review-candidates/items.json")
    selected = [row for row in template if row["id"] in {pos["id"], neg["id"]}]
    destination = root / "scene-decisions.csv"
    storage.write_csv(destination, [{**row, "decision": "accept", "reviewer": "Fixture"}
                                    for row in selected], FIELDS)
    assert main([*args, "export"]) == 1
    storage.write_csv(destination, [{**row, "decision": "accept", "reviewer": "Fixture", "confirmed": "yes"}
                                    for row in selected], FIELDS)
    assert main([*args, "export", "status"]) == 0
    assert main([*args, "export"]) == 0
    report = storage.read_json(root / "export/report.json")
    assert report["accepted"] == 2 and report["pending"] == len(template)-2
    assert report["negative_fraction"] == .5 and report["detector_shortfall"] == 78
    spec = settings(path, "pilot")["datasets"]["serengeti"]
    lookup = source_lookup(load_sources("serengeti", spec))
    samples = approved_scenes("serengeti", spec, root / "export", lookup, allow_fixture=True)
    assert len(samples) == 2
    assert read_boxes(root / f"export/labels/train/{neg['id']}.txt", 5) == []
    obj = pos["instances"][0]
    coco = storage.read_json(root / "export/instances_train.json")
    assert obj["bbox"] in [a["bbox"] for a in coco["annotations"]]
    source = pos["instances"][0]["source"]
    key = source["dataset"], source["image_id"].casefold()
    lookup[key] = {**lookup[key], "split": "test"}
    with pytest.raises(ValueError, match="outside established training"):
        approved_scenes("serengeti", spec, root / "export", lookup, allow_fixture=True)

    labels = root / "scene-work" / pos["id"]
    invalid = json.loads(json.dumps(pos))
    invalid["instances"][0]["bbox"][0] += 1
    _, _, reasons = assess(invalid, labels, engine)
    assert "annotation_mismatch" in reasons
    assert list((root / "compare").glob("comparison_*.jpg"))
    assert storage.read_json(root / "compare/report.json")["v1"]["generated"] == 8
    assert {p: storage.checksum(p) for p in old.rglob("*") if p.is_file()} == checks
    marker = labels / "_complete.json"
    before = marker.stat().st_mtime_ns
    (root / "compose").rename(root / "compose-before-restart")
    assert main([*args, "compose", "screen", "validate", "review-scenes"]) == 0
    assert marker.stat().st_mtime_ns == before
