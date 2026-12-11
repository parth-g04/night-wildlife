"""V2 CPU fixtures and existing detector contract checks."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import yaml

from scripts.diagnose_scene_mask_holes import diagnose, main as diagnose_masks
from src.detector_experiments.registry import approved_scenes, source_lookup
from src.gan_geometry import read_boxes
from src.scene_generation import storage
from src.scene_generation.composition import Rejected
from src.scene_generation.datasets import image_details, load_sources
from src.scene_generation.library import save_mask
from src.scene_generation.review import FIELDS
from src.scene_generation.v2 import load_generator
from src.scene_generation.v2.__main__ import DEFAULT, main, settings
from src.scene_generation.v2.assets import mask_defects, measure
from src.scene_generation.v2.quality import assess, compatibility, proposals, screen
from src.scene_generation.v2.render import SceneGenerator, harmonize, perspective_height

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


def test_irregular_animal_silhouette_distinguishes_exterior_from_holes(tmp_path):
    from src.scene_generation.library import load_mask

    y, x = np.ogrid[:96, :144]
    trunk = ((x-70)/53)**2 + ((y-43)/26)**2 < 1
    head = ((x-119)/23)**2 + ((y-37)/19)**2 < 1
    legs = (y >= 54) & (y < 90) & (((x > 28) & (x < 45)) | ((x > 93) & (x < 109)))
    animal = trunk | head | legs
    path = tmp_path / "silhouette.png"
    save_mask(path, animal)
    assert np.array_equal(load_mask(path, (144, 96)), animal)
    with pytest.raises(ValueError, match="Invalid binary mask"):
        load_mask(path, (96, 144))
    assert mask_defects(animal) == (0, 0)
    # A small enclosed opening is measured accurately without filling the source mask.
    opening = ((x-65)/6)**2 + ((y-48)/7)**2 < 1
    with_opening = animal & ~opening
    fragments, holes = mask_defects(with_opening)
    assert fragments == 0 and holes == pytest.approx(opening.sum()/animal.sum())
    assert 0 < holes < settings(DEFAULT, "pilot")["asset_quality"]["max_holes"]
    large_gap = ((x-70)/39)**2 + ((y-43)/18)**2 < 1
    assert mask_defects(animal & ~large_gap)[1] > settings(DEFAULT, "pilot")["asset_quality"]["max_holes"]
    disconnected = animal | ((y < 8) & (x < 12))
    assert mask_defects(disconnected)[0] > 0
    assert not with_opening[48, 65]


def test_hole_free_cutoff_still_fails_asset_quality(tmp_path):
    mask = np.zeros((52, 62), bool)
    mask[:33, :] = True
    mask[33:, 14:26] = True
    mask[33:, 41:52] = True
    rgb = np.random.default_rng(42).integers(30, 170, (52, 62, 3), dtype=np.uint8)
    picture = Image.fromarray(rgb)
    picture.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    picture.save(tmp_path / "asset.png")
    save_mask(tmp_path / "mask.png", mask)
    asset = dict(id="cut", source={"image_id": "fixture"}, species=None, **{"class": "elephant"},
                 illumination="ir", approval={}, size=[62, 52], crop_box=[10, 10, 72, 62],
                 original_size=[100, 100], rgba="asset.png", mask="mask.png")
    result = measure(asset, tmp_path, settings(DEFAULT, "pilot")["asset_quality"])
    assert result["measurements"]["holes"] == 0
    assert "large_straight_cutoff" in result["reasons"] and not result["eligible"]


def test_mask_diagnostic_separates_seed_write_resize_and_connectivity():
    mask = np.zeros((256, 256), dtype=bool)
    mask[30:226, 30:226] = True
    mask[70:186, 70:186] = False
    mask[30:70, 100] = False
    report = diagnose(mask)
    assert report["reference_agrees"]
    assert report["reference_native_4_hole_pixels"] == 0
    assert report["reference_thumbnail_4_hole_pixels"] == 58 * 58
    if report["legacy_seed_error"]:
        assert report["legacy_readonly"] and report["legacy_marked_exterior_pixels"] == 0
        assert report["legacy_remaining_zero_pixels"] > report["writable_thumbnail_hole_pixels"]
    else:
        assert report["legacy_remaining_zero_pixels"] == report["writable_thumbnail_hole_pixels"]
    diagonal = np.ones((5, 5), dtype=bool)
    diagonal[0, 0] = diagonal[1, 1] = diagonal[2, 2] = False
    report = diagnose(diagonal)
    assert report["reference_native_4_hole_pixels"] == 2
    assert report["reference_native_8_hole_pixels"] == 0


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
    assert main([*args, "pilot"]) == 3
    assert not (output / "layouts").exists()
    template = storage.read_json(output / "review-assets/items.json")
    decisions = output / "asset-decisions.csv"
    storage.write_csv(decisions, [{**template[0], "decision": "accept", "reviewer": "Fixture"}], FIELDS)
    assert main([*args, "layouts"]) == 1
    withheld = next(row["id"] for row in storage.read_json(output / "asset-quality/items.json")
                    if row["eligible"] and row["illumination"] == "rgb")
    storage.write_csv(decisions, [{**row, "decision": "reject" if row["id"] == withheld else "accept",
                                   "reviewer": "Fixture", "confirmed": "yes"} for row in template], FIELDS)
    assert main([*args, "pilot"]) == 0
    assert withheld not in load_generator(path).assets
    return path, output, old, args, sources


def test_scene_geometry_determinism_negative_and_budget(reviewed_v2, monkeypatch):
    path, output, _, _, _ = reviewed_v2
    engine = load_generator(path)
    bg = next(bg for bg in engine.backgrounds.values() if bg["illumination"] == "ir")
    cat = "antelope"
    data = dict(categories=[cat], background_id=bg["id"], seed=15, style="ir", placements=[[.50, .73]])
    a, b = engine.generate(**data), engine.generate(**data)
    assert a["layout"] == b["layout"] and a["image"].tobytes() == b["image"].tobytes()
    obj = a["scene"]["instances"][0]
    assert obj["anatomy_review"]["reviewer"] == "Fixture"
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
    positive = [layout for layout in layouts if layout["objects"]]
    assert {1, 2} <= {layout["expected_count"] for layout in positive}
    assert len({layout["background_id"] for layout in positive}) < len(positive)
    cross_cfg = {**engine.cfg, "background_dataset": "iwildcam"}
    cross_bg = [{**item, "source": {**item["source"], "dataset": "iwildcam"}}
                for item in engine.backgrounds.values()]
    cross = SceneGenerator(cross_cfg, list(engine.assets.values()), cross_bg, engine.measurements)
    pairs, readiness = compatibility(cross)
    assert readiness["positive_ready"] and pairs[bg["id"]][1] > 0
    assert readiness["by_style"]["ir"]["backgrounds"][0]["dataset"] == "iwildcam"
    layout_method = engine.layout
    def force_fallback(**kw):
        if len(kw["categories"]) > 1:
            raise Rejected("Fixture crowding")
        return layout_method(**kw)
    monkeypatch.setattr(engine, "layout", force_fallback)
    fallback, _ = proposals(engine, 12)
    assert any(row["requested_count"] > row["expected_count"] == 1 for row in fallback)


def test_partial_review_export_provenance_leakage_and_resume(reviewed_v2, capsys):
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
    storage.write_csv(destination, [{**row, "decision": "accept", "reviewer": "Fixture", "confirmed": "yes"}
                                    for row in selected if row["id"] == neg["id"]], FIELDS)
    assert main([*args, "export"]) == 3
    assert not (root / "export").exists() and not (root / "approvals").exists()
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
    from src.detector_experiments.__main__ import main as detector_main
    detector = yaml.safe_load((root / "export/detector.yaml").read_text())
    detector.update(fixture_mode=True, link_mode="copy")
    detector["experiments"]["E"]["real"] = ["night"]
    detector_config = root / "fixture-detector.yaml"
    detector_config.write_text(yaml.safe_dump(detector), encoding="utf-8")
    assert detector_main(["--config", str(detector_config), "--experiment", "E", "--profile", "full",
                          "prepare"]) == 0
    prepared = Path(detector["output"]) / "serengeti/E/seed_42/full/prepared"
    assert storage.read_json(prepared / "exclusions.json")["sampled_synthetic"] == 2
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
    capsys.readouterr()
    assert diagnose_masks(["--config", str(path)]) == 0
    diagnostic = json.loads(capsys.readouterr().out)
    assert diagnostic["assets"] > 0 and diagnostic["summary"]["reference_disagreements"] == 0
    assert {p: storage.checksum(p) for p in old.rglob("*") if p.is_file()} == checks
    marker = labels / "_complete.json"
    before = marker.stat().st_mtime_ns
    (root / "compose").rename(root / "compose-before-restart")
    assert main([*args, "compose", "screen", "validate", "review-scenes"]) == 0
    assert marker.stat().st_mtime_ns == before
    config = yaml.safe_load(path.read_text())
    config["asset_quality"]["min_pixels"] = 1000000
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main([*args, "reuse"]) == 1
    empty = root.parent / "empty_v2"
    assert main([*args, "--output", str(empty), "reuse", "asset-quality", "layouts"]) == 1
    assert storage.read_json(empty / "asset-quality/report.json")["eligible_count"] == 0
    assert not storage.read_json(empty / "compatibility/report.json")["positive_ready"]
    assert not (empty / "layouts").exists()
