"""CPU fixture tests for the deadline generation, review, and detector handoff."""
from contextlib import nullcontext
import io
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gan_v1_sprint as v1
from gan_detector_handoff import handoff
from gan_geometry import read_boxes
from gan_inference import NightTranslator
from gan_v2_data import DOMAINS, read_json, write_csv, write_json
from make_synthetic_dataset import make_synthetic_dataset
from prepare_gan_v2 import prepare, verify_prepared


@pytest.fixture
def sprint(tmp_path):
    processed = tmp_path / "processed"
    pool = processed / "serengeti/pool"
    paths = {key: tmp_path / key for key in ("v1_dataset", "v1_checkpoints", "upstream", "subset",
                                             "candidates", "dataset", "results", "crop_rules",
                                             "illumination_review", "camera_layouts")}
    paths["pool"] = pool
    cfg = dict(paths=paths, seed=42, cycle_gan=dict(commit="fixture"))
    rows, assets = [], {}
    for i, (split, period) in enumerate([("train", "day")] * 3 + [
            ("train", "night"), ("val", "day"), ("val", "night"), ("test", "night")]):
        group = pool / f"{split}_{period}"
        image = group / "images" / f"frame{i}.png"
        label = group / "labels" / f"frame{i}.txt"
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        pixels = np.random.default_rng(i).integers(50, 250, (45, 90, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(image)
        label.write_text("1 .5 .5 .4 .4\n2 .25 .25 .1 .1\n", encoding="utf-8")
        assets[i] = image, label
        rows.append(dict(image_id=f"frame{i}", file_name=image.name, location=f"site_{split}",
                         split=split, period=period))
    write_csv(paths["subset"], rows, list(rows[0]))
    for domain, split in DOMAINS.items():
        indices = {"day": [0, 1, 2], "night_ir": [3]}.get(domain, [])
        write_csv(paths["candidates"] / f"{domain}.csv",
                  [dict(filename=assets[i][0].name, split=split, path=assets[i][0]) for i in indices],
                  ["filename", "split", "path"])
    return cfg, {"_root": tmp_path, "_paths": {"processed": processed}}, assets


def test_selection_is_nested_unique_and_uses_only_v1_train_links(sprint, monkeypatch):
    cfg, _, assets = sprint
    train_a = cfg["paths"]["v1_dataset"] / "trainA"
    train_a.mkdir(parents=True)
    for index in range(3):
        (train_a / assets[index][0].name).touch()
    links = {link: assets[index][0] for index, link in enumerate(sorted(train_a.iterdir()))}
    original_resolve = Path.resolve

    def resolve(path, *args, **kwargs):
        return links.get(path) or original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    entries = v1.v1_inventory(cfg)
    all_selected = v1.v1_selection(entries, 0, 42)
    assert v1.v1_selection(reversed(entries), 2, 42) == all_selected[:2]
    assert len({entry.image for entry in all_selected}) == 3
    assert all(entry.pool == "train_day" for entry in all_selected)
    assets[2][1].unlink()
    missing_last = v1.v1_selection(v1.v1_inventory(cfg), 0, 42)[-1]
    assert missing_last.image == assets[2][0]
    assert v1.output_row(missing_last, "checkpoint", 42, "commit")["annotation_flag"] == (
        "invalid_or_missing_annotations")
    links[train_a / assets[0][0].name] = assets[4][0]
    with pytest.raises(ValueError, match="source mismatch"):
        v1.v1_inventory(cfg)


def test_resume_snapshot_partial_export_and_detector_handoff(sprint, tmp_path, monkeypatch):
    cfg, detector_paths, assets = sprint
    checkpoint = cfg["paths"]["v1_checkpoints"] / "40_net_G_A.pth"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"fixture")
    entries = [entry for entry in v1.pool_index(cfg).values() if entry.pool == "train_day"]
    calls = []

    class Translator:
        def __init__(self, *_args, **_kwargs):
            from types import SimpleNamespace

            self.device = SimpleNamespace(type="cpu")
            self.metadata = {"sha256": v1.sha256(checkpoint)}

        def translate_batch(self, images):
            calls.extend(images)
            return [v1.open_rgb(image).resize((256, 256)).point(lambda pixel: pixel // 2)
                    for image in images]

    monkeypatch.setattr(v1, "NightTranslator", Translator)
    monkeypatch.setattr(v1, "upstream_dir", lambda _cfg: tmp_path)
    monkeypatch.setattr(v1, "v1_inventory", lambda _cfg: entries)
    monkeypatch.setattr(v1, "generation_lock", lambda _root: nullcontext())
    root = tmp_path / "sprint"
    v1.translate(cfg, root, 1, 42, 2, "cpu", lambda device: device)
    package = root / "review/early"
    template = ROOT / "scripts/gan_review.html"
    v1.review_package(root, package, template)
    assert len(read_json(package / "manifest.json")) == 1
    v1.translate(cfg, root, 3, 42, 2, "cpu", lambda device: device)
    v1.translate(cfg, root, 3, 42, 2, "cpu", lambda device: device)
    assert len(set(calls)) == len(calls) == 3
    damaged = next((root / "items").iterdir())
    damaged_source = read_json(damaged / "item.json")["source_image"]
    (damaged / "image.png").write_bytes(b"damaged")
    v1.translate(cfg, root, 3, 42, 2, "cpu", lambda device: device)
    assert calls[3:] == [damaged_source]
    assert next((root / "damaged").glob("*/image.png")).read_bytes() == b"damaged"
    package = root / "review/full"
    v1.review_package(root, package, template)
    rows = read_json(package / "manifest.json")
    assert len(rows) == 3
    row = rows[0]
    assert row["geometry"]["original"] == [90, 45]
    assert row["geometry"]["output"] == [256, 256]
    assert read_boxes(package / row["input_label"], 5) == [(1, .5, .5, .4, .4), (2, .25, .25, .1, .1)]
    assert (package / "contact_001.png").is_file()
    assert row["sha256"] in (package / "index.html").read_text(encoding="utf-8")
    review = tmp_path / "review.csv"
    decision = dict(generated_name=row["generated_name"], sha256=row["sha256"], review_token=row["review_token"],
                    decision="accept", reviewer="Fixture Reviewer")
    write_csv(review, [decision], list(decision))
    export_args = detector_paths, "fixture", package / "fake", package / "manifest.json", review
    with pytest.raises(ValueError, match="exactly one"):
        make_synthetic_dataset(*export_args)

    scene = yaml.safe_load((ROOT / "configs/scene_generation.yaml").read_text())
    scene["output"] = str(tmp_path / "scene")
    scene["datasets"]["serengeti"].update(root=str(cfg["paths"]["pool"]),
                                         split_manifest=str(cfg["paths"]["subset"]),
                                         illumination_dir=str(cfg["paths"]["candidates"]), manifest=None)
    scene_path = tmp_path / "scene.yaml"
    scene_path.write_text(yaml.safe_dump(scene), encoding="utf-8")
    detector = yaml.safe_load((ROOT / "configs/detector_experiments.yaml").read_text())
    detector["scene_config"] = str(scene_path)
    detector_path = tmp_path / "detector.yaml"
    detector_path.write_text(yaml.safe_dump(detector), encoding="utf-8")
    report_path = handoff(detector_paths, cfg, root, package, review, "fixture", detector_path, 42)
    report = read_json(report_path)
    assert [report["splits"][split]["images"] for split in ("train", "val", "test")] == [4, 2, 1]
    assert report["review_counts"] == {"used": 1, "rejected": 0, "unreviewed": 2}
    records = read_json(Path(report["coco_image_root"]) / "items.json")
    assert {item["image_id"] for item in records["val"]} == {"frame4", "frame5"}
    assert {item["image_id"] for item in records["test"]} == {"frame6"}
    coco = read_json(report_path.parent / "instances_train.json")
    assert len(coco["annotations"]) == 8
    synthetic = next(item for item in coco["images"] if item["width"] == 256)
    box = next(item for item in coco["annotations"] if item["image_id"] == synthetic["id"])
    assert box["bbox"] == pytest.approx([76.8, 76.8, 102.4, 102.4])
    assert box["category_id"] == 2
    # A held-out copy invalidates the existing view without modifying the approved pool.
    held = assets[4][0]
    held.write_bytes(Path(row["source_image"]).read_bytes())
    more = rows[1]
    decisions = [decision, {**decision, **{key: more[key] for key in ("generated_name", "sha256", "review_token")}}]
    write_csv(review, decisions, list(decision))
    filtered = handoff(detector_paths, cfg, root, package, review, "filtered", detector_path, 42)
    filtered_report = read_json(filtered)
    assert filtered_report["review_counts"]["used"] == 2
    assert (filtered_report["eligible_translations"], filtered_report["excluded_translations"]) == (1, 1)
    assert handoff(detector_paths, cfg, root, package, review, "filtered", detector_path, 42) == filtered
    leakage = read_json(Path(filtered_report["exclusion_report"]))
    assert any(r["kind"] == "translation" and "derivative_of_contaminated_source" in r["reasons"]
               for r in leakage["excluded"])
    altered = [{**row, "source_image": str(assets[4][0]), "source_label": str(assets[4][1])}, *rows[1:]]
    write_json(package / "manifest.json", altered)
    with pytest.raises(ValueError, match="Unsafe"):
        make_synthetic_dataset(*export_args, partial=True)
    write_json(package / "manifest.json", [{**row, "geometry": {**row["geometry"],
              "original": [45, 90]}}, *rows[1:]])
    with pytest.raises(ValueError, match="Review token"):
        make_synthetic_dataset(*export_args, partial=True)
    write_json(package / "manifest.json", rows)
    (package / "fake" / row["generated_name"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Reviewed image has changed"):
        make_synthetic_dataset(*export_args, partial=True)


def test_ir_preparation_needs_human_approval_but_no_color(sprint):
    cfg, _, assets = sprint
    paths = cfg["paths"]
    with pytest.raises(FileNotFoundError, match="Approved camera crop rules"):
        prepare(cfg, style="ir")
    paths["crop_rules"].write_text(yaml.safe_dump({"layouts": {
        "site_train:90x45": dict(bottom_fraction=0, reviewer="Fixture", evidence="reviewed fixture")}}),
        encoding="utf-8")
    approvals = [dict(split=split, filename=assets[index][0].name, domain=domain, reviewer="Fixture",
                      annotations_complete="yes") for index, split, domain in
                 [(0, "train_day", "day"), (3, "train_night", "night_ir")]]
    write_csv(paths["illumination_review"], approvals, list(approvals[0]))
    prepare(cfg, style="ir")
    manifest = verify_prepared(paths["dataset"], required=("day", "night_ir"))
    assert {row["filename"] for row in manifest} == {"frame0.png", "frame3.png"}
    assert not (paths["dataset"] / "night_color").exists()


def test_cpu_application_upload_batch_preprocess_and_metadata(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from torchvision.transforms.functional import to_tensor

    model_file = tmp_path / "models/networks.py"
    model_file.parent.mkdir()
    model_file.write_text(
        "from torch import nn, tensor\n"
        "def get_norm_layer(norm_type): return None\n"
        "class ResnetGenerator(nn.Module):\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        super().__init__()\n"
        "        self.gain = nn.Parameter(tensor(1.0))\n"
        "    def forward(self, batch): return batch * self.gain\n",
        encoding="utf-8")
    checkpoint = tmp_path / "40_net_G_A.pth"
    torch.save({"module.gain": torch.tensor(.5)}, checkpoint)
    translator = NightTranslator(checkpoint, upstream=tmp_path, device="cpu")
    image = Image.fromarray(np.random.default_rng(42).integers(0, 256, (68, 100, 3), dtype=np.uint8))
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    stream.seek(0)
    generated, metadata = translator.translate(stream)
    expected_input = image.resize((256, 256), Image.Resampling.BICUBIC)
    expected = (((to_tensor(expected_input) - .5) / .5 * .5).permute(1, 2, 0).numpy() + 1) / 2 * 255
    assert np.array_equal(generated, expected.astype(np.uint8))
    assert all(np.array_equal(generated, batch) for batch in translator.translate_batch([image, image]))
    assert metadata["epoch"] == "40" and metadata["device"] == "cpu"
    assert metadata["sha256"] == v1.sha256(checkpoint)
    v2_model = NightTranslator(checkpoint, upstream=tmp_path, device="cpu", version="v2", size=128,
                               bottom_fraction=.1)
    assert v2_model.translate(image)[0].size == (128, 128)

    import json
    from scripts import gan_sprint

    monkeypatch.setattr(gan_sprint, "upstream_dir", lambda _: tmp_path)
    cfg = {"paths": {"v1_checkpoints": tmp_path}, "cycle_gan": {"commit": "fixture"}}
    source = tmp_path / "upload.png"
    image.save(source)
    gan_sprint.app_smoke(cfg, tmp_path, "cpu", source)
    first = json.loads(capsys.readouterr().out.splitlines()[-1])
    gan_sprint.app_smoke(cfg, tmp_path, "cpu", source)
    cached = json.loads(capsys.readouterr().out.splitlines()[-1])
    gan_sprint.app_smoke(cfg, tmp_path, "cpu", source, fresh=True)
    fresh = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert not first["cached"] and cached["cached"] and not fresh["cached"]
    assert first["image"] == cached["image"] != fresh["image"]
    assert first["output_sha256"] == fresh["output_sha256"]
    assert read_json(Path(fresh["image"]).parent / "verification.json") == {
        "input_sha256": v1.sha256(source), "checkpoint_sha256": v1.sha256(checkpoint),
        "output_sha256": v1.sha256(Path(fresh["image"])),
    }
    second_source = tmp_path / "other-upload.png"
    Image.new("RGB", (100, 68), (20, 95, 155)).save(second_source)
    gan_sprint.app_smoke(cfg, tmp_path, "cpu", second_source, fresh=True)
    second = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert not second["cached"] and second["input_sha256"] != fresh["input_sha256"]
    assert second["output_sha256"] != fresh["output_sha256"]


def test_matched_grid_checks_source_geometry_before_rendering(tmp_path):
    from scripts import gan_sprint

    left, right = tmp_path / "left", tmp_path / "right"
    for stage, geometry in ((left, [0, 0, 64, 32]), (right, [0, 0, 64, 31])):
        stage.mkdir()
        gan_sprint.write_json(stage / "sample_manifest.json", {
            "generated": [{"source_image": "day.jpg", "geometry": {"crop": geometry}}], "reference": [],
        })
    with pytest.raises(ValueError, match="different inventories or geometry"):
        gan_sprint.matched_grid(tmp_path / "grid", left / "metrics.json", right / "metrics.json")


def test_human_preservation_report_checks_image_hash_and_counts_failures(tmp_path):
    from gan_v2_quality import record_preservation

    inference = tmp_path / "inference"
    evaluation = tmp_path / "evaluation"
    generated = inference / "fake" / "scene.png"
    generated.parent.mkdir(parents=True)
    evaluation.mkdir()
    generated.write_bytes(b"render bytes")
    for stage in (inference, evaluation):
        write_json(stage / "_complete.json", {"signature": stage.name})
    write_json(evaluation / "sample_manifest.json", {"generated_root": str(inference),
               "generated": [{"generated_name": "scene.png"}]})
    decision = dict(generated_name="scene.png", sha256=v1.sha256(generated), animal_preserved="yes", boxes_align="no", reviewer="fixture")
    review = tmp_path / "decisions.csv"
    write_csv(evaluation / "visual_review.template.csv", [decision], tuple(decision))
    write_csv(review, [decision], tuple(decision))
    summary = record_preservation(evaluation, inference, review, tmp_path / "preservation")
    assert summary["reviewed"] == summary["animal_preserved"] == 1
    assert summary["both_pass"] == summary["boxes_aligned"] == 0
    generated.write_bytes(b"different render")
    with pytest.raises(ValueError, match="stale human preservation"):
        record_preservation(evaluation, inference, review, tmp_path / "stale")
