"""Fixture checks for detector data integrity, shared metrics and resumability."""
import builtins
from pathlib import Path

from PIL import Image
import pytest
import yaml

from src.detector_experiments import __main__ as runner
from src.detector_experiments.adapters import faster_model, faster_target
from src.detector_experiments.metrics import ap_summary, detection, evaluator, operating_metrics, validation_threshold
from src.detector_experiments.registry import (approved_reviewed, source_lookup, training_eligibility,
                                               validate_shift, validate_stress)
from src.detector_experiments.sampling import sample_experiment
from src.scene_generation.storage import checksum, digest, read_json, write_csv, write_json
from src.scene_generation.library import yolo_xyxy

from test_scene_generation import pilot


def row(key, split="train", cls=0, *, kind="real", source=None):
    return {"id": key, "dataset": "serengeti", "image_id": key,
            "split": split, "boxes": [] if cls is None else [[cls, .5, .5, .4, .4]],
            "size": [100, 80], "kind": kind, "source_keys": source or [f"serengeti/{key}"],
            "pixel_sha256": key, "phash": int(digest(key)[:16], 16),
            "period": "night", "illumination": "ir"}


def test_train_only_exclusion_preserves_holdout_and_propagates_external_sources():
    held_val = {**row("val", "val"), "location": "val", "phash": 0, "pixel_sha256": "same"}
    held_test = {**row("test", "test"), "dataset": "iwildcam", "location": "test", "phash": 123}
    held = [held_val, held_test]
    exact = {**row("exact"), "location": "train", "pixel_sha256": "same"}
    background = {**row("bg"), "dataset": "iwildcam", "location": "train", "phash": 122}
    clean = {**row("clean"), "location": "train"}
    derived = {**row("derived", kind="translation"), "source_ids": [exact["id"]]}
    scene = {**row("scene", kind="scenes"), "source_ids": [background["id"]]}
    other = {**row("other", kind="scenes"), "source_ids": [clean["id"]]}
    lookup = source_lookup([exact, background, clean])
    args = ([clean, exact], [scene, other, derived], lookup, held, 1, {0: "antelope"})
    real, synthetic, report = training_eligibility(*args)
    assert [r["id"] for r in real] == ["clean"]
    assert [r["id"] for r in synthetic] == ["other"]
    assert {r["id"]: r["matched_held_out_ids"] for r in report["excluded"]} == {
        "exact": ["val"], "derived": ["val"], "scene": ["test"]}
    assert report == training_eligibility(args[0][::-1], args[1][::-1], *args[2:])[2]
    assert held == [held_val, held_test]
    validate_shift(real + synthetic, held, 1)
    with pytest.raises(ValueError, match="decoded-image overlap"):
        validate_shift(real + [exact], held, 1)


def test_shared_metrics_against_known_predictions():
    classes = {0: "antelope", 1: "elephant"}
    one, two, empty = row("one", "val"), row("two", "val", 1), row("empty", "val", None)
    images = [one, two, empty]
    boxes = [(30, 24, 70, 56), (30, 24, 70, 56), (0, 0, 8, 8)]
    preds = {"one": [detection(boxes[0], 1, .9, one, offset=1)],
             "two": [detection(boxes[1], 0, .7, two)],
             "empty": [detection(boxes[2], 0, .6, empty)]}
    actual = operating_metrics(images, preds, classes, .5, .5, 100)
    assert actual["precision"] == pytest.approx(1 / 3)
    assert actual["recall"] == .5 and actual["f1"] == pytest.approx(.4)
    assert actual["matched_iou"] == 1
    assert actual["count_mae"] == pytest.approx(1 / 3)
    assert actual["confusion"] == [[1, 0, 0], [1, 0, 0], [1, 0, 0]]
    threshold = validation_threshold(images, preds, classes, {
        "validation_thresholds": [.5, .8, .95], "match_iou": .5, "max_detections": 100})
    assert threshold == .8
    preds["two"] = [detection(boxes[1], 1, .8, two)]
    assert detection((-4, -2, 8, 4), 1, .5, empty, offset=1)["bbox_xyxy"] == [0, 0, 8, 4]
    assert detection((200, 200, 300, 300), 1, .5, empty, offset=1) is None


def test_actual_coco_empty_and_perfect_cases():
    pytest.importorskip("pycocotools.coco")
    images = [row("one", "val"), row("two", "val", None)]
    classes = {0: "antelope", 1: "elephant"}
    correct = detection([30, 24, 70, 56], 0, .9, images[0])
    background = detection([20, 20, 40, 40], 0, .2, images[1])
    result = ap_summary(images, {"one": [correct], "two": [background]}, classes, 100)
    assert result["mAP50"] == pytest.approx(1)
    assert result["mAP50-95"] == pytest.approx(1)
    assert result["classes"]["elephant"]["AP50"] is None
    missing = ap_summary(images, {}, classes, 100)
    assert missing["classes"]["antelope"]["AP50-95"] == 0
    no_targets = ap_summary(images[1:], {}, classes, 100)
    assert no_targets["mAP50"] is None


def test_faster_class_conversion_and_offline_architecture():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    target = faster_target(row("positive", cls=1))
    assert target["labels"].tolist() == [2]
    assert target["boxes"].tolist()[0] == pytest.approx([30, 24, 70, 56])
    negative = faster_target(row("empty", cls=None))
    assert tuple(negative["boxes"].shape) == (0, 4)
    assert tuple(negative["labels"].shape) == (0,)
    model = faster_model({"image_size": 64, "max_detections": 10, "score_floor": .001, "nms_iou": .7}, 2)
    assert model.roi_heads.box_predictor.cls_score.out_features == 3
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with torch.inference_mode():
            predicted = model.eval()([torch.ones((3, 64, 64))])[0]
        assert predicted["boxes"].shape[-1] == 4
        assert all(label in {1, 2} for label in predicted["labels"].tolist())
    finally:
        torch.set_num_threads(previous)


def test_synthetic_registration_rechecks_approvals_and_bytes(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    image, label = images / "refined.png", labels / "refined.txt"
    Image.new("RGB", (100, 80)).save(image)
    label.write_text("0 .5 .5 .4 .4\n", encoding="utf-8")
    parent = {**row("source"), "location": "site", "source_sha256": "src", "label_sha256": "label"}
    spec = {"classes": {0: "antelope"}, "provenance": "fixture"}
    item = {"id": "refined", "split": "train", "illumination": "ir", "sources": [parent]}
    write_json(tmp_path / "manifest.json", {"dataset": "serengeti", "class_names": {0: "antelope"}, "items": [item]})
    fields = ("id", "checksum", "decision", "reviewer")
    token = digest(["serengeti", item, checksum(image), checksum(label)])
    review = dict(zip(fields, ("refined", token, "pending", "fixture")))
    write_csv(tmp_path / "review.csv", [review], fields)
    with pytest.raises(ValueError, match="Unresolved"):
        approved_reviewed("serengeti", spec, tmp_path, source_lookup([parent]))
    review["decision"] = "accept"
    write_csv(tmp_path / "review.csv", [review], fields)
    assert approved_reviewed("serengeti", spec, tmp_path, source_lookup([parent]))[0]["kind"] == "reviewed"
    with pytest.raises(ValueError, match="incompatible"):
        approved_reviewed("iwildcam", spec, tmp_path, source_lookup([parent]))
    held = {**parent, "split": "test"}
    with pytest.raises(ValueError, match="outside"):
        approved_reviewed("serengeti", spec, tmp_path, source_lookup([held]))
    label.write_text("0 .5 .5 .5 .5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        approved_reviewed("serengeti", spec, tmp_path, source_lookup([parent]))


def test_matched_sampling_replacement_and_stress_source_separation():
    real = [row(f"real{i}", cls=i % 2) for i in range(10)] + [row("val", "val"), row("test", "test")]
    synthetic = [row(f"synth{i}", cls=None if i == 0 else i % 2, kind="scenes") for i in range(8)]
    config = {"sampling": {"pilot_synthetic": 8, "synthetic_quotas": {
        "matched": {"count": 4, "negative_fraction": .25}}}}
    arm = {"real": ["night"], "synthetic": "copy_paste", "quota": "matched"}
    picked = sample_experiment(config, arm, real, synthetic, 18, "full")
    assert picked == sample_experiment(config, arm, real, synthetic, 18, "full")
    replacement = sample_experiment(config, {**arm, "mode": "replacement"}, real, synthetic, 18, "full")
    assert len(picked["train"]) == 14 and len(replacement["train"]) == 10
    assert sum(not item["boxes"] for item in picked["train"]) == 1
    assert [record["id"] for record in picked["val"]] == ["val"]
    validate_stress(picked["train"], [row("stress", kind="scenes")], distance=0)
    contaminated = row("stress", source=picked["train"][0]["source_keys"], kind="scenes")
    with pytest.raises(ValueError, match="blocked"):
        validate_stress(picked["train"], [contaminated], distance=0)
    with pytest.raises(ValueError, match="held-out"):
        validate_shift([row("new", source=["serengeti/val"])], picked["val"], 0)


def test_missing_optional_ap_dependency(monkeypatch):
    original = builtins.__import__

    def without_coco(name, *args, **kwargs):
        if name.startswith("pycocotools"):
            raise ImportError("fixture")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_coco)
    with pytest.raises(RuntimeError, match="optional pycocotools"):
        evaluator()


def test_detector_fixture_cli_prepares_recovers_and_guards_outputs(pilot, monkeypatch):
    scene, _ = pilot
    cfg = yaml.safe_load(Path("configs/detector_experiments.yaml").read_text())
    output = scene.parent / "detectors_v1"
    cfg.update(output=str(output), scene_config=str(scene), link_mode="copy")
    cfg["experiments"]["A"]["real"] = ["night"]
    cfg["training"]["min_disk_gib"] = 0
    cfg["training"]["min_ram_gib"] = 0
    config = scene.parent / "detector.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    args = ["--config", str(config), "--profile", "smoke", "--device", "cpu", "--scratch"]
    assert runner.main([*args, "prepare"]) == 0
    prepared = output / "serengeti/A/seed_42/smoke/prepared"
    composition = read_json(prepared / "composition.json")
    assert [composition["splits"][split]["images"] for split in ("train", "val", "test")] == [6, 1, 1]
    assert runner.main([*args, "prepare"]) == 0
    original = checksum(prepared / "_complete.json")
    for detector in ("rtdetr_l", "fasterrcnn_r50_fpn"):
        assert runner.main([*args, "--detector", detector, "prepare"]) == 0
        assert checksum(prepared / "_complete.json") == original
    monkeypatch.setattr(runner, "dependencies", lambda family: {"fixture": "1"})

    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(runner, "train", interrupted)
    assert runner.main([*args, "smoke"]) == 130
    assert runner.main([*args, "smoke"]) == 1

    def completed(settings, data, classes, work, initial, resume):
        assert settings["epochs"] == 2 and initial is None and resume
        path = work / "fixture.pt"
        path.write_bytes(b"fixture")
        return path, path, [{"epoch": 1, "train_loss": 1.}, {"epoch": 2, "train_loss": .5}]

    monkeypatch.setattr(runner, "train", completed)
    assert runner.main([*args, "--resume", "smoke", "compare"]) == 0
    assert runner.main([*args, "smoke"]) == 0
    try:
        evaluator()
    except RuntimeError:
        pass
    else:
        def fixture_predictions(family, model, rows, settings):
            return ({row["id"]: [detection(yolo_xyxy(box, row["size"]), box[0], .9, row)
                                 for box in row["boxes"]] for row in rows},
                    {row["id"]: 1. for row in rows})

        monkeypatch.setattr(runner, "load_prediction_model", lambda *args: None)
        monkeypatch.setattr(runner, "infer", fixture_predictions)
        assert runner.main([*args, "evaluate", "report"]) == 0
        assert runner.main([*args, "--final-test", "evaluate"]) == 0
        metrics = read_json(prepared.parent / "yolov8m/evaluate_test/metrics.json")
        assert metrics["threshold_selected_on"] == "validation"
        assert metrics["subsets"]["all"]["ap"]["mAP50"] == pytest.approx(1.)
        assert len(list((output / "reports").glob("*/index.md"))) == 1
    records = read_json(prepared / "items.json")
    held_image = Path(records["val"][0]["image"])
    held_image.write_bytes(Path(records["train"][0]["image"]).read_bytes())
    assert runner.main([*args, "prepare"]) == 1
    clean_root = output.parent / "clean_detectors"
    assert runner.main([*args, "--output", str(clean_root), "prepare"]) == 0
    clean = read_json(clean_root / "serengeti/A/seed_42/smoke/prepared/items.json")
    for split in ("val", "test"):
        assert [r["id"] for r in clean[split]] == [r["id"] for r in records[split]]
    assert records["train"][0]["id"] not in {row["id"] for row in clean["train"]}
    labels = next((prepared / "labels" / "train").glob("*.txt"))
    labels.write_text("changed", encoding="utf-8")
    assert runner.main([*args, "smoke"]) == 1
    config.write_text(yaml.safe_dump({**cfg, "link_mode": "symlink"}), encoding="utf-8")
    assert runner.main([*args, "prepare"]) == 1
