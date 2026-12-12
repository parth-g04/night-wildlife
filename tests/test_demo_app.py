"""Fixture tests for the demo and its published backend contracts."""
import io
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import yaml

from src import demo_inference
from src.demo_artifacts import (Paths, comparison_key, configured_paths, discover_detectors, metric_row,
                                per_class_metrics, read_evaluation, read_training_validation, selectable_runs, stamp)
from src.scene_generation.storage import checksum, publish, read_json, write_json
from test_scene_generation import pilot
from test_scene_generation_v2 import reviewed_v2


def png_bytes(size=(32, 18)):
    stream = io.BytesIO()
    Image.new("RGB", size, "#274335").save(stream, format="PNG")
    return stream.getvalue()


def test_upload_validation_orientation_and_distinct_identity(monkeypatch):
    with pytest.raises(ValueError, match="could not be decoded"):
        demo_inference.decode_upload(b"invalid data")
    stream = io.BytesIO()
    image = Image.new("RGB", (17, 24))
    exif = image.getexif()
    exif[274] = 6
    image.save(stream, format="JPEG", exif=exif)
    decoded = demo_inference.decode_upload(stream.getvalue())
    assert decoded.mode == "RGB" and decoded.size == (24, 17)
    assert demo_inference.input_id(stream.getvalue()) != demo_inference.input_id(png_bytes())
    monkeypatch.setattr(demo_inference, "MAX_PIXELS", 400)
    with pytest.raises(ValueError, match="megapixels"):
        demo_inference.decode_upload(png_bytes())
    monkeypatch.setattr(demo_inference, "MAX_BYTES", 5)
    with pytest.raises(ValueError, match="15 MB"):
        demo_inference.decode_upload(png_bytes())


@pytest.fixture
def published(tmp_path):
    root = tmp_path / "detector_experiments/v2"
    root.mkdir(parents=True)
    write_json(root / "_detector_run.json", {"pipeline": "detector_experiments", "schema": 1})
    names = {0: "antelope", 1: "elephant"}
    for profile, screened in (("pilot", True), ("smoke", True), ("full", False)):
        profile_root = root / "serengeti/D/seed_42" / profile
        prepared = profile_root / "prepared"
        composition = dict(dataset="serengeti", profile=profile, seed=42,
                           splits={"train": {"images": 50}, "val": {"images": 9}},
                           split_fingerprints={"train": "train-sha", "val": "val-sha"})
        if screened:
            composition["eligibility"] = {"excluded": 3}
        with publish(prepared, "data", recipe={"inputs": {"eligibility": "clean"} if screened else {}}) as stage:
            (stage / "dataset.yaml").write_text(yaml.safe_dump({"names": names}), encoding="utf-8")
            write_json(stage / "composition.json", composition)
            if screened:
                write_json(stage / "exclusions.json", {"held_out_fingerprints": {"serengeti": {"val": "example"}}})
        base_hash = checksum(prepared / "_complete.json")
        folder = profile_root / "yolov8m"
        training = folder / "training"
        with publish(training, "trained") as stage:
            (stage / "best.pt").write_bytes(b"fixture")
            write_json(stage / "composition.json", composition)
            write_json(stage / "history.json", [
                {"epoch": 1, "metrics/mAP50(B)": .6, "metrics/mAP50-95(B)": .48},
                {"epoch": 2, "metrics/mAP50(B)": .5, "metrics/mAP50-95(B)": .41},
            ])
            write_json(stage / "training.json", {"prepared_sha256": base_hash,
                       "checkpoint_sha256": checksum(stage / "best.pt"), "settings": {
                           "family": "yolo", "num_classes": len(names), "image_size": 640,
                           "max_detections": 100, "nms_iou": .7,
                       }})
        with publish(folder / "evaluate_validation", "evaluated", recipe={"inputs": {
            str(training): checksum(training / "_complete.json"), str(prepared): base_hash,
        }}) as stage:
            write_json(stage / "metrics.json", {"mode": "validation", "threshold_selected_on": "validation",
                       "operating_confidence": .3, "evaluation_inventory": "val-sha", "protocol": "COCO",
                       "validation_inventory": "val-sha", "annotation": "fixture boxes",
                       "metric_definition": {"iou": .5}, "subsets": {"all": {"status": "complete",
                       "images": 9, "objects": 5, "ap": {"mAP50": .45, "mAP50-95": None},
                       "operating": {"precision": .6, "recall": .5}}},
                       "composition": composition})
    absent = tmp_path / "missing"
    return Paths(tmp_path, (), absent, absent, "pilot", absent, absent)


def test_discovery_scopes_metrics_and_checkpoint_selection(published):
    runs, invalid = discover_detectors(published)
    assert invalid == 0 and len(runs) == 3
    pilot, = selectable_runs(runs, "pilot")
    smoke, = selectable_runs(runs, "smoke")
    assert pilot.classes == {0: "antelope", 1: "elephant"}
    assert not selectable_runs(runs, "full")
    assert selectable_runs(runs, "full", historical=True)[0].profile == "full"
    a = read_evaluation(pilot, pilot.evaluation_paths[0])
    b = read_evaluation(smoke, smoke.evaluation_paths[0])
    assert comparison_key(pilot, a) != comparison_key(smoke, b)
    assert comparison_key(pilot, a) != comparison_key(pilot, {**a, "evaluation_inventory": "different"})
    assert metric_row(a, "all")["mAP50"] == .45
    assert metric_row(a, "all")["mAP50–95"] is None
    assert metric_row(a, "night") is None
    item = {"ap": {"classes": {"elephant": {"AP50": .7, "AP50-95": .5}}},
            "operating": {"confusion_labels": ["elephant", "background"], "confusion": [[3, 1], [2, 0]]}}
    assert per_class_metrics(item) == [{"Species": "elephant", "AP50": .7, "AP50–95": .5,
                                        "Objects": 4, "Precision": .6, "Recall": .75}]
    pilot.checkpoint.unlink()
    refreshed, _ = discover_detectors(published)
    assert not selectable_runs(refreshed, "pilot")
    assert len(refreshed) == 3


def test_checkpoint_hash_and_class_map_before_prediction(published, monkeypatch):
    pytest.importorskip("torch")
    run = selectable_runs(discover_detectors(published)[0], "pilot")[0]
    monkeypatch.setattr(demo_inference, "load_prediction_model", lambda settings, checkpoint:
                        SimpleNamespace(names={0: "person", 1: "car"}))
    with pytest.raises(ValueError, match="Checkpoint classes"):
        demo_inference.load_detector(run, stamp(run.checkpoint))
    run.checkpoint.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Checksum changed"):
        demo_inference.load_detector(run, stamp(run.checkpoint))


def test_fresh_uploads_run_cpu_gan(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    models = tmp_path / "models"
    models.mkdir()
    (models / "networks.py").write_text(
        "from torch import nn, tensor\n"
        "def get_norm_layer(norm_type): return None\n"
        "class ResnetGenerator(nn.Module):\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        super().__init__()\n"
        "        self.gain = nn.Parameter(tensor(1.0))\n"
        "    def forward(self, image): return -image * self.gain\n", encoding="utf-8")
    checkpoint = tmp_path / "40_net_G_A.pth"
    torch.save({"gain": torch.tensor(.5)}, checkpoint)
    model = demo_inference.translator(SimpleNamespace(gan_checkpoint=checkpoint, cyclegan=tmp_path))
    a, metadata = demo_inference.translated(model, demo_inference.decode_upload(png_bytes()))
    other = demo_inference.png(Image.new("RGB", (22, 24), "#b54d23"))
    b, _ = demo_inference.translated(model, demo_inference.decode_upload(other))
    assert a != b and demo_inference.decode_upload(a).size == (256, 256)
    assert metadata["checkpoint"] == "40_net_G_A.pth" and metadata["device"] == "cpu"


def test_screened_scene_library_and_actual_download(reviewed_v2):
    config, output, *_ = reviewed_v2
    resource = demo_inference.load_scene(SimpleNamespace(scene_config=config, scene_run=output,
                                                         scene_profile="pilot"))
    gen, _, pairs = resource
    key = next(key for key, (assets, _) in pairs.items() if gen.backgrounds[key]["illumination"] == "ir"
               and any(asset["class"] == "antelope" for asset in assets))
    result = demo_inference.generate_scene(resource, key, ["antelope"], 15, [[.50, .73]])
    assert result["counts"] == {"antelope": 1}
    assert result["image"] != result["annotated"]
    assert json.loads(result["coco"])["annotations"][0]["area"] > 0
    assert result["metadata"]["screening"] in {"eligible_for_review", "closer_inspection"}
    assert result["yolo"].split()[0] == "0"


def test_zero_detection_keeps_photo_and_returns_real_empty_labels(published, monkeypatch):
    from threading import Lock

    run = selectable_runs(discover_detectors(published)[0], "pilot")[0]
    def empty(family, model, rows, settings):
        assert settings["score_floor"] == .35 and Path(rows[0]["prepared_image"]).is_file()
        return {"demo": []}, {"demo": 2.4}
    monkeypatch.setattr(demo_inference, "infer", empty)
    image = demo_inference.decode_upload(png_bytes())
    preview, labels, elapsed = demo_inference.detect(
        (object(), {"family": "yolo"}, Lock()), run, image, .35)
    assert demo_inference.decode_upload(preview).tobytes() == image.tobytes()
    assert labels == [] and elapsed == 2.4


def test_feasible_category_prefixes_use_distinct_sources():
    def asset(ident, category, source):
        return {"id": ident, "class": category, "source": {"dataset": "serengeti", "image_id": source,
                                                          "pixel_sha256": source}}
    assets = [asset("1", "antelope", "same"), asset("2", "jackal", "same"), asset("3", "jackal", "other")]
    assert demo_inference.category_options(assets, ["antelope"], 2) == ["jackal"]
    assert set(demo_inference.assignment(assets, ["antelope", "jackal"], 2)) == {"1", "3"}
    assert demo_inference.assignment(assets, ["antelope", "antelope"], 2) is None


def test_yolo_and_coco_download_visibility(tmp_path):
    Image.new("L", (100, 60), 0).save(tmp_path / "mask.png")
    with Image.open(tmp_path / "mask.png") as source:
        mask = source.copy()
    mask.paste(255, (10, 20, 30, 40))
    mask.save(tmp_path / "mask.png")
    scene = {"size": [100, 60], "instances": [
        {"category_id": 1, "bbox": [10, 20, 20, 20], "mask": "mask.png"}]}
    yolo, coco = demo_inference.scene_annotations(scene, {0: "antelope", 1: "elephant"}, tmp_path)
    cls, *coords = yolo.split()
    assert cls == "1" and list(map(float, coords)) == pytest.approx([.2, .5, .2, 1/3])
    ann, = json.loads(coco)["annotations"]
    assert ann["category_id"] == 2 and ann["bbox"] == [10, 20, 20, 20] and ann["area"] == 400
    assert sum(ann["segmentation"]["counts"][1::2]) == ann["area"]


def test_streamlit_sections_degrade_independently(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    for key in ("RESULTS", "SCENE_RUN", "GAN_CHECKPOINT"):
        monkeypatch.setenv(f"NIGHTWILDLIFE_{key}", str(tmp_path / "missing"))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
    assert not app.exception
    for page, message in [
        ("Day-to-night translation", "epoch-40 checkpoint"),
        ("Controlled scenes", "asset library is pending"),
        ("Wildlife detection", "No published compatible pilot checkpoints"),
        ("Research results", "No verified detector metrics"),
    ]:
        app.radio(key="workspace").set_value(page).run()
        assert not app.exception
        assert any(message in info.value for info in app.info)


def test_streamlit_shows_published_cohort(published, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("NIGHTWILDLIFE_RESULTS", str(published.results))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
    app.radio(key="workspace").set_value("Research results").run()
    assert not app.exception
    rows = app.dataframe[0].value.to_dict("records")
    assert rows[0]["Detector"] == "yolov8m" and rows[0]["mAP50"] == pytest.approx(.45)
    assert any(row["Experiment"] == "C_V1" and row["Status"] == "Pending in this cohort" for row in rows)


def test_dgx_pilot_defaults_and_training_histories(published, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    yolo = selectable_runs(discover_detectors(published)[0], "pilot")[0]
    composition = read_json(yolo.folder / "training/composition.json")
    for detector, family, metrics in [
        ("fasterrcnn_r50_fpn", "fasterrcnn", {"val_mAP50": .32, "val_mAP50-95": .16}),
        ("rtdetr_l", "rtdetr", {"metrics/mAP50(B)": .22, "metrics/mAP50-95(B)": .11}),
    ]:
        folder = yolo.folder.parent / detector
        native = folder / "work/native_001/weights"
        native.mkdir(parents=True)
        (native / "best.pt").write_bytes(b"duplicate fixture")
        with publish(folder / "training", "trained") as stage:
            (stage / "best.pt").write_bytes(b"fixture")
            write_json(stage / "composition.json", composition)
            write_json(stage / "history.json", [{"epoch": 8, **metrics}])
            info = read_json(yolo.folder / "training/training.json")
            info["settings"]["family"] = family
            write_json(stage / "training.json", info)
    runs = selectable_runs(discover_detectors(published)[0], "pilot")
    assert [run.detector for run in runs] == ["yolov8m", "fasterrcnn_r50_fpn", "rtdetr_l"]
    assert all(run.checkpoint.parent.name == "training" for run in runs)
    assert read_training_validation(runs[0])["Epoch"] == 2
    assert read_training_validation(runs[0])["mAP50"] == pytest.approx(.5)
    assert read_training_validation(runs[1])["mAP50"] == pytest.approx(.32)
    assert read_training_validation(runs[2])["mAP50–95"] == pytest.approx(.11)
    monkeypatch.setenv("NIGHTWILDLIFE_RESULTS", str(published.results))
    monkeypatch.delenv("NIGHTWILDLIFE_SCENE_RUN", raising=False)
    assert configured_paths().scene_run == published.results / "scene_generation/pilot_cross_v2_anatomy_review"
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20).run()
    app.radio(key="workspace").set_value("Wildlife detection").run()
    assert not app.exception
    assert app.selectbox[0].value == "yolov8m"
    assert app.selectbox[1].value == yolo.key
    assert set(app.selectbox[0].options) == {run.detector for run in runs}
    app.radio(key="workspace").set_value("Research results").run()
    assert not app.exception
    standalone = app.dataframe[0].value
    assert set(standalone["Detector"].dropna()) == {"yolov8m"}
    training = next(table.value for table in app.dataframe if "Trainer evaluator" in table.value.columns)
    assert set(training["Detector"]) == {run.detector for run in runs}
    assert set(training["Validation fingerprint"]) == {"val-sha"}


def test_quality_exports_keep_frame_shape_and_checkpoint_provenance():
    import json

    square = png_bytes((32, 32))
    restored = demo_inference.aspect_restored(square, (41, 19))
    with Image.open(io.BytesIO(restored)) as preview:
        assert preview.size == (41, 19)
    run = SimpleNamespace(checkpoint_hash="fixture", experiment="G", detector="yolov8m")
    export = json.loads(demo_inference.detection_document(run, (41, 19), .3, []))
    assert export["checkpoint_sha256"] == "fixture" and export["size"] == [41, 19]
    assert export["detections"] == []
