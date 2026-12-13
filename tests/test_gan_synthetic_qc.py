"""Post-training checks on small deterministic fixtures, without GPU dependencies."""

import numpy as np
from PIL import Image
import pytest

from scripts import gan_synthetic_qc as cli
from gan_synthetic_qc import agreement, check_package, photometric_structure, read_export_quality
from gan_geometry import bottom_crop, write_boxes
from src.scene_generation.storage import checksum, digest, read_json, write_json


def colors():
    choices = np.random.default_rng(1).integers(0, 2, (32, 32)).repeat(3, axis=0).repeat(3, axis=1)
    night = np.array([(12, 20, 6), (95, 65, 30)], dtype=np.uint8)[choices]
    day = night.astype(np.int16)*2+35
    return Image.fromarray(day.astype(np.uint8)), Image.fromarray(night)


def test_no_detection_agreement_for_missed_wrong_class_shifted_or_extra_animals():
    def det(cls, box):
        return dict(class_id=cls, bbox_xyxy=box)

    truth = [(0, [0, 0, 15, 15]), (1, [20, 20, 40, 40])]
    correct = [det(cls, box) for cls, box in truth]
    assert agreement(truth, correct, correct)["passed"]
    assert not agreement(truth, correct, correct[:1])["passed"]
    assert not agreement(truth, correct, [correct[0], det(2, truth[1][1])])["passed"]
    assert not agreement(truth, correct, [correct[0], det(1, [30, 30, 50, 50])])["passed"]
    assert not agreement(truth, correct, correct+[det(2, [10, 10, 30, 30])])["passed"]


def test_photometry_structure_and_severe_artifacts():
    source, night = colors()
    truth = [(0, [24, 24, 65, 65])]
    assert photometric_structure(source, night, truth, "color")["reasons"] == []
    assert "target_illumination_unconfirmed" in photometric_structure(source, source, truth, "color")["reasons"]
    white = Image.new("RGB", source.size, "white")
    assert "severe_exposure_or_flat_output" in photometric_structure(source, white, truth, "color")["reasons"]
    stripes = np.indices((96, 96))[0]//8 % 2
    grid = Image.fromarray(np.array([(10, 10, 10), (200, 200, 200)], dtype=np.uint8)[stripes])
    assert "periodic_grid_edges" in photometric_structure(source, grid, truth, "color")["reasons"]


def test_quality_receipts_are_bound_to_exact_training_package_and_fail_closed(tmp_path, monkeypatch):
    package = tmp_path / "package"
    for folder in ("fake", "real", "labels"):
        (package / folder).mkdir(parents=True, exist_ok=True)
    real, fake = colors()
    original = tmp_path / "original.png"
    original_label = tmp_path / "original.txt"
    generated = package / "fake" / "test.png"
    real.save(original)
    real.save(package / "real" / "test.png")
    fake.save(generated)
    boxes = [(0, .5, .5, .4, .4)]
    write_boxes(original_label, boxes)
    write_boxes(package / "labels" / "test.txt", boxes)
    item = dict(split="train_day", filename=original.name, source_image=str(original), source_label=str(original_label),
                generated_name=generated.name, input_image="real/test.png", input_label="labels/test.txt",
                geometry=bottom_crop(real.size, 0).as_dict(), sha256=checksum(generated),
                label_sha256=checksum(package / "labels" / "test.txt"), cohort="automatically_screened", parent_checkpoint_sha256="g")
    item["review_token"] = digest(item)
    lineage = dict(scope="train_translation", verification_level="human_audited_input_cohort", checkpoint_sha256="g",
                   source_inventory={("train_day", original.name): dict(image=str(original), label=str(original_label),
                   image_sha256=checksum(original), label_sha256=checksum(original_label))})
    manifest = package / "manifest.json"
    write_json(manifest, [item])
    diagnostic = tmp_path / "no_detector"
    check_package(package, diagnostic, "color", lineage)
    assert read_json(diagnostic / "results.json")[0]["reasons"] == ["independent_detector_unavailable"]
    with pytest.raises(ValueError, match="diagnostic-only"):
        read_export_quality(diagnostic, package / "fake", manifest)

    import gan_synthetic_qc as qc

    def fake_detector(root, folder, rows):
        prediction = dict(class_id=0, bbox_xyxy=[29, 29, 67, 67])
        return {row["id"]: [prediction] for row in rows}, {"validated": True}

    monkeypatch.setattr(qc, "detector_predictions", fake_detector)
    receipt = tmp_path / "auto_qc"
    check_package(package, receipt, "color", lineage, (None, None))
    assert read_json(receipt / "results.json")[0]["human_verified"] is False
    _, approved = read_export_quality(receipt, package / "fake", manifest)
    assert approved == {generated.name: (checksum(generated), item["review_token"])}
    write_json(manifest, [{**item, "changed": True}])
    with pytest.raises(ValueError, match="does not match"):
        read_export_quality(receipt, package / "fake", manifest)
