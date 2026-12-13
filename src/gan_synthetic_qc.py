"""Read-only checks and a fail-closed receipt for reviewed GAN translations."""

from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from gan_geometry import Geometry, images_in, read_boxes
from gan_v2_data import CLASSES
from src.demo_artifacts import published_document, read_detector_run, read_evaluation, safe_file
from src.detector_experiments import adapters
from src.detector_experiments.metrics import iou
from src.gan_illumination import illumination_metrics
from src.scene_generation.library import yolo_xyxy
from src.scene_generation.storage import assert_file, checksum, digest, publish, read_json, stage_input, write_csv, write_json

QC_PROTOCOL = "gan_synthetic_quality_v1"
POLICY = dict(min_edge_correlation=.30, min_box_edge_correlation=.25, min_box_side=7, min_iou=.50,
              min_contrast=7., max_black_or_white_fraction=.75, grid_periods=[8, 16],
              max_grid_ratio=2.5, grid_source_margin=.75, min_grid_edge=12.)


def crop_gray(gray, box):
    x1, y1, x2, y2 = box
    return gray[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))]


def edges(gray):
    height, width = gray.shape
    y, x = np.gradient(gray)
    return np.hypot(x[1:height-1, 1:width-1], y[1:height-1, 1:width-1])


def edge_similarity(left, right):
    if min(left.shape) < POLICY["min_box_side"]:
        return None
    a, b = edges(left).ravel(), edges(right).ravel()
    a, b = a-a.mean(), b-b.mean()
    total = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(np.dot(a, b)/total, -1., 1.)) if total > 1e-6 else None


def grid_measure(gray, period, axis):
    edge = np.abs(np.diff(gray, axis=axis)).mean(axis=1-axis)
    phases = np.array([edge[index::period].mean() for index in range(period) if edge[index::period].size])
    return float(phases.max()/max(phases.mean(), 1e-6)), float(phases.max())


def photometric_structure(source, generated, truth, style):
    from gan_v2_screening import classify

    a, b = (np.asarray(image.convert("L"), dtype=np.float32) for image in (source, generated))
    frame_score = edge_similarity(a, b)
    boxes = [edge_similarity(crop_gray(a, t[1]), crop_gray(b, t[1])) for t in truth]
    photo = illumination_metrics(np.asarray(generated), rgb=True)
    night_style = classify("train_night", photo)
    ratios = []
    for period in POLICY["grid_periods"]:
        for axis in (0, 1):
            ratio, peak = grid_measure(b, period, axis)
            original_ratio, _ = grid_measure(a, period, axis)
            ratios.append(dict(period=period, axis=axis, original_ratio=original_ratio, generated_ratio=ratio, peak=peak))
    artifacts = []
    if b.std() < POLICY["min_contrast"] or max(float((b <= 3).mean()), float((b >= 252).mean())) >= POLICY["max_black_or_white_fraction"]:
        artifacts.append("severe_exposure_or_flat_output")
    if any(row["generated_ratio"] >= max(POLICY["max_grid_ratio"], row["original_ratio"]+POLICY["grid_source_margin"])
           and row["peak"] >= POLICY["min_grid_edge"] for row in ratios):
        artifacts.append("periodic_grid_edges")
    reasons = list(artifacts)
    if night_style != f"night_{style}":
        reasons.append("target_illumination_unconfirmed")
    if frame_score is None or frame_score < POLICY["min_edge_correlation"]:
        reasons.append("weak_frame_structure")
    if not boxes or any(score is None or score < POLICY["min_box_edge_correlation"] for score in boxes):
        reasons.append("weak_or_unmeasurable_animal_structure")
    return dict(frame_edge_correlation=frame_score, box_edge_correlation=boxes, generated_illumination=night_style,
                illumination_features=photo, grid=ratios, reasons=reasons)


def agreement(truth, source, generated):
    def match(detections):
        used = set()
        result = []
        for cls, box in truth:
            options = [(iou(box, det["bbox_xyxy"]), index) for index, det in enumerate(detections)
                       if index not in used and det["class_id"] == cls]
            score, index = max(options, default=(0., -1))
            result.append(detections[index]["bbox_xyxy"] if score >= POLICY["min_iou"] else None)
            if result[-1] is not None:
                used.add(index)
        return result, len(detections)-len(used)

    left, extra_source = match(source)
    right, extra_generated = match(generated)
    pair_ious = [iou(a, b) if a is not None and b is not None else None for a, b in zip(left, right)]
    passed = bool(truth) and not extra_source and not extra_generated and all(
        score is not None and score >= POLICY["min_iou"] for score in pair_ious)
    return dict(passed=passed, expected=len(truth), matched_source=sum(a is not None for a in left),
                matched_generated=sum(b is not None for b in right), extra_source=extra_source,
                extra_generated=extra_generated, pair_ious=pair_ious)


def detector_predictions(root, folder, rows):
    run = read_detector_run(root, folder)
    validation = folder / "evaluate_validation"
    record = read_evaluation(run, validation)
    training = folder / "training"
    manifest = read_json(training / "_complete.json")
    counts = published_document(training, "composition.json", manifest)["splits"]["train"]
    if (run.dataset != "serengeti" or run.isolation != "Leakage-screened" or run.checkpoint is None
            or tuple(run.classes[i] for i in range(len(run.classes))) != CLASSES
            or counts["kind"].get("real", 0) != counts["images"] or counts["images"] < 1
            or any(record["subsets"].get(domain, {}).get("status") != "complete" for domain in ("day", "night"))):
        raise ValueError("QC detector needs a real-only leakage-screened Serengeti model and complete day/night standalone validation")
    assert_file(run.checkpoint, run.checkpoint_hash)
    threshold = float(record["operating_confidence"])
    if not 0 < threshold <= 1:
        raise ValueError("QC detector needs a positive validation-selected operating threshold")
    settings = {**run.settings, "device": "cpu", "warmup_images": 0, "score_floor": threshold}
    model = adapters.load_prediction_model(settings, run.checkpoint)
    predictions, _ = adapters.infer(settings["family"], model, rows, settings)
    assert_file(run.checkpoint, run.checkpoint_hash)
    return predictions, dict(folder=str(folder), checkpoint_sha256=run.checkpoint_hash, training_sha256=run.training_hash,
                             validation_sha256=checksum(validation / "_complete.json"), operating_confidence=threshold,
                             family=settings["family"], independence="real_only_training_no_gan_images", validated=True)


def check_package(package, output, style, lineage, detector=None):
    manifest = package / "manifest.json"
    frozen = checksum(manifest)
    items = read_json(manifest)
    if not items or set(row["split"] for row in items) != {"train_day" if lineage["scope"] == "train_translation" else "val_day"}:
        raise ValueError("QC expects one nonempty training or validation translation cohort")
    if len({row["generated_name"] for row in items}) != len(items) or {row["generated_name"] for row in items} != {
            path.name for path in images_in(package / "fake")}:
        raise ValueError("Generated package membership differs from its manifest")
    rows, reports = [], []
    for index, item in enumerate(items):
        original = path_from_item(item, "source_image", "source_sha256", lineage)
        original_label = path_from_item(item, "source_label", "source_label_sha256", lineage)
        prepared = safe_file(package, item["input_image"])
        image = safe_file(package / "fake", item["generated_name"])
        label = safe_file(package, item["input_label"])
        if lineage["scope"] == "train_translation":
            if item.get("cohort") != "automatically_screened" or item.get("parent_checkpoint_sha256") != lineage["checkpoint_sha256"]:
                raise ValueError("Translation row has the wrong synthesis lineage")
            if digest({key: value for key, value in item.items() if key != "review_token"}) != item["review_token"]:
                raise ValueError("Translation review token changed")
            assert_file(image, item["sha256"])
            assert_file(label, item["label_sha256"])
        geometry = Geometry(**item["geometry"])
        boxes = read_boxes(label, len(CLASSES))
        projected = [geometry.box(box)[0] for box in read_boxes(original_label, len(CLASSES))]
        if (not boxes or len(projected) != len(boxes) or any(a is None or max(abs(x-y) for x, y in zip(a, b)) > 1e-9
                                                           for a, b in zip(projected, boxes))):
            raise ValueError("Translation label projection differs from the source geometry")
        with Image.open(original) as decoded, Image.open(image) as fake, Image.open(prepared) as real:
            source = geometry.apply(decoded.convert("RGB"), Image.Resampling.BICUBIC)
            generated = fake.convert("RGB")
            if generated.size != source.size or real.size != source.size:
                raise ValueError(f"GAN output or paired input geometry changed: {image}")
            # The published real image is a uint8 tensor round-trip. Match against the exact source crop.
            if np.abs(np.asarray(source, dtype=np.int16)-np.asarray(real.convert("RGB"), dtype=np.int16)).max() > 1:
                raise ValueError(f"Paired GAN input differs from the source crop: {prepared}")
            truth = [(box[0], yolo_xyxy(box, source.size)) for box in boxes]
            measures = photometric_structure(source, generated, truth, style)
        rows.extend(dict(id=f"{index}_{side}", prepared_image=str(path), size=list(geometry.output), split=item["split"])
                    for side, path in (("source", prepared), ("generated", image)))
        reports.append(dict(generated_name=item["generated_name"], generated_sha256=checksum(image),
                            prepared_sha256=checksum(prepared), review_token=item.get("review_token"),
                            source_image=str(original), paired_input=str(prepared), generated_image=str(image), truth=truth, **measures))
    predictions, detector_receipt = detector_predictions(*detector, rows) if detector else ({}, None)
    for index, row in enumerate(reports):
        if detector_receipt:
            row["detector_agreement"] = agreement(row["truth"], predictions[f"{index}_source"], predictions[f"{index}_generated"])
            if not row["detector_agreement"]["passed"]:
                row["reasons"].append("independent_detector_disagreement")
        else:
            row["reasons"].append("independent_detector_unavailable")
        if lineage["scope"] != "train_translation":
            row["reasons"].append("validation_diagnostics_only")
        row["status"] = "withheld" if row["reasons"] else "automatically_screened_candidate"
        row["human_verified"] = False
        assert_file(package / "fake" / row["generated_name"], row["generated_sha256"])
        assert_file(rows[2*index]["prepared_image"], row["prepared_sha256"])
    assert_file(manifest, frozen)
    info = dict(protocol=QC_PROTOCOL, lineage={key: value for key, value in lineage.items() if key != "source_inventory"},
                style=style, manifest_sha256=frozen, translated_directory=str(package / "fake"), detector=detector_receipt,
                policy=POLICY, status_counts=dict(Counter(row["status"] for row in reports)),
                reason_counts=dict(Counter(reason for row in reports for reason in row["reasons"])),
                human_verification_required=True, detector_predictions=bool(detector_receipt))
    with publish(output, digest([info, reports])) as stage:
        write_json(stage / "summary.json", info)
        write_json(stage / "results.json", reports)
        write_json(stage / "predictions.json", predictions)
        fields = ("generated_name", "generated_sha256", "status", "human_verified", "generated_illumination", "reasons")
        write_csv(stage / "results.csv", ({key: row[key] for key in fields} for row in reports), fields)
    return info


def path_from_item(item, field, hash_field, lineage):
    path = Path(item[field])
    source = lineage["source_inventory"][(item["split"], item["filename"])]
    if str(path) != source[field.removeprefix("source_")]:
        raise ValueError("Translation inputs do not match the screened source inventory")
    expected = source["image_sha256" if field == "source_image" else "label_sha256"]
    assert_file(path, expected)
    if hash_field in item and item[hash_field] != expected:
        raise ValueError("Translation source hash is inconsistent")
    return path


def read_export_quality(receipt, translated, manifest):
    token = stage_input(receipt)
    info = read_json(receipt / "summary.json")
    if (info["protocol"] != QC_PROTOCOL or info["lineage"]["scope"] != "train_translation"
            or info["lineage"]["verification_level"] != "human_audited_input_cohort"
            or not info["detector"] or not info["detector"]["validated"] or not info["human_verification_required"]
            or info["translated_directory"] != str(translated) or info["manifest_sha256"] != checksum(manifest)):
        raise ValueError("QC receipt is diagnostic-only or does not match the published translation package")
    approved = {}
    for row in read_json(receipt / "results.json"):
        if (row["status"] == "automatically_screened_candidate" and not row["reasons"] and not row["human_verified"]
                and row["detector_agreement"]["passed"]):
            approved[row["generated_name"]] = (row["generated_sha256"], row["review_token"])
    return token, approved
