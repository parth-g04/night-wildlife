"""COCO-compatible AP and shared validation-selected operating metrics."""
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import math

import numpy as np

from ..scene_generation.library import yolo_xyxy


def evaluator():
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise RuntimeError("Detection AP requires the optional pycocotools package; see the DGX runbook") from exc
    return COCO, COCOeval


def detection(box, label, score, row, offset=0):
    """Convert backend xyxy predictions to native class IDs and source pixels."""
    values = [float(value) for value in box]
    if len(values) != 4 or not all(math.isfinite(value) for value in values) or not 0 <= float(score) <= 1:
        raise ValueError("Invalid detector confidence or geometry")
    width, height = row["size"]
    x1, y1, x2, y2 = (min(limit, max(0.0, value)) for limit, value in zip((width, height) * 2, values))
    if x1 >= x2 or y1 >= y2:
        return None
    return {"image_id": row["id"], "class_id": int(label) - offset, "confidence": float(score),
            "bbox_xyxy": [x1, y1, x2, y2], "source_split": row["split"], "image_size": row["size"]}


def xywh(box):
    x, y, right, bottom = box
    return [x, y, right - x, bottom - y]


def ap_summary(rows, predictions, classes, maximum, include_curves=True):
    COCO, COCOeval = evaluator()
    images, ann, detections = [], [], []
    for image_id, row in enumerate(rows, 1):
        width, height = row["size"]
        images.append({"id": image_id, "width": width, "height": height})
        for box in row["boxes"]:
            xy = xywh(yolo_xyxy(box, row["size"]))
            ann.append({"id": len(ann) + 1, "image_id": image_id, "category_id": box[0] + 1,
                        "bbox": xy, "area": xy[2] * xy[3], "iscrowd": 0})
        for obj in predictions.get(row["id"], [])[:maximum]:
            detections.append({"image_id": image_id, "category_id": obj["class_id"] + 1,
                               "bbox": xywh(obj["bbox_xyxy"]), "score": obj["confidence"]})
    empty = {"mAP50": None, "mAP50-95": None,
             "classes": {name: {"AP50": None, "AP50-95": None} for name in classes.values()},
             "pr_curves": {}}
    if not ann:
        return empty
    dataset = {"images": images, "annotations": ann, "info": {},
               "categories": [{"id": key + 1, "name": name} for key, name in sorted(classes.items())]}
    gt = COCO()
    gt.dataset = dataset
    with redirect_stdout(StringIO()):
        gt.createIndex()
        if detections:
            dt = gt.loadRes(detections)
        else:
            dt = COCO()
            dt.dataset = {**dataset, "annotations": []}
            dt.createIndex()
        ev = COCOeval(gt, dt, "bbox")
        ev.params.maxDets = [1, min(10, maximum), maximum]
        ev.evaluate()
        ev.accumulate()
    precision = ev.eval["precision"][:, :, :, 0, -1]

    def mean(array):
        valid = array[array >= 0]
        return float(valid.mean()) if valid.size else None

    result = {"mAP50": mean(precision[0]), "mAP50-95": mean(precision), "classes": {}, "pr_curves": {}}
    for key, name in sorted(classes.items()):
        result["classes"][name] = {"AP50": mean(precision[0, :, key]), "AP50-95": mean(precision[:, :, key])}
        if include_curves and np.any(precision[0, :, key] >= 0):
            result["pr_curves"][name] = {"recall": ev.params.recThrs.tolist(),
                                         "precision": precision[0, :, key].tolist()}
    return result


def iou(left, right):
    w = max(0, min(left[2], right[2]) - max(left[0], right[0]))
    h = max(0, min(left[3], right[3]) - max(left[1], right[1]))
    a = (left[2] - left[0]) * (left[3] - left[1])
    b = (right[2] - right[0]) * (right[3] - right[1])
    denominator = a + b - w * h
    return w * h / denominator if denominator else 0.0


def operating_metrics(rows, predictions, classes, threshold, min_iou, maximum):
    count = len(classes)
    confusion = [[0] * (count + 1) for _ in range(count + 1)]
    matches, per_image = [], []
    groups = defaultdict(lambda: [0, 0])
    fp_empty = 0
    for row in rows:
        truth = [(box[0], yolo_xyxy(box, row["size"])) for box in row["boxes"]]
        pred = [p for p in predictions.get(row["id"], [])[:maximum] if p["confidence"] >= threshold]
        open_truth, matched, correct = set(range(len(truth))), set(), set()
        # Match class-aware first, then identify class confusions among remaining boxes.
        for same_class in (True, False):
            for index, obj in enumerate(pred):
                if index in matched:
                    continue
                cls, bbox = obj["class_id"], obj["bbox_xyxy"]
                choices = [(iou(bbox, truth[key][1]), -key, key) for key in sorted(open_truth)
                           if (cls == truth[key][0]) == same_class]
                overlap, _, key = max(choices, default=(0, 0, 0))
                if overlap >= min_iou:
                    confusion[truth[key][0]][cls] += 1
                    open_truth.remove(key)
                    matched.add(index)
                    if same_class:
                        correct.add(key)
                        matches.append(overlap)
        for index, obj in enumerate(pred):
            if index not in matched:
                confusion[count][obj["class_id"]] += 1
        for key in open_truth:
            confusion[truth[key][0]][count] += 1
        if not truth:
            fp_empty += len(pred)
        width, height = row["size"]
        composition = "+".join(sorted({classes[cls] for cls, _ in truth}))
        vis = row.get("visible_fractions")
        for key, (cls, box) in enumerate(truth):
            area = (box[2] - box[0]) * (box[3] - box[1]) / (width * height)
            size = "small" if area < .02 else "large" if area >= .15 else "medium"
            strata = [f"animal_count/{len(truth)}", f"size/{size}", f"class/{classes[cls]}",
                      f"composition/{composition}", f"illumination/{row.get('illumination', 'unknown')}"]
            if vis is not None:
                strata.append(f"visibility/{'partial' if vis[key] < .99 else 'full'}")
                strata.append(f"visibility/{'<0.75' if vis[key] < .75 else '0.75-0.99' if vis[key] < .99 else '>=0.99'}")
            for stratum in strata:
                groups[stratum][0] += int(key in correct)
                groups[stratum][1] += 1
        per_image.append({"image_id": row["id"], "ground_truth": len(truth), "detections": len(pred),
                          "correct": len(correct), "absolute_error": abs(len(truth) - len(pred))})
    tp = len(matches)
    predicted = sum(row["detections"] for row in per_image)
    actual = sum(row["ground_truth"] for row in per_image)
    precision = tp / predicted if predicted else 0.0
    recall = tp / actual if actual else 0.0
    n = len(rows)
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall)
            if precision + recall else 0.0, "matched_iou": sum(matches) / tp if tp else None,
            "count_mae": sum(row["absolute_error"] for row in per_image) / n if n else None,
            "false_positives_on_empty": fp_empty, "empty_images": sum(not row["ground_truth"] for row in per_image),
            "confusion": confusion, "confusion_labels": [classes[i] for i in range(count)] + ["background"],
            "counts": per_image, "recall_groups": {key: {"true_positive": good, "objects": total,
                                                        "recall": good / total} for key, (good, total) in groups.items()}}


def validation_threshold(rows, predictions, classes, settings):
    if not rows or any(row["split"] != "val" for row in rows):
        raise ValueError("Operating thresholds must be selected on validation images")
    return max(settings["validation_thresholds"], key=lambda value: (operating_metrics(
        rows, predictions, classes, value, settings["match_iou"], settings["max_detections"])["f1"], value))
