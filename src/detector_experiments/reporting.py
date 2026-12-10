"""Evaluation subsets, annotated previews and reports from completed runs."""
from collections import Counter
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..common import ROOT
from ..scene_generation.library import yolo_xyxy
from ..scene_generation.storage import digest, read_json, stage_input, write_json
from .metrics import ap_summary, operating_metrics, validation_threshold


def evaluate_run(output, data, supplemental, settings, classes, checkpoint, kind, infer,
                 composition, annotation):
    val = data["val"]
    predictions, times = infer(val)
    threshold = validation_threshold(val, predictions, classes, settings)
    if kind == "validation":
        rows = val
    else:
        rows = supplemental if supplemental is not None else data["test"]
        predictions, times = infer(rows)
    metrics = {}
    subsets = {"all": rows}
    if kind != "stress":
        for value in ("day", "dusk", "night"):
            subsets[value] = [row for row in rows if row["period"] == value]
        for value in ("ir", "rgb"):
            subsets[f"reviewed_{value}"] = [row for row in rows if row.get("reviewed_illumination") == value]
    else:
        for name in ("ir", "rgb"):
            subsets[name] = [row for row in rows if row["illumination"] == name]
    for name, items in subsets.items():
        if not items:
            metrics[name] = {"status": "unavailable", "images": 0, "objects": 0}
            continue
        latency = [times[row["id"]] for row in items]
        metrics[name] = {
            "status": "complete", "images": len(items), "objects": sum(len(row["boxes"]) for row in items),
            "ap": ap_summary(items, predictions, classes, settings["max_detections"]),
            "operating": operating_metrics(items, predictions, classes, threshold, settings["match_iou"],
                                          settings["max_detections"]),
            "latency_ms": {"mean": float(np.mean(latency)), "median": float(np.median(latency)),
                           "p95": float(np.percentile(latency, 95))},
        }
    write_json(output / "metrics.json", {
        "protocol": "pycocotools_bbox_v1",
        "mode": kind, "threshold_selected_on": "validation", "operating_confidence": threshold,
        "evaluation_inventory": digest([(row["id"], row["source_sha256"], row["label_sha256"]) for row in rows]),
        "validation_inventory": composition["split_fingerprints"]["val"],
        "metric_definition": {"score_floor": settings["score_floor"], "match_iou": settings["match_iou"],
                              "nms_iou": settings["nms_iou"], "max_detections": settings["max_detections"]},
        "annotation": annotation, "cross_annotation": settings.get("cross_annotation"),
        "harmonization": settings.get("harmonization"),
        "checkpoint_size_bytes": checkpoint.stat().st_size, "subsets": metrics,
        "composition": composition,
    })
    write_json(output / "predictions.json", [{"image_id": row["id"], "split": row["split"],
                                             "size": row["size"], "latency_ms": times[row["id"]],
                                             "detections": predictions.get(row["id"], [])} for row in rows])
    gallery(output, rows, predictions, classes, threshold, settings["overlay_limit"])


def gallery(output, rows, predictions, classes, threshold, count):
    folder = output / "overlays"
    folder.mkdir()
    # Include high-error frames and cover several conditions without random selection.
    ranked = sorted(rows, key=lambda row: (-abs(len(row["boxes"]) - sum(
        obj["confidence"] >= threshold for obj in predictions[row["id"]])), row["id"]))
    for row in ranked[:count]:
        with Image.open(row["prepared_image"]) as original:
            image = original.convert("RGB")
        draw = ImageDraw.Draw(image)
        width = max(2, image.width // 400)
        for box in row["boxes"]:
            xy = yolo_xyxy(box, image.size)
            draw.rectangle(xy, outline="#4ee182", width=width)
            draw.text(xy[:2], f"GT {classes[box[0]]}", fill="#4ee182", stroke_width=1)
        for obj in predictions[row["id"]]:
            if obj["confidence"] >= threshold:
                xy = obj["bbox_xyxy"]
                draw.rectangle(xy, outline="#ffae42", width=width)
                draw.text((xy[0], xy[1] + 13), f"{classes[obj['class_id']]} {obj['confidence']:.2f}",
                          fill="#ffae42", stroke_width=1)
        image.thumbnail((1100, 1100))
        image.save(folder / f"{row['id']}.jpg", quality=89)


def comparison(root, experiments, detectors, dataset, profile, seed):
    runs = []
    for arm in experiments:
        for name in detectors:
            run = root / dataset / arm / f"seed_{seed}" / profile / name
            training = run / "training"
            evaluations = {}
            for kind in ("validation", "test", "stress", "cross"):
                path = run / f"evaluate_{kind}"
                if (path / "_complete.json").is_file():
                    stage_input(path)
                    evaluations[kind] = read_json(path / "metrics.json")
            if (training / "_complete.json").is_file():
                stage_input(training)
                history = read_json(training / "history.json")
                composition = read_json(training / "composition.json")
            else:
                history, composition = [], None
            runs.append({"experiment": arm, "detector": name,
                         "status": "evaluated" if evaluations else "trained" if history else "not_run",
                         "path": str(run), "history": history, "evaluations": evaluations,
                         "composition": composition})
    inventories = Counter((kind, metrics["evaluation_inventory"])
                          for row in runs for kind, metrics in row["evaluations"].items())
    legacy = []
    if dataset == "serengeti":
        with (ROOT / "docs" / "baseline_comparison.csv").open(encoding="utf-8", newline="") as stream:
            legacy = [row for row in csv.DictReader(stream) if row["split"] == "test_night"]
    return {"dataset": dataset, "profile": profile, "seed": seed, "runs": runs,
            "inventory_groups": [{"mode": kind, "inventory": key, "count": value}
                                 for (kind, key), value in sorted(inventories.items())],
            "legacy_test_night": legacy, "legacy_protocol": "historical Ultralytics baseline evaluation"}


def plots(output, result):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Report charts require optional matplotlib") from exc
    write_json(output / "comparison.json", result)
    lines = ["# Detector experiment report", "", f"Dataset {result['dataset']}, "
             f"profile {result['profile']}, seed {result['seed']}.",
             "", "| Experiment | Detector | Status | Train images | Train objects | Real | Synthetic |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for row in result["runs"]:
        name = f"{row['experiment']}_{row['detector']}"
        composition = row["composition"]
        counts = composition["splits"]["train"] if composition else None
        real = counts["kind"].get("real", 0) if counts else None
        values = ("-", "-", "-", "-") if counts is None else (
            counts["images"], counts["objects"], real, counts["images"] - real)
        lines.append(f"| {row['experiment']} | {row['detector']} | {row['status']} | "
                     + " | ".join(map(str, values)) + " |")
        if composition:
            for key in ("images_by_class", "objects_by_class"):
                bar_chart(plt, output / f"{name}_{key}.png", counts[key], key.replace("_", " "), "Count")
        if row["history"]:
            history_plot(plt, output / f"{name}_history.png", row["history"])
        for mode, metrics in row["evaluations"].items():
            tag = f"{name}_{mode}"
            summaries = metrics["subsets"]
            ap_values = {key: value["ap"]["mAP50-95"] for key, value in summaries.items()
                         if value["status"] == "complete"}
            bar_chart(plt, output / f"{tag}_conditions.png", ap_values, "AP by evaluation subset", "COCO mAP50-95")
            summary = summaries["all"]
            bar_chart(plt, output / f"{tag}_per_class.png",
                      {cls: ap["AP50-95"] for cls, ap in summary["ap"]["classes"].items()},
                      "Class-wise AP", "COCO mAP50-95")
            operating = summary["operating"]
            fig, ax = plt.subplots(figsize=(7, 6))
            labels = operating["confusion_labels"]
            image = ax.imshow(operating["confusion"], cmap="Blues")
            ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels,
                   xlabel="Predicted", ylabel="Annotated")
            ax.tick_params(axis="x", rotation=35)
            fig.colorbar(image, ax=ax)
            finish(plt, fig, output / f"{tag}_confusion.png")
            curves = summary["ap"]["pr_curves"]
            if curves:
                fig, ax = plt.subplots(figsize=(7, 4))
                for category, curve in curves.items():
                    ax.plot(curve["recall"], curve["precision"], label=category)
                ax.set(xlabel="Recall", ylabel="Precision at IoU 0.50", ylim=(0, 1.02))
                ax.legend()
                finish(plt, fig, output / f"{tag}_pr.png")
            counts = Counter((item["ground_truth"], item["detections"]) for item in operating["counts"])
            if counts:
                fig, ax = plt.subplots(figsize=(6, 5))
                ax.scatter([pair[0] for pair in counts], [pair[1] for pair in counts],
                           s=[20 + 8 * np.sqrt(n) for n in counts.values()], alpha=.7)
                ax.set(xlabel="Annotated objects", ylabel="Detected objects",
                       title=f"Count MAE {operating['count_mae']:.3f}")
                finish(plt, fig, output / f"{tag}_counts.png")
    lines += ["", "Compare COCO AP only within the same evaluation inventory and protocol. "
              "Historical Ultralytics values appear separately in the comparison JSON."]
    groups = {}
    for row in result["runs"]:
        for mode, metrics in row["evaluations"].items():
            key = (mode, metrics["evaluation_inventory"])
            groups.setdefault(key, {})[f"{row['experiment']}/{row['detector']}"] = metrics
    for (mode, identifier), variants in groups.items():
        for label, values, ylabel in (
            ("ap", {key: value["subsets"]["all"]["ap"]["mAP50-95"] for key, value in variants.items()}, "COCO mAP50-95"),
            ("latency", {key: value["subsets"]["all"]["latency_ms"]["median"] for key, value in variants.items()}, "Median ms/image"),
            ("size", {key: value["checkpoint_size_bytes"] / 1024**2 for key, value in variants.items()}, "Checkpoint MiB"),
        ):
            bar_chart(plt, output / f"comparison_{mode}_{identifier[:10]}_{label}.png", values, mode, ylabel)
    (output / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def finish(plt, fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def bar_chart(plt, path, values, title, label):
    values = {key: value for key, value in values.items() if value is not None}
    if not values:
        return
    fig, ax = plt.subplots(figsize=(7, max(3, len(values) * .42)))
    ax.barh(list(values), list(values.values()), color="#2b8190")
    ax.set(xlabel=label, title=title)
    finish(plt, fig, path)


def history_plot(plt, path, history):
    fig, axes = plt.subplots(2, 1, figsize=(8, 7))
    epochs = [row.get("epoch", index) for index, row in enumerate(history, 1)]
    for key in sorted({k for row in history for k in row}):
        if "loss" in key:
            axes[0].plot(epochs, [row.get(key) for row in history], label=key)
        elif "mAP" in key or "metrics/" in key:
            axes[1].plot(epochs, [row.get(key) for row in history], label=key)
    for axis, name in zip(axes, ("Training / validation loss", "Validation metrics")):
        axis.set(xlabel="Epoch", title=name)
        if axis.lines:
            axis.legend()
    finish(plt, fig, path)
