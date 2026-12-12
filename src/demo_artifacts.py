"""Read-only discovery of published research artifacts for the local demo."""
from dataclasses import dataclass
import csv
from datetime import datetime
import math
import os
from pathlib import Path

import yaml

from .common import ROOT
from .scene_generation.storage import checksum, digest, read_json

FAMILIES = {"yolov8m": "yolo", "fasterrcnn_r50_fpn": "fasterrcnn", "rtdetr_l": "rtdetr"}
PROFILES = ("smoke", "pilot", "full")
MODES = ("validation", "test", "stress", "cross")
ARTIFACT_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError)


def local_path(value):
    path = Path(value).expanduser()
    return (ROOT / path).resolve()


@dataclass(frozen=True)
class Paths:
    results: Path
    detector_roots: tuple
    scene_config: Path
    scene_run: Path
    scene_profile: str
    gan_checkpoint: Path
    cyclegan: Path
    gan_v2_release: Path | None = None
    gan_v2_releases: tuple = ()


def configured_paths():
    env = os.environ
    results = local_path(env.get("NIGHTWILDLIFE_RESULTS", "results"))
    return Paths(
        results=results,
        detector_roots=tuple(local_path(value) for value in env.get(
            "NIGHTWILDLIFE_DETECTOR_ROOTS", "").split(os.pathsep) if value),
        scene_config=local_path(env.get("NIGHTWILDLIFE_SCENE_CONFIG",
                                        "configs/scene_generation_cross_dataset_v2.yaml")),
        scene_run=local_path(env.get("NIGHTWILDLIFE_SCENE_RUN",
                                     str(results / "scene_generation/pilot_cross_v2_anatomy_review"))),
        scene_profile=env.get("NIGHTWILDLIFE_SCENE_PROFILE", "pilot"),
        gan_checkpoint=local_path(env.get("NIGHTWILDLIFE_GAN_CHECKPOINT",
                                          str(results / "gan_checkpoints/serengeti_cyclegan_full/40_net_G_A.pth"))),
        cyclegan=local_path(env.get("NIGHTWILDLIFE_CYCLEGAN", "external/cyclegan")),
        gan_v2_release=local_path(env["NIGHTWILDLIFE_GAN_V2_RELEASE"]) if env.get("NIGHTWILDLIFE_GAN_V2_RELEASE") else None,
        gan_v2_releases=tuple((style, local_path(env[key])) for style, key in
                              (("color", "NIGHTWILDLIFE_GAN_V2_COLOR"), ("ir", "NIGHTWILDLIFE_GAN_V2_IR")) if env.get(key)),
    )


def stamp(path):
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size
    except OSError:
        return None


def safe_file(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Artifact missing or outside its trusted directory")
    return path


def published_document(stage, name, marker):
    path = safe_file(stage, name)
    if checksum(path) != marker["files"][name]:
        raise ValueError("Published artifact checksum changed")
    return read_json(path)


def detector_roots(paths):
    for root in dict.fromkeys([*paths.detector_roots, paths.results / "detector_experiments",
                              *sorted(paths.results.glob("detector_experiments/*")),
                              *sorted(paths.results.glob("gan_deadline/*/handoffs/*/detector")),
                              *sorted(paths.results.glob("scene_generation/*/detector-runs"))]):
        try:
            if read_json(root / "_detector_run.json") == {"pipeline": "detector_experiments", "schema": 1}:
                yield root
        except ARTIFACT_ERRORS:
            continue


def class_mapping(path, marker):
    path = safe_file(path, "dataset.yaml")
    if checksum(path) != marker["files"]["dataset.yaml"]:
        raise ValueError("Dataset class map checksum changed")
    values = yaml.safe_load(path.read_text(encoding="utf-8"))["names"]
    names = dict(enumerate(values)) if isinstance(values, list) else {int(k): v for k, v in values.items()}
    if (not names or len(names) != len(values) or sorted(names) != list(range(len(names))) or not all(
            isinstance(value, str) and value.strip() for value in names.values())
            or len(set(names.values())) != len(names)):
        raise ValueError("Invalid native detector class map")
    return names


@dataclass(frozen=True)
class DetectorRun:
    key: str
    folder: Path
    dataset: str
    experiment: str
    seed: int
    profile: str
    detector: str
    isolation: str
    settings: dict
    classes: dict
    checkpoint_hash: str
    checkpoint: Path | None
    prepared_hash: str
    training_hash: str
    evaluation_paths: tuple

    @property
    def title(self):
        epochs = self.settings.get("epochs")
        schedule = f" · {epochs} epochs" if epochs else ""
        return (f"{self.detector} · {self.dataset} / {self.experiment} · {self.profile} · "
                f"seed {self.seed}{schedule} · {self.isolation} · {self.key}")


def detector_runtime(run):
    """Read the earliest successful training event for this publication."""
    training = run.folder / "training"
    try:
        marker_path = training / "_complete.json"
        if checksum(marker_path) != run.training_hash:
            return None, None
        marker = read_json(marker_path)
    except ARTIFACT_ERRORS:
        return None, None
    signature = marker.get("recipe", {}).get("run_signature") if marker.get("recipe") else None
    if signature is None:
        return None, None
    identity = {key: getattr(run, key) for key in ("dataset", "experiment", "detector", "seed", "profile")}
    candidates = []
    for folder in (run.folder.parents[4] / "logs").glob("train-*"):
        try:
            path = folder / "event.json"
            event = read_json(path)
            if (event["exit_code"] == 0 and event["configuration_implementation"] == signature
                    and str(training) in event["outputs"] and all(event[key] == value for key, value in identity.items())):
                start, end = (datetime.fromisoformat(event[key]) for key in ("started", "finished"))
                if start <= end:
                    candidates.append((end, (end-start).total_seconds(), path))
        except ARTIFACT_ERRORS:
            continue
    if not candidates:
        return None, None
    _, seconds, path = min(candidates)
    return seconds, path


def read_gan_v2_release(release):
    marker = read_json(safe_file(release, "_complete.json"))
    record = published_document(release, "checkpoint.json", marker)
    run = release.parent.parent
    style, epoch, size = record["style"], record["epoch"], record["size"]
    if (release.parent.name != "checkpoint-publications" or record["version"] != "v2" or record["direction"] != "AtoB"
            or style not in {"ir", "color"} or run.name not in {f"v2_{style}_pilot", f"v2_{style}_full"}
            or type(epoch) is not int or epoch < 1
            or type(size) is not int or size < 32 or size % 4):
        raise ValueError("Invalid published V2 generator")
    epoch_text, sep, sample_count = release.name.partition("_n")
    if not sep or epoch_text != str(epoch) or not sample_count.isdigit() or int(sample_count) < 2:
        raise ValueError("Invalid V2 checkpoint publication identity")
    expected = f"checkpoints/{run.name}/{epoch}_net_G_A.pth"
    if record["checkpoint"] != expected:
        raise ValueError("V2 checkpoint path differs from its run and epoch")
    checkpoint = safe_file(run, expected)
    plan = safe_file(run, "data/plan.json")
    results = run.parent.parent
    inference = safe_file(results, f"validation/{run.name}/{epoch}/inference.json")
    metrics = safe_file(results, f"evaluation/{run.name}/{release.name}_paired/metrics.json")
    for path, key in ((plan, "plan_sha256"), (inference, "inference_sha256"), (metrics, "metrics_sha256")):
        if checksum(path) != record[key]:
            raise ValueError(f"V2 checkpoint provenance changed: {path}")
        if not read_json(safe_file(path.parent, "_complete.json")).get("signature"):
            raise ValueError(f"Incomplete V2 checkpoint provenance: {path.parent}")
    training, prediction, validation = (read_json(path) for path in (plan, inference, metrics))
    if (training["size"] != size or training["style"] != style or training["commit"] != record["commit"]
            or prediction["sha256"] != record["sha256"] or int(prediction["epoch"]) != epoch
            or validation["model"] != run.name or int(validation["epoch"]) != epoch
            or validation["samples_per_domain"] != int(sample_count)):
        raise ValueError("V2 checkpoint, training and validation identities disagree")
    return {**record, "checkpoint": checkpoint, "initialization": "V1 initialized" if training.get("v1_initialization") else "fresh V2"}


def read_detector_run(root, folder):
    dataset, experiment, seed_name, profile, detector = folder.relative_to(root).parts
    seed = int(seed_name.removeprefix("seed_"))
    training = folder / "training"
    prepared = folder.parent / "prepared"
    if not all(path.resolve().is_relative_to(root.resolve()) for path in (training, prepared)):
        raise ValueError("Training or dataset publication escapes its detector root")
    training_file = safe_file(training, "_complete.json")
    marker = read_json(training_file)
    info = published_document(training, "training.json", marker)
    composition = published_document(training, "composition.json", marker)
    if ((dataset, profile, seed) != (composition["dataset"], composition["profile"], composition["seed"])
            or profile not in PROFILES or info["settings"]["family"] != FAMILIES[detector]):
        raise ValueError("Training metadata and run identity disagree")
    prepared_file = safe_file(prepared, "_complete.json")
    prepared_hash = checksum(prepared_file)
    if prepared_hash != info["prepared_sha256"]:
        raise ValueError("Training metadata refers to a different prepared dataset")
    prepared_marker = read_json(prepared_file)
    names = class_mapping(prepared, prepared_marker)
    if len(names) != info["settings"]["num_classes"]:
        raise ValueError("Training metadata has a different class count")
    checkpoint_hash = info["checkpoint_sha256"]
    if marker["files"]["best.pt"] != checkpoint_hash:
        raise ValueError("Training metadata has a different checkpoint checksum")
    candidate = training / "best.pt"
    checkpoint = (candidate if candidate.is_file() and not candidate.is_symlink()
                  and candidate.stat().st_size else None)
    screened = False
    if "eligibility" in prepared_marker["recipe"].get("inputs", {}):
        exclusions = published_document(prepared, "exclusions.json", prepared_marker)
        prepared_composition = published_document(prepared, "composition.json", prepared_marker)
        screened = (composition == prepared_composition and "eligibility" in composition
                    and bool(exclusions["held_out_fingerprints"]))
    label = "Leakage-screened" if screened else "Historical / legacy protocol"
    evaluation_paths = tuple(folder / f"evaluate_{mode}" for mode in MODES
                             if (folder / f"evaluate_{mode}/_complete.json").is_file())
    return DetectorRun(digest(str(folder))[:8], folder, dataset, experiment, seed, profile, detector, label,
                       info["settings"], names, checkpoint_hash, checkpoint, prepared_hash,
                       checksum(training_file), evaluation_paths)


def discover_detectors(paths):
    runs, ignored = [], 0
    for root in detector_roots(paths):
        for marker in sorted(root.glob("*/*/seed_*/*/*/training/_complete.json")):
            try:
                folder = marker.parent.parent
                if not folder.resolve().is_relative_to(root.resolve()):
                    raise ValueError("Unexpected detector path")
                runs.append(read_detector_run(root, folder))
            except ARTIFACT_ERRORS:
                ignored += 1
    return runs, ignored


def selectable_runs(runs, profile, historical=False):
    return sorted((run for run in runs if run.profile == profile and run.checkpoint
                   and (historical or run.isolation == "Leakage-screened")),
                  key=lambda run: (run.detector != "yolov8m", run.isolation != "Leakage-screened",
                                   run.experiment != "D", run.seed != 42, run.settings.get("epochs") or 0, run.title))


def read_training_validation(run):
    """Show the last reported epoch from the canonical trainer publication."""
    stage = run.folder / "training"
    marker_path = safe_file(stage, "_complete.json")
    if checksum(marker_path) != run.training_hash:
        raise ValueError("Training publication changed")
    marker = read_json(marker_path)
    history = published_document(stage, "history.json", marker)
    composition = published_document(stage, "composition.json", marker)
    keys = (("val_mAP50", "val_mAP50-95") if run.detector == "fasterrcnn_r50_fpn"
            else ("metrics/mAP50(B)", "metrics/mAP50-95(B)"))
    scored = []
    for row in history:
        epoch = number(row.get("epoch"))
        ap50, ap = (number(row.get(key)) for key in keys)
        if epoch is not None and epoch > 0 and int(epoch) == epoch and (
                ap50 is not None or ap is not None):
            scored.append((int(epoch), ap50, ap))
    if not scored:
        return None
    epoch, ap50, ap = max(scored, key=lambda row: row[0])
    splits = composition.get("splits", {})
    fingerprints = composition.get("split_fingerprints", {})
    return {"Epoch": epoch, "mAP50": ap50, "mAP50–95": ap,
            "Training images": splits.get("train", {}).get("images"),
            "Validation images": splits.get("val", {}).get("images"),
            "Train fingerprint": fingerprints.get("train"), "Validation fingerprint": fingerprints.get("val"),
            "Trainer evaluator": "Torchvision + COCO AP" if run.detector == "fasterrcnn_r50_fpn" else "Ultralytics"}


def read_evaluation(run, stage):
    if not stage.resolve().is_relative_to(run.folder.resolve()):
        raise ValueError("Evaluation escapes its detector run")
    marker = read_json(safe_file(stage, "_complete.json"))
    checks = marker["recipe"]["inputs"]
    linked = {Path(str(key).replace("\\", "/")).name: value for key, value in checks.items()}
    if linked.get("training") != run.training_hash:
        raise ValueError("Evaluation refers to a different training run")
    if linked.get("prepared") != run.prepared_hash:
        raise ValueError("Evaluation refers to a different prepared dataset")
    record = published_document(stage, "metrics.json", marker)
    mode = stage.name.removeprefix("evaluate_")
    composition = record["composition"]
    if (mode not in MODES or record["mode"] != mode or record["threshold_selected_on"] != "validation"
            or (composition["dataset"], composition["profile"], composition["seed"])
            != (run.dataset, run.profile, run.seed)
            or not isinstance(record["subsets"], dict)
            or not all(isinstance(item, dict) for item in record["subsets"].values())):
        raise ValueError("Evaluation protocol and result path disagree")
    return record


def comparison_key(run, record):
    return (run.dataset, run.profile, run.seed, run.isolation, record["mode"], record["protocol"],
            record["evaluation_inventory"], digest(record["metric_definition"]),
            digest(record.get("harmonization")))


def number(value):
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return None
    return value if type(value) in (int, float) and math.isfinite(value) else None


def metric_row(record, subset):
    item = record["subsets"].get(subset)
    if not item or item.get("status") != "complete":
        return None
    ap, operating = item.get("ap", {}), item.get("operating", {})
    return {"Images": item.get("images"), "Boxes": item.get("objects"),
            "mAP50": number(ap.get("mAP50")), "mAP50–95": number(ap.get("mAP50-95")),
            "Precision": number(operating.get("precision")), "Recall": number(operating.get("recall")),
            "F1": number(operating.get("f1")), "Mean latency (ms)": number(item.get("latency_ms", {}).get("mean"))}


def per_class_metrics(item):
    operating = item.get("operating", {})
    matrix, labels = operating.get("confusion", []), operating.get("confusion_labels", [])
    valid = len(matrix) == len(labels) and all(len(row) == len(labels) for row in matrix)
    rows = []
    for name, ap in item.get("ap", {}).get("classes", {}).items():
        row = {"Species": name, "AP50": number(ap.get("AP50")), "AP50–95": number(ap.get("AP50-95"))}
        if valid and name in labels:
            index = labels.index(name)
            correct = matrix[index][index]
            predicted = sum(line[index] for line in matrix)
            objects = sum(matrix[index])
            row.update(Objects=objects, Precision=correct / predicted if predicted else None,
                       Recall=correct / objects if objects else None)
        rows.append(row)
    return rows


def gan_results(paths):
    base = paths.results
    roots = [base / "gan_v2", *sorted(base.glob("gan_deadline/*/v2/*/results"))]
    rows = []
    for root in roots:
        for path in sorted(root.glob("evaluation/*/*/metrics.json")):
            try:
                safe_file(path.parent, "_complete.json")
                row = read_json(safe_file(path.parent, "metrics.json"))
                if number(row.get("fid")) is not None and number(row.get("kid_mean")) is not None:
                    rows.append({key: row.get(key) for key in ("model", "epoch", "samples_per_domain", "seed",
                                "fid", "kid_mean", "kid_std", "kid_subset_size", "small_sample_fid",
                                "feature_extractor", "mean_grayscale_ssim")})
            except ARTIFACT_ERRORS:
                continue
    return rows


def historical_results():
    with (ROOT / "docs/baseline_comparison.csv").open(newline="", encoding="utf-8") as stream:
        return [{**row, **{key: number(row[key]) for key in ("precision", "recall", "mAP50", "mAP50-95")}}
                for row in csv.DictReader(stream)]


def scene_identity(paths):
    return tuple(stamp(path) for path in (
        paths.scene_config, paths.scene_run / "usable-assets/_complete.json",
        paths.scene_run / "asset-decisions.csv", paths.scene_run / "review-assets/_complete.json",
        paths.scene_run / "reuse/_complete.json",
    ))
