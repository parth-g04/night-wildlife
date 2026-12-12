"""Read saved RT-DETR trainer receipts without loading weights or running training."""

import csv
import json
from pathlib import Path

import yaml

from .demo_artifacts import ARTIFACT_ERRORS, number, safe_file


NATIVE_KEYS = ("model", "pretrained", "epochs", "optimizer", "lr0", "lrf", "cos_lr", "warmup_epochs",
               "warmup_bias_lr", "warmup_momentum", "weight_decay", "nbs", "amp", "batch", "imgsz",
               "mosaic", "close_mosaic", "mixup", "cutmix", "freeze", "deterministic", "seed")


def audit(evidence, folder, training, history):
    work = folder / "work"
    settings = training["settings"]
    sources = [str(folder / "training" / name) for name in ("training.json", "history.json", "composition.json")]
    result = dict(run=str(folder), sources=sources, backend_versions=training.get("backend_versions", {}),
                  published_settings={key: settings[key] for key in ("epochs", "optimizer", "learning_rate", "amp",
                                      "image_size", "batch", "augmentation") if key in settings},
                  native_history="unavailable", native_arguments=None, issues=[])
    evidence.coverage.setdefault("rtdetr_diagnostics", []).append(result)
    history = dict(sorted(history.items()))
    result["epochs"] = [dict(epoch=epoch, **{key: number(value) for key, value in row.items()
                             if "loss" in key.lower() or key.startswith("lr/") or key.startswith("metrics/")})
                        for epoch, row in history.items()]
    result["metrics"] = {key: trend(history, key) for key in sorted({
        key for row in history.values() for key in row if "loss" in key.lower() or "mAP" in key or key.startswith("lr/")})}

    def snapshot(parent, filename):
        path = safe_file(parent, filename)
        payload = path.read_bytes()
        evidence.record(path, payload, "native_training_log", integrity="snapshot_only")
        sources.append(str(path))
        return payload

    if not (work / "native_directory.json").is_file():
        result["issues"].append("No native_directory.json receipt available")
        return
    try:
        if not work.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Training work directory escapes its detector run")
        saved = Path(json.loads(snapshot(work, "native_directory.json"))["directory"])
        native = work / saved.name
        if not saved.name.startswith("native_") or not native.resolve().is_relative_to(work.resolve()):
            raise ValueError("Unexpected native training directory")
    except ARTIFACT_ERRORS as exc:
        result["issues"].append(str(exc))
        return
    try:
        args = yaml.safe_load(snapshot(native, "args.yaml"))
        if args.get("data") != settings.get("data_yaml") or args.get("seed") != settings.get("seed"):
            raise ValueError("Native arguments and published data path or seed disagree")
        result["native_arguments"] = {key: args[key] for key in NATIVE_KEYS if key in args}
        if args.get("epochs") != settings.get("epochs"):
            result["issues"].append("Native epoch setting differs from the published training plan")
    except ARTIFACT_ERRORS as exc:
        result["issues"].append(str(exc))
    try:
        payload = snapshot(native, "results.csv")
        rows = [{key.strip(): value.strip() for key, value in row.items() if value and value.strip()}
                for row in csv.DictReader(payload.decode("utf-8-sig").splitlines())]
        if len(rows) != len(history) or any(
                int(epoch) != number(native_row.get("epoch")) or
                {key: number(value) for key, value in native_row.items()} !=
                {key: number(value) for key, value in canonical_row.items()}
                for (epoch, canonical_row), native_row in zip(history.items(), rows)):
            raise ValueError("Native results.csv does not reproduce published history.json")
        result["native_history"] = "matches_published_history"
    except ARTIFACT_ERRORS as exc:
        result["issues"].append(str(exc))


def trend(history, key):
    recorded = [(epoch, number(row.get(key))) for epoch, row in history.items() if key in row]
    finite = [(epoch, value) for epoch, value in recorded if value is not None]
    peak = max(finite, key=lambda pair: pair[1]) if finite and "mAP" in key else (None, None)
    final = max(history)
    return dict(epoch_1=number(history.get(1, {}).get(key)), last_epoch=final,
                final=number(history[final].get(key)), peak_epoch=peak[0], peak_value=peak[1],
                missing_or_nonfinite=[epoch for epoch, value in recorded if value is None])
