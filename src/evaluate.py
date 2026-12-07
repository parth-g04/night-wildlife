"""Evaluate trained models and append aggregate and per-class metrics."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import yaml

from common import get_logger, load_config


METRIC_FIELDS = ["experiment", "eval_set", "mAP50", "mAP50-95", "precision", "recall"]
PER_CLASS_FIELDS = ["experiment", "eval_set", "class", "AP50", "AP50-95"]


def append_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.is_file() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def evaluate(cfg: dict, models: dict[str, str | Path], datasets: dict[str, str | Path] | None = None) -> list[dict]:
    log = get_logger("evaluate", cfg)
    results = cfg["_paths"]["results"]
    results.mkdir(parents=True, exist_ok=True)
    processed = cfg["_paths"]["processed"] / "serengeti"
    pool = processed / "pool"

    if datasets is None:
        datasets = {}
        for name in ("val_day", "val_night", "test_day", "test_night", "test_simnight"):
            pool_dir = pool / name
            if (pool_dir / "images").is_dir() and any((pool_dir / "images").iterdir()):
                yaml_path = processed / f"{name}_eval.yaml"
                classes_path = cfg.get("subset", {}).get("classes_file", "configs/classes.yaml")
                classes_path = cfg["_root"] / classes_path if not Path(classes_path).is_absolute() else Path(classes_path)
                with classes_path.open("r", encoding="utf-8") as f:
                    class_doc = yaml.safe_load(f) or {}
                names = sorted(str(name) for name in class_doc if isinstance(class_doc[name], list))
                yaml_path.write_text(
                    yaml.safe_dump({
                        "path": str(processed.resolve()),
                        "val": (pool_dir / "images").resolve().as_posix(),
                        "names": names,
                    }, sort_keys=False),
                    encoding="utf-8",
                )
                datasets[name] = yaml_path
    for name, path in cfg.get("evaluation", {}).get("extra_eval_sets", {}).items():
        extra = Path(path)
        if not extra.is_absolute():
            extra = cfg["_root"] / extra
        datasets[name] = extra

    aggregate_rows = []
    per_class_rows = []
    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(f"Ultralytics unavailable for evaluation: {exc}") from exc

    for experiment, weight in models.items():
        weight = Path(weight)
        if not weight.is_file():
            log.warning("Skipping %s: weights unavailable: %s", experiment, weight)
            continue
        model = YOLO(str(weight))
        for eval_name, yaml_path in datasets.items():
            yaml_path = Path(yaml_path)
            if not yaml_path.is_file():
                log.warning("Skipping evaluation %s/%s: dataset YAML missing", experiment, eval_name)
                continue
            try:
                metrics = model.val(
                    data=str(yaml_path),
                    imgsz=int(cfg.get("train", {}).get("imgsz", 640)),
                    split="val",
                    workers=min(4, int(cfg.get("train", {}).get("workers", 4))),
                    cache=False,
                    seed=cfg.get("seed", 42),
                    verbose=False,
                )
                box = metrics.box
                row = {
                    "experiment": experiment,
                    "eval_set": eval_name,
                    "mAP50": float(box.map50),
                    "mAP50-95": float(box.map),
                    "precision": float(box.mp),
                    "recall": float(box.mr),
                }
                aggregate_rows.append(row)

                class_names = []
                names = getattr(metrics, "names", None)
                if isinstance(names, dict):
                    class_names = [names[key] for key in sorted(names)]
                ap50 = getattr(box, "ap50_per_class", None)
                ap = getattr(box, "ap_per_class", None)
                if ap50 is not None and ap is not None:
                    for index, (value50, value_ap) in enumerate(zip(ap50, ap)):
                        class_name = class_names[index] if index < len(class_names) else str(index)
                        per_class_rows.append({
                            "experiment": experiment,
                            "eval_set": eval_name,
                            "class": class_name,
                            "AP50": float(value50),
                            "AP50-95": float(value_ap),
                        })
            except Exception as exc:
                log.exception("Evaluation failed experiment=%s eval_set=%s: %s", experiment, eval_name, exc)

    append_csv(results / "metrics.csv", METRIC_FIELDS, aggregate_rows)
    append_csv(results / "per_class_ap.csv", PER_CLASS_FIELDS, per_class_rows)

    try:
        import matplotlib.pyplot as plt
        import pandas as pd
        metrics_path = results / "metrics.csv"
        if metrics_path.is_file():
            frame = pd.read_csv(metrics_path)
            if not frame.empty:
                table = frame.pivot_table(index="eval_set", columns="experiment", values="mAP50")
                ax = table.plot(kind="bar", figsize=(10, 6))
                ax.set_ylabel("mAP50")
                ax.set_title("Wildlife detector comparison")
                ax.figure.tight_layout()
                ax.figure.savefig(results / "map_comparison.png", dpi=160)
                plt.close(ax.figure)
    except ImportError:
        log.info("matplotlib or pandas unavailable; map_comparison.png was not created")
    log.info("Evaluation rows appended: aggregate=%d per_class=%d", len(aggregate_rows), len(per_class_rows))
    return aggregate_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate named trained models")
    parser.add_argument("config")
    parser.add_argument("--model", action="append", default=[], help="experiment=weights.pt")
    parser.add_argument("--dataset", action="append", default=[], help="name=dataset.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    models = {}
    for item in args.model:
        experiment, weight = item.split("=", 1)
        models[experiment] = weight
    datasets = {}
    for item in args.dataset:
        name, path = item.split("=", 1)
        datasets[name] = path
    evaluate(cfg, models, datasets if datasets else None)


if __name__ == "__main__":
    main()
