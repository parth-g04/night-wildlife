"""Train one named Ultralytics detector experiment."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from common import get_logger, load_config, resolve_repo_path, seed_everything


def train(cfg: dict, experiment: str, train_dirs: list[Path]) -> Path | None:
    log = get_logger(f"train_{experiment}", cfg)
    seed_everything(cfg.get("seed", 42))
    weight_dir = cfg["_paths"]["results"] / "models" / experiment / "weights"
    existing = weight_dir / "best.pt"
    if existing.is_file():
        log.info("Resuming by reusing existing weights: %s", existing)
        return existing

    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError(f"Ultralytics unavailable: {exc}") from exc

    processed = cfg["_paths"]["processed"] / "serengeti"
    train_images = []
    for directory in train_dirs:
        directory = Path(directory)
        image_dir = directory / "images"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Training image pool missing: {image_dir}")
        train_images.extend(sorted(path for path in image_dir.glob("*") if path.is_file()))
    if not train_images:
        raise ValueError(f"No training images found for experiment {experiment}")

    train_list = processed / f"{experiment}_train_images.txt"
    train_list.write_text(
        "\n".join(path.resolve().as_posix() for path in train_images) + "\n",
        encoding="utf-8",
    )
    val_dir = processed / "pool" / "val_day"
    if not (val_dir / "images").is_dir():
        raise FileNotFoundError(f"Validation pool missing: {val_dir}")

    classes_path = cfg.get("subset", {}).get("classes_file", "configs/classes.yaml")
    classes_path = resolve_repo_path(classes_path)
    with classes_path.open("r", encoding="utf-8") as f:
        class_doc = yaml.safe_load(f) or {}
    names = sorted(str(name) for name in class_doc if isinstance(class_doc[name], list))

    data = processed / f"{experiment}_data.yaml"
    data.write_text(
        yaml.safe_dump({
            "path": str(processed.resolve()),
            "train": train_list.resolve().as_posix(),
            "val": (val_dir / "images").resolve().as_posix(),
            "names": names,
        }, sort_keys=False),
        encoding="utf-8",
    )

    train_cfg = cfg.get("train", {})
    base_batch = int(train_cfg.get("batch", 32))
    if base_batch < 1:
        raise ValueError("train.batch must be at least 1")
    for batch in (base_batch, base_batch // 2, base_batch // 4, 1):
        batch = max(1, batch)
        try:
            model = YOLO(train_cfg.get("model", "yolov8m.pt"))
            model.train(
                data=str(data),
                epochs=int(train_cfg.get("epochs", 50)),
                imgsz=int(train_cfg.get("imgsz", 640)),
                batch=batch,
                seed=cfg.get("seed", 42),
                device=train_cfg.get("device", "auto"),
                workers=min(4, int(train_cfg.get("workers", 4))),
                cache=bool(train_cfg.get("cache", False)),
                project=str(cfg["_paths"]["results"] / "models"),
                name=experiment,
                exist_ok=False,
                verbose=False,
            )
            best = weight_dir / "best.pt"
            if not best.is_file():
                raise RuntimeError(f"Training completed but best.pt was not created: {best}")
            log.info("Training complete: experiment=%s batch=%d weights=%s", experiment, batch, best)
            return best
        except Exception as exc:
            message = str(exc).lower()
            if "out of memory" in message or "cuda oom" in message:
                log.warning("CUDA OOM at batch=%d for %s", batch, experiment)
                continue
            raise RuntimeError(f"Training {experiment} failed: {exc}") from exc
    raise RuntimeError(f"Training {experiment} failed even at batch=1")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a named detector experiment")
    parser.add_argument("config")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--train-dirs", nargs="+", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    train(cfg, args.experiment, [resolve_repo_path(path) for path in args.train_dirs])


if __name__ == "__main__":
    main()
