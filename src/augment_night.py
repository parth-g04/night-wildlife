"""Seeded simulated low-light/IR augmentation."""
from __future__ import annotations

import argparse
import random
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from common import get_logger, load_config, seed_everything


def simulate_night(img: Image.Image, seed: int = 42, cfg: dict | None = None) -> Image.Image:
    cfg = cfg or {}
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    gamma_range = cfg.get("gamma", [1.8, 2.8])
    gamma = rng.uniform(float(gamma_range[0]), float(gamma_range[1]))
    lut = [min(255, max(0, round(255 * ((value / 255) ** gamma)))) for value in range(256)]
    dark = img.convert("RGB").point(lut * 3)
    arr = np.asarray(dark, dtype=np.int16)
    noise_range = int(cfg.get("noise", 7))
    noise = np_rng.integers(-noise_range, noise_range + 1, size=arr.shape, dtype=np.int16)
    out = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), mode="RGB")
    if rng.random() < float(cfg.get("ir_probability", 0.45)):
        out = out.convert("L").convert("RGB")
    return out


def augment_one(args: tuple) -> bool:
    source, target, label_source, label_target, seed, aug_cfg = args
    if target.is_file() and label_target.is_file():
        return True
    try:
        with Image.open(source) as image:
            image = simulate_night(image, seed, aug_cfg)
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(target.suffix + ".tmp.jpg")
            image.save(temp, format="JPEG", quality=92)
            temp.replace(target)
        if label_source.is_file():
            label_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(label_source, label_target)
        return True
    except (OSError, ValueError):
        return False


def augment_night(cfg: dict) -> dict:
    log = get_logger("augment_night", cfg)
    processed = cfg["_paths"]["processed"]
    source = cfg.get("augment", {}).get(
        "source", processed / "serengeti" / "pool" / "train_day"
    )
    source = Path(source)
    if not source.is_absolute():
        source = cfg["_root"] / source
    output = cfg.get("augment", {}).get(
        "output", processed / "serengeti" / "pool" / "train_simnight"
    )
    output = Path(output)
    if not output.is_absolute():
        output = cfg["_root"] / output
    if not (source / "images").is_dir():
        raise FileNotFoundError(f"Train day image pool not found: {source / 'images'}")
    output.mkdir(parents=True, exist_ok=True)

    aug_cfg = cfg.get("augment", {})
    work = []
    for index, image_path in enumerate(sorted((source / "images").glob("*"))):
        if not image_path.is_file():
            continue
        label_source = source / "labels" / f"{image_path.stem}.txt"
        work.append((
            image_path,
            output / "images" / image_path.name,
            label_source,
            output / "labels" / f"{image_path.stem}.txt",
            cfg.get("seed", 42) + index,
            aug_cfg,
        ))

    workers = min(4, int(cfg.get("workers", 4)))
    if work and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(augment_one, work))
    else:
        results = [augment_one(item) for item in work]
    created = sum(bool(result) for result in results)
    log.info("Simulated-night pool: used=%d unreadable_or_skipped=%d", created, len(work) - created)
    print(f"Simulated-night output: {output}, used={created}")
    return {"used": created, "failed": len(work) - created}


def main() -> None:
    parser = argparse.ArgumentParser(description="Create resumable simulated-night copies")
    parser.add_argument("config", help="YAML config path")
    parser.add_argument("--source")
    parser.add_argument("--output")
    args = parser.parse_args()
    from common import resolve_repo_path
    cfg = load_config(args.config)
    if args.source:
        cfg.setdefault("augment", {})["source"] = resolve_repo_path(args.source)
    if args.output:
        cfg.setdefault("augment", {})["output"] = resolve_repo_path(args.output)
    seed_everything(cfg.get("seed", 42))
    augment_night(cfg)


if __name__ == "__main__":
    main()
