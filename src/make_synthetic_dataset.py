"""Build train_synth_<generator> from translated images and original labels."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from PIL import Image

from common import get_logger, load_config


def make_synthetic_dataset(cfg: dict, generator_name: str, translated_dir: str | Path) -> dict:
    log = get_logger("make_synthetic_dataset", cfg)
    translated = Path(translated_dir)
    if not translated.is_absolute():
        translated = cfg["_root"] / translated
    if not translated.is_dir():
        raise FileNotFoundError(f"Translated image directory not found: {translated}")
    train_day = cfg["_paths"]["processed"] / "serengeti" / "pool" / "train_day"
    labels = train_day / "labels"
    output = cfg["_paths"]["processed"] / "serengeti" / "pool" / f"train_synth_{generator_name}"
    (output / "images").mkdir(parents=True, exist_ok=True)
    (output / "labels").mkdir(parents=True, exist_ok=True)

    used = 0
    missing_labels = 0
    unreadable = 0
    for source in sorted(translated.iterdir()):
        if not source.is_file():
            continue
        try:
            with Image.open(source) as image:
                image.verify()
        except (OSError, ValueError):
            unreadable += 1
            continue
        label = labels / f"{source.stem}.txt"
        if not label.is_file():
            missing_labels += 1
            continue
        target = output / "images" / source.name
        if not target.is_file():
            shutil.copy2(source, target)
        target_label = output / "labels" / label.name
        if not target_label.is_file():
            shutil.copy2(label, target_label)
        used += 1

    log.info(
        "Synthetic pool name=%s used=%d missing_labels=%d unreadable=%d output=%s",
        generator_name, used, missing_labels, unreadable, output,
    )
    print(
        f"Synthetic pool {output}: used={used}, missing_labels={missing_labels}, unreadable={unreadable}"
    )
    return {"used": used, "missing_labels": missing_labels, "unreadable": unreadable}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build synthetic detector training pool")
    parser.add_argument("config")
    parser.add_argument("--generator", required=True)
    parser.add_argument("--translated-dir", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    make_synthetic_dataset(cfg, args.generator, args.translated_dir)


if __name__ == "__main__":
    main()
