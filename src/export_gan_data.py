"""Export unpaired CycleGAN/CUT-style datasets from YOLO pools."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from PIL import Image

from common import get_logger, load_config, seed_everything


def resize_center_square(source: Path, target: Path, size: int) -> bool:
    if target.is_file():
        return True
    try:
        with Image.open(source) as image:
            image = image.convert("RGB")
            image.thumbnail((size, size), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (size, size), (0, 0, 0))
            canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(target.suffix + ".tmp.jpg")
            canvas.save(temp, format="JPEG", quality=92)
            temp.replace(target)
        return True
    except (OSError, ValueError):
        return False


def export_gan_data(cfg: dict, name: str, size: int) -> dict:
    log = get_logger("export_gan_data", cfg)
    if size not in (256, 512):
        raise ValueError("GAN export size must be 256 or 512")
    pool = cfg["_paths"]["processed"] / "serengeti" / "pool"
    root = cfg["_paths"]["processed"] / "gan" / name
    folders = {
        "trainA": pool / "train_day",
        "trainB": pool / "train_night",
        "testA": pool / "test_day",
        "testB": pool / "test_night",
    }
    exported = {}
    for folder_name, source_pool in folders.items():
        target_dir = root / folder_name
        target_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        source_images = source_pool / "images"
        if source_images.is_dir():
            for source in sorted(source_images.glob("*")):
                if resize_center_square(source, target_dir / source.name, size):
                    count += 1
        exported[folder_name] = count

    translate = root / "to_translate"
    (translate / "images").mkdir(parents=True, exist_ok=True)
    (translate / "labels").mkdir(parents=True, exist_ok=True)
    translate_count = 0
    train_day = pool / "train_day"
    if (train_day / "images").is_dir():
        for source in sorted((train_day / "images").glob("*")):
            if resize_center_square(source, translate / "images" / source.name, size):
                label = train_day / "labels" / f"{source.stem}.txt"
                if label.is_file():
                    shutil.copy2(label, translate / "labels" / label.name)
                translate_count += 1

    log.info(
        "GAN data exported name=%s size=%d counts=%s to_translate=%d",
        name, size, exported, translate_count,
    )
    print(
        f"GAN export {root}: trainA={exported['trainA']} trainB={exported['trainB']} "
        f"testA={exported['testA']} testB={exported['testB']} to_translate={translate_count}"
    )
    print(
        "Aspect handling: each image is thumbnail-resized to fit the square, "
        "then center-padded with black pixels; labels remain valid."
    )
    return {**exported, "to_translate": translate_count, "root": str(root)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GAN training data")
    parser.add_argument("config")
    parser.add_argument("--name", default="serengeti")
    parser.add_argument("--size", type=int, choices=(256, 512), default=256)
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 42))
    export_gan_data(cfg, args.name, args.size)


if __name__ == "__main__":
    main()
