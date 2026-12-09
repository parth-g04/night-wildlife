"""Export letterboxed GAN inputs and explicitly mapped translation label sidecars."""
from __future__ import annotations

import argparse

from PIL import Image

from common import load_config
from gan_geometry import images_in, letterbox, read_boxes, unique_stems, write_boxes
from gan_v2_data import CLASSES, build_directory, digest, fingerprint, log, reusable, write_json


def export_gan_data(cfg: dict, name: str, size: int) -> dict:
    if size not in (256, 512):
        raise ValueError("GAN export size must be 256 or 512")
    if not name or not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"Invalid GAN export name: {name}")
    pool = cfg["_paths"]["processed"] / "serengeti" / "pool"
    root = cfg["_paths"]["processed"] / "gan" / name
    if root.resolve() != root.absolute():
        raise ValueError(f"GAN export path contains a symlink: {root}")
    folders = {"trainA": "train_day", "trainB": "train_night",
               "testA": "val_day", "testB": "val_night"}
    sources = {}
    for folder, split in folders.items():
        images = images_in(pool / split / "images")
        labels = unique_stems((pool / split / "labels").glob("*.txt"))
        if {source.stem.casefold() for source in images} != labels.keys() or not images:
            raise ValueError(f"Missing or orphan image-label pairs in {pool / split}")
        sources[folder] = [(source, labels[source.stem.casefold()]) for source in images]
    counts = {key: len(entries) for key, entries in sources.items()}
    result = {**counts, "to_translate": counts["trainA"], "root": str(root)}
    signature = digest([2, size, fingerprint(p for entries in sources.values() for pair in entries for p in pair)])
    if reusable(root, signature):
        return result

    manifest = []
    with build_directory(root, signature) as stage:
        for folder, entries in sources.items():
            (stage / folder).mkdir()
            for source, label in entries:
                boxes = read_boxes(label, len(CLASSES))
                with Image.open(source) as opened:
                    image = opened.convert("RGB")
                geometry = letterbox(image, size)
                output = geometry.apply(image)
                output.save(stage / folder / f"{source.stem}.png")
                if folder != "trainA":
                    continue
                image_rel = f"to_translate/images/{source.stem}.png"
                label_rel = f"to_translate/labels/{source.stem}.txt"
                (stage / image_rel).parent.mkdir(parents=True, exist_ok=True)
                output.save(stage / image_rel)
                write_boxes(stage / label_rel, [geometry.box(box)[0] for box in boxes])
                manifest.append(dict(generated_name=f"{source.stem}_fake.png", input_image=image_rel,
                                     input_label=label_rel, output_size=geometry.output, split="train_day",
                                     source_image=str(source.resolve()), source_label=str(label.resolve()),
                                     geometry=geometry.as_dict()))
        write_json(stage / "manifest.json", manifest)
    log("gan_export_complete", **result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--name", default="serengeti")
    parser.add_argument("--size", type=int, choices=(256, 512), default=256)
    args = parser.parse_args()
    export_gan_data(load_config(args.config), args.name, args.size)
