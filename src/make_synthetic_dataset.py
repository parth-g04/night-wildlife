"""Build a synthetic YOLO pool from manifest-mapped, individually reviewed translations."""
from __future__ import annotations

import argparse
from hashlib import file_digest
from pathlib import Path
import shutil
import sys

from PIL import Image

if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

from common import load_config
from gan_geometry import Geometry, images_in, read_boxes
from gan_v2_data import (CLASSES, build_directory, digest, fingerprint, log, read_csv, read_json,
                         reusable, write_json)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def make_synthetic_dataset(cfg, generator_name, translated_dir, manifest_path, review_path, *,
                           partial=False, quality_receipt=None):
    if not generator_name or not generator_name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(f"Invalid generator name: {generator_name}")
    translated, manifest_path, review_path = [
        (cfg["_root"] / Path(name).expanduser()).resolve()
        for name in (translated_dir, manifest_path, review_path)
    ]
    pool = cfg["_paths"]["processed"] / "serengeti" / "pool"
    train_day = (pool / "train_day" / "images").resolve()
    output = pool / f"train_synth_{generator_name}"
    if (output == translated or output in translated.parents or translated in output.parents
            or output.resolve() != output.absolute()):
        raise ValueError("Synthetic output must be outside the translated directory and may not be a symlink")
    mapping = {}
    source_images = set()
    for row in read_json(manifest_path):
        generated = row["generated_name"]
        source_image = Path(row["source_image"]).resolve()
        source_label = Path(row["source_label"]).resolve()
        if (row["split"] != "train_day" or source_image.parent != train_day
                or not source_image.is_file() or source_image in source_images
                or source_label.parent != train_day.parent / "labels"
                or source_label.stem.casefold() != source_image.stem.casefold()
                or Path(generated).name != generated or generated.casefold() in mapping):
            raise ValueError(f"Unsafe or ambiguous translation mapping: {row}")
        source_images.add(source_image)
        mapping[generated.casefold()] = row

    review = {}
    quality = None
    for row in read_csv(review_path, ("generated_name", "sha256", "decision", "reviewer")):
        name = row["generated_name"]
        if (not name or name in review or name.casefold() not in mapping
                or row["decision"] not in {"accept", "reject"} or not (row["reviewer"] or "").strip()):
            raise ValueError(f"Invalid or duplicate preservation decision: {row}")
        item = mapping[name.casefold()]
        if item.get("cohort") == "automatically_screened" and row["decision"] == "accept":
            checks = ("animal_preserved", "boxes_align", "annotations_complete", "animal_identity_verified")
            bindings = ("review_token", "sha256", "source_sha256", "source_label_sha256", "label_sha256",
                        "parent_checkpoint_sha256")
            if any(not item.get(field) for field in bindings) or any(row.get(check) != "yes" for check in checks):
                raise ValueError(f"Screened translation needs explicit animal, box and annotation approval, including animal identity: {name}")
            if quality_receipt is None:
                raise ValueError("Screened translations require a published synthetic quality receipt")
            if quality is None:
                from gan_synthetic_qc import read_export_quality

                quality = read_export_quality((cfg["_root"] / Path(quality_receipt).expanduser()).resolve(), translated, manifest_path)
            if quality[1].get(name) != (row["sha256"], row.get("review_token")):
                raise ValueError(f"Screened translation did not pass independent quality checks: {name}")
        if "review_token" in item:
            binding = digest({key: value for key, value in item.items() if key != "review_token"})
            if row.get("review_token") != binding or item["review_token"] != binding:
                raise ValueError(f"Review token does not match the source and annotation manifest: {name}")
        review[name] = row
    files = images_in(translated)
    names = {image.name for image in files}
    if (not review.keys() <= names) or (not partial and names != review.keys()):
        raise ValueError("Every generated image must have exactly one preservation decision")
    if not files:
        raise ValueError("Translated directory has no images")
    used = []
    for image in files:
        if image.name not in review:
            continue
        row = mapping[image.name.casefold()]
        if row["generated_name"] != image.name:
            raise ValueError(f"Generated image filename differs from its manifest: {image}")
        checksum = sha256(image)
        if checksum != review[image.name]["sha256"] or checksum != row.get("sha256", checksum):
            raise ValueError(f"Reviewed image has changed: {image}")
        if partial and review[image.name]["decision"] == "reject":
            continue
        label = (manifest_path.parent / row["input_label"]).resolve()
        if not label.is_relative_to(manifest_path.parent):
            raise ValueError(f"Manifest label resolves outside its artifact: {label}")
        for path, key in ((label, "label_sha256"), (Path(row["source_image"]), "source_sha256"),
                          (Path(row["source_label"]), "source_label_sha256")):
            if key in row and sha256(path) != row[key]:
                raise ValueError(f"Reviewed input or label has changed: {path}")
        boxes = read_boxes(label, len(CLASSES))
        geometry = Geometry(**row["geometry"])
        original = read_boxes(row["source_label"], len(CLASSES))
        expected = [box for original_box in original if (box := geometry.box(original_box)[0]) is not None]
        if (len(boxes) != len(expected) or any(
                abs(value - reference) > 1e-9 for actual, projected in zip(boxes, expected)
                for value, reference in zip(actual, projected))):
            raise ValueError(f"Transformed labels disagree with their source geometry: {label}")
        with Image.open(image) as decoded:
            if decoded.size != tuple(row["output_size"]) or decoded.size != tuple(geometry.output):
                raise ValueError(f"Generated geometry differs from manifest: {image}")
            decoded.verify()
        if review[image.name]["decision"] == "accept":
            if not boxes:
                raise ValueError(f"Accepted translation has no target boxes: {label}")
            used.append((image, label, row, checksum))
    if not used:
        raise ValueError("No translations were approved")
    signature = digest([2, fingerprint([manifest_path, review_path, *(label for _, label, _, _ in used)]),
                        [(img.name, checksum) for img, _, _, checksum in used]])
    if quality is not None:
        signature = digest([signature, quality[0]])
    provenance = []
    for image, _, row, checksum in used:
        proof = {**row, "sha256": checksum, "reviewer": review[image.name]["reviewer"]}
        if row.get("cohort") == "automatically_screened":
            proof.update(synthetic_verification="human_verified_after_automatic_qc", quality_receipt_sha256=quality[0],
                         preservation_decisions={field: review[image.name][field] for field in (
                             "animal_identity_verified", "animal_preserved", "annotations_complete", "boxes_align")})
        provenance.append(proof)
    if not reusable(output, signature):
        with build_directory(output, signature) as stage:
            (stage / "images").mkdir()
            (stage / "labels").mkdir()
            for image, label, _, _ in used:
                shutil.copy2(image, stage / "images" / image.name)
                shutil.copy2(label, stage / "labels" / f"{image.stem}.txt")
            write_json(stage / "manifest.json", provenance)
    else:
        if read_json(output / "manifest.json") != provenance:
            raise ValueError(f"Existing approved pool provenance has changed: {output}")
        if {image.name for image in images_in(output / "images")} != {image.name for image, *_ in used}:
            raise ValueError(f"Existing approved pool image membership has changed: {output}")
        for image, label, _, checksum in used:
            if (sha256(output / "images" / image.name) != checksum
                    or sha256(output / "labels" / f"{image.stem}.txt") != sha256(label)):
                raise ValueError(f"Existing approved translation has changed: {image.name}")
    rejected = len(review) - len(used)
    log("synthetic_pool_complete", output=output, used=len(used), rejected=rejected,
        unreviewed=len(files)-len(review))
    counts = {"used": len(used), "rejected": rejected}
    if partial:
        counts["unreviewed"] = len(files) - len(review)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--generator", required=True)
    parser.add_argument("--translated-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--review", required=True)
    parser.add_argument("--quality-receipt", help="Published Phase 2 QC directory for automatically screened GAN sources")
    parser.add_argument("--partial", action="store_true", help="Export only reviewed accept decisions")
    args = parser.parse_args()
    make_synthetic_dataset(load_config(args.config), args.generator, args.translated_dir,
                           args.manifest, args.review, partial=args.partial, quality_receipt=args.quality_receipt)
