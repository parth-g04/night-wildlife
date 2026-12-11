"""Publish the approved V1 pool through the existing detector framework."""
from pathlib import Path

import yaml

from common import resolve_repo_path
from gan_v2_data import build_directory, digest, read_json, reusable, write_json
from make_synthetic_dataset import make_synthetic_dataset, sha256
from src.detector_experiments.__main__ import main as detector_main


def coco_annotations(rows, classes, dataset):
    images, annotations = [], []
    for image_id, row in enumerate(rows, 1):
        width, height = row["size"]
        filename = Path(row["prepared_image"]).relative_to(dataset).as_posix()
        images.append(dict(id=image_id, width=width, height=height, file_name=filename))
        for category, x, y, w, h in row["boxes"]:
            left, right = max(0, (x-w/2)*width), min(width, (x+w/2)*width)
            top, bottom = max(0, (y-h/2)*height), min(height, (y+h/2)*height)
            bbox = [left, top, right-left, bottom-top]
            annotations.append(dict(id=len(annotations) + 1, image_id=image_id,
                                    category_id=category + 1, bbox=bbox,
                                    area=bbox[2] * bbox[3], iscrowd=0))
    return dict(images=images, annotations=annotations,
                categories=[dict(id=category + 1, name=name) for category, name in classes.items()])


def handoff(cfg, sprint_cfg, root, package, review, export_name, detector_config, seed):
    manifest = package / "manifest.json"
    if not (package / "_complete.json").is_file():
        raise FileNotFoundError(f"Completed review package required: {package}")
    if not all(row.get("review_token") for row in read_json(manifest)):
        raise ValueError(f"Review manifest is missing checksum bindings: {manifest}")
    pool = cfg["_paths"]["processed"] / "serengeti" / "pool"
    if pool.resolve() != sprint_cfg["paths"]["pool"]:
        raise ValueError("DGX and GAN configurations refer to different Serengeti pools")
    generator = f"cyclegan_v1_sprint_{export_name}"
    counts = make_synthetic_dataset(cfg, generator, package / "fake", manifest, review, partial=True)
    approved = pool / f"train_synth_{generator}"
    handoff_dir = root / "handoffs" / export_name
    config_dir = handoff_dir / "config"
    config_path = config_dir / "detector.yaml"
    source = resolve_repo_path(detector_config)
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["output"] = str(handoff_dir / "detector")
    config["experiments"]["C_V1"].pop("quota", None)
    config["datasets"]["serengeti"]["reviewed_sources"]["cyclegan_v1"]["path"] = str(approved)
    config["link_mode"] = "copy"
    config_signature = digest(config)
    if not reusable(config_dir, config_signature):
        with build_directory(config_dir, config_signature) as work:
            (work / config_path.name).write_text(yaml.safe_dump(config), encoding="utf-8")
    if yaml.safe_load(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError(f"Detector handoff configuration changed: {config_path}")
    args = ["--config", str(config_path), "--experiment", "C_V1", "--profile", "full",
            "--seed", str(seed)]
    if detector_main([*args, "prepare"]) != 0:
        raise RuntimeError(f"Detector preparation or leakage check failed: {config['output']}/logs")
    prepared = Path(config["output"]) / "serengeti" / "C_V1" / f"seed_{seed}" / "full" / "prepared"
    records = read_json(prepared / "items.json")
    composition = read_json(prepared / "composition.json")
    names = yaml.safe_load((prepared / "dataset.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    split_counts = composition["splits"]
    exclusions = read_json(prepared / "exclusions.json")
    kept = sum(row["kind"] == "translation" for row in records["train"])
    withheld = {row["id"] for row in exclusions["excluded"] if row["kind"] == "translation"}
    if kept + len(withheld) != counts["used"] or kept != exclusions["after"]["synthetic"]["images"]:
        raise ValueError("Approved translations must reconcile with detector eligibility and exclusions")
    report = handoff_dir / "validation"
    signature = digest([1, sha256(prepared / "_complete.json"), sha256(approved / "manifest.json"), counts])
    if not reusable(report, signature):
        with build_directory(report, signature) as stage:
            for split, rows in records.items():
                write_json(stage / f"instances_{split}.json", coco_annotations(rows, names, prepared))
            write_json(stage / "provenance.json", {"detector_items": str(prepared / "items.json"),
                       "synthetic_sources": read_json(approved / "manifest.json")})
            write_json(stage / "report.json", dict(
                dataset="C_V1", status="passed", yolo_config=str(prepared / "dataset.yaml"),
                detector_config=str(config_path), coco_image_root=str(prepared), review_counts=counts,
                eligible_translations=kept, excluded_translations=len(withheld),
                exclusion_report=str(prepared / "exclusions.json"),
                splits=split_counts, split_fingerprints=composition["split_fingerprints"],
                checks=["existing split membership", "held-out source identities", "decoded-pixel overlap",
                        "near-duplicate holdout check", "translation geometry and approval checksums",
                        "image-label pairs verified by detector preparation"]))
    return report / "report.json"
