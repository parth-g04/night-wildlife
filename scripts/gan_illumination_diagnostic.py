"""Compare learned and simulated day-to-night outputs on frozen validation inputs."""

import argparse
from collections import Counter
from io import BytesIO
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from augment_night import simulate_night
from gan_geometry import Geometry, images_in, read_boxes
from gan_v2_audit import sheet
from gan_v2_cycle import eligible_layouts, ranked_validation, rank_validation_locations, source_rows
from gan_v2_data import CLASSES, candidate_index, layouts, load_v2, pool_index, reviewed_illumination, upstream_dir
from gan_v2_screening import classify, verify_sources
from scripts.gan_screened import model_checkpoint, validation_config
from src.common import load_config
from src.demo_inference import decode_upload, translated, translator
from src.gan_illumination import illumination_metrics
from src.gan_inference import NightTranslator
from src.report_evidence import Evidence, collect_gan_loss
from src.scene_generation.library import yolo_xyxy
from src.scene_generation.storage import assert_file, checksum, digest, publish, read_json, safe_id, stage_input, write_csv, write_json


def image_metrics(image, source=None):
    rgb = np.asarray(image.convert("RGB"))
    gray = np.asarray(image.convert("L"))
    values = illumination_metrics(rgb, rgb=True)
    total = rgb.astype(float).sum(axis=2)
    valid = total >= 12
    shares = (rgb[valid]/total[valid, None]).mean(axis=0) if valid.any() else [None]*3
    values.update(zip(("red_chromaticity", "green_chromaticity", "blue_chromaticity"), (None if x is None else float(x) for x in shares)))
    values["color_night_heuristic"] = classify("train_night", values) == "night_color"
    values["luminance_p10"], values["luminance_p50"], values["luminance_p90"] = map(float, np.percentile(gray, [10, 50, 90]))
    values["near_black_pct"] = float((gray <= 3).mean()*100)
    values["near_white_pct"] = float((gray >= 252).mean()*100)
    values["luminance_histogram_8bit"] = np.bincount(gray.ravel(), minlength=256).tolist()
    if source is not None:
        source_rgb = np.asarray(source.convert("RGB"), dtype=np.int16)
        source_gray = np.asarray(source.convert("L"), dtype=np.int16)
        delta = np.abs(source_rgb - rgb.astype(np.int16))
        try:
            from skimage.metrics import structural_similarity
        except ImportError:
            ssim = None
        else:
            ssim = float(structural_similarity(source_gray, gray, data_range=255))
        values.update(rgb_mae=float(delta.mean()), unchanged_pixels_pct=float((delta.max(axis=2) == 0).mean()*100),
                      mean_luminance_delta=float((gray.astype(np.int16)-source_gray).mean()),
                      grayscale_ssim=ssim)
    return values


def frozen_inventory(cfg, pool, count):
    assigned = layouts(cfg, pool)
    day = ranked_validation(cfg, pool)
    review = reviewed_illumination(cfg, pool)
    night = sorted((pool[key] for key, value in review.items() if key[0] == "val_night" and value == "night_color"),
                   key=lambda entry: entry.image.name)
    night = rank_validation_locations(cfg, eligible_layouts(cfg, pool, night))[:count]
    if len(day) != count or len(night) != count:
        raise ValueError("Validation sample does not match the requested balanced colour inventory")
    return [list(source_rows(cfg, entries, 256, assigned)) for entries in (day, night)]


def v1_evidence(cfg, stage, pool):
    paths = cfg["paths"]
    checkpoints = paths["v1_checkpoints"]
    files = sorted(checkpoints.glob("*_net_G_A.pth"))
    sources = [checkpoints / "train_opt.txt", checkpoints / "loss_log.txt"]
    domains = {}
    queues = candidate_index(cfg, pool)
    for side, split in (("A", "train_day"), ("B", "train_night")):
        path = paths["v1_dataset"] / f"train{side}"
        if path.is_dir():
            actual = {p.resolve() for p in images_in(path)}
            expected = {row.image.resolve() for row in pool.values() if row.pool == split}
            domains[side] = dict(path=str(path), expected_split=split, actual_count=len(actual), exact_source_membership=actual == expected)
            if side == "B":
                domains[side]["current_heuristic_labels_for_linked_sources"] = dict(Counter(
                    queues[key] for key, item in pool.items() if item.pool == split and item.image.resolve() in actual))
        else:
            domains[side] = dict(path=str(path), expected_split=split, available=False)
    evidence = Evidence()
    for path in sources:
        if path.is_file():
            (stage / path.name).write_bytes(path.read_bytes())
            if path.name == "loss_log.txt":
                collect_gan_loss(evidence, path)
    loss_rows = evidence.rows["gan_loss"]
    if loss_rows:
        write_csv(stage / "training-loss.csv", loss_rows, tuple(loss_rows[0]))
    write_json(stage / "v1-training-evidence.json", dict(domains=domains, loss_observations=len(loss_rows),
               generators={path.name: checksum(path) for path in files},
               discriminators=sorted(path.name for path in checkpoints.glob("*_net_D_*.pth")),
               logs={str(path): checksum(path) if path.is_file() else None for path in sources}))


def verified_v2(base, epoch, dry_hash, day, night):
    recipe, run, checkpoint = model_checkpoint(base, "color", epoch)
    record = base / "results" / "matched-validation" / str(epoch)
    stage_input(record)
    comparison = read_json(record / "comparison.json")
    manifest = base / "results" / "evaluation" / run.name / f"{epoch}_n{len(day)}_paired" / "sample_manifest.json"
    assert_file(manifest, comparison["artifacts"][str(manifest)])
    saved = read_json(manifest)
    if (recipe["dry_run_sha256"] != dry_hash or comparison["v2_sha256"] != checksum(checkpoint)
            or digest(saved["reference"]) != digest(night) or any(digest({k: actual[k] for k in row}) != digest(row)
                 for actual, row in zip(saved["generated"], day)) or len(saved["generated"]) != len(day)):
        raise ValueError("V2 comparison differs from the fixed validation sources, geometry, or references")
    package = Path(saved["generated_root"])
    expected = base / "results" / "validation" / run.name / str(epoch)
    if package != expected or not (package / "_complete.json").is_file():
        raise ValueError("V2 validation publication is missing or inconsistent")
    return checkpoint, [package / "fake" / row["generated_name"] for row in saved["generated"]]


def shape_pairs(stage, records, images, detector):
    if detector is None:
        return
    from gan_synthetic_qc import agreement, detector_predictions

    inputs = [dict(id=item["sample"], prepared_image=str(stage / item["file"]), size=[256, 256], split="val_day")
              for item in records if item["variant"] != "real_color_night"]
    predictions, receipt = detector_predictions(*detector, inputs)
    for item in records:
        if item["variant"] not in {"real_day", "real_color_night"} and item["sample"] in images:
            reference, truth = images[item["sample"]]
            item["detector_agreement"] = agreement(truth, predictions[reference], predictions[item["sample"]])
    write_json(stage / "detector-agreement.json", dict(detector=receipt, predictions=predictions,
               pairs={item["sample"]: item["detector_agreement"] for item in records if "detector_agreement" in item}))


def diagnose(cfg, dry, output, count, epochs, sim_cfg, v2=None, detector=None):
    dry_hash = stage_input(dry)
    verify_sources(cfg, dry)
    upstream = upstream_dir(cfg)
    cfg = validation_config(cfg, dry, output, "color", count)
    pool = pool_index(cfg)
    day, night = frozen_inventory(cfg, pool, count)
    checkpoints = {str(epoch): cfg["paths"]["v1_checkpoints"] / f"{epoch}_net_G_A.pth" for epoch in epochs}
    checkpoints["40"] = cfg["paths"]["v1_checkpoints"] / "40_net_G_A.pth"
    metadata = {epoch: checksum(path) for epoch, path in checkpoints.items()}
    v2 = verified_v2(*v2, dry_hash, day, night) if v2 else None
    v2_assets = [*v2[1], v2[0]] if v2 else []
    signature = digest([dry_hash, day, night, metadata, sim_cfg, {str(path): checksum(path) for path in v2_assets}, detector])
    with publish(output, signature) as stage:
        v1 = translator(SimpleNamespace(gan_checkpoint=checkpoints["40"], cyclegan=upstream))
        records, detector_pairs = [], {}
        for i, (source, ref) in enumerate(zip(day, night), 1):
            photo = decode_upload(Path(source["source_image"]).read_bytes())
            geometry = Geometry(**source["geometry"])
            with Image.open(source["source_image"]) as raw:
                raw = raw.convert("RGB")
            native_crop = raw.crop(tuple(geometry.crop))
            day_square = v1.preprocess(native_crop)
            with Image.open(ref["source_image"]) as image:
                reference = Geometry(**ref["geometry"]).apply(image.convert("RGB"), Image.Resampling.BICUBIC)
            sim = v1.preprocess(simulate_night(raw, seed=cfg["seed"]+i-1, cfg=sim_cfg).crop(tuple(geometry.crop)))
            payload, app_meta = translated(v1, photo)
            with Image.open(BytesIO(payload)) as image:
                app_image = image.convert("RGB")
            v1_match, _ = v1.translate(native_crop)
            app_input = v1.preprocess(photo)
            boxes = read_boxes(source["source_label"], len(CLASSES))
            truth = [(b[0], yolo_xyxy(b, day_square.size)) for box in boxes if (b := geometry.box(box)[0])]
            variants = {"real_day": (day_square, None), "real_color_night": (reference, None), "simnight": (sim, day_square),
                        "v1_e40": (v1_match, day_square), "v1_e40_application": (app_image, app_input)}
            if v2:
                with Image.open(v2[1][i-1]) as image:
                    variants["v2"] = (image.convert("RGB"), day_square)
            for variant, (image, original) in variants.items():
                identifier = f"{i:03d}_{variant}"
                path = stage / "images" / f"{identifier}.png"
                path.parent.mkdir(exist_ok=True)
                image.save(path)
                records.append(dict(sample=identifier, variant=variant, index=i, file=path.relative_to(stage).as_posix(),
                                    sha256=checksum(path), **image_metrics(image, original)))
                if variant not in {"real_day", "real_color_night", "v1_e40_application"}:
                    detector_pairs[identifier] = (f"{i:03d}_real_day", truth)
            app_path = stage / "images" / f"{i:03d}_app_native.png"
            app_path.write_bytes(payload)
            (stage / "app-trace").mkdir(exist_ok=True)
            write_json(stage / "app-trace" / f"{i:03d}.json", dict(source_sha256=checksum(source["source_image"]),
                       app_png_sha256=checksum(app_path), model_eval=not v1.model.training, **app_meta))
        for epoch, path in checkpoints.items():
            if epoch == "40":
                continue
            model = NightTranslator(path, upstream=upstream)
            for i, source in enumerate(day, 1):
                with Image.open(source["source_image"]) as image:
                    native = image.convert("RGB").crop(tuple(source["geometry"]["crop"]))
                generated, _ = model.translate(native)
                identifier = f"{i:03d}_v1_e{epoch}"
                relative = f"images/{identifier}.png"
                generated.save(stage / relative)
                records.append(dict(sample=identifier, variant=f"v1_e{epoch}", index=i, file=relative,
                                    sha256=checksum(stage / relative), **image_metrics(generated, model.preprocess(native))))
            del model
        for epoch, checkpoint in checkpoints.items():
            assert_file(checkpoint, metadata[epoch])
        shape_pairs(stage, records, detector_pairs, detector)
        grid_variants = ["real_day", "simnight", "v1_e40", *(["v2"] if v2 else []), "real_color_night"]
        indexed = {(item["index"], item["variant"]): item for item in records}

        def examples():
            for index in range(1, count+1):
                images = []
                for variant in grid_variants:
                    with Image.open(stage / indexed[index, variant]["file"]) as image:
                        images.append((variant, image.convert("RGB")))
                yield images

        sheet(stage / "matched.png", islice(examples(), count), len(grid_variants))
        v1_evidence(cfg, stage, pool)
        write_json(stage / "inventory.json", dict(dry_run_sha256=dry_hash, day=day, reference=night,
                   v1_checkpoint_sha256=metadata, v2_checkpoint_sha256=checksum(v2[0]) if v2 else None,
                   simnight=dict(source="regenerated validation comparator using existing SimNight kernel", settings=sim_cfg,
                                 seed_formula="study seed + ordered validation index (zero-based)")))
        write_json(stage / "per-image.json", records)
        fields = tuple(dict.fromkeys(key for row in records for key in row if key not in {"luminance_histogram_8bit", "detector_agreement"}))
        write_csv(stage / "per-image.csv", ({key: row.get(key) for key in fields} for row in records), fields)
        summaries = {}
        for variant in sorted({row["variant"] for row in records}):
            group = [row for row in records if row["variant"] == variant]
            summaries[variant] = dict(count=len(group), color_night_heuristic_matches=sum(row["color_night_heuristic"] for row in group),
                  luminance_histogram=np.sum([row["luminance_histogram_8bit"] for row in group], axis=0).tolist(),
                  medians={key: float(np.median([row[key] for row in group])) for key in fields
                           if key not in {"index", "color_night_heuristic"} and all(type(row.get(key)) is float for row in group)})
        write_json(stage / "summary.json", dict(protocol="fixed_color_validation_diagnostic_v1", variants=summaries,
                   ssim_available=any(row.get("grayscale_ssim") is not None for row in records),
                   limits="Small camera-trap validation sample; heuristic colour agreement is not human night-realism assessment"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--diagnostic-id", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--v1-epochs", type=int, nargs="+", default=[40])
    parser.add_argument("--v2-run-id")
    parser.add_argument("--v2-epoch", type=int)
    parser.add_argument("--detector-root", type=Path)
    parser.add_argument("--detector-run", type=Path)
    args = parser.parse_args()
    if bool(args.v2_run_id) != bool(args.v2_epoch) or bool(args.detector_root) != bool(args.detector_run):
        parser.error("Provide both V2 identifiers and both optional detector paths, or omit their respective pairs")
    study = ROOT / "results" / "gan_auto" / safe_id(args.study_id)
    output = study / "illumination_diagnostics" / safe_id(args.diagnostic_id)
    v2 = (study / "training" / safe_id(args.v2_run_id), args.v2_epoch) if args.v2_run_id else None
    detector = (args.detector_root.resolve(), args.detector_run.resolve()) if args.detector_root else None
    diagnose(load_v2("configs/gan_v2.yaml"), study / "cpu_screen", output, args.count, args.v1_epochs,
             load_config("configs/dgx.yaml").get("augment", {}), v2, detector)
    print(f"Published validation illumination diagnosis at {output}")


if __name__ == "__main__":
    main()
