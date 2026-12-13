"""Independent detector and region-structure comparison on fixed GAN validation images."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from gan_geometry import Geometry, read_boxes
from gan_synthetic_qc import detector_predictions, edges
from gan_v2_data import CLASSES, load_v2, pool_index, upstream_dir
from gan_v2_screening import verify_sources
from scripts.gan_illumination_diagnostic import frozen_inventory, image_metrics, verified_v2
from scripts.gan_layout_review import output_path
from scripts.gan_screened import validation_config
from src.demo_inference import cpu_threads
from src.detector_experiments.metrics import iou
from src.gan_inference import NightTranslator
from src.scene_generation.library import yolo_xyxy
from src.scene_generation.storage import checksum, digest, publish, safe_id, stage_input, write_csv, write_json


def match_locations(truth, predictions, threshold=.5):
    candidates = sorted((iou(box, prediction["bbox_xyxy"]), i, j) for i, (_, box) in enumerate(truth)
                        for j, prediction in enumerate(predictions))
    matched, used = {}, set()
    for overlap, i, j in reversed(candidates):
        if overlap < threshold:
            break
        if i not in matched and j not in used:
            matched[i] = {**predictions[j], "truth_iou": overlap}
            used.add(j)
    return matched, len(predictions)-len(used)


def detector_comparison(truth, source, generated):
    before, _ = match_locations(truth, source)
    after, extra = match_locations(truth, generated)
    animals = []
    for index, (cls, box) in enumerate(truth):
        a, b = before.get(index), after.get(index)
        animals.append(dict(class_id=cls, reference_box=box, before=a, after=b,
                            confidence_delta=b["confidence"]-a["confidence"] if a and b else None,
                            source_truth_iou=a["truth_iou"] if a else None, generated_truth_iou=b["truth_iou"] if b else None,
                            pair_iou=iou(a["bbox_xyxy"], b["bbox_xyxy"]) if a and b else None,
                            class_agreement=a["class_id"] == b["class_id"] if a and b else None))
    counts = dict(objects=len(truth), localized=len(after), missed=len(truth)-len(after), unmatched_predictions=extra,
                  correct_class=sum(row["class_id"] == truth[index][0] for index, row in after.items()),
                  class_agreement=sum(item["class_agreement"] is True for item in animals),
                  both_localized=sum(item["pair_iou"] is not None for item in animals),
                  source_only=sum(item["before"] is not None and item["after"] is None for item in animals))
    return counts, animals


def region_structure(source, generated, truth):
    a, b = (edges(np.asarray(image.convert("L"), dtype=np.float32)) for image in (source, generated))
    mask = np.zeros((source.height, source.width), dtype=bool)
    for _, (x1, y1, x2, y2) in truth:
        mask[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))] = True
    mask = mask[1:-1, 1:-1]
    def correlate(region):
        x, y = a[region], b[region]
        if x.size < 49 or min(float(x.std()), float(y.std())) < 1e-6:
            return None
        return float(np.clip(np.corrcoef(x, y)[0, 1], -1., 1.))
    return dict(animal_region_edge_correlation=correlate(mask), background_edge_correlation=correlate(~mask))


def run(cfg, study, output, count, checkpoints, detector):
    import torch

    torch.set_num_threads(cpu_threads())
    dry = study / "cpu_screen"
    dry_hash = stage_input(dry)
    verify_sources(cfg, dry)
    cfg = validation_config(cfg, dry, output, "color", count)
    day, night = frozen_inventory(cfg, pool_index(cfg), count)
    v1_path = cfg["paths"]["v1_checkpoints"] / "40_net_G_A.pth"
    v1 = NightTranslator(v1_path, upstream=upstream_dir(cfg), device="cpu")
    generated = {variant: verified_v2(base, epoch, dry_hash, day, night) for variant, (base, epoch) in checkpoints.items()}
    evidence = {name: dict(checkpoint_sha256=checksum(path), output_sha256=[checksum(p) for p in images])
                for name, (path, images) in generated.items()}
    signature = digest([dry_hash, day, night, v1.metadata, evidence, detector])
    with publish(output, signature) as stage:
        (stage / "images").mkdir()
        inputs, records = [], {}
        for index, (left, right) in enumerate(zip(day, night), 1):
            real, truth = {}, {}
            for label, row in (("real_day", left), ("real_color_night", right)):
                geo = Geometry(**row["geometry"])
                with Image.open(row["source_image"]) as source:
                    real[label] = geo.apply(source.convert("RGB"), Image.Resampling.BICUBIC)
                truth[label] = [(box[0], yolo_xyxy(box, geo.output)) for raw in read_boxes(row["source_label"], len(CLASSES))
                                if (box := geo.box(raw)[0]) is not None]
            with Image.open(left["source_image"]) as source:
                original_v1, _ = v1.translate(source.convert("RGB").crop(tuple(left["geometry"]["crop"])))
            for label, candidate in {**real, "v1_e40": original_v1, **{
                    name: images[index-1] for name, (_, images) in generated.items()}}.items():
                if isinstance(candidate, Path):
                    if checksum(candidate) != evidence[label]["output_sha256"][index-1]:
                        raise ValueError(f"Published validation image changed: {candidate}")
                    with Image.open(candidate) as image:
                        candidate = image.convert("RGB")
                if candidate.size != (256, 256):
                    raise ValueError(f"Invalid matched validation geometry for {label}")
                identity = f"{index:03d}_{label}"
                path = stage / "images" / f"{identity}.png"
                candidate.save(path)
                key = label if label in real else "real_day"
                inputs.append(dict(id=identity, prepared_image=str(path), size=[256, 256],
                                   split="val_night" if label == "real_color_night" else "val_day"))
                structure = {} if label in real else region_structure(real["real_day"], candidate, truth[key])
                metrics = image_metrics(candidate)
                records[identity] = dict(variant=label, source_id=f"{index:03d}_{key}", truth=truth[key], sha256=checksum(path),
                                         photometry=metrics["mean_brightness"], **structure)
        predictions, receipt = detector_predictions(*detector, inputs)
        totals, values, size_counts, details = defaultdict(Counter), defaultdict(lambda: defaultdict(list)), defaultdict(Counter), {}
        continuous = ("animal_region_edge_correlation", "background_edge_correlation", "confidence_delta", "pair_iou",
                      "source_truth_iou", "generated_truth_iou")
        for identity, row in records.items():
            counts, animals = detector_comparison(row["truth"], predictions[row["source_id"]], predictions[identity])
            totals[row["variant"]].update(counts)
            details[identity] = {**row, **counts, "animals": animals, "predictions": predictions[identity]}
            for animal in animals:
                x1, y1, x2, y2 = animal["reference_box"]
                band = "under_1_percent" if (x2-x1)*(y2-y1) < 256**2*.01 else "at_least_1_percent"
                after = animal["after"]
                size_counts[row["variant"], band].update(objects=1, missed=after is None,
                        correct_class=after is not None and after["class_id"] == animal["class_id"])
            for metrics in [row, *animals]:
                for name in continuous:
                    if metrics.get(name) is not None:
                        values[row["variant"]][name].append(metrics[name])
        summaries = []
        for variant, counts in sorted(totals.items()):
            summary = dict(variant=variant, images=count, **counts)
            for name in continuous:
                samples = values[variant][name]
                summary.update({f"median_{name}": float(np.median(samples)) if samples else None, f"n_{name}": len(samples)})
            summaries.append(summary)
        write_csv(stage / "summary.csv", summaries, tuple(summaries[0]))
        write_csv(stage / "box_size.csv", (dict(variant=v, area_band=b, **c) for (v, b), c in sorted(size_counts.items())),
                  ("variant", "area_band", "objects", "missed", "correct_class"))
        write_json(stage / "per-image.json", details)
        write_json(stage / "comparison.json", dict(screen_sha256=dry_hash, detector=receipt, day=day, real_night=night,
                   v1_checkpoint_sha256=v1.metadata["sha256"], v2=evidence, summaries=summaries,
                   limitations="Real day and night rows calibrate detector reliability at the published threshold on the same crop geometry. Unmatched detections are hallucination candidates; agreement does not establish anatomy."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--fresh-run", required=True)
    parser.add_argument("--warm-run", required=True)
    parser.add_argument("--output-id", required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--detector-root", type=Path, required=True)
    parser.add_argument("--detector-run", type=Path, required=True)
    parser.add_argument("--additional-run", action="append", nargs=3, metavar=("LABEL", "RUN_ID", "EPOCH"), default=[])
    args = parser.parse_args()
    study = output_path(ROOT / "results/gan_auto", safe_id(args.study_id))
    checkpoints = {"fresh_e50": (study / "training" / safe_id(args.fresh_run), 50), **{
        f"warm_e{epoch}": (study / "training" / safe_id(args.warm_run), epoch) for epoch in (5, 10, 20, 30)}}
    for label, run_id, epoch in args.additional_run:
        if label in checkpoints or label in {"v1_e40", "real_day", "real_color_night"}:
            parser.error(f"Duplicate comparison label: {label}")
        checkpoints[safe_id(label)] = (study / "training" / safe_id(run_id), int(epoch))
    output = output_path(study, "semantic_evaluation", safe_id(args.output_id))
    run(load_v2("configs/gan_v2.yaml"), study, output, args.count, checkpoints,
        (args.detector_root.resolve(), args.detector_run.resolve()))
    print(f"Published semantic validation comparison at {output}")


if __name__ == "__main__":
    main()
