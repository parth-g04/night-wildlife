"""Build a read-only evidence bundle from NightWildlife publications."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from types import SimpleNamespace

from .common import ROOT
from .demo_artifacts import (ARTIFACT_ERRORS, detector_roots, number, per_class_metrics,
                             read_detector_run, read_evaluation, safe_file)
from .scene_generation.storage import checksum, digest, publish, write_json


DETECTOR_ID = "dataset experiment seed profile detector isolation"
EVALUATION_ID = "stage mode protocol inventory validation_inventory comparison_group"
TABLES = {
    "detector_training": f"run {DETECTOR_ID} evaluator epoch metric value source",
    "detector_evaluation": (f"run {DETECTOR_ID} {EVALUATION_ID} subset status images objects "
                            "mAP50 mAP50-95 precision recall f1 operating_confidence match_iou "
                            "latency_mean_ms latency_median_ms latency_p95_ms count_mae source"),
    "detector_per_class": (f"run {DETECTOR_ID} {EVALUATION_ID} subset species "
                           "AP50 AP50-95 objects precision recall source"),
    "detector_pr": f"run {DETECTOR_ID} {EVALUATION_ID} subset species iou recall precision source",
    "detector_historical": "stage protocol experiment split precision recall mAP50 mAP50-95 source",
    "dataset_distribution": "prepared dataset experiment seed profile split fingerprint dimension label count source",
    "handoff_validation": "handoff status dataset metric value source",
    "gan_checkpoints": ("run model epoch style samples_per_domain seed fid kid_mean kid_std kid_subset_size "
                        "kid_subsets small_sample_fid mean_grayscale_ssim feature_extractor weights_sha256 "
                        "input_resize feature_resize software comparison_group source_inventory "
                        "reference_inventory generated_geometry checkpoint_sha256 inference_source sample_manifest source"),
    "gan_loss": "run epoch iteration segment metric value source",
    "scene_comparison": "run version cohort dimension metric value source",
    "scene_screening": "run scene status dimension metric value source",
    "scene_assets": "run cohort species asset_id source_id appearances source",
    "scene_instances": ("run cohort scene illumination background species asset_id source_id contact_x "
                        "contact_y contact_y_fraction height_fraction scale original_luma matched_luma "
                        "local_luma matched_minus_local_luma source"),
    "scene_pairs": ("run cohort scene illumination first_species second_species first_asset second_asset "
                    "contact_y_gap_fraction first_to_second_height_ratio source"),
}
EVALUATION_STAGE = {"validation": "standalone_validation", "test": "final_test",
                    "stress": "standalone_stress", "cross": "standalone_cross"}


class Evidence:
    def __init__(self):
        self.rows = {name: [] for name in TABLES}
        self.sources = {}
        self.issues = []
        self.roots = {}
        self.coverage = {}

    def issue(self, path, detail):
        self.issues.append({"path": str(path), "detail": str(detail)})

    def record(self, path, payload, role, **metadata):
        key = str(path)
        entry = dict(sha256=sha256(payload).hexdigest(), bytes=len(payload), role=role, **metadata)
        if key in self.sources and self.sources[key]["sha256"] != entry["sha256"]:
            raise ValueError(f"Source changed during collection: {path}")
        self.sources[key] = entry
        return entry["sha256"]

    def published(self, stage, filename, *, signature_only=False):
        marker_path = safe_file(stage, "_complete.json")
        marker_bytes = marker_path.read_bytes()
        marker = json.loads(marker_bytes)
        if not marker.get("signature"):
            raise ValueError(f"Missing publication signature: {stage}")
        path = safe_file(stage, filename)
        payload = path.read_bytes()
        files = marker.get("files")
        if files is not None:
            if sha256(payload).hexdigest() != files.get(filename):
                raise ValueError(f"Published artifact checksum changed: {path}")
        elif not signature_only:
            raise ValueError(f"Missing publication file checksums: {stage}")
        data = json.loads(payload)
        self.record(marker_path, marker_bytes, "publication_marker")
        self.record(path, payload, "published_artifact", publication=str(marker_path),
                    integrity="verified_file_checksum" if files is not None else "signature_marker_only")
        return data

    def add(self, table, **row):
        self.rows[table].append(row)


def collect_detectors(evidence, results, extra):
    paths = SimpleNamespace(results=results, detector_roots=extra)
    roots = sorted({root.resolve() for root in detector_roots(paths)})
    evidence.roots["detector"] = [str(root) for root in roots]
    evidence.coverage["detector_runs"] = []
    evidence.coverage["prepared_datasets"] = []
    handoffs = {stage.parent for stage in results.glob("gan_deadline/*/handoffs/*/validation")}
    handoffs.update(root.parent for root in roots if root.name == "detector" and (root.parent / "validation").is_dir())
    evidence.roots["handoff"] = []
    for handoff in sorted(handoffs):
        stage = handoff / "validation"
        try:
            report = evidence.published(stage, "report.json", signature_only=True)
            if report.get("dataset") != "C_V1" or report.get("status") != "passed":
                raise ValueError("Unrecognized approved C_V1 handoff receipt")
            evidence.roots["handoff"].append(str(handoff))
            for metric, value in flatten(report):
                evidence.add("handoff_validation", handoff=str(handoff), status=report["status"],
                             dataset=report["dataset"], metric=metric, value=value, source=str(stage / "report.json"))
        except ARTIFACT_ERRORS as exc:
            evidence.issue(stage, exc)
    for root in roots:
        for marker in sorted(root.glob("*/*/seed_*/*/prepared/_complete.json")):
            try:
                collect_prepared(evidence, root, marker.parent)
            except ARTIFACT_ERRORS as exc:
                evidence.issue(marker, exc)
        for marker in sorted(root.glob("*/*/seed_*/*/*/training/_complete.json")):
            try:
                folder = marker.parent.parent
                if not folder.resolve().is_relative_to(root):
                    raise ValueError("Detector run escapes its registered root")
                run = read_detector_run(root, folder)
                collect_detector(evidence, run)
            except ARTIFACT_ERRORS as exc:
                evidence.issue(marker, exc)


def collect_prepared(evidence, root, stage):
    if not stage.resolve().is_relative_to(root):
        raise ValueError("Prepared dataset escapes its registered root")
    dataset, experiment, seed, profile, _ = stage.relative_to(root).parts
    seed = int(seed.removeprefix("seed_"))
    composition = evidence.published(stage, "composition.json")
    if (dataset, seed, profile) != (composition["dataset"], composition["seed"], composition["profile"]):
        raise ValueError("Composition and prepared dataset path disagree")
    evidence.coverage["prepared_datasets"].append(str(stage))
    for split, values in composition["splits"].items():
        for dimension, counts in values.items():
            for label, count in (counts.items() if isinstance(counts, dict) else ((dimension, counts),)):
                evidence.add("dataset_distribution", prepared=str(stage), dataset=dataset, experiment=experiment,
                             seed=seed, profile=profile, split=split, dimension=dimension, label=label,
                             fingerprint=composition.get("split_fingerprints", {}).get(split), count=number(count),
                             source=str(stage / "composition.json"))


def collect_detector(evidence, run):
    context = {key: getattr(run, key) for key in DETECTOR_ID.split()}
    context["run"] = str(run.folder)
    coverage = {**context, "checkpoint_sha256": run.checkpoint_hash,
                "training_publication_sha256": run.training_hash,
                "prepared_publication_sha256": run.prepared_hash,
                "evaluation": {mode: "unpublished" for mode in EVALUATION_STAGE}}
    evidence.coverage["detector_runs"].append(coverage)
    stage = run.folder / "training"
    evidence.published(stage, "training.json")
    evidence.published(stage, "composition.json")
    faster = run.detector == "fasterrcnn_r50_fpn"
    evaluator = "Torchvision + COCO AP" if faster else "Ultralytics"
    try:
        history = evidence.published(stage, "history.json")
        if not isinstance(history, list) or not all(isinstance(row, dict) for row in history):
            raise ValueError("Invalid trainer history")
        for row in history:
            epoch = number(row.get("epoch"))
            if epoch is None or epoch <= 0 or int(epoch) != epoch:
                evidence.issue(stage / "history.json", "Skipped a history row without a valid epoch")
                continue
            for key, value in row.items():
                if key != "epoch":
                    evidence.add("detector_training", **context, evaluator=evaluator, epoch=int(epoch),
                                 metric=key, value=number(value), source=str(stage / "history.json"))
        coverage["trainer_history"] = "published"
    except ARTIFACT_ERRORS as exc:
        coverage["trainer_history"] = "unavailable"
        evidence.issue(stage / "history.json", exc)
    for stage in run.evaluation_paths:
        mode = stage.name.removeprefix("evaluate_")
        try:
            expected = read_evaluation(run, stage)
            record = evidence.published(stage, "metrics.json")
            if expected != record:
                raise ValueError("Evaluation changed while collecting evidence")
            collect_evaluation(evidence, context, stage, record)
            coverage["evaluation"][mode] = "published"
        except ARTIFACT_ERRORS as exc:
            coverage["evaluation"][mode] = "invalid"
            evidence.issue(stage, exc)


def collect_evaluation(evidence, context, stage, record):
    mode = record["mode"]
    group = digest([context["dataset"], context["profile"], context["seed"], context["isolation"],
                    record["protocol"], mode, record["evaluation_inventory"], record["metric_definition"],
                    record.get("harmonization")])
    identity = dict(**context, mode=mode, stage=EVALUATION_STAGE[mode], protocol=record["protocol"],
                    inventory=record["evaluation_inventory"], validation_inventory=record.get("validation_inventory"),
                    comparison_group=group, source=str(stage / "metrics.json"))
    subsets = record["subsets"]
    for subset in dict.fromkeys(("all", "day", "dusk", "night", *subsets)):
        summary = subsets.get(subset, {})
        status = summary.get("status", "unpublished")
        ap = summary.get("ap", {}) if status == "complete" else {}
        operating = summary.get("operating", {}) if status == "complete" else {}
        latency = summary.get("latency_ms", {}) if status == "complete" else {}
        evidence.add("detector_evaluation", **identity, subset=subset, status=status,
                     images=number(summary.get("images")), objects=number(summary.get("objects")),
                     **{key: number(ap.get(key)) for key in ("mAP50", "mAP50-95")},
                     **{key: number(operating.get(key)) for key in ("precision", "recall", "f1", "count_mae")},
                     **{f"latency_{key}_ms": number(latency.get(key)) for key in ("mean", "median", "p95")},
                     operating_confidence=number(record.get("operating_confidence")),
                     match_iou=number(record["metric_definition"].get("match_iou")))
        if status != "complete":
            continue
        for row in per_class_metrics(summary):
            evidence.add("detector_per_class", **identity, subset=subset, species=row["Species"],
                         **{"AP50-95": row["AP50–95"], "AP50": row["AP50"], "objects": row.get("Objects"),
                            "precision": row.get("Precision"), "recall": row.get("Recall")})
        for species, curve in ap.get("pr_curves", {}).items():
            recall, precision = curve["recall"], curve["precision"]
            if len(recall) != len(precision) or any(number(point) is None for point in (*recall, *precision)):
                evidence.issue(identity["source"], f"Invalid PR samples for {subset}/{species}")
                continue
            for x, y in zip(recall, precision):
                evidence.add("detector_pr", **identity, subset=subset, species=species, iou=0.50,
                             recall=number(x), precision=number(y))


def collect_historical(evidence, path):
    payload = path.read_bytes()
    evidence.record(path, payload, "historical_baseline")
    for row in csv.DictReader(payload.decode("utf-8-sig").splitlines()):
        evidence.add("detector_historical", stage="historical", protocol="legacy Ultralytics baseline",
                     experiment=row["experiment"], split=row["split"], source=str(path),
                     **{key: number(row.get(key)) for key in ("precision", "recall", "mAP50", "mAP50-95")})


GAN_EPOCH = re.compile(r"\(epoch:\s*(\d+),\s*iters:\s*(\d+),[^)]*\)\s*(.*)")
GAN_LOSS = re.compile(r"([\w]+):\s*([-+\d.eE]+)")


def collect_gan(evidence, results, extra):
    roots = sorted({path.resolve() for path in (
        results / "gan_v2", *results.glob("gan_deadline/*/v2/*/results"), *extra) if path.is_dir()})
    evidence.roots["gan"] = list(map(str, roots))
    for root in roots:
        for marker in sorted(root.glob("evaluation/*/*/_complete.json")):
            try:
                collect_gan_metrics(evidence, root, marker.parent)
            except ARTIFACT_ERRORS as exc:
                evidence.issue(marker, exc)
    logs = set()
    for root in roots:
        for log in root.glob("runs/*/training.log"):
            native = log.parent / "checkpoints" / log.parent.name / "loss_log.txt"
            logs.add(native if native.is_file() else log)
        logs.update(root.glob("runs/*/checkpoints/*/loss_log.txt"))
    logs.update(results.glob("gan_checkpoints/*/loss_log.txt"))
    for log in sorted(logs):
        try:
            collect_gan_loss(evidence, log)
        except OSError as exc:
            evidence.issue(log, exc)


def collect_gan_metrics(evidence, root, stage):
    if not stage.resolve().is_relative_to(root):
        raise ValueError("GAN evaluation escapes its configured root")
    row = evidence.published(stage, "metrics.json", signature_only=True)
    samples = evidence.published(stage, "sample_manifest.json", signature_only=True)
    model = row["model"]
    if model != stage.parent.name:
        raise ValueError("GAN model and evaluation path disagree")
    styles = {"v1_mixed": "mixed", "v1_against_ir": "ir", "v2_ir_pilot": "ir", "v2_ir_full": "ir",
              "v2_color_pilot": "color", "v2_color_full": "color"}
    style = styles.get(model)
    generated, reference = samples["generated"], samples["reference"]
    count = number(row.get("samples_per_domain"))
    if count != len(generated) or count != len(reference) or count < 2 or (
            any(r["split"] != "val_day" for r in generated) or any(r["split"] != "val_night" for r in reference)):
        raise ValueError("GAN sample manifest and evaluation protocol disagree")
    inventory = digest([r["source_image"] for r in generated])
    geometry = digest([(r["source_image"], r["geometry"]) for r in generated])
    reference_inventory = digest([(r["source_image"], r["geometry"]) for r in reference])
    software = {k: v for k, v in row.get("software", {}).items() if k != "scikit-image"}
    protocol = [style, count, row.get("seed"), row.get("kid_subset_size"), row.get("kid_subsets"),
                row.get("feature_extractor"), row.get("weights_sha256"), row.get("input_resize"),
                row.get("feature_resize"), software]
    group = digest([inventory, reference_inventory, protocol]) if all(v is not None for v in protocol) else None
    epoch = number(row.get("epoch"))
    if epoch is None or epoch < 1 or int(epoch) != epoch or stage.name.split("_", 1)[0] != str(int(epoch)):
        raise ValueError("GAN epoch and evaluation path disagree")
    inference = root / ("compare_v1" if model.startswith("v1_") else f"validation/{model}") / str(int(epoch))
    provenance = {}
    if (inference / "_complete.json").is_file():
        try:
            info = evidence.published(inference, "inference.json", signature_only=True)
            if number(info["epoch"]) != epoch or inference.resolve() != Path(samples["generated_root"]).resolve():
                raise ValueError("GAN inference provenance disagrees with the sample manifest")
            provenance = {"checkpoint_sha256": info["sha256"], "inference_source": str(inference / "inference.json")}
        except ARTIFACT_ERRORS as exc:
            evidence.issue(inference, exc)
    fields = ("seed", "fid", "kid_mean", "kid_std", "kid_subset_size", "kid_subsets", "mean_grayscale_ssim")
    evidence.add("gan_checkpoints", run=str(root), model=model, epoch=int(epoch), style=style,
                 samples_per_domain=count, **{key: number(row.get(key)) for key in fields},
                 **{key: row.get(key) for key in ("small_sample_fid", "feature_extractor", "weights_sha256",
                                                   "input_resize", "feature_resize")},
                 software=json.dumps(row.get("software", {}), sort_keys=True), comparison_group=group,
                 source_inventory=inventory, reference_inventory=reference_inventory, generated_geometry=geometry,
                 **provenance, sample_manifest=str(stage / "sample_manifest.json"), source=str(stage / "metrics.json"))


def collect_gan_loss(evidence, path):
    payload = path.read_bytes()
    evidence.record(path, payload, "native_training_log", integrity="snapshot_only")
    previous = None
    segment = 0
    for line in payload.decode("utf-8", errors="replace").splitlines():
        if match := GAN_EPOCH.search(line):
            point = int(match[1]), int(match[2])
            if previous is None or point <= previous:
                segment += 1
            previous = point
            for metric, value in GAN_LOSS.findall(match[3]):
                if number(value) is not None:
                    evidence.add("gan_loss", run=str(path.parent), epoch=point[0], iteration=point[1], segment=segment,
                                 metric=metric, value=number(value), source=str(path))


def flatten(values, prefix=""):
    for key, value in values.items():
        label = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            yield from flatten(value, label)
        elif value is None or number(value) is not None:
            yield label, number(value)


def collect_scenes(evidence, results, extra):
    roots = sorted({path.resolve() for path in (*results.glob("scene_generation/*"), *extra) if path.is_dir()})
    evidence.roots["scene"] = []
    for root in roots:
        if not any((root / stage / "_complete.json").is_file() for stage in ("compose", "screen", "compare")):
            continue
        evidence.roots["scene"].append(str(root))
        for stage, filename, handler in (
            ("compare", "report.json", scene_comparison), ("screen", "report.json", scene_screening),
            ("compose", "items.json", scene_instances), ("screen", "items.json", scene_instances),
            ("export", "report.json", scene_export),
        ):
            if not (root / stage / "_complete.json").is_file():
                continue
            try:
                values = evidence.published(root / stage, filename)
                handler(evidence, root, stage, str(root / stage / filename), values)
            except ARTIFACT_ERRORS as exc:
                evidence.issue(root / stage / filename, exc)


def scene_comparison(evidence, root, stage, source, values):
    for version in ("v1", "v2"):
        for metric, value in flatten(values[version]):
            dimension, _, _ = metric.partition("/")
            if dimension in {"category_counts", "animal_counts", "illumination", "distinct_assets",
                             "distinct_backgrounds", "distinct_locations"}:
                cohort = "rendered" if version == "v1" else "review_candidates"
            elif dimension in {"ground_contact_violations", "truncation_flags", "overlap_violations",
                               "illumination_mismatch_flags", "measured_scenes"}:
                cohort = "measurable_rendered"
            else:
                cohort = "pipeline"
            evidence.add("scene_comparison", run=str(root), version=version, cohort=cohort,
                         dimension=dimension, metric=metric, value=value, source=source)


def scene_screening(evidence, root, stage, source, values):
    for metric, value in flatten(values["aggregate"]):
        evidence.add("scene_screening", run=str(root), dimension="aggregate", metric=metric, value=value, source=source)
    for scene in values["scenes"]:
        context = dict(run=str(root), scene=scene["id"], status=scene["status"], source=source)
        for metric, value in flatten(scene.get("measurements", {})):
            evidence.add("scene_screening", **context, dimension="measurement", metric=metric, value=value)
        for key in ("flags", "exclusion_reasons"):
            for reason in scene.get(key, []):
                evidence.add("scene_screening", **context, dimension=key, metric=reason, value=1)


def scene_export(evidence, root, stage, source, values):
    for metric, value in flatten(values):
        evidence.add("scene_comparison", run=str(root), version="v2" if (root / "screen").is_dir() else "v1",
                     cohort="export", dimension="export", metric=metric, value=value, source=source)


def scene_instances(evidence, root, stage, source, scenes):
    cohort = "rendered" if stage == "compose" else "review_candidates"
    use = Counter()
    for scene in scenes:
        context = dict(run=str(root), cohort=cohort, scene=scene["id"], illumination=scene.get("illumination"), source=source)
        height = scene["size"][1]
        instances = []
        for obj in scene["instances"]:
            provenance = obj.get("source", {})
            image_id = provenance.get("image_id")
            original = f"{provenance.get('dataset', '')}/{image_id}" if image_id is not None else None
            species, asset = obj["class"], obj["asset_id"]
            use[species, asset, original] += 1
            placement, appearance = obj.get("placement", {}), obj.get("appearance", {})
            x, y = placement.get("contact_px", (None, None))
            depth = y / (height - 1) if y is not None and height > 1 else None
            scale_height = number(placement.get("height_fraction"))
            luma = {key: number(appearance.get(key)) for key in ("original_luma", "matched_luma", "local_luma")}
            matched, local = luma["matched_luma"], luma["local_luma"]
            evidence.add("scene_instances", **context, background=scene["background"]["id"], species=species,
                         asset_id=asset, source_id=original, contact_x=x, contact_y=y, contact_y_fraction=depth,
                         height_fraction=scale_height, scale=number(placement.get("scale")), **luma,
                         matched_minus_local_luma=matched-local if matched is not None and local is not None else None)
            if depth is not None and scale_height and scale_height > 0:
                instances.append((species, asset, depth, scale_height))
        for a, b in combinations(sorted(instances), 2):
            evidence.add("scene_pairs", **context, first_species=a[0], second_species=b[0], first_asset=a[1],
                         second_asset=b[1], contact_y_gap_fraction=abs(a[2]-b[2]), first_to_second_height_ratio=a[3]/b[3])
    for (species, asset, original), count in use.items():
        evidence.add("scene_assets", run=str(root), cohort=cohort, species=species, asset_id=asset,
                     source_id=original, appearances=count, source=source)


def grouped(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups.items()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results", help="Published results directory")
    parser.add_argument("--detector-root", type=Path, action="append", default=[], help="Extra registered detector root")
    parser.add_argument("--gan-root", type=Path, action="append", default=[], help="Extra GAN results root")
    parser.add_argument("--scene-run", type=Path, action="append", default=[], help="Extra scene run directory")
    parser.add_argument("--output", type=Path, required=True, help="New report directory")
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution (default 300)")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() or args.dpi < 150:
        parser.error("Choose a new output directory and at least 150 DPI")

    results = args.results.resolve()
    evidence = Evidence()
    collect_detectors(evidence, results, args.detector_root)
    collect_historical(evidence, ROOT / "docs" / "baseline_comparison.csv")
    collect_gan(evidence, results, args.gan_root)
    collect_scenes(evidence, results, args.scene_run)
    for roots in evidence.roots.values():
        for root in roots:
            if output.is_relative_to(Path(root)):
                parser.error(f"Choose a report directory outside the source run {root}")
    for kind, candidates in (("detector", args.detector_root), ("gan", args.gan_root), ("scene", args.scene_run)):
        for candidate in candidates:
            if str(candidate.resolve()) not in evidence.roots[kind]:
                evidence.issue(candidate, f"No recognized {kind} root")

    from .report_evidence_plots import Charts

    code = {path.name: checksum(path) for path in (Path(__file__), Path(__file__).with_name("report_evidence_plots.py"))}
    signature = digest([evidence.sources, code, args.dpi])
    with publish(output, signature) as stage:
        products = {}
        for name, rows in evidence.rows.items():
            filename = f"{name}.csv"
            with (stage / filename).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=TABLES[name].split())
                writer.writeheader()
                writer.writerows(rows)
            products[filename] = {"rows": len(rows), "sources": sorted({row["source"] for row in rows})}
        charts = Charts(stage, args.dpi)
        charts.render(evidence.rows)
        products.update(charts.products)
        for filename, item in products.items():
            item["sha256"] = checksum(stage / filename)
        write_json(stage / "evidence_manifest.json", dict(
            schema=1, results=str(results), png_dpi=args.dpi, collector_sha256=code, matplotlib=charts.version,
            roots=evidence.roots, sources=evidence.sources, coverage=evidence.coverage, issues=evidence.issues,
            outputs=products, empty_tables=[name for name, rows in evidence.rows.items() if not rows]))
    print(f"Wrote {len(products)} report files to {output}. See evidence_manifest.json for coverage and issues.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
