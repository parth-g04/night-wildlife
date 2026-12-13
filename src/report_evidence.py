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
from .demo_artifacts import (ARTIFACT_ERRORS, detector_roots, detector_runtime, number, per_class_metrics,
                             read_detector_run, read_evaluation, safe_file)
from .scene_generation.storage import checksum, digest, publish, write_json


DETECTOR_ID = "dataset experiment seed profile detector isolation"
EVALUATION_ID = "stage mode protocol inventory validation_inventory comparison_group"
REPORT_SUBSETS = ("all", "day", "dusk", "night")
REPORT_ARMS = ("A", "B", "C_V1", "D", "E", "C_V2", "N", "F", "G")
REPORT_MODELS = ("yolov8m", "fasterrcnn_r50_fpn", "rtdetr_l")
TABLES = {
    "detector_runs": f"run {DETECTOR_ID} configured_epochs training_stage_seconds checkpoint_sha256 prepared_sha256 source duration_source",
    "detector_training": f"run {DETECTOR_ID} evaluator epoch metric value source",
    "detector_epoch_endpoints": (f"run {DETECTOR_ID} evaluator train_fingerprint validation_fingerprint metric "
                                 "configured_epochs first_recorded_epoch epoch_1 final_recorded_epoch final delta source"),
    "detector_evaluation": (f"run {DETECTOR_ID} {EVALUATION_ID} configured_epochs comparison_design plan_source subset status images objects "
                            "mAP50 mAP50-95 precision recall f1 operating_confidence match_iou train_fingerprint "
                            "latency_mean_ms latency_median_ms latency_p95_ms count_mae source"),
    "detector_comparisons": (f"comparison axis group run {DETECTOR_ID} {EVALUATION_ID} configured_epochs comparison_design plan_source subset status images objects "
                             "mAP50 mAP50-95 precision recall f1 operating_confidence match_iou train_fingerprint "
                             "latency_mean_ms latency_median_ms latency_p95_ms count_mae source"),
    "detector_per_class": (f"run {DETECTOR_ID} {EVALUATION_ID} subset species "
                           "AP50 AP50-95 objects precision recall source"),
    "detector_pr": f"run {DETECTOR_ID} {EVALUATION_ID} subset species iou recall precision source",
    "detector_historical": "stage protocol experiment split precision recall mAP50 mAP50-95 source",
    "dataset_distribution": "prepared dataset experiment seed profile split fingerprint dimension label count source",
    "prepared_synthetic": "prepared dataset experiment seed profile kind dimension label count source",
    "handoff_validation": "handoff status dataset metric value source",
    "gan_checkpoints": ("run model cohort reference_cohort verification_level admission_sha256 epoch style samples_per_domain seed fid kid_mean kid_std kid_subset_size "
                        "kid_subsets small_sample_fid mean_grayscale_ssim feature_extractor weights_sha256 "
                        "input_resize feature_resize software comparison_group source_inventory "
                        "reference_inventory generated_geometry checkpoint_sha256 inference_source release_source sample_manifest source"),
    "gan_loss": "run epoch iteration segment metric value source",
    "gan_benchmarks": ("run cohort verification_level admission_sha256 style device epochs elapsed_seconds day_images night_images steps_per_epoch "
                       "completed_steps steps_per_second target_steps_per_epoch target_epochs projected_training_seconds plan_sha256 source plan_source"),
    "gan_dataset_distribution": "prepared cohort domain measure category count source",
    "gan_human_preservation": ("run model cohort validation_images reviewed pending animal_preserved boxes_aligned "
                               "both_pass evaluation inference decisions_sha256 source"),
    "scene_comparison": "run version cohort dimension metric value source",
    "scene_screening": "run scene status dimension metric value source",
    "scene_export_inventory": "run dimension label count source",
    "sam_quality": "run stage cohort asset_id category illumination metric value source",
    "sam_lineage": ("run v1_run asset_id category illumination sam_score mask_box_iou mask_inside_box "
                    "v1_structural_flags v2_eligible v2_holes v2_fragments v2_warnings source v1_source lineage_source"),
    "sample_images": "kind run scope label image_id width height sha256 output source provenance",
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
    def __init__(self, sample_limit=0, validation_only=False):
        self.rows = {name: [] for name in TABLES}
        self.sources = {}
        self.issues = []
        self.roots = {}
        self.coverage = {}
        self.sample_limit = sample_limit
        self.samples = {}
        self.validation_only = validation_only

    def issue(self, path, detail):
        self.issues.append({"path": str(path), "detail": str(detail)})

    def record(self, path, payload, role, **metadata):
        key = str(path)
        entry = dict(sha256=sha256(payload).hexdigest(), bytes=len(payload), role=role, **metadata)
        if key in self.sources and self.sources[key]["sha256"] != entry["sha256"]:
            raise ValueError(f"Source changed during collection: {path}")
        self.sources[key] = entry
        return entry["sha256"]

    def published_bytes(self, stage, filename, *, signature_only=False):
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
        self.record(marker_path, marker_bytes, "publication_marker")
        self.record(path, payload, "published_artifact", publication=str(marker_path),
                    integrity="verified_file_checksum" if files is not None else "signature_marker_only")
        return payload

    def published(self, stage, filename, *, signature_only=False):
        return json.loads(self.published_bytes(stage, filename, signature_only=signature_only))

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
        locked_plan = None
        path = root / "submission_plan.json"
        if path.is_file():
            try:
                payload = path.read_bytes()
                locked_plan = json.loads(payload)
                if Path(locked_plan["output"]).resolve() != root:
                    raise ValueError("Submission plan identifies a different detector root")
                evidence.record(path, payload, "submission_plan", integrity="snapshot_only")
            except ARTIFACT_ERRORS as exc:
                locked_plan = None
                evidence.issue(path, exc)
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
                collect_detector(evidence, run, locked_plan)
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
    items_file = stage / "items.json"
    if items_file.is_file() and any(k != "real" and v for k, v in composition["splits"]["train"].get("kind", {}).items()):
        items = [row for row in evidence.published(stage, "items.json")["train"] if row["kind"] != "real"]
        for (kind,), rows in grouped(items, "kind"):
            counts = {"images": {"positive": sum(bool(row["boxes"]) for row in rows),
                                  "negative": sum(not row["boxes"] for row in rows)},
                      "asset_scene_reuse": Counter(asset for row in rows for asset in set(row.get("asset_ids", [])))}
            for dimension, values in counts.items():
                for label, count in values.items():
                    evidence.add("prepared_synthetic", prepared=str(stage), dataset=dataset, experiment=experiment,
                                 seed=seed, profile=profile, kind=kind, dimension=dimension, label=label, count=count,
                                 source=str(items_file))


def collect_detector(evidence, run, locked_plan=None):
    context = {key: getattr(run, key) for key in DETECTOR_ID.split()}
    context["run"] = str(run.folder)
    coverage = {**context, "checkpoint_sha256": run.checkpoint_hash,
                "training_publication_sha256": run.training_hash,
                "prepared_publication_sha256": run.prepared_hash,
                "evaluation": {mode: "unpublished" for mode in EVALUATION_STAGE}}
    evidence.coverage["detector_runs"].append(coverage)
    stage = run.folder / "training"
    training = evidence.published(stage, "training.json")
    composition = evidence.published(stage, "composition.json")
    seconds, event = detector_runtime(run)
    if event:
        evidence.record(event, event.read_bytes(), "successful_training_event", integrity="snapshot_only")
    evidence.add("detector_runs", **context, configured_epochs=run.settings.get("epochs"),
                 training_stage_seconds=seconds, checkpoint_sha256=run.checkpoint_hash, prepared_sha256=run.prepared_hash,
                 source=str(stage / "training.json"), duration_source=str(event) if event else None)
    fingerprints = composition.get("split_fingerprints", {})
    design, plan_source = "standard", None
    if locked_plan and locked_plan.get("matched_synthetic") is not None:
        prepared = locked_plan["prepared"].get(run.experiment, {})
        if (prepared.get("prepared_sha256") == run.prepared_hash and locked_plan["epochs"] == run.settings.get("epochs")
                and locked_plan.get("profile", "pilot") == run.profile):
            design = f"matched replacement, {locked_plan['matched_synthetic']} synthetic images"
            plan_source = str(run.folder.parents[4] / "submission_plan.json")
    if locked_plan and locked_plan.get("expanded_train_cap") and (
            locked_plan["prepared"].get(run.experiment, {}).get("prepared_sha256") == run.prepared_hash):
        design = f"expanded real training, cap {locked_plan['expanded_train_cap']}"
        plan_source = str(run.folder.parents[4] / "submission_plan.json")
    faster = run.detector == "fasterrcnn_r50_fpn"
    evaluator = "Torchvision + COCO AP" if faster else "Ultralytics"
    try:
        history = evidence.published(stage, "history.json")
        if not isinstance(history, list) or not all(isinstance(row, dict) for row in history):
            raise ValueError("Invalid trainer history")
        by_epoch = {}
        for row in history:
            epoch = number(row.get("epoch"))
            if epoch is None or epoch <= 0 or int(epoch) != epoch:
                evidence.issue(stage / "history.json", "Skipped a history row without a valid epoch")
                continue
            epoch = int(epoch)
            if epoch in by_epoch:
                raise ValueError(f"Duplicate trainer history epoch {epoch}")
            by_epoch[epoch] = row
        for epoch, row in sorted(by_epoch.items()):
            for key, value in row.items():
                if key != "epoch":
                    evidence.add("detector_training", **context, evaluator=evaluator, epoch=epoch,
                                 metric=key, value=number(value), source=str(stage / "history.json"))
        if by_epoch:
            collect_epoch_endpoints(evidence, context, evaluator, stage, by_epoch, fingerprints, run.settings)
        if run.detector == "rtdetr_l":
            from .report_rtdetr import audit

            audit(evidence, run.folder, training, by_epoch)
        coverage["trainer_history"] = "published"
    except ARTIFACT_ERRORS as exc:
        coverage["trainer_history"] = "unavailable"
        evidence.issue(stage / "history.json", exc)
    for stage in run.evaluation_paths:
        mode = stage.name.removeprefix("evaluate_")
        if evidence.validation_only and mode != "validation":
            coverage["evaluation"][mode] = "excluded_from_validation_bundle"
            continue
        try:
            expected = read_evaluation(run, stage)
            record = evidence.published(stage, "metrics.json")
            if expected != record:
                raise ValueError("Evaluation changed while collecting evidence")
            if mode == "test":
                selection = run.folder / "final-selection"
                if (selection / "_complete.json").is_file():
                    value = evidence.published(selection, "selection.json")
                    marker = read_json(stage / "_complete.json")
                    if (marker["recipe"]["inputs"].get("selection") != checksum(selection / "_complete.json")
                            or value["checkpoint_sha256"] != run.checkpoint_hash
                            or value["test_inventory"] != record["evaluation_inventory"]
                            or value["operating_confidence"] != record["operating_confidence"]):
                        raise ValueError("Final evaluation disagrees with its freeze receipt")
                    coverage["final_selection"] = value
            collect_evaluation(evidence, context, stage, record, fingerprints.get("train"),
                               run.settings.get("epochs"), design, plan_source)
            coverage["evaluation"][mode] = "published"
            if evidence.sample_limit:
                from .report_evidence_media import detector_samples

                detector_samples(evidence, run, stage, mode)
        except ARTIFACT_ERRORS as exc:
            coverage["evaluation"][mode] = "invalid"
            evidence.issue(stage, exc)


def collect_epoch_endpoints(evidence, context, evaluator, stage, history, fingerprints, settings):
    first, last = min(history), max(history)
    metrics = {key for row in history.values() for key in row if "loss" in key.lower() or "mAP" in key}
    for metric in sorted(metrics):
        initial, final = number(history.get(1, {}).get(metric)), number(history[last].get(metric))
        evidence.add("detector_epoch_endpoints", **context, evaluator=evaluator, metric=metric,
                     configured_epochs=settings.get("epochs"), first_recorded_epoch=first, epoch_1=initial,
                     final_recorded_epoch=last, final=final, delta=final-initial if None not in (initial, final) else None,
                     train_fingerprint=fingerprints.get("train"), validation_fingerprint=fingerprints.get("val"),
                     source=str(stage / "history.json"))


def collect_evaluation(evidence, context, stage, record, train_fingerprint, epochs=None, design="standard", plan_source=None):
    mode = record["mode"]
    group = digest([context["dataset"], context["profile"], context["seed"], context["isolation"],
                    record["protocol"], mode, record["evaluation_inventory"], record["metric_definition"],
                    record.get("annotation"), record.get("cross_annotation"), record.get("harmonization")])
    identity = dict(**context, mode=mode, stage=EVALUATION_STAGE[mode], protocol=record["protocol"],
                    inventory=record["evaluation_inventory"], validation_inventory=record.get("validation_inventory"),
                    comparison_group=group, source=str(stage / "metrics.json"))
    subsets = record["subsets"]
    for subset in dict.fromkeys((*REPORT_SUBSETS, *subsets)):
        summary = subsets.get(subset, {})
        status = summary.get("status", "unpublished")
        ap = summary.get("ap", {}) if status == "complete" else {}
        operating = summary.get("operating", {}) if status == "complete" else {}
        latency = summary.get("latency_ms", {}) if status == "complete" else {}
        evidence.add("detector_evaluation", **identity, subset=subset, status=status, train_fingerprint=train_fingerprint,
                     configured_epochs=epochs, comparison_design=design, plan_source=plan_source,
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


def collect_comparisons(evidence):
    groups = defaultdict(list)
    for row in evidence.rows["detector_evaluation"]:
        if row["subset"] not in REPORT_SUBSETS or row["mode"] not in {"validation", "test"}:
            continue
        base = (row["comparison_group"], row["subset"], row.get("configured_epochs"), row.get("comparison_design"))
        if row["experiment"] in REPORT_ARMS:
            groups[("experiment", row["detector"], *base)].append(row)
        if row["detector"] in REPORT_MODELS:
            groups[("architecture", row["experiment"], row["train_fingerprint"] or row["run"], *base)].append(row)
    for key, rows in groups.items():
        comparison, axis = key[:2]
        variants = REPORT_ARMS if comparison == "experiment" else REPORT_MODELS
        field = "experiment" if comparison == "experiment" else "detector"
        for variant in variants:
            matches = [row for row in rows if row[field] == variant]
            if not matches:
                scope = {key: rows[0][key] for key in ("dataset", "profile", "seed", "isolation", "stage", "mode",
                                                       "protocol", "inventory", "comparison_group", "subset")}
                scope.update(configured_epochs=rows[0].get("configured_epochs"), comparison_design=rows[0].get("comparison_design"))
                scope["detector" if comparison == "experiment" else "experiment"] = axis
                matches = [{**scope, field: variant, "status": "no_matching_publication"}]
            for row in matches:
                evidence.add("detector_comparisons", comparison=comparison, axis=axis, group=digest(key), **row)


def collect_historical(evidence, path):
    payload = path.read_bytes()
    evidence.record(path, payload, "historical_baseline")
    for row in csv.DictReader(payload.decode("utf-8-sig").splitlines()):
        if evidence.validation_only and not row["split"].startswith("val_"):
            continue
        evidence.add("detector_historical", stage="historical", protocol="legacy Ultralytics baseline",
                     experiment=row["experiment"], split=row["split"], source=str(path),
                     **{key: number(row.get(key)) for key in ("precision", "recall", "mAP50", "mAP50-95")})


GAN_EPOCH = re.compile(r"\(epoch:\s*(\d+),\s*iters:\s*(\d+),[^)]*\)\s*(.*)")
GAN_LOSS = re.compile(r"([\w]+):\s*([-+\d.eE]+)")


def collect_gan(evidence, results, extra):
    roots = sorted({path.resolve() for path in (
        results / "gan_v2", *results.glob("gan_deadline/*/v2/*/results"),
        *results.glob("gan_auto/*/training/*/results"), *extra) if path.is_dir()})
    evidence.roots["gan"] = list(map(str, roots))
    for marker in sorted(results.glob("gan_auto/*/cpu_screen/_complete.json")):
        try:
            screening = marker.parent
            summary = evidence.published(screening, "summary.json")
            cohort = summary["cohort"]
            if cohort != "automatically_screened":
                raise ValueError("Unexpected GAN screening cohort")
            datasets = screening.parent.glob("datasets/*/*/_complete.json")
            for stage in (screening, *(path.parent for path in sorted(datasets))):
                data = evidence.published_bytes(stage, "statistics.csv")
                for stat in csv.DictReader(data.decode("utf-8-sig").splitlines()):
                    evidence.add("gan_dataset_distribution", prepared=str(stage), cohort=cohort, domain=stat["domain"],
                                 measure=stat["measure"], category=stat["category"], count=number(stat["count"]),
                                 source=str(stage / "statistics.csv"))
        except ARTIFACT_ERRORS as exc:
            evidence.issue(marker, exc)
    for root in roots:
        prepared = root.parent / "dataset"
        if root.name == "results" and (prepared / "_complete.json").is_file():
            try:
                payload = evidence.published_bytes(prepared, "statistics.csv", signature_only=True)
                for stat in csv.DictReader(payload.decode("utf-8-sig").splitlines()):
                    evidence.add("gan_dataset_distribution", prepared=str(prepared), domain=stat["domain"],
                                 measure=stat["measure"], category=stat["category"], count=number(stat["count"]),
                                 source=str(prepared / "statistics.csv"))
            except ARTIFACT_ERRORS as exc:
                evidence.issue(prepared, exc)
        for marker in sorted(root.glob("evaluation/*/*/_complete.json")):
            try:
                collect_gan_metrics(evidence, root, marker.parent)
            except ARTIFACT_ERRORS as exc:
                evidence.issue(marker, exc)
        for marker in sorted(root.glob("human_preservation/*/*/_complete.json")):
            stage = marker.parent
            try:
                summary = evidence.published(stage, "summary.json", signature_only=True)
                evidence.add("gan_human_preservation", run=str(root), model=stage.parent.name, cohort=stage.name,
                             **summary, source=str(stage / "summary.json"))
            except ARTIFACT_ERRORS as exc:
                evidence.issue(stage, exc)
        for path in sorted(root.glob("runs/*/benchmark.json")):
            try:
                payload = path.read_bytes()
                record = json.loads(payload)
                plan = path.parent / "data" / "plan.json"
                source = plan.read_bytes()
                if sha256(source).hexdigest() != record["plan_sha256"]:
                    raise ValueError("GAN benchmark does not match its saved training plan")
                evidence.record(plan, source, "gan_training_plan", integrity="snapshot_only")
                evidence.record(path, payload, "gan_training_benchmark", integrity="snapshot_only")
                columns = TABLES["gan_benchmarks"].split()
                admission = record.get("exploratory_admission", {})
                row = {key: record[key] for key in columns if key in record}
                evidence.add("gan_benchmarks", **{**row, "run": str(path.parent), "source": str(path), "plan_source": str(plan),
                             "verification_level": admission.get("verification_level"), "admission_sha256": admission.get("receipt_sha256")})
            except ARTIFACT_ERRORS as exc:
                evidence.issue(path, exc)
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
              "v1_matched_ir": "ir", "v1_matched_color": "color", "v2_color_pilot": "color", "v2_color_full": "color"}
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
    inference_name = (f"compare_v1_{style}_matched" if model.startswith("v1_matched_") else
                      "compare_v1" if model.startswith("v1_") else f"validation/{model}")
    inference = root / inference_name / str(int(epoch))
    provenance = {}
    if (inference / "_complete.json").is_file():
        try:
            info = evidence.published(inference, "inference.json", signature_only=True)
            if number(info["epoch"]) != epoch or inference.resolve() != Path(samples["generated_root"]).resolve():
                raise ValueError("GAN inference provenance disagrees with the sample manifest")
            provenance = {"checkpoint_sha256": info["sha256"], "inference_source": str(inference / "inference.json")}
        except ARTIFACT_ERRORS as exc:
            evidence.issue(inference, exc)
    if model.startswith("v2_") and stage.name.endswith("_paired"):
        release = root / "runs" / model / "checkpoint-publications" / stage.name.removesuffix("_paired")
        if (release / "_complete.json").is_file():
            try:
                record = evidence.published(release, "checkpoint.json")
                if record["epoch"] != epoch or record["sha256"] != provenance.get("checkpoint_sha256"):
                    raise ValueError("V2 checkpoint publication does not match the evaluated generator")
                provenance["release_source"] = str(release / "checkpoint.json")
            except ARTIFACT_ERRORS as exc:
                evidence.issue(release, exc)
    fields = ("seed", "fid", "kid_mean", "kid_std", "kid_subset_size", "kid_subsets", "mean_grayscale_ssim")
    cohorts = {}
    if (root / "validation-protocol" / "_complete.json").is_file():
        receipt = evidence.published(root / "validation-protocol", "protocol.json")
        if receipt["cohort"] == "automatically_screened":
            cohorts = dict(cohort="historical_v1" if model.startswith("v1_") else receipt["cohort"],
                           reference_cohort=receipt["reference_cohort"])
            if model.startswith("v2_") and (admission := receipt.get("exploratory_admission")):
                cohorts.update(verification_level=admission["verification_level"], admission_sha256=admission["receipt_sha256"])
    evidence.add("gan_checkpoints", run=str(root), model=model, epoch=int(epoch), style=style, **cohorts,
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
        if not any((root / stage / "_complete.json").is_file()
                   for stage in ("compose", "screen", "compare", "segment", "asset-quality", "review-assets")):
            continue
        evidence.roots["scene"].append(str(root))
        for stage, filename, handler in (
            ("compare", "report.json", scene_comparison), ("screen", "report.json", scene_screening),
            ("compose", "items.json", scene_instances), ("screen", "items.json", scene_instances),
            ("export", "report.json", scene_export),
            ("export", "provenance.json", scene_export_inventory),
            ("segment", "items.json", sam_v1), ("asset-quality", "items.json", sam_v2),
            ("asset-quality", "report.json", sam_summary), ("usable-assets", "report.json", sam_summary),
        ):
            if not (root / stage / "_complete.json").is_file():
                continue
            try:
                values = evidence.published(root / stage, filename)
                handler(evidence, root, stage, str(root / stage / filename), values)
            except ARTIFACT_ERRORS as exc:
                evidence.issue(root / stage / filename, exc)
    collect_sam_lineage(evidence)


def collect_sam_lineage(evidence):
    roots = list(map(Path, evidence.roots["scene"]))
    segments = {}
    for root in roots:
        marker = str(root / "segment" / "_complete.json")
        if marker in evidence.sources:
            segments[evidence.sources[marker]["sha256"]] = root
    if not segments:
        return
    for root in roots:
        reuse, quality = root / "reuse", root / "asset-quality"
        if not all((stage / "_complete.json").is_file() for stage in (reuse, quality)):
            continue
        try:
            lineage = evidence.published(reuse, "items.json")
            original = segments.get(lineage["source_checksums"]["segment"])
            if original is None:
                evidence.issue(reuse, "The V1 segmentation publication referenced by V2 is unavailable")
                continue
            before = {row["id"]: row for row in evidence.published(original / "segment", "items.json")}
            after = evidence.published(quality, "items.json")
            for item in after:
                previous = before[item["id"]]
                if item["source_image_id"] != previous["source"]["image_id"]:
                    raise ValueError(f"V1 and V2 source IDs differ for {item['id']}")
            for item in after:
                previous = before[item["id"]]
                evidence.add("sam_lineage", run=str(root), v1_run=str(original), asset_id=item["id"],
                             category=item["category"], illumination=item["illumination"],
                             sam_score=number(previous.get("quality_score")),
                             mask_box_iou=number(previous["quality"].get("mask_box_iou")),
                             mask_inside_box=number(previous["quality"].get("mask_inside_box")),
                             v1_structural_flags=len(previous["quality"]["flags"]), v2_eligible=int(item["eligible"]),
                             v2_holes=number(item["measurements"].get("holes")),
                             v2_fragments=number(item["measurements"].get("fragments")),
                             v2_warnings=len(item["warnings"]), source=str(quality / "items.json"),
                             v1_source=str(original / "segment" / "items.json"), lineage_source=str(reuse / "items.json"))
        except ARTIFACT_ERRORS as exc:
            evidence.issue(quality, exc)


def sam_v1(evidence, root, stage, source, items):
    flagged = 0
    for item in items:
        flags = item["quality"]["flags"]
        flagged += bool(flags)
        values = {**item["quality"], "sam_score": item.get("quality_score"), "structural_flags": len(flags)}
        for metric, value in flatten(values):
            evidence.add("sam_quality", run=str(root), stage=stage, cohort="V1 SAM candidates", asset_id=item["id"],
                         category=item["class"], illumination=item["source"].get("illumination"),
                         metric=metric, value=value, source=source)
    for metric, value in (("candidates", len(items)), ("unflagged", len(items)-flagged), ("flagged", flagged)):
        evidence.add("sam_quality", run=str(root), stage=stage, cohort="V1 SAM candidates", metric=metric,
                     value=value, source=source)


def sam_v2(evidence, root, stage, source, items):
    for item in items:
        measurements = {**item["measurements"], "eligible": int(item["eligible"]),
                        "exclusion_reasons": len(item["reasons"]), "warnings": len(item["warnings"])}
        for metric, value in flatten(measurements):
            evidence.add("sam_quality", run=str(root), stage=stage, cohort="V1-approved cutouts screened by V2",
                         asset_id=item["id"], category=item["category"], illumination=item["illumination"],
                         metric=metric, value=value, source=source)


def sam_summary(evidence, root, stage, source, report):
    cohort = ("V1-approved cutouts screened by V2" if stage == "asset-quality" else "V2 anatomy review decisions")
    for metric, value in flatten(report):
        evidence.add("sam_quality", run=str(root), stage=stage, cohort=cohort, metric=metric, value=value, source=source)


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


def scene_export_inventory(evidence, root, stage, source, manifest):
    counts = {key: Counter() for key in ("images", "class_boxes", "class_images", "species_boxes", "asset_scene_reuse")}
    counts["images"].update({"positive": 0, "negative": 0})
    for exported in manifest["scenes"]:
        rows = exported["scene"]["instances"]
        counts["images"]["positive" if rows else "negative"] += 1
        counts["class_boxes"].update(row["class"] for row in rows)
        counts["class_images"].update({row["class"] for row in rows})
        counts["species_boxes"].update(row["asset_approval"]["species"] for row in rows
                                        if row.get("asset_approval", {}).get("species"))
        counts["asset_scene_reuse"].update({row["asset_id"] for row in rows})
    for dimension, values in counts.items():
        for label, count in sorted(values.items()):
            evidence.add("scene_export_inventory", run=str(root), dimension=dimension, label=label, count=count, source=source)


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
    parser.add_argument("--samples-per-stage", type=int, default=4, help="Sample images per publication (0 disables)")
    parser.add_argument("--validation-only", action="store_true", help="Omit detector test and supplemental results for selection")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists() or args.dpi < 150:
        parser.error("Choose a new output directory and at least 150 DPI")
    if not 0 <= args.samples_per_stage <= 20:
        parser.error("Choose between 0 and 20 samples per publication")

    results = args.results.resolve()
    evidence = Evidence(args.samples_per_stage, args.validation_only)
    collect_detectors(evidence, results, args.detector_root)
    collect_comparisons(evidence)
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

    from .report_evidence_media import collect_samples
    from .report_evidence_plots import Charts

    if evidence.sample_limit:
        collect_samples(evidence)

    modules = ("report_evidence.py", "report_evidence_plots.py", "report_evidence_media.py", "report_rtdetr.py",
               "demo_artifacts.py", "scene_generation/storage.py")
    code = {name: checksum(Path(__file__).parent / name) for name in modules}
    signature = digest([evidence.sources, code, args.dpi, evidence.sample_limit, evidence.validation_only])
    with publish(output, signature) as stage:
        products = {}
        for row in evidence.rows["sample_images"]:
            target = stage / row["output"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(evidence.samples[row["output"]])
            products[row["output"]] = {"image": row["kind"], "sources": [row["source"], row["provenance"]]}
        if audits := evidence.coverage.get("rtdetr_diagnostics"):
            write_json(stage / "rtdetr_diagnostics.json", audits)
            products["rtdetr_diagnostics.json"] = {"runs": len(audits), "sources": sorted({
                source for audit in audits for source in audit["sources"]})}
        for name, rows in evidence.rows.items():
            filename = f"{name}.csv"
            with (stage / filename).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=TABLES[name].split())
                writer.writeheader()
                writer.writerows(rows)
            products[filename] = {"rows": len(rows), "sources": sorted({value for row in rows for key, value in row.items()
                                  if value and (key == "source" or key.endswith("_source") or key in {"sample_manifest", "provenance"})})}
        charts = Charts(stage, args.dpi)
        charts.render(evidence.rows)
        products.update(charts.products)
        for filename, item in products.items():
            item["sha256"] = checksum(stage / filename)
        write_json(stage / "evidence_manifest.json", dict(
            schema=2, results=str(results), png_dpi=args.dpi, samples_per_stage=evidence.sample_limit,
            validation_only=evidence.validation_only,
            collector_sha256=code, matplotlib=charts.version,
            roots=evidence.roots, sources=evidence.sources, coverage=evidence.coverage, issues=evidence.issues,
            outputs=products, empty_tables=[name for name, rows in evidence.rows.items() if not rows]))
    print(f"Wrote {len(products)} report files to {output}. See evidence_manifest.json for coverage and issues.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
