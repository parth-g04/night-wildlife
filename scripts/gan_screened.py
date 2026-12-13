"""Versioned, automatically screened CycleGAN V2 experiments on DGX."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from gan_geometry import bottom_crop
from gan_exploratory_admission import admit, admission_evidence
from gan_v2_cycle import NETWORKS, checkpoint_complete, infer, ranked_validation, source_rows, train
from gan_v2_data import layouts, load_v2, pool_index, write_json
from gan_v2_quality import evaluate
from gan_v2_screening import (COHORT, audit_clearance, dry_run, ingest_audit, prepare_dataset, verify_sources)
from hardware import check_gpu, machine
from scripts.gan_sprint import matched_grid
from src.scene_generation.storage import (assert_file, checksum, digest, publish, read_json, safe_id,
                                          stage_input, stage_ready)
from src.submission_detectors import GPU_ADMISSION_DENIAL, submission_gpu_slot


def repository(config):
    paths = ("scripts/gan_screened.py", "scripts/gan_screening_audit.html", "src/gan_v2_screening.py",
             "src/gan_illumination.py", "src/gan_geometry.py", "src/gan_priority_review.py", "src/gan_v2_cycle.py",
             "src/gan_v2_data.py", "src/gan_v2_quality.py", "src/prepare_gan_v2.py", "requirements-gan-v2.txt",
             "src/gan_exploratory_admission.py", "src/gan_layout_review.py", "src/scene_generation/storage.py",
             "src/gan_v3_structure.py", "scripts/gan_v3_train.py")
    return dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                config=str(config), config_sha256=checksum(config), code_sha256={path: checksum(ROOT / path) for path in paths})


@contextmanager
def guarded(stage, logs):
    attempt = logs / f"{stage}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    attempt.mkdir(parents=True)
    started = monotonic()
    try:
        with submission_gpu_slot():
            deadline = monotonic() + 120
            count = 0
            while True:
                count += 1
                resources = machine(ROOT)
                write_json(attempt / f"resources-{count:02d}.json", resources)
                try:
                    check_gpu("cuda:0", resources)
                    break
                except RuntimeError as exc:
                    remaining = deadline-monotonic()
                    if f"RuntimeError: {exc}" != GPU_ADMISSION_DENIAL or remaining <= 0:
                        raise
                    sleep(min(10, remaining))
            yield attempt
    except BaseException as exc:
        write_json(attempt / "status.json", dict(status="failed_or_interrupted", error=str(exc),
                   elapsed_seconds=monotonic()-started))
        raise
    else:
        write_json(attempt / "status.json", dict(status="complete", elapsed_seconds=monotonic()-started))


def experiment_config(cfg, dataset, results):
    return {**cfg, "paths": {**cfg["paths"], "dataset": dataset, "results": results},
            "cycle_gan": {**cfg["cycle_gan"], "size": 256, "workers": 0}}


def checkpoint_registry(run, epochs, every):
    model = run / "checkpoints" / run.name
    records = run / "checkpoint-receipts"
    for epoch in range(every, epochs+1, every):
        record = records / str(epoch)
        if record.exists():
            stage_input(record)
            saved = read_json(record / "checkpoint.json")
            assert_file(run / "data" / "plan.json", saved["plan_sha256"])
            for name, expected in saved["network_sha256"].items():
                assert_file(model / name, expected)
        elif checkpoint_complete(model, epoch):
            hashes = {f"{epoch}_net_{network}.pth": checksum(model / f"{epoch}_net_{network}.pth") for network in NETWORKS}
            saved = dict(cohort=COHORT, epoch=epoch, network_sha256=hashes, plan_sha256=checksum(run / "data" / "plan.json"))
            with publish(record, digest(saved)) as stage:
                write_json(stage / "checkpoint.json", saved)


def benchmark_estimate(elapsed, steps_per_epoch, target_limit, target_epochs):
    if min(elapsed, steps_per_epoch, target_limit, target_epochs) <= 0:
        raise ValueError("Runtime and all benchmark dimensions must be positive")
    steps = 2*steps_per_epoch
    return dict(measured_training_seconds=elapsed, steps_per_epoch=steps_per_epoch, completed_steps=steps,
                steps_per_second=steps/elapsed, target_steps_per_epoch=target_limit, target_epochs=target_epochs,
                projected_training_seconds=elapsed*target_limit*target_epochs/steps,
                estimate_scope="Linear estimate includes benchmark startup and checkpoint I/O; excludes validation and admissions")


def full_estimate(bench, recipe, target_limit, target_epochs):
    benchmark_receipt = stage_input(bench / "benchmark")
    measured = read_json(bench / "benchmark" / "measurement.json")
    stage_input(bench / "recipe")
    config = read_json(bench / "recipe" / "run.json")
    if config["mode"] != "pilot" or measured["epochs"] != 2 or not measured["fresh"]:
        raise ValueError("Expected a fresh completed two-epoch throughput benchmark")
    for key in ("style", "dry_run_sha256", "audit_sha256", "exploratory_admission", "dataset_sha256",
                "v1_initialization", "implementation_sha256", "v3_controls"):
        if config.get(key) != recipe.get(key):
            raise ValueError(f"The representative benchmark used a different {key}")
    # Bind the estimate to a complete two-epoch run, not an interrupted/reused attempt.
    run = bench / "results" / "runs" / f"v2_{recipe['style']}_pilot"
    assert_file(run / "data" / "plan.json", measured["plan_sha256"])
    checkpoint_registry(run, 2, 1)
    stage_input(run / "checkpoint-receipts" / "2")
    return {**benchmark_estimate(measured["measured_training_seconds"], measured["steps_per_epoch"], target_limit,
                                 target_epochs), "benchmark_sha256": benchmark_receipt, "benchmark": str(bench)}


def training(cfg, args, workspace, dry, version, *, controls=None, train_operation=None):
    mode = "pilot" if args.stage == "benchmark" else "full"
    epochs = (1, 1) if mode == "pilot" else tuple(args.epochs)
    every = 1 if mode == "pilot" else 5
    if min(epochs) < 1 or sum(epochs) % every or args.limit < 2:
        raise ValueError("Need positive schedule phases, a final numbered checkpoint and at least two pairs")
    dataset = workspace / "datasets" / args.style / safe_id(args.dataset_id)
    dataset_hash = stage_input(dataset)
    info = read_json(dataset / "screening.json")
    if info["cohort"] != COHORT or info["dry_run_sha256"] != stage_input(dry) or info["style"] != args.style:
        raise ValueError("Prepared dataset does not belong to this screened cohort and style")
    if args.limit > info["actual_pairs"]:
        raise ValueError(f"Requested {args.limit} pairs; prepared {info['actual_pairs']}. Choose a supported limit explicitly.")
    exploratory = getattr(args, "exploratory_admission_id", None)
    if bool(exploratory) == bool(args.audit_id):
        raise ValueError("Choose exactly one independent admission pathway")
    verify_sources(cfg, dry)
    base = workspace / "training" / safe_id(args.run_id)
    options = experiment_config(cfg, dataset, base / "results")
    initial = {}
    if args.v1_init:
        v1 = cfg["paths"]["v1_checkpoints"]
        if not checkpoint_complete(v1, 40):
            raise ValueError("V1 initialization needs all four complete epoch-40 networks")
        initial = {str(v1 / f"40_net_{network}.pth"): checksum(v1 / f"40_net_{network}.pth") for network in NETWORKS}
    recipe = dict(cohort=COHORT, run_id=args.run_id, style=args.style, mode=mode, epochs=list(epochs), save_every=every,
                  train_pairs=args.limit, dry_run_sha256=info["dry_run_sha256"], dataset_sha256=dataset_hash,
                  v1_initialization=initial,
                  implementation_sha256=digest([version["config_sha256"], version["code_sha256"]]), seed=cfg["seed"])
    if exploratory:
        receipt = workspace / "exploratory_admissions" / safe_id(exploratory)
        recipe["exploratory_admission"] = admission_evidence(workspace, dry, dataset, args.style, receipt,
                                              info["dry_run_sha256"], dataset_hash, version, info["actual_pairs"])
    else:
        audit = workspace / "audits" / safe_id(args.audit_id)
        recipe["audit_sha256"] = audit_clearance(dry, audit, args.style)
    if controls is not None:
        if not exploratory or not initial:
            raise ValueError("V3 controls require exploratory admission and verified V1 initialization")
        recipe["v3_controls"] = controls
        options["cycle_gan"].update(v3_controls=controls, learning_rate=controls["learning_rate"])
    if mode == "full":
        bench = workspace / "training" / safe_id(args.benchmark_id)
        recipe["projection"] = full_estimate(bench, recipe, args.limit, sum(epochs))
        validation_config(cfg, dry, base / "results", args.style, args.count)
        recipe["validation_count"] = args.count
        recipe["validation_v1_sha256"] = checksum(cfg["paths"]["v1_checkpoints"] / "40_net_G_A.pth")
    else:
        if not args.limit <= args.target_limit <= info["actual_pairs"] or args.target_epochs < 2:
            raise ValueError("Benchmark target must be at least the benchmark size and fit the prepared dataset")
        recipe.update(target_limit=args.target_limit, target_epochs=args.target_epochs)
    signature = digest(recipe)
    options["cycle_gan"].update({f"{mode}_epochs": epochs, "balanced_limit": args.limit, "save_every": every,
                                "v1_init_epoch": 40 if initial else None, "screened_provenance": signature})
    if not stage_ready(base / "recipe", signature):
        with publish(base / "recipe", signature) as stage:
            write_json(stage / "run.json", recipe)
            write_json(stage / "software.json", version)
            write_json(stage / "configuration.json", options)
    run = base / "results" / "runs" / f"v2_{args.style}_{mode}"
    completion = base / ("benchmark" if mode == "pilot" else "training_complete")
    if stage_ready(completion, signature):
        checkpoint_registry(run, sum(epochs), every)
        print(f"Training already published at {run}", flush=True)
        return
    with guarded(args.stage, base / "logs") as attempt:
        checkpoint_registry(run, sum(epochs), every)
        fresh = not (run / "training.log").exists()
        started = monotonic()
        try:
            (train_operation or train)(options, args.style, mode)
        finally:
            elapsed = monotonic()-started
            checkpoint_registry(run, sum(epochs), every)
            write_json(attempt / "training_timing.json", dict(elapsed_seconds=elapsed, fresh=fresh))
        for epoch in range(every, sum(epochs)+1, every):
            stage_input(run / "checkpoint-receipts" / str(epoch))
        selected = read_json(run / "data" / "selection.json")
        if {len(rows) for rows in selected.values()} != {args.limit}:
            raise ValueError("The staged training inventory differs from the requested balanced size")
        if mode == "pilot" and not fresh:
            raise RuntimeError("The resumed benchmark checkpoint is retained. Use a fresh run ID for uninterrupted throughput.")
        result = dict(cohort=COHORT, mode=mode, style=args.style, device="cuda:0", epochs=sum(epochs), day_images=len(selected["A"]),
                      night_images=len(selected["B"]), elapsed_seconds=elapsed, steps_per_epoch=args.limit,
                      fresh=fresh, plan_sha256=checksum(run / "data" / "plan.json"), attempt=str(attempt))
        if exploratory:
            result["exploratory_admission"] = recipe["exploratory_admission"]
        if controls is not None:
            result["v3_controls"] = controls
        if mode == "pilot":
            result.update(benchmark_estimate(elapsed, args.limit, args.target_limit, args.target_epochs))
            with publish(base / "benchmark", signature) as stage:
                write_json(stage / "measurement.json", result)
            write_json(run / "benchmark.json", result)  # Existing evidence collector entry point.
        else:
            with publish(base / "training_complete", signature) as stage:
                write_json(stage / "training.json", result)
        print(f"Training report published at {base}", flush=True)


def validation_config(cfg, dry, results, style, count):
    paired = read_json(dry / "summary.json")["balanced_pairs"][style]["human_verified_validation"]
    if not 2 <= count <= paired:
        raise ValueError(f"Verified {style} validation supports {paired} pairs; requested {count}. No metric was produced.")
    verified = dry / "verified_validation"
    adjusted = experiment_config(cfg, cfg["paths"]["dataset"], results)
    adjusted.update(verified_review_only=True, balanced_validation=True)
    adjusted["paths"].update(illumination_review=verified / "illumination_review.csv", crop_rules=verified / "crop_rules.yaml")
    adjusted["cycle_gan"].update(validation_limit=count, reviewed_validation_layouts_only=True)
    return adjusted


def model_checkpoint(base, style, epoch):
    stage_input(base / "recipe")
    recipe = read_json(base / "recipe" / "run.json")
    name = f"v2_{style}_{recipe['mode']}"
    run = base / "results" / "runs" / name
    receipt = run / "checkpoint-receipts" / str(epoch)
    stage_input(receipt)
    record = read_json(receipt / "checkpoint.json")
    assert_file(run / "data" / "plan.json", record["plan_sha256"])
    generator = f"{epoch}_net_G_A.pth"
    checkpoint = run / "checkpoints" / name / generator
    assert_file(checkpoint, record["network_sha256"][generator])
    return recipe, run, checkpoint


def evaluate_checkpoint(cfg, args, workspace, dry):
    base = workspace / "training" / safe_id(args.run_id)
    recipe, run, checkpoint = model_checkpoint(base, args.style, args.epoch)
    dry_hash = stage_input(dry)
    if recipe["dry_run_sha256"] != dry_hash:
        raise ValueError("Checkpoint is from a different screened dataset snapshot")
    results = base / "results"
    cfg = validation_config(cfg, dry, results, args.style, args.count)
    verify_sources(cfg, dry)
    pool = pool_index(cfg)
    rows = list(source_rows(cfg, ranked_validation(cfg, pool), 256, layouts(cfg, pool)))
    v1 = cfg["paths"]["v1_checkpoints"] / "40_net_G_A.pth"
    v1_hash, v2_hash = checksum(v1), checksum(checkpoint)
    if recipe["mode"] == "full" and (args.count != recipe["validation_count"] or v1_hash != recipe["validation_v1_sha256"]):
        raise ValueError("The validation count or V1 checkpoint differs from the frozen training recipe")
    protocol = dict(cohort=COHORT, reference_cohort="human_verified", style=args.style, count=args.count,
                    dry_run_sha256=dry_hash, v1_sha256=v1_hash, validation_day_sha256=digest(rows))
    if "exploratory_admission" in recipe:
        protocol["exploratory_admission"] = recipe["exploratory_admission"]
    if "v3_controls" in recipe:
        protocol["v3_controls"] = recipe["v3_controls"]
    if not stage_ready(results / "validation-protocol", digest(protocol)):
        with publish(results / "validation-protocol", digest(protocol)) as stage:
            write_json(stage / "protocol.json", protocol)
    record = results / "matched-validation" / str(args.epoch)
    signature = digest([protocol, args.epoch, v2_hash])
    if stage_ready(record, signature):
        for path, expected in read_json(record / "comparison.json")["artifacts"].items():
            assert_file(path, expected)
        return
    mode = recipe["mode"]
    baseline_root = results / f"compare_v1_{args.style}_matched" / "40"
    current_root = results / "validation" / run.name / str(args.epoch)
    with guarded(f"evaluate-{args.epoch}", base / "logs"):
        infer(cfg, rows, 256, v1, baseline_root)
        baseline = evaluate(cfg, "v1", args.style, mode, 40, args.count, paired=True, matched_v1=True)
        infer(cfg, rows, 256, checkpoint, current_root)
        current = evaluate(cfg, "v2", args.style, mode, args.epoch, args.count, paired=True)
        grid = results / "matched_grids" / run.name / f"{args.epoch}_n{args.count}"
        matched_grid(grid, baseline, current)
        if read_json(baseline_root / "inference.json")["sha256"] != v1_hash or read_json(current_root / "inference.json")["sha256"] != v2_hash:
            raise ValueError("An evaluation checkpoint changed during inference")
        artifacts = [baseline, current, baseline.parent / "sample_manifest.json", current.parent / "sample_manifest.json",
                     current.parent / "paired_structure.csv", baseline.parent / "paired_structure.csv",
                     grid / "comparison_001.png"]
        with publish(record, signature) as stage:
            write_json(stage / "comparison.json", dict(**protocol, v2_sha256=v2_hash, epoch=args.epoch,
                       evaluation="standalone_matched_validation", artifacts={str(path): checksum(path) for path in artifacts}))


def translate_for_review(cfg, args, workspace, dry):
    base = workspace / "training" / safe_id(args.run_id)
    recipe, run, checkpoint = model_checkpoint(base, args.style, args.epoch)
    if "exploratory_admission" in recipe:
        raise ValueError("Exploratory GAN admission grants no synthetic detector translation or export permission")
    if recipe["dry_run_sha256"] != stage_input(dry):
        raise ValueError("Checkpoint is from a different screened dataset snapshot")
    comparison = base / "results" / "matched-validation" / str(args.epoch)
    stage_input(comparison)
    assert_file(checkpoint, read_json(comparison / "comparison.json")["v2_sha256"])
    verify_sources(cfg, dry)
    chosen = read_json(run / "data" / "selection.json")["A"]
    if not 1 <= args.limit <= len(chosen):
        raise ValueError("Translation limit must fit the training-day inventory")
    output = base / "translation-review" / f"{args.epoch}_n{args.limit}"
    checkpoint_hash = checksum(checkpoint)
    rows = [dict(split=row["split"], filename=row["filename"], source_image=row["source_image"],
                 source_label=row["source_label"], location=row["location"], layout=row["layout"], cohort=COHORT,
                 geometry=bottom_crop(tuple(row["geometry"]["original"]), row["crop_evidence"]["fraction"], 256).as_dict(),
                 parent_checkpoint_sha256=checkpoint_hash) for row in chosen[:args.limit]]
    with guarded(f"translation-review-{args.epoch}", base / "logs"):
        infer(cfg, rows, 256, checkpoint, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/gan_v2.yaml")
    parser.add_argument("--study-id", required=True)
    stages = parser.add_subparsers(dest="stage", required=True)
    screen = stages.add_parser("dry-run")
    screen.add_argument("--approvals", action="append", default=[], type=Path)
    screen.add_argument("--audit-per-stratum", type=int, default=5)
    audit = stages.add_parser("record-audit")
    audit.add_argument("--observations", required=True, type=Path)
    audit.add_argument("--audit-id", required=True)
    exploratory = stages.add_parser("admit-exploratory", help="Publish a CPU-only, image-training admission receipt")
    exploratory.add_argument("--style", required=True, choices=("color", "ir"))
    exploratory.add_argument("--dataset-id", required=True)
    exploratory.add_argument("--admission-id", required=True)
    exploratory.add_argument("--expect-pairs", type=int, required=True)
    for stage in ("prepare", "benchmark", "train", "evaluate", "translate-review"):
        sub = stages.add_parser(stage)
        sub.add_argument("--style", required=True, choices=("color", "ir"))
        if stage in {"prepare", "benchmark", "train"}:
            sub.add_argument("--dataset-id", required=True)
        if stage != "prepare":
            sub.add_argument("--run-id", required=True)
        if stage in {"benchmark", "train"}:
            admission = sub.add_mutually_exclusive_group(required=True)
            admission.add_argument("--audit-id")
            admission.add_argument("--exploratory-admission-id")
            sub.add_argument("--v1-init", action="store_true")
        if stage != "evaluate":
            sub.add_argument("--limit", type=int, required=True)
        if stage == "benchmark":
            sub.add_argument("--target-limit", type=int, required=True)
            sub.add_argument("--target-epochs", type=int, default=50)
        if stage == "train":
            sub.add_argument("--benchmark-id", required=True)
            sub.add_argument("--epochs", nargs=2, type=int, default=(25, 25), metavar=("CONSTANT", "DECAY"))
            sub.add_argument("--count", type=int, required=True, help="Frozen matched validation pairs per domain")
        if stage in {"evaluate", "translate-review"}:
            sub.add_argument("--epoch", type=int, required=True)
        if stage == "evaluate":
            sub.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    config = (ROOT / args.config).resolve()
    cfg = load_v2(config)
    workspace = ROOT / "results" / "gan_auto" / safe_id(args.study_id)
    if workspace.resolve() != workspace:
        raise ValueError("Screened workspace may not use symlinked output directories")
    for source in cfg["paths"].values():
        if source == workspace or source in workspace.parents or workspace in source.parents:
            raise ValueError(f"Screened study output overlaps configured input or historical output {source}")
    dry = workspace / "cpu_screen"
    if args.stage == "dry-run":
        report = dry_run(cfg, dry, [path.resolve() for path in args.approvals], args.audit_per_stratum,
                         ROOT / "scripts" / "gan_screening_audit.html", repository(config))
        print(f"Screened cohort and audit saved at {dry} ({report['candidate_images']} candidates)", flush=True)
    elif args.stage == "record-audit":
        location = workspace / "audits" / safe_id(args.audit_id)
        summary = ingest_audit(dry, args.observations, location)
        print(f"Recorded {summary['observed_count']} observations at {location}", flush=True)
    elif args.stage == "prepare":
        location = workspace / "datasets" / args.style / safe_id(args.dataset_id)
        actual = prepare_dataset(cfg, dry, args.style, args.limit, location)
        print(f"Prepared {actual} balanced {args.style} pairs at {location}", flush=True)
    elif args.stage == "admit-exploratory":
        location = workspace / "exploratory_admissions" / safe_id(args.admission_id)
        dataset = workspace / "datasets" / args.style / safe_id(args.dataset_id)
        evidence = admit(cfg, workspace, dry, dataset, args.style, location, repository(config), args.expect_pairs)
        print(f"Admitted {evidence['actual_pairs']} balanced image pairs for exploratory GAN training at {location}", flush=True)
    elif args.stage in {"benchmark", "train"}:
        training(cfg, args, workspace, dry, repository(config))
    elif args.stage == "evaluate":
        evaluate_checkpoint(cfg, args, workspace, dry)
    elif args.stage == "translate-review":
        translate_for_review(cfg, args, workspace, dry)


if __name__ == "__main__":
    main()
