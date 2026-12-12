"""Plan guarded detector runs and freeze held-out evaluation inputs."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from math import isfinite
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic, sleep

import yaml

from .common import ROOT, resolve_repo_path
from .demo_artifacts import published_document, read_detector_run, read_evaluation
from .detector_night_control import NightControlRunner, verify_control_rows
from .detector_experiments.__main__ import Runner
from .detector_experiments.adapters import dependencies, infer, load_prediction_model
from .detector_experiments.metrics import evaluator
from .detector_experiments.registry import verify_scene_stage
from .scene_generation.storage import assert_file, checksum, digest, publish, read_json, safe_id, write_json


MODELS = ("yolov8m", "fasterrcnn_r50_fpn", "rtdetr_l")
ARMS = ("A", "B", "C_V1", "D", "E", "E_REPLACE", "F", "G", "H", "C_V2", "I", "N")
EVAL_KEYS = ("score_floor", "match_iou", "nms_iou", "max_detections")
SPLITS = ("train", "val", "test")
GPU_ADMISSION_DENIAL = ("RuntimeError: GPU appears busy or telemetry is incomplete. "
                        "Inspect resource logs and explicitly pass --allow-busy-gpu.")


def publication(path, name):
    return published_document(path, name, read_json(path / "_complete.json"))


def prepared_receipt(path):
    marker = read_json(path / "_complete.json")
    composition = published_document(path, "composition.json", marker)
    exclusions = published_document(path, "exclusions.json", marker)
    fingerprints = composition["split_fingerprints"]
    held = exclusions["held_out_fingerprints"]
    if (not marker["recipe"]["inputs"].get("eligibility") or not composition.get("eligibility")
            or not held or not composition.get("annotation") or any(not fingerprints.get(k) for k in SPLITS)):
        raise ValueError(f"Missing established split, annotation, or leakage receipt: {path}")
    return dict(sha256=checksum(path / "_complete.json"), dataset=composition["dataset"],
                annotation=composition["annotation"], split_fingerprints=fingerprints,
                held_out_fingerprints=held, splits=composition["splits"], eligibility=composition["eligibility"])


def verify_inventory(actual, reference, *, match_train=False):
    splits = SPLITS if match_train else ("val", "test")
    if (any(actual[key] != reference[key] for key in ("dataset", "annotation"))
            or any(actual["split_fingerprints"][key] != reference["split_fingerprints"][key] for key in splits)
            or any(actual["held_out_fingerprints"].get(key) != value
                   for key, value in reference["held_out_fingerprints"].items())
            or match_train and actual["held_out_fingerprints"] != reference["held_out_fingerprints"]):
        raise ValueError("Prepared membership, annotation protocol or held-out leakage fingerprints differ")


def scene_export(path):
    approval = verify_scene_stage(path)
    manifest = publication(path, "provenance.json")
    if manifest["split"] != "train" or manifest["fixture_only"] or manifest["method"] != "controlled_mask_based_copy_paste":
        raise ValueError("Expected a reviewed production train scene export")
    classes, images, uses, scene_use, species, backgrounds, locations = (Counter() for _ in range(7))
    ids = set()
    positive = negative = 0
    for item in manifest["scenes"]:
        key = safe_id(item["scene_id"])
        scene = item["scene"]
        if key in ids or key != scene["id"] or approval["scenes"].get(key) != item["approval"]:
            raise ValueError(f"Scene approval disagrees with export: {key}")
        ids.add(key)
        objects = scene["instances"]
        positive += bool(objects)
        negative += not bool(objects)
        classes.update(o["class"] for o in objects)
        images.update({o["class"] for o in objects})
        uses.update(o["asset_id"] for o in objects)
        scene_use.update({o["asset_id"] for o in objects})
        species.update(o["asset_approval"]["species"] for o in objects if o.get("asset_approval", {}).get("species"))
        background = scene["background"]
        backgrounds[background["id"]] += 1
        locations[background["source"]["location"]] += 1
    if ids != set(approval["scenes"]):
        raise ValueError("Export does not match the accepted scene approvals")
    return dict(export=str(path), publication_sha256=checksum(path / "_complete.json"), positive_images=positive,
                negative_images=negative, class_boxes=dict(classes), class_images=dict(images),
                recorded_species_boxes=dict(species), source_asset_instances=dict(uses), source_asset_scene_reuse=dict(scene_use),
                background_reuse=dict(backgrounds), background_locations=dict(locations),
                source_assets=len(uses), most_reused_asset_scenes=max(scene_use.values(), default=0))


def prepared_synthetic_summary(path):
    receipt = prepared_receipt(path)
    marker = read_json(path / "_complete.json")
    names = yaml.safe_load((path / "dataset.yaml").read_text(encoding="utf-8"))["names"]
    assert_file(path / "dataset.yaml", marker["files"]["dataset.yaml"])
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    rows = [row for row in publication(path, "items.json")["train"] if row["kind"] != "real"]
    if len(rows) != receipt["eligibility"]["sampled_synthetic"]:
        raise ValueError("Prepared items disagree with the reported synthetic sample count")
    classes, images, reuse = Counter(), Counter(), Counter()
    for row in rows:
        labels = [names[box[0]] for box in row["boxes"]]
        classes.update(labels)
        images.update(set(labels))
        reuse.update(set(row.get("asset_ids", [])))
    return dict(path=str(path), publication_sha256=receipt["sha256"], composition=receipt,
                synthetic_positive_images=sum(bool(row["boxes"]) for row in rows),
                synthetic_negative_images=sum(not row["boxes"] for row in rows),
                synthetic_class_boxes=dict(classes), synthetic_class_images=dict(images), source_asset_scene_reuse=dict(reuse))


def configure(args):
    output = resolve_repo_path(args.output)
    config_path = resolve_repo_path(args.config)
    baseline = resolve_repo_path(args.reference_root)
    if output.exists() or any(output.is_relative_to(root) or root.is_relative_to(output) for root in (baseline, config_path)):
        raise ValueError("Choose a fresh output beside the source detector root")
    if args.config_out is None:
        raise ValueError("Specify a new --config-out alongside the planned output")
    target = resolve_repo_path(args.config_out)
    if (target.exists() or target.with_suffix(".plan.json").exists() or target.is_relative_to(output)
            or target.is_relative_to(baseline)):
        raise ValueError("Choose a new config file beside the output root")
    if args.matched_synthetic is not None and (args.matched_synthetic < 1 or any(a not in {"A", "B", "C_V1", "C_V2", "E"} for a in args.arms)):
        raise ValueError("Matched replacement budgets apply to augmentation arms A/B/C_V1/E/C_V2")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    reference = baseline / args.dataset / "D" / f"seed_{args.seed}" / "pilot"
    receipt = prepared_receipt(reference / "prepared")
    cfg["training"]["pilot"]["epochs"] = 30
    cfg["output"] = str(output)
    if args.real_train_cap is not None:
        if args.real_train_cap <= cfg["sampling"]["pilot_train"] or "N" in args.arms or args.match_prepared_root:
            raise ValueError("An expanded train cap must exceed the pilot cap and use a separate non-matched plan")
        cfg["sampling"]["pilot_train"] = args.real_train_cap
    if "N" in args.arms:
        if not args.match_prepared_root or args.arms != ["N"]:
            raise ValueError("Night-only N requires the F preparation reference and a separate plan")
        cfg["experiments"]["N"] = {"real": ["night"]}
    initial = {}
    for model in args.models:
        if model == "rtdetr_l":
            if not args.corrected_rtdetr_root:
                raise ValueError("RT-DETR requires its corrected published D reference")
            continue
        run = read_detector_run(baseline, reference / model)
        if run.settings.get("epochs") != 8 or run.isolation != "Leakage-screened":
            raise ValueError(f"Expected the original leakage-screened eight-epoch D pilot: {run.folder}")
        configured = cfg["detectors"][model]
        for key in ("family", "batch", "image_size", "learning_rate", "amp", "optimizer", "augmentation"):
            default = "SGD" if key == "optimizer" else {} if key == "augmentation" else None
            if run.settings.get(key, default) != configured.get(key, default):
                raise ValueError(f"Base config differs from {model}'s pilot setting {key}")
        marker = read_json(run.folder / "training/_complete.json")
        initial[model] = marker["recipe"]["inputs"]["initial_sha256"]
        assert_file(resolve_repo_path(configured["weights"]), initial[model])

    exported = None
    if any(arm in {"E", "E_REPLACE", "F", "G", "H"} for arm in args.arms):
        if not args.scene_export:
            raise ValueError("Specify the exact --scene-export for scene arms")
        path = resolve_repo_path(args.scene_export)
        exported = scene_export(path)
        sources = cfg["datasets"][args.dataset]["reviewed_sources"]
        sources["copy_paste"] = dict(kind="scenes", path=str(path))
        if not exported["positive_images"]:
            raise ValueError("Scene export has no approved positive images")
    for arm, value in (("C_V1", args.c_v1_pool), ("C_V2", args.c_v2_pool)):
        if arm in args.arms:
            if not value:
                raise ValueError(f"Specify the actual reviewed training translation pool for {arm}")
            key = cfg["experiments"][arm]["synthetic"]
            cfg["datasets"][args.dataset]["reviewed_sources"][key]["path"] = str(resolve_repo_path(value))
    if args.matched_synthetic is not None:
        quota = cfg["sampling"]["synthetic_quotas"]["matched"]
        quota["count"] = args.matched_synthetic
        for arm in set(args.arms) - {"A"}:
            cfg["experiments"][arm].update(quota="matched", mode="replacement")
    if args.corrected_rtdetr_root:
        checked = resolve_repo_path(args.corrected_rtdetr_root)
        corrected = checked / args.dataset / "D" / f"seed_{args.seed}" / "pilot"
        verify_inventory(prepared_receipt(corrected / "prepared"), receipt, match_train=True)
        run = read_detector_run(checked, corrected / "rtdetr_l")
        if run.settings.get("epochs") != 30:
            raise ValueError("Corrected RT-DETR publication is not a 30-epoch run")
        read_evaluation(run, run.folder / "evaluate_validation")
        if "rtdetr_l" in args.models:
            configured = cfg["detectors"]["rtdetr_l"]
            configured.update({key: run.settings[key] for key in ("family", "batch", "image_size", "learning_rate",
                              "amp", "optimizer", "augmentation") if key in run.settings})
            initial["rtdetr_l"] = read_json(run.folder / "training/_complete.json")["recipe"]["inputs"]["initial_sha256"]
            assert_file(resolve_repo_path(configured["weights"]), initial["rtdetr_l"])
    plan = dict(reference=str(reference / "prepared"), reference_sha256=receipt["sha256"],
                epochs=30, profile="pilot", dataset=args.dataset, seed=args.seed, models=initial, arms=list(dict.fromkeys(args.arms)),
                output=str(output), matched_synthetic=args.matched_synthetic, scene_export=exported,
                corrected_rtdetr_root=args.corrected_rtdetr_root)
    if args.real_train_cap is not None:
        plan["expanded_train_cap"] = args.real_train_cap
    if args.match_prepared_root:
        saved = resolve_repo_path(args.match_prepared_root)
        if output.is_relative_to(saved) or saved.is_relative_to(output) or target.is_relative_to(saved):
            raise ValueError("Choose an output and config separate from the matched detector root")
        plan["matched_preparations"] = {}
        for arm in args.arms:
            path = saved / args.dataset / ("F" if arm == "N" else arm) / f"seed_{args.seed}" / "pilot" / "prepared"
            original = prepared_receipt(path)
            verify_inventory(original, receipt)
            original_composition = publication(path, "composition.json")
            if arm != "N" and original_composition.get("arm") != cfg["experiments"][arm]:
                raise ValueError(f"Configured arm differs from the published preparation for {arm}")
            plan["matched_preparations"][arm] = dict(path=str(path), sha256=original["sha256"])
    with target.open("x", encoding="utf-8") as file:
        yaml.safe_dump(cfg, file, sort_keys=False)
    plan_path = target.with_suffix(".plan.json")
    plan["config_sha256"] = checksum(target)
    with plan_path.open("x", encoding="utf-8") as file:
        json.dump(plan, file, indent=2, sort_keys=True)
    print(json.dumps(dict(config=str(target), plan=str(plan_path), scene_export=exported), indent=2))


def require_success(arguments):
    result = subprocess.run([sys.executable, "-m", "src.detector_experiments", *arguments], check=False)
    if result.returncode:
        raise RuntimeError(f"Detector stage failed: {arguments[-1]}")


def gpu_stage_worker(runner_type, options, stage, receipt):
    runner = runner_type(options)
    code = runner.execute(stage)
    write_json(receipt, {"exit_code": code, "event_dir": str(runner.event_dir)})


def gpu_stage_attempt(runner, stage, receipt):
    # A completed process releases its CUDA context before the next guarded stage.
    options = argparse.Namespace(**{**vars(runner.args), "stages": [stage]})
    process = multiprocessing.get_context("spawn").Process(
        target=gpu_stage_worker, args=(type(runner), options, stage, receipt))
    process.start()
    try:
        process.join()
        if process.exitcode or not receipt.is_file():
            raise RuntimeError(f"Detector {stage} worker exited without a result ({process.exitcode})")
        result = read_json(receipt)
    except KeyboardInterrupt:
        process.join()
        raise
    finally:
        process.close()
    return result["exit_code"], Path(result["event_dir"])


def run_with_admission_retry(runner, stage, *, cooldown, interval, max_wait):
    """Retry only the runner's busy-GPU or incomplete-telemetry admission failure."""
    logs = runner.root / "logs"
    logs.mkdir(exist_ok=True)
    label = {"train": "training", "evaluate": "evaluation"}[stage]
    trace = Path(tempfile.mkdtemp(prefix=f"submission-{label}-", dir=logs)) / "attempts.jsonl"

    def record(status, **details):
        row = dict(status=status, stage=stage, model=str(runner.model_root), **details)
        with trace.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps({"event": "submission_gpu_stage", "trace": str(trace), **row}), flush=True)

    if cooldown:
        record("cooldown", seconds=cooldown)
        sleep(cooldown)
    deadline = None
    attempt = 0
    while True:
        attempt += 1
        try:
            code, event_dir = gpu_stage_attempt(runner, stage, trace.parent / f"attempt-{attempt}.json")
        except (OSError, RuntimeError) as exc:
            record("failed", attempt=attempt, error=str(exc))
            raise RuntimeError(f"Detector {label} failed: {exc}. See {trace}") from exc
        event_path = event_dir / "event.json"
        event = read_json(event_path)
        resource_path = event_dir / "resources.json"
        has_resources = resource_path.is_file() and str(resource_path) in event["outputs"]
        denied = code == 1 and has_resources and event.get("error") == GPU_ADMISSION_DENIAL
        record("admission_denied" if denied else "complete" if code == 0 else "failed",
               attempt=attempt, exit_code=code, error=event.get("error"), stage_event=str(event_path),
               resources=str(resource_path) if has_resources else None)
        if code == 0:
            return
        if not denied:
            raise RuntimeError(f"Detector {label} failed: {event.get('error') or code}. See {trace}")
        if deadline is None:
            deadline = monotonic() + max_wait
        remaining = deadline - monotonic()
        if remaining > 0:
            delay = min(interval, remaining)
            record("retry_wait", after_attempt=attempt, seconds=delay, max_wait_seconds=max_wait)
            sleep(delay)
            if monotonic() < deadline:
                continue
        record("admission_deadline", attempts=attempt, max_wait_seconds=max_wait)
        raise RuntimeError(f"GPU admission did not clear within {max_wait:g} seconds for detector {label}. "
                           f"Completed publications are retained. See {trace}")


def run_gpu_stage(args, runner, stage):
    run_with_admission_retry(runner, stage, cooldown=args.gpu_cooldown, interval=args.gpu_retry_interval,
                             max_wait=args.gpu_max_wait)


def execute_model(args, plan, config, arm, model):
    root = Path(plan["output"])
    options = argparse.Namespace(config=str(config), output=str(root), dataset=plan["dataset"], experiment=arm,
                                 profile="pilot", seed=plan["seed"], detector=model, device=args.device,
                                 scratch=False, stages=["evaluate"], allow_busy_gpu=False,
                                 approve_full=False, resume=args.resume,
                                 final_test=False, stress=False, cross_map=None)
    runner = Runner(options)
    trained = (runner.training / "_complete.json").is_file()
    evaluation = runner.model_root / "evaluate_validation"
    if (evaluation / "_complete.json").is_file():
        runner.verify(runner.prepared)
        runner.verify(runner.training)
        runner.verify(evaluation)
        read_evaluation(read_detector_run(root, runner.model_root), evaluation)
        print(f"Reusing published standalone validation: {evaluation}", flush=True)
        return
    if not trained and args.stage == "validation":
        print(f"Standalone validation pending training: {runner.model_root}", flush=True)
        return
    if not trained:
        run_gpu_stage(args, runner, "train")
    run_gpu_stage(args, runner, "evaluate")


@contextmanager
def submission_gpu_slot():
    if os.name != "posix":
        raise RuntimeError("Run guarded training and evaluation on the DGX")
    import fcntl

    path = ROOT / "results" / "detector_experiments" / ".submission_cuda.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another submission detector training or evaluation is active") from exc
        yield


def execute_plan(args):
    config = resolve_repo_path(args.config)
    plan = read_json(config.with_suffix(".plan.json"))
    assert_file(config, plan["config_sha256"])
    reference = prepared_receipt(Path(plan["reference"]))
    if reference["sha256"] != plan["reference_sha256"]:
        raise ValueError("Original D preparation publication changed")
    if exported := plan["scene_export"]:
        if scene_export(Path(exported["export"])) != exported:
            raise ValueError("The reviewed scene export changed between planning and launch")
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    if args.stage != "prepare" and not args.device.startswith("cuda"):
        raise ValueError("This training plan requires DGX CUDA admission")
    for model, expected in plan["models"].items():
        assert_file(resolve_repo_path(cfg["detectors"][model]["weights"]), expected)
    common = ["--config", str(config), "--dataset", plan["dataset"], "--profile", "pilot", "--seed", str(plan["seed"]),
              "--device", args.device]
    root = Path(plan["output"])
    counts = {}
    for arm in plan["arms"]:
        scope = [*common, "--experiment", arm]
        saved = plan.get("matched_preparations", {}).get(arm)
        if arm == "N" and not saved:
            raise ValueError("Night-only N requires the exact F preparation receipt")
        if args.stage == "prepare":
            model = next(iter(plan["models"]))
            if arm == "N":
                options = argparse.Namespace(config=str(config), output=str(root), dataset=plan["dataset"], experiment=arm,
                                             profile="pilot", seed=plan["seed"], detector=model, scratch=False,
                                             stages=["prepare"])
                if NightControlRunner(options, saved).execute("prepare"):
                    raise RuntimeError(f"F-derived N preparation failed. See {root / 'logs'}")
            else:
                require_success([*scope, "--detector", model, "prepare"])
        stage = root / plan["dataset"] / arm / f"seed_{plan['seed']}" / "pilot" / "prepared"
        prepared = prepared_receipt(stage)
        verify_inventory(prepared, reference, match_train=arm == "D" and not plan.get("expanded_train_cap"))
        if saved:
            original = Path(saved["path"])
            original_receipt = prepared_receipt(original)
            if original_receipt["sha256"] != saved["sha256"]:
                raise ValueError(f"Published reference preparation for {arm} changed")
            if arm == "N":
                verify_control_rows(publication(stage, "items.json"), publication(original, "items.json"))
                verify_inventory(prepared, original_receipt)
                lineage = publication(stage, "composition.json").get("derived_from_f", {})
                if lineage.get("sha256") != saved["sha256"] or lineage.get("path") != saved["path"]:
                    raise ValueError("N is missing its F-derived preparation receipt. Use a fresh recovery output")
            else:
                verify_inventory(prepared, original_receipt, match_train=True)
        train = prepared["splits"]["train"]
        selected = prepared["eligibility"]["sampled_synthetic"]
        quota = plan["matched_synthetic"]
        if quota is not None and selected != (0 if arm == "A" else quota):
            raise ValueError(f"{arm} cannot meet the approved matched synthetic count: {selected} vs {quota}")
        if arm not in {"A", "D", "N"} and selected <= 0:
            raise ValueError(f"No eligible synthetic samples were prepared for {arm}")
        counts[arm] = dict(training_images=train["images"], synthetic_images=selected,
                           training_boxes=train["objects"], conditions=train["conditions"],
                           prepared_sha256=prepared["sha256"])
    if plan["matched_synthetic"] is not None and len({row["training_images"] for row in counts.values()}) != 1:
        raise ValueError("Matched replacement runs do not share the same total training-image count")
    print(json.dumps(dict(stage=args.stage, composition=counts), indent=2))
    locked = root / "submission_plan.json"
    plan_receipt = {**plan, "prepared": counts}
    if args.stage == "prepare":
        if locked.exists():
            if read_json(locked) != plan_receipt:
                raise ValueError("Verified submission preparation changed")
        else:
            with locked.open("x", encoding="utf-8") as stream:
                json.dump(plan_receipt, stream, indent=2, sort_keys=True)
        return
    if read_json(locked) != plan_receipt:
        raise ValueError("Training inputs differ from the locked submission preparation")
    # Run one model at a time. The existing runner checks GPU admission on every launch.
    for arm in plan["arms"]:
        for model in plan["models"]:
            execute_model(args, plan, config, arm, model)


def inventory_digest(rows, split):
    if not rows or any(row["split"] != split or row["kind"] != "real" for row in rows):
        raise ValueError(f"The frozen {split} inventory must contain real images from that split")
    return digest([(row["id"], row["source_sha256"], row["label_sha256"]) for row in rows])


def selection_snapshot(run):
    if run.isolation != "Leakage-screened" or run.profile == "smoke" or run.checkpoint is None:
        raise ValueError("Select a published leakage-screened pilot or full checkpoint")
    assert_file(run.checkpoint, run.checkpoint_hash)
    validation = run.folder / "evaluate_validation"
    result = read_evaluation(run, validation)
    stage = run.folder.parent / "prepared"
    prepared = prepared_receipt(stage)
    data = publication(stage, "items.json")
    validation_hash = inventory_digest(data["val"], "val")
    test_hash = inventory_digest(data["test"], "test")
    threshold = result["operating_confidence"]
    if (result["annotation"] != prepared["annotation"] or result["evaluation_inventory"] != validation_hash
            or result["validation_inventory"] != validation_hash or prepared["split_fingerprints"]["val"] != validation_hash
            or prepared["split_fingerprints"]["test"] != test_hash or result["protocol"] != "pycocotools_bbox_v1"
            or not result["metric_definition"]["score_floor"] <= threshold <= 1
            or not any(result["subsets"].get(name, {}).get("ap", {}).get("mAP50-95") is not None for name in ("all", "night"))):
        raise ValueError("Validation protocol, operating threshold, or frozen inventories are inconsistent")
    marker = read_json(validation / "_complete.json")
    device = marker["recipe"]["inputs"]["evaluation_device"]
    validation_scores = {name: {key: subset.get("ap", {}).get(key) for key in ("mAP50", "mAP50-95")}
                         for name, subset in result["subsets"].items() if name in {"all", "day", "dusk", "night"}}
    return dict(run=str(run.folder), checkpoint_sha256=run.checkpoint_hash, training_sha256=run.training_hash,
                prepared_sha256=run.prepared_hash, validation_sha256=checksum(validation / "_complete.json"),
                annotation=prepared["annotation"], protocol=result["protocol"], metric_definition=result["metric_definition"],
                validation_inventory=validation_hash, test_inventory=test_hash, operating_confidence=threshold,
                threshold_selected_on="validation", validation_scores=validation_scores, device=device), data


def freeze(args):
    run = read_detector_run(resolve_repo_path(args.output), resolve_repo_path(args.run))
    if (run.folder / "evaluate_test").exists() or not args.criterion.strip():
        raise ValueError("Freeze a documented validation-based decision before any held-out evaluation")
    snapshot, _ = selection_snapshot(run)
    snapshot["selection_criterion"] = args.criterion.strip()
    snapshot["config_sha256"] = checksum(resolve_repo_path(args.config))
    receipt = run.folder / "final-selection"
    with publish(receipt, digest(snapshot)) as stage:
        write_json(stage / "selection.json", snapshot)
    print(json.dumps(snapshot, indent=2))


class FrozenRunner(Runner):
    def evaluate(self):
        from .detector_experiments.reporting import evaluate_run
        import torch

        run = read_detector_run(self.root, self.model_root)
        receipt = self.model_root / "final-selection"
        frozen = publication(receipt, "selection.json")
        current, data = selection_snapshot(run)
        if (any(frozen.get(key) != value for key, value in current.items())
                or frozen["config_sha256"] != checksum(resolve_repo_path(self.args.config))
                or self.args.device != frozen["device"]):
            raise ValueError("Evaluation inputs, backend device or selection changed after the freeze")
        self.verify(self.prepared)
        self.verify(self.training)
        validation = self.model_root / "evaluate_validation"
        self.verify(validation)
        settings = self.settings(with_training=False)
        if {key: settings[key] for key in EVAL_KEYS} != frozen["metric_definition"]:
            raise ValueError("Evaluation settings differ from standalone validation")
        backend = dependencies(settings["family"])
        if backend != publication(self.training, "training.json")["backend_versions"]:
            raise ValueError("Detector backend versions differ from the training publication")
        evaluator()
        settings["validation_thresholds"] = [frozen["operating_confidence"]]
        saved = publication(validation, "predictions.json")
        predictions = {row["image_id"]: row["detections"] for row in saved}
        times = {row["image_id"]: row["latency_ms"] for row in saved}
        if (len(saved) != len(predictions) or set(predictions) != {row["id"] for row in data["val"]}
                or any(row["split"] != "val" for row in saved)):
            raise ValueError("Saved validation predictions do not match the frozen validation inventory")
        self.inputs.update(selection=checksum(receipt / "_complete.json"), evaluation_device=self.args.device)
        signature = digest([self.signature, self.inputs, "frozen_test", backend])

        def save(stage):
            torch.set_num_threads(settings["cpu_threads"])
            model = load_prediction_model(settings, run.checkpoint)

            def predict(rows):
                if rows is data["val"]:
                    return predictions, times
                return infer(settings["family"], model, rows, settings)

            evaluate_run(stage, data, None, settings, self.classes, run.checkpoint, "test", predict,
                         publication(self.prepared, "composition.json"), frozen["annotation"])
            metrics = read_json(stage / "metrics.json")
            if (metrics["operating_confidence"] != frozen["operating_confidence"]
                    or metrics["evaluation_inventory"] != frozen["test_inventory"]):
                raise ValueError("Held-out evaluation disagrees with its frozen selection")

        self.publish(self.model_root / "evaluate_test", signature, save)


def evaluate_frozen(args):
    root, folder = resolve_repo_path(args.output), resolve_repo_path(args.run)
    run = read_detector_run(root, folder)
    frozen = publication(folder / "final-selection", "selection.json")
    options = argparse.Namespace(config=args.config, output=str(root), dataset=run.dataset, experiment=run.experiment,
                                 detector=run.detector, seed=run.seed, profile=run.profile, device=frozen["device"],
                                 scratch=False, stages=["evaluate"], allow_busy_gpu=False)
    runner = FrozenRunner(options)
    if options.device.startswith("cuda"):
        run_gpu_stage(args, runner, "evaluate")
    elif runner.execute("evaluate"):
        raise RuntimeError("Frozen test evaluation failed. Inspect the run's event log.")


def add_admission_options(command):
    command.add_argument("--gpu-cooldown", type=float, default=0, metavar="SECONDS",
                         help="Wait before each pending GPU stage (default 0)")
    command.add_argument("--gpu-retry-interval", type=float, default=10, metavar="SECONDS",
                         help="Interval after a transient GPU admission failure (default 10)")
    command.add_argument("--gpu-max-wait", type=float, default=120, metavar="SECONDS",
                         help="Retry window after the first admission denial; 0 disables retries (default 120)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--config", default="configs/detector_experiments.yaml")
    plan.add_argument("--config-out", required=True)
    plan.add_argument("--output", required=True)
    plan.add_argument("--reference-root", required=True)
    plan.add_argument("--corrected-rtdetr-root")
    plan.add_argument("--dataset", default="serengeti")
    plan.add_argument("--seed", type=int, default=42)
    plan.add_argument("--arms", nargs="+", choices=ARMS, default=["D"])
    plan.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS[:2]))
    plan.add_argument("--match-prepared-root", help="Require the same published membership for these arms")
    plan.add_argument("--real-train-cap", type=int, help="Expand real training while keeping pilot validation/test membership")
    plan.add_argument("--scene-export")
    plan.add_argument("--c-v1-pool")
    plan.add_argument("--c-v2-pool")
    plan.add_argument("--matched-synthetic", type=int)
    run = commands.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--resume", action="store_true")
    add_admission_options(run)
    run.add_argument("stage", choices=("prepare", "train", "validation"))
    inspect = commands.add_parser("inspect-scenes")
    inspect.add_argument("--export", required=True)
    inspect.add_argument("--prepared")
    for name in ("freeze", "evaluate-frozen"):
        select = commands.add_parser(name)
        select.add_argument("--config", required=True)
        select.add_argument("--output", required=True)
        select.add_argument("--run", required=True)
        if name == "freeze":
            select.add_argument("--criterion", required=True)
        else:
            add_admission_options(select)
    args = parser.parse_args(argv)
    if args.command in {"run", "evaluate-frozen"} and (
            not all(map(isfinite, (args.gpu_cooldown, args.gpu_retry_interval, args.gpu_max_wait)))
            or min(args.gpu_cooldown, args.gpu_max_wait) < 0 or args.gpu_retry_interval <= 0):
        parser.error("GPU cooldown and maximum wait must be finite and nonnegative, and retry interval must be positive")
    os.environ.setdefault("WANDB_MODE", "disabled")
    try:
        if args.command == "plan":
            configure(args)
        elif args.command == "run" and args.stage == "prepare":
            execute_plan(args)
        elif args.command == "run":
            with submission_gpu_slot():
                execute_plan(args)
        elif args.command == "inspect-scenes":
            report = {"export": scene_export(resolve_repo_path(args.export))}
            if args.prepared:
                report["prepared"] = prepared_synthetic_summary(resolve_repo_path(args.prepared))
            print(json.dumps(report, indent=2))
        elif args.command == "freeze":
            freeze(args)
        else:
            with submission_gpu_slot():
                evaluate_frozen(args)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, yaml.YAMLError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
