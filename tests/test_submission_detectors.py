"""Saved-artifact fixtures for accelerated submission workflows."""

from types import SimpleNamespace
import json

import pytest

from src import submission_detectors as submission
from src.demo_artifacts import Paths, detector_runtime, discover_detectors, read_gan_v2_release
from src.detector_night_control import NightControlRunner, membership, verify_control_rows, verify_night_control
from src.detector_experiments.__main__ import Runner, prepare_view
from src.detector_experiments.sampling import distribution, sample_experiment
from src.hardware import check_gpu
from src.scene_generation.storage import checksum, digest, publish, read_json, write_json


def test_versioned_detector_freeze_binds_validation_inventory_and_checkpoint(tmp_path):
    root = tmp_path / "detector_experiments/rtdetr30_D_seed42_20261212T084025Z"
    folder = root / "serengeti/D/seed_42/pilot/rtdetr_l"
    prepared = folder.parent / "prepared"
    training, validation = folder / "training", folder / "evaluate_validation"
    data = {split: [dict(id=split, split=split, kind="real", source_sha256=f"{split}-image", label_sha256=f"{split}-label")]
            for split in submission.SPLITS}
    fingerprints = {split: digest([(split, f"{split}-image", f"{split}-label")]) for split in data}
    composition = dict(dataset="serengeti", seed=42, profile="pilot", annotation="fixture boxes",
                       split_fingerprints=fingerprints, eligibility={"sampled_synthetic": 0}, splits={})
    with publish(prepared, "data", recipe={"inputs": {"eligibility": "screened"}}) as out:
        write_json(out / "composition.json", composition)
        write_json(out / "exclusions.json", {"held_out_fingerprints": {"serengeti": {"val": "val", "test": "test"}}})
        write_json(out / "items.json", data)
        (out / "dataset.yaml").write_text("names: [antelope]\n", encoding="utf-8")
    prep_hash = checksum(prepared / "_complete.json")
    with publish(training, "trained", recipe={"run_signature": "fixture", "inputs": {"initial_sha256": "pretrained"}}) as out:
        (out / "best.pt").write_bytes(b"trusted checkpoint fixture")
        write_json(out / "training.json", dict(settings={"family": "rtdetr", "num_classes": 1, "epochs": 30},
                   prepared_sha256=prep_hash, checkpoint_sha256=checksum(out / "best.pt")))
        write_json(out / "composition.json", composition)
    with publish(validation, "validation", recipe={"inputs": {str(prepared): prep_hash,
                 str(training): checksum(training / "_complete.json"), "evaluation_device": "cuda:0"}}) as out:
        write_json(out / "metrics.json", dict(mode="validation", threshold_selected_on="validation", operating_confidence=.3,
                   protocol="pycocotools_bbox_v1", annotation="fixture boxes", metric_definition={"score_floor": .001},
                   evaluation_inventory=fingerprints["val"], validation_inventory=fingerprints["val"],
                   subsets={"all": {"status": "complete", "ap": {"mAP50-95": .5}}}, composition=composition))
    write_json(root / "_detector_run.json", {"pipeline": "detector_experiments", "schema": 1})
    events = root / "logs/train-success"
    events.mkdir(parents=True)
    write_json(events / "event.json", dict(exit_code=0, configuration_implementation="fixture", outputs=[str(training)],
               dataset="serengeti", experiment="D", detector="rtdetr_l", seed=42, profile="pilot",
               started="2026-12-12T01:00:00+00:00", finished="2026-12-12T01:03:00+00:00"))
    paths = Paths(tmp_path, (), tmp_path, tmp_path, "pilot", tmp_path, tmp_path)
    runs, ignored = discover_detectors(paths)
    run, = runs
    assert ignored == 0 and "30 epochs" in run.title
    assert detector_runtime(run)[0] == 180
    config = tmp_path / "fixture.yaml"
    config.write_text("config: fixture", encoding="utf-8")
    args = SimpleNamespace(output=root, run=folder, config=config, criterion="Highest matched validation AP")
    submission.freeze(args)
    receipt = read_json(folder / "final-selection/selection.json")
    assert receipt["operating_confidence"] == .3 and receipt["test_inventory"] == fingerprints["test"]
    assert receipt["validation_scores"]["all"]["mAP50-95"] == .5
    assert not (folder / "evaluate_test").exists()
    actual = submission.prepared_receipt(prepared)
    changed = {**actual, "split_fingerprints": {**fingerprints, "train": "changed"}}
    submission.verify_inventory(changed, actual)
    with pytest.raises(ValueError, match="Prepared membership"):
        submission.verify_inventory(changed, actual, match_train=True)
    (training / "best.pt").write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="Checksum changed"):
        submission.selection_snapshot(run)


def test_v2_app_publication_binds_checkpoint_to_plan_and_evaluation(tmp_path):
    result = tmp_path / "results"
    name = "v2_ir_pilot"
    run = result / "runs" / name
    release = run / "checkpoint-publications/2_n8"
    checkpoint = f"checkpoints/{name}/2_net_G_A.pth"
    paths = {"plan_sha256": run / "data/plan.json",
             "inference_sha256": result / "validation" / name / "2/inference.json",
             "metrics_sha256": result / "evaluation" / name / "2_n8_paired/metrics.json"}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path.parent / "_complete.json", {"signature": "fixture"})
    (run / checkpoint).parent.mkdir(parents=True)
    (run / checkpoint).write_bytes(b"generator fixture")
    write_json(paths["plan_sha256"], {"size": 256, "style": "ir", "commit": "fixture"})
    write_json(paths["inference_sha256"], {"sha256": checksum(run / checkpoint), "epoch": 2})
    write_json(paths["metrics_sha256"], {"model": name, "epoch": 2, "samples_per_domain": 8})
    with publish(release, "v2 verified") as out:
        write_json(out / "checkpoint.json", dict(version="v2", epoch=2, style="ir", direction="AtoB", size=256,
                   commit="fixture", checkpoint=checkpoint, sha256=checksum(run / checkpoint),
                   **{key: checksum(path) for key, path in paths.items()}))
    assert read_gan_v2_release(release)["checkpoint"] == run / checkpoint
    write_json(paths["metrics_sha256"], {"changed": True})
    with pytest.raises(ValueError, match="provenance changed"):
        read_gan_v2_release(release)


def gpu_resources(state):
    devices = [{"utilization_pct": 0, "used_mib": 0}]
    jobs = {"exit_code": 0, "stdout": ""}
    if state == "occupied":
        devices[0]["utilization_pct"] = 50
        jobs["stdout"] = "active compute process"
    if state == "lingering":
        devices[0]["used_mib"] = 1874
        jobs["stdout"] = "gpu-id, 1234, python, 1862"
    if state == "incomplete":
        jobs = {"unavailable": "nvidia-smi query timed out"}
    return {"torch": {"cuda_available": state != "unavailable"}, "devices": devices, "compute_jobs": jobs}


class EvaluationFixture(submission.Runner):
    """Use production stage journaling and the real admission rule without model inference."""

    def __init__(self, root, options, states):
        self.root, self.args = root, options
        self.profile, self.signature = "pilot", "fixture"
        self.prepared = root / "prepared"
        self.model_root = root / options.experiment / options.detector
        self.training = self.model_root / "training"
        self.states = iter(states)
        self.admissions = 0

    def admit_gpu(self):
        state = next(self.states)
        resources = gpu_resources(state)
        path = self.event_dir / "resources.json"
        write_json(path, resources)
        self.outputs.append(str(path))
        self.admissions += 1
        assert self.args.allow_busy_gpu is False
        check_gpu(self.args.device, resources, self.args.allow_busy_gpu)
        return state

    def train(self):
        if self.admit_gpu() == "bad_training":
            raise ValueError("Invalid training labels")
        with publish(self.training, "training-fixture") as stage:
            (stage / "best.pt").write_bytes(b"completed checkpoint")

    def evaluate(self):
        state = self.admit_gpu()
        if state == "bad_metrics":
            raise ValueError("Invalid evaluation labels")
        with publish(self.model_root / "evaluate_validation", "evaluated") as stage:
            write_json(stage / "metrics.json", {"mode": "validation"})


@pytest.fixture
def admission_clock(monkeypatch):
    clock = SimpleNamespace(now=0, sleeps=[])

    def wait(seconds):
        clock.sleeps.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(submission, "monotonic", lambda: clock.now)
    monkeypatch.setattr(submission, "sleep", wait)
    monkeypatch.setattr(submission, "gpu_stage_attempt", lambda runner, stage, _: (runner.execute(stage), runner.event_dir))
    return clock


def trace_rows(root, label="evaluation"):
    trace, = root.glob(f"logs/submission-{label}-*/attempts.jsonl")
    return [json.loads(line) for line in trace.read_text().splitlines()]


@pytest.mark.parametrize("transient", ["occupied", "incomplete"])
def test_retries_transient_admission_and_records_fresh_resources(tmp_path, admission_clock, transient):
    args = SimpleNamespace(device="cuda:0", allow_busy_gpu=False, dataset="serengeti", experiment="D", detector="yolov8m", seed=42)
    runner = EvaluationFixture(tmp_path, args, [transient, "ready"])
    submission.run_with_admission_retry(runner, "evaluate", cooldown=2, interval=10, max_wait=120)
    rows = trace_rows(tmp_path)
    assert admission_clock.sleeps == [2, 10]
    assert runner.admissions == 2
    assert [r["status"] for r in rows] == ["cooldown", "admission_denied", "retry_wait", "complete"]
    assert read_json(rows[1]["resources"]) == gpu_resources(transient)
    assert read_json(rows[3]["resources"]) == gpu_resources("ready")
    assert rows[1]["stage_event"] != rows[3]["stage_event"]


@pytest.mark.parametrize(("stage", "label"), [("train", "training"), ("evaluate", "evaluation")])
def test_persistent_occupancy_stops_at_deadline(tmp_path, admission_clock, stage, label):
    args = SimpleNamespace(device="cuda:0", allow_busy_gpu=False, dataset="serengeti", experiment="D", detector="yolov8m", seed=42)
    runner = EvaluationFixture(tmp_path, args, ["occupied"] * 3)
    with pytest.raises(RuntimeError, match="within 25 seconds"):
        submission.run_with_admission_retry(runner, stage, cooldown=0, interval=10, max_wait=25)
    assert runner.admissions == 3
    assert admission_clock.sleeps == [10, 10, 5]
    assert trace_rows(tmp_path, label)[-1]["status"] == "admission_deadline"
    assert not runner.model_root.exists()


@pytest.mark.parametrize("state", ["unavailable", "bad_metrics"])
def test_unrelated_error_is_not_retried(tmp_path, admission_clock, state):
    args = SimpleNamespace(device="cuda:0", allow_busy_gpu=False, dataset="serengeti", experiment="D", detector="yolov8m", seed=42)
    runner = EvaluationFixture(tmp_path, args, [state])
    with pytest.raises(RuntimeError, match="Detector evaluation failed"):
        submission.run_with_admission_retry(runner, "evaluate", cooldown=0, interval=10, max_wait=120)
    assert runner.admissions == 1 and admission_clock.sleeps == []
    assert trace_rows(tmp_path)[-1]["status"] == "failed"


@pytest.mark.parametrize("resume_stage", ["train", "validation"])
def test_resume_skips_training_after_evaluation_admission_exhaustion(tmp_path, admission_clock, monkeypatch, resume_stage):
    states = iter((["ready", "occupied"], ["ready"]))
    monkeypatch.setattr(submission, "Runner", lambda options: EvaluationFixture(tmp_path, options, next(states)))
    training = tmp_path / "D" / "yolov8m" / "training"
    args = SimpleNamespace(device="cuda:0", stage="train", resume=False, gpu_cooldown=2,
                           gpu_retry_interval=10, gpu_max_wait=0)
    plan = dict(output=str(tmp_path), dataset="serengeti", seed=42)
    model = (plan, tmp_path / "config.yaml", "D", "yolov8m")
    with pytest.raises(RuntimeError, match="did not clear"):
        submission.execute_model(args, *model)
    original = [checksum(training / name) for name in ("_complete.json", "best.pt")]
    args.resume = True
    args.stage = resume_stage
    submission.execute_model(args, *model)
    assert len(list((tmp_path / "logs").glob("train-*"))) == 1
    assert [checksum(training / name) for name in ("_complete.json", "best.pt")] == original
    assert admission_clock.sleeps == [2, 2, 2]
    assert (training.parent / "evaluate_validation/_complete.json").is_file()


def test_training_failure_stops_without_evaluation_retry(tmp_path, admission_clock, monkeypatch):
    monkeypatch.setattr(submission, "Runner", lambda options: EvaluationFixture(tmp_path, options, ["bad_training"]))
    args = SimpleNamespace(device="cuda:0", stage="train", resume=False, gpu_cooldown=2,
                           gpu_retry_interval=10, gpu_max_wait=120)
    with pytest.raises(RuntimeError, match="Detector training failed"):
        submission.execute_model(args, dict(output=str(tmp_path), dataset="serengeti", seed=42),
                                 tmp_path / "config.yaml", "D", "yolov8m")
    assert admission_clock.sleeps == [2]
    assert [r["status"] for r in trace_rows(tmp_path, "training")] == ["cooldown", "failed"]
    assert not list((tmp_path / "logs").glob("evaluate-*"))


@pytest.mark.parametrize("stage", ["train", "evaluate"])
def test_gpu_worker_returns_its_own_stage_event(tmp_path, stage):
    options = SimpleNamespace(config="configs/detector_experiments.yaml", output=str(tmp_path), dataset="serengeti",
                              experiment="D", profile="pilot", seed=42, detector="yolov8m", device="cuda:0",
                              scratch=False, stages=["evaluate"], allow_busy_gpu=False,
                              final_test=False, stress=False, cross_map=None, approve_full=False, resume=False)
    runner = submission.Runner(options)
    # Test worker launch without needing real weights or dataset inventory.
    if stage == "train":
        import yaml

        config = yaml.safe_load((submission.ROOT / options.config).read_text(encoding="utf-8"))
        weights = tmp_path / "initial.pt"
        weights.write_bytes(b"fixture")
        config["detectors"]["yolov8m"]["weights"] = str(weights)
        options.config = str(tmp_path / "detector.yaml")
        (tmp_path / "detector.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        runner = submission.Runner(options)
    code, event = submission.gpu_stage_attempt(runner, stage, tmp_path / "worker-result.json")
    assert code == 1 and event.parent == tmp_path / "logs"
    assert "Required stage is incomplete" in read_json(event / "event.json")["error"]
    assert not (event / "resources.json").exists()


def test_resumed_a_evaluation_then_b_training_retries_idle_compute_process(tmp_path, admission_clock, monkeypatch):
    training_a = tmp_path / "A" / "yolov8m" / "training"
    with publish(training_a, "training-fixture") as stage:
        (stage / "best.pt").write_bytes(b"original A checkpoint")
    original = [checksum(training_a / name) for name in ("_complete.json", "best.pt")]
    states = {"A": ["ready"], "B": ["lingering", "ready", "incomplete", "ready"]}
    monkeypatch.setattr(submission, "Runner", lambda options: EvaluationFixture(tmp_path, options, states[options.experiment]))
    calls = []

    def attempt(runner, stage, _):
        calls.append((runner.args.experiment, stage, runner.args.resume))
        return runner.execute(stage), runner.event_dir

    monkeypatch.setattr(submission, "gpu_stage_attempt", attempt)
    args = SimpleNamespace(device="cuda:0", stage="train", resume=True, gpu_cooldown=0,
                           gpu_retry_interval=10, gpu_max_wait=120)
    plan = dict(output=str(tmp_path), dataset="serengeti", seed=42)
    for arm in ("A", "B"):
        submission.execute_model(args, plan, tmp_path / "config.yaml", arm, "yolov8m")
    assert calls == [("A", "evaluate", True), ("B", "train", True), ("B", "train", True),
                     ("B", "evaluate", True), ("B", "evaluate", True)]
    assert admission_clock.sleeps == [10, 10]
    assert [checksum(training_a / name) for name in ("_complete.json", "best.pt")] == original
    assert (tmp_path / "B" / "yolov8m" / "evaluate_validation" / "_complete.json").is_file()
    denial, _, completion = trace_rows(tmp_path, "training")
    assert denial["stage"] == "train" and denial["status"] == "admission_denied"
    assert read_json(denial["resources"]) == gpu_resources("lingering")
    assert completion["status"] == "complete"


def test_matched_night_control_requires_the_same_real_images_and_labels():
    real = dict(id="camera1", kind="real", source_sha256="image-a", label_sha256="label-a")
    synthetic = dict(id="rendered", kind="scenes", source_sha256="image-b", label_sha256="label-b")
    verify_night_control([real], [synthetic, real])
    with pytest.raises(ValueError, match="different membership"):
        verify_night_control([{**real, "label_sha256": "different"}], [synthetic, real])
    with pytest.raises(ValueError, match="different membership"):
        verify_night_control([real, synthetic], [synthetic, real])


@pytest.mark.parametrize("failure", [None, "changed_holdout", "leakage"])
def test_submission_reconstructs_exact_f_view_without_sampling(tmp_path, monkeypatch, failure):
    from PIL import Image
    import yaml
    from test_detector_experiments import row

    images = tmp_path / "source"
    images.mkdir()

    def record(key, split="train", kind="real"):
        result = row(key, split, kind=kind)
        image, label = images / f"{key}.png", images / f"{key}.txt"
        Image.new("RGB", (100, 80), (len(key)*8, len(split)*16, len(kind)*20)).save(image)
        label.write_text("0 .5 .5 .4 .4\n", encoding="utf-8")
        return dict(result, location=f"camera-{split}", image=str(image), label=str(label),
                    source_sha256=checksum(image), label_sha256=checksum(label), review={"origin": key})

    real = [record("one"), record("two")]
    validation, test, scene = record("val", "val"), record("test", "test"), record("synthetic", kind="scenes")
    held = {"serengeti": {"val": digest(membership([validation])), "test": digest(membership([test]))}}
    config = yaml.safe_load((submission.ROOT / "configs/detector_experiments.yaml").read_text(encoding="utf-8"))
    config["experiments"]["N"] = {"real": ["night"]}
    config["sampling"].update(pilot_train=1, pilot_val=1)
    independently_sampled = sample_experiment(config, config["experiments"]["N"], [*real, validation, test], [], 42, "pilot")
    f_real = next(item for item in real if item not in independently_sampled["train"])
    if failure == "leakage":
        validation["pixel_sha256"] = f_real["pixel_sha256"]
    selected = {"train": [f_real, scene], "val": [validation], "test": [test]}
    with pytest.raises(ValueError, match="different membership"):
        verify_night_control(independently_sampled["train"], selected["train"])

    scene_config = yaml.safe_load((submission.ROOT / config["scene_config"]).read_text(encoding="utf-8"))
    split_manifest = tmp_path / "splits.csv"
    split_manifest.write_text("fixture", encoding="utf-8")
    scene_config["datasets"]["serengeti"]["split_manifest"] = str(split_manifest)
    scene_path = tmp_path / "scene.yaml"
    scene_path.write_text(yaml.safe_dump(scene_config), encoding="utf-8")
    classes = scene_config["datasets"]["serengeti"]["classes"]
    annotation = config["datasets"]["serengeti"]["annotation"]

    def prepared(path, arm, items, synth):
        recipe = {"inputs": {"eligibility": "fixture", "split_manifests": {"serengeti": checksum(split_manifest)}}}
        with publish(path, "fixture", recipe=recipe) as stage:
            prepare_view(items, stage, path, classes, "copy")
            write_json(stage / "composition.json", {"dataset": "serengeti", "annotation": annotation, "seed": 42,
                       "profile": "pilot", "arm": config["experiments"][arm], "eligibility": {"sampled_synthetic": synth},
                       "split_fingerprints": {split: digest(membership(rows)) for split, rows in items.items()},
                       "splits": {split: distribution(rows, classes) for split, rows in items.items()}})
            write_json(stage / "exclusions.json", {"held_out_fingerprints": held, "sampled_synthetic": synth,
                       "sampled_held_out_fingerprints": held["serengeti"]})

    f_path = tmp_path / "existing-F" / "serengeti/F/seed_42/pilot/prepared"
    old_n = tmp_path / "failed-N" / "serengeti/N/seed_42/pilot/prepared"
    prepared(f_path, "F", selected, 1)
    prepared(old_n, "N", independently_sampled, 0)
    f_hash, failed_hash = (checksum(path / "_complete.json") for path in (f_path, old_n))
    n_root = tmp_path / "recovered-N"
    config.update(output=str(n_root), scene_config=str(scene_path), link_mode="copy")
    config_path = tmp_path / "control.yaml"
    weights = tmp_path / "pretrained.pt"
    weights.write_bytes(b"fixture")
    config["detectors"]["yolov8m"]["weights"] = str(weights)
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    plan = dict(config_sha256=checksum(config_path), reference=str(f_path), reference_sha256=f_hash,
                scene_export=None, models={"yolov8m": checksum(weights)}, dataset="serengeti", seed=42, output=str(n_root),
                arms=["N"], matched_synthetic=None, matched_preparations={"N": {"path": str(f_path), "sha256": f_hash}})
    write_json(config_path.with_suffix(".plan.json"), plan)
    monkeypatch.setattr(NightControlRunner, "actual", lambda *_: [*real, validation,
                        {**test, "source_sha256": "changed"} if failure == "changed_holdout" else test])
    monkeypatch.setattr(submission, "require_success", lambda _: pytest.fail("N called the independent sampler"))
    args = SimpleNamespace(config=str(config_path), stage="prepare", device="cpu")
    n_path = n_root / "serengeti/N/seed_42/pilot/prepared"
    if failure:
        with pytest.raises(RuntimeError, match="F-derived N preparation failed"):
            submission.execute_plan(args)
        assert not n_path.exists()
        event, = (n_root / "logs").glob("prepare-*/event.json")
        message = "held-out inventory changed" if failure == "changed_holdout" else "fail N's leakage check"
        assert message in read_json(event)["error"]
        assert checksum(f_path / "_complete.json") == f_hash and checksum(old_n / "_complete.json") == failed_hash
        return

    submission.execute_plan(args)
    submission.execute_plan(args)
    verify_control_rows(submission.publication(n_path, "items.json"), submission.publication(f_path, "items.json"))
    f_marker, n_marker = (read_json(path / "_complete.json") for path in (f_path, n_path))
    files = [name for name in n_marker["files"] if name.startswith(("images/", "labels/"))]
    assert all(n_marker["files"][name] == f_marker["files"][name] for name in files)
    assert not any("synthetic" in name for name in files)
    assert submission.publication(n_path, "composition.json")["derived_from_f"]["sha256"] == f_hash
    options = SimpleNamespace(config=str(config_path), output=str(n_root), dataset="serengeti", experiment="N",
                              seed=42, profile="pilot", detector="yolov8m", scratch=False, stages=["evaluate"])
    assert Runner(options).verify(n_path) == checksum(n_path / "_complete.json")
    assert checksum(f_path / "_complete.json") == f_hash and checksum(old_n / "_complete.json") == failed_hash
