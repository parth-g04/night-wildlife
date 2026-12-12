"""Saved-artifact fixtures for accelerated submission workflows."""

from types import SimpleNamespace

import pytest

from src import submission_detectors as submission
from src.demo_artifacts import Paths, detector_runtime, discover_detectors, read_gan_v2_release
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
