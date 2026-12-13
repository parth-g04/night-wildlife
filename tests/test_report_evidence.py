"""Exercise the report collector against the published artifact contracts."""

import csv
import shutil

from PIL import Image
import pytest
import yaml

from src.report_evidence import Evidence, collect_comparisons, collect_detectors, collect_gan, collect_scenes, main
from src.report_evidence_plots import Charts
from src.report_rtdetr import audit
from src.scene_generation.storage import checksum, publish, read_json, write_json
from test_demo_app import published  # noqa: F401


def test_detector_roots_history_and_linked_evaluations(published):
    main_root = published.results / "detector_experiments/v2"
    handoff = published.results / "gan_deadline/v1_epoch40_seed42/handoffs/first500/detector"
    handoff.mkdir(parents=True)
    shutil.copyfile(main_root / "_detector_run.json", handoff / "_detector_run.json")
    validation = handoff.parent / "validation"
    validation.mkdir()
    write_json(validation / "_complete.json", {"signature": "validated"})
    write_json(validation / "report.json", {"dataset": "C_V1", "status": "passed", "eligible_translations": 11})
    origin = main_root / "serengeti/D/seed_42/full"
    dest = handoff / "serengeti/C_V1/seed_42/full"
    shutil.copytree(origin, dest, ignore=shutil.ignore_patterns("evaluate_validation"))
    model = dest / "yolov8m"
    composition = read_json(dest / "prepared/composition.json")
    for mode in ("validation", "test"):
        with publish(model / f"evaluate_{mode}", mode, recipe={"inputs": {
            str(model / "training"): checksum(model / "training/_complete.json"),
            str(dest / "prepared"): checksum(dest / "prepared/_complete.json"),
        }}) as stage:
            write_json(stage / "metrics.json", dict(mode=mode, threshold_selected_on="validation", protocol="COCO",
                       evaluation_inventory=f"{mode}-inventory", validation_inventory="val-sha", metric_definition={},
                       composition=composition, subsets={"all": {
                           "status": "complete", "images": 4, "objects": 3,
                           "ap": {"mAP50": .25, "classes": {"elephant": {"AP50": .25, "AP50-95": None}},
                                  "pr_curves": {"elephant": {"recall": [0., 1.], "precision": [.5, 0.]}}},
                       }, "dusk": {"status": "unavailable", "images": 0, "objects": 0}}))
            (stage / "overlays").mkdir()
            Image.new("RGB", (16, 9), "green").save(stage / "overlays/frame.jpg")
    corrupt = main_root / "serengeti/D/seed_42/pilot/yolov8m/evaluate_validation/metrics.json"
    corrupt.write_text("{}", encoding="utf-8")
    evidence = Evidence(2)
    collect_detectors(evidence, published.results, [])
    assert set(evidence.roots["detector"]) == {str(main_root), str(handoff)}
    assert evidence.roots["handoff"] == [str(handoff.parent)]
    assert evidence.rows["handoff_validation"][0]["value"] == 11
    assert any("checksum" in issue["detail"].lower() for issue in evidence.issues)
    assert {r["epoch"] for r in evidence.rows["detector_training"] if r["experiment"] == "C_V1"} == {1, 2}
    assert any(r["experiment"] == "C_V1" and r["count"] == 50 for r in evidence.rows["dataset_distribution"])
    rows = [r for r in evidence.rows["detector_evaluation"] if r["experiment"] == "C_V1"]
    assert {r["stage"] for r in rows} == {"standalone_validation", "final_test"}
    assert {r["isolation"] for r in rows} == {"Historical / legacy protocol"}
    assert {r["status"] for r in rows if r["subset"] == "dusk"} == {"unavailable"}
    assert {r["status"] for r in rows if r["subset"] == "night"} == {"unpublished"}
    assert len({r["comparison_group"] for r in rows}) == 2
    assert len(evidence.rows["detector_pr"]) == 4
    assert all(r["AP50-95"] is None for r in evidence.rows["detector_per_class"])
    first = next(row for row in evidence.rows["detector_epoch_endpoints"] if row["experiment"] == "C_V1")
    assert first["epoch_1"] == .6 and first["final"] == .5 and first["final_recorded_epoch"] == 2
    assert {r["scope"] for r in evidence.rows["sample_images"]} == {"validation", "test"}
    for sample in evidence.rows["sample_images"]:
        assert sample["kind"] == "annotated_predictions"
        assert sample["width"] == 16 and sample["height"] == 9
    validation_only = Evidence(2, validation_only=True)
    collect_detectors(validation_only, published.results, [])
    assert {r["mode"] for r in validation_only.rows["detector_evaluation"]} == {"validation"}
    assert all("evaluate_test" not in path for path in validation_only.sources)


def test_gan_matching_uses_reference_inventory_and_omits_incomplete(tmp_path):
    root = tmp_path / "gan_v2"
    for model, epoch, reference in (("v1_mixed", 10, "mixed"), ("v1_against_ir", 40, "ir"),
                                    ("v2_ir_pilot", 1, "ir"), ("v2_ir_pilot", 2, "different-ir")):
        path = root / "evaluation" / model / f"{epoch}_n2"
        path.mkdir(parents=True)
        write_json(path / "_complete.json", {"signature": "gan"})
        write_json(path / "metrics.json", dict(model=model, epoch=epoch, fid=float(epoch), kid_mean=-.05,
                   samples_per_domain=2, seed=42, kid_subset_size=2, kid_subsets=50, feature_extractor="fixture",
                   weights_sha256="fixture", input_resize="bicubic", feature_resize="inception", software={}))
        write_json(path / "sample_manifest.json", dict(
            generated=[dict(source_image=f"day{i}", split="val_day", geometry={"model": model}) for i in range(2)],
            reference=[dict(source_image=f"{reference}{i}", split="val_night", geometry={}) for i in range(2)]))
    (root / "evaluation/v1_mixed/10_n2/_complete.json").unlink()
    evidence = Evidence()
    collect_gan(evidence, tmp_path, [])
    assert not evidence.issues
    rows = {(r["model"], r["epoch"]): r for r in evidence.rows["gan_checkpoints"]}
    assert len(rows) == 3
    assert rows["v1_against_ir", 40]["comparison_group"] == rows["v2_ir_pilot", 1]["comparison_group"]
    assert rows["v2_ir_pilot", 1]["generated_geometry"] != rows["v1_against_ir", 40]["generated_geometry"]
    assert rows["v2_ir_pilot", 1]["comparison_group"] != rows["v2_ir_pilot", 2]["comparison_group"]
    assert rows["v2_ir_pilot", 1]["kid_std"] is None


def test_exporter_labels_exploratory_benchmark_without_serializing_nested_metadata(tmp_path):
    results = tmp_path / "results"
    run = results / "gan_auto/study/training/bench/results/runs/v2_color_pilot"
    (run / "data").mkdir(parents=True)
    plan = run / "data/plan.json"
    write_json(plan, {"seed": 42})
    write_json(run / "benchmark.json", dict(style="color", epochs=2, plan_sha256=checksum(plan), fresh=True,
               exploratory_admission=dict(verification_level="automatically_screened_exploratory", receipt_sha256="fixture")))
    out = tmp_path / "evidence"
    assert main(["--results", str(results), "--output", str(out)]) == 0
    with (out / "gan_benchmarks.csv").open(newline="", encoding="utf-8") as stream:
        row, = csv.DictReader(stream)
    assert row["verification_level"] == "automatically_screened_exploratory"
    assert row["admission_sha256"] == "fixture"


def test_cli_reports_missing_values_scene_diagnostics_and_png_provenance(tmp_path):
    results = tmp_path / "results"
    scene = results / "scene_generation/pilot_cross_v2_anatomy_review"
    with publish(scene / "compare", "compare") as stage:
        write_json(stage / "report.json", {"v1": {"generated": 3, "measured_scenes": 3, "overlap_violations": 1},
                   "v2": {"generated": 4, "measured_scenes": 4, "overlap_violations": 0, "approved": None}})
    obj = dict(asset_id="lion", placement={"contact_px": [10, 20], "height_fraction": .25, "scale": 1.1},
               source={"dataset": "serengeti", "image_id": "lion-a"}, **{"class": "big_cat"},
               appearance={"local_luma": 18, "matched_luma": 26})
    obj2 = {**obj, "asset_id": "hyena", "class": "hyena", "placement": {"contact_px": [20, 20], "height_fraction": .125}}
    with publish(scene / "screen", "screen") as stage:
        write_json(stage / "items.json", [dict(id="sample", size=[60, 41], illumination="ir",
                   background={"id": "bg"}, instances=[obj, obj2])])
        write_json(stage / "report.json", {"aggregate": {"attempted": 5}, "scenes": []})
    changed = scene / "screen/report.json"
    changed.write_text("{}", encoding="utf-8")
    out = tmp_path / "evidence"
    assert main(["--results", str(results), "--output", str(out)]) == 0
    manifest = read_json(out / "evidence_manifest.json")
    assert manifest["png_dpi"] == 300
    assert manifest["issues"][0]["path"] == str(changed)
    assert "gan_checkpoints" in manifest["empty_tables"]
    assert "detector_historical" not in manifest["empty_tables"]
    with (out / "scene_comparison.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert next(r for r in rows if r["metric"] == "approved")["value"] == ""
    assert next(r for r in rows if r["version"] == "v2" and r["metric"] == "overlap_violations")["value"] == "0"
    with (out / "scene_pairs.csv").open(newline="", encoding="utf-8") as stream:
        pair, = csv.DictReader(stream)
    assert pair["first_to_second_height_ratio"] == "2.0"
    assert pair["contact_y_gap_fraction"] == "0.0"
    with (out / "scene_instances.csv").open(newline="", encoding="utf-8") as stream:
        assert next(csv.DictReader(stream))["matched_minus_local_luma"] == "8"
    plot, = out.glob("scene_comparison_*measurable_rendered*.png")
    with Image.open(plot) as png:
        assert png.width >= 2400 and int(png.info["dpi"][0]) >= 299
    assert manifest["outputs"][plot.name]["sha256"] == checksum(plot)
    assert manifest["outputs"][plot.name]["sources"] == [str(scene / "compare/report.json")]
    with pytest.raises(SystemExit):
        main(["--results", str(results), "--output", str(out)])


def test_comparisons_require_inventory_and_training_scope(tmp_path):
    evidence = Evidence()
    base = dict(dataset="serengeti", profile="pilot", seed=42, isolation="Leakage-screened", mode="validation",
                stage="standalone_validation", subset="night", protocol="COCO", inventory="matched-validation",
                comparison_group="test-scope", status="complete", source="fixture", **{"mAP50": .25})
    for arm, model, train, scope in (("A", "yolov8m", "train-a", "test-scope"),
                                      ("B", "yolov8m", "train-b", "test-scope"),
                                      ("A", "rtdetr_l", "train-a", "test-scope"),
                                      ("A", "fasterrcnn_r50_fpn", "different", "test-scope"),
                                      ("C_V1", "yolov8m", "train-c", "different-validation")):
        evidence.add("detector_evaluation", **{**base, "comparison_group": scope}, experiment=arm, detector=model,
                     run=f"{arm}/{model}", train_fingerprint=train)
    evidence.add("detector_evaluation", **base, experiment="E", detector="yolov8m", run="E/yolo-long",
                 train_fingerprint="train-e", configured_epochs=30, comparison_design="matched replacement")
    collect_comparisons(evidence)
    rows = evidence.rows["detector_comparisons"]
    arm = next(r for r in rows if r["comparison"] == "experiment" and r.get("run") == "A/yolov8m")
    arch = next(r for r in rows if r["comparison"] == "architecture" and r.get("run") == "A/yolov8m")
    assert {r["run"] for r in rows if r["group"] == arm["group"] and r.get("run")} == {"A/yolov8m", "B/yolov8m"}
    assert {r["run"] for r in rows if r["group"] == arch["group"] and r.get("run")} == {"A/yolov8m", "A/rtdetr_l"}
    missing = next(r for r in rows if r["group"] == arch["group"] and r["detector"] == "fasterrcnn_r50_fpn")
    assert missing["status"] == "no_matching_publication" and "mAP50" not in missing
    charts = Charts(tmp_path, 150)
    charts.comparison_plots(rows)
    assert len(charts.products) == 2


def test_native_rtdetr_diagnostics_audit_saved_args_and_epochs(tmp_path):
    work = tmp_path / "work"
    native = work / "native_001"
    native.mkdir(parents=True)
    write_json(work / "native_directory.json", {"directory": str(native)})
    args = {"data": "/dgx/prepared/dataset.yaml", "seed": 42, "epochs": 8, "warmup_bias_lr": .1, "lr0": .0001}
    (native / "args.yaml").write_text(yaml.safe_dump(args), encoding="utf-8")
    metrics = "metrics/mAP50(B)"
    csv_path = native / "results.csv"
    csv_path.write_text(f" epoch,{metrics},train/giou_loss,lr/pg0\n1,.1,4,.08\n8,.2,3,.00001\n", encoding="utf-8")
    history = {1: dict(epoch=1, **{metrics: .1, "train/giou_loss": 4, "lr/pg0": .08}),
               8: dict(epoch=8, **{metrics: .2, "train/giou_loss": 3, "lr/pg0": .00001})}
    evidence = Evidence()
    training = {"settings": {"data_yaml": args["data"], "seed": 42, "epochs": 8}, "backend_versions": {}}
    audit(evidence, tmp_path, training, history)
    audit_row, = evidence.coverage["rtdetr_diagnostics"]
    assert audit_row["native_history"] == "matches_published_history"
    assert audit_row["native_arguments"]["warmup_bias_lr"] == .1
    assert audit_row["metrics"][metrics]["peak_epoch"] == 8
    assert audit_row["metrics"]["lr/pg0"]["epoch_1"] == .08
    csv_path.write_text(f"epoch,{metrics}\n8,.9\n", encoding="utf-8")
    other = Evidence()
    audit(other, tmp_path, training, history)
    assert other.coverage["rtdetr_diagnostics"][0]["native_history"] == "unavailable"


def test_media_and_sam_join_follow_saved_lineage(tmp_path):
    results = tmp_path / "results"
    root = results / "scene_generation"
    v1, v2 = root / "v1", root / "v2"
    instance = dict(id="asset", source={"image_id": "source-a", "illumination": "ir"},
                    **{"class": "elephant"}, quality={"flags": [], "mask_box_iou": .7})
    with publish(v1 / "segment", "seg") as stage:
        write_json(stage / "items.json", [instance])
    with publish(v2 / "reuse", "reuse") as stage:
        write_json(stage / "items.json", {"source_checksums": {"segment": checksum(v1 / "segment/_complete.json")}})
    with publish(v2 / "asset-quality", "quality") as stage:
        write_json(stage / "items.json", [dict(id="asset", source_image_id="source-a", category="elephant",
                   illumination="ir", eligible=False, measurements={"holes": .2}, warnings=[], reasons=["hole"])])
        write_json(stage / "report.json", {"approved_input_count": 1, "eligible_count": 0})
    with publish(v2 / "review-assets", "review") as stage:
        Image.new("RGB", (10, 8), "blue").save(stage / "sheet_001.jpg")
        Image.new("RGB", (10, 8), "red").save(stage / "sheet_002.jpg")
    (v2 / "review-assets" / "sheet_002.jpg").write_bytes(b"tampered")
    from src.report_evidence_media import collect_samples

    evidence = Evidence(2)
    collect_scenes(evidence, results, [])
    collect_samples(evidence)
    pair, = evidence.rows["sam_lineage"]
    assert pair["mask_box_iou"] == .7 and pair["v2_eligible"] == 0 and pair["v2_holes"] == .2
    sample, = evidence.rows["sample_images"]
    assert sample["sha256"] == checksum(v2 / "review-assets" / "sheet_001.jpg")
    assert evidence.samples[sample["output"]] == (v2 / "review-assets" / "sheet_001.jpg").read_bytes()
    assert any("checksum" in item["detail"] for item in evidence.issues)
