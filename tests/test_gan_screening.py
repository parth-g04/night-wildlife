"""CPU regression coverage for screened cohorts, audit gates and run receipts."""

from contextlib import contextmanager
import shutil
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest
import yaml

from scripts import gan_screened as cli
from gan_audit_remediation import build_remediation, remediation_plan
from gan_exploratory_admission import admit
from gan_geometry import bottom_crop, read_boxes, write_boxes
from gan_layout_review import (DECISION_FIELDS, build_review, capture_metadata, ingest_layouts, ir_diagnosis,
                               rank_layouts, representative, rescreen_inputs)
from gan_priority_review import FRAME_FIELDS
from gan_v2_data import DOMAINS, read_csv, write_csv
from gan_v2_screening import COHORT, audit_clearance, dry_run, ingest_audit, prepare_dataset
from make_synthetic_dataset import make_synthetic_dataset
from src.scene_generation.storage import checksum, digest, publish, read_json, write_json


@pytest.fixture
def screened(tmp_path):
    processed = tmp_path / "processed"
    pool = processed / "serengeti" / "pool"
    paths = dict(pool=pool, subset=tmp_path / "subset.csv", candidates=tmp_path / "candidates",
                 dataset=tmp_path / "strict_dataset", results=tmp_path / "strict_results")
    cfg = dict(paths=paths, seed=42, cycle_gan=dict(commit="fixture"))
    specimens = [
        ("train_day", "a", "A", "day"), ("train_day", "b", "A", "day"),
        ("train_day", "dup", "A", "day"), ("train_day", "clipped", "A", "day"),
        ("train_day", "unknown", "unknown", "day"), ("train_day", "invalid", "A", "day"),
        ("train_day", "bad_size", "A", "day"),
        ("train_night", "ir_a", "B", "night_ir"), ("train_night", "ir_b", "B", "night_ir"),
        ("train_night", "color_a", "C", "night_color"), ("train_night", "color_b", "C", "night_color"),
        ("train_night", "border", "B", "review_night"), ("train_night", "mixed_a", "M", "night_ir"),
        ("train_night", "mixed_b", "M", "night_color"),
        ("val_day", "val_a", "D", "day"), ("val_day", "val_b", "D", "day"),
        ("val_night", "val_c", "E", "night_color"), ("val_night", "val_d", "E", "night_color"),
        ("test_day", "test", "F", "day"),
    ]
    assets, subset, queues = {}, [], {domain: [] for domain in DOMAINS}
    for i, (split, stem, camera, domain) in enumerate(specimens):
        target = pool / split / "images" / f"{stem}.png"
        label = pool / split / "labels" / f"{stem}.txt"
        rng = np.random.default_rng(i)
        if domain == "day":
            samples = [(125, 140, 90), (60, 105, 130)]
        elif domain == "night_color":
            samples = [(12, 20, 6), (95, 65, 30)]
        elif domain == "night_ir":
            samples = [(12, 12, 12), (81, 81, 81)]
        else:
            samples = [(10, 10, 11), (81, 81, 82)]
        mask = rng.integers(0, 2, (12, 16))
        if stem == "mixed_a":
            mask[:3] = 0
        tiles = np.array(samples, dtype=np.uint8)[mask]
        target.parent.mkdir(parents=True, exist_ok=True)
        image = Image.fromarray(tiles.repeat(6, axis=0).repeat(6, axis=1))
        if stem == "bad_size":
            image = image.resize((120, 72))
        image.save(target)
        y = .87 if stem == "clipped" else .5
        write_boxes(label, [(i % 5, .5, y, .2, .2)])
        if stem == "invalid":
            label.write_text("9 .5 .5 .2 .2\n", encoding="utf-8")
        phase, period = split.split("_")
        subset.append(dict(split=phase, period=period, location=camera, file_name=target.name))
        if phase == "train":
            queues[domain].append(dict(split=split, filename=target.name))
        assets[stem] = (target, label)
    shutil.copyfile(assets["dup"][0], assets["test"][0])
    write_csv(paths["subset"], subset, tuple(subset[0]))
    for domain, rows in queues.items():
        write_csv(paths["candidates"] / f"{domain}.csv", rows, ("split", "filename"))
    # Explicit layout metadata allows the test to catch an unapproved size even when the layout name matches.
    paths["camera_layouts"] = tmp_path / "layout.csv"
    write_csv(paths["camera_layouts"], [dict(split=split, filename=f"{stem}.png", layout=camera)
              for split, stem, camera, _ in specimens], ("split", "filename", "layout"))
    approval = tmp_path / "reviewed" / "approvals"
    witnesses = []
    approved_frames = []
    for split, stem, camera, domain in specimens:
        if stem not in {"a", "ir_a", "color_a", "mixed_a", "val_a", "val_b", "val_c", "val_d"}:
            continue
        image, label = assets[stem]
        fields = dict(split=split, filename=image.name, image_sha256=checksum(image), label_sha256=checksum(label))
        witnesses.append({**fields, "layout": camera, "proposed_crop": .1})
        if split.startswith("val_"):
            approved_frames.append({**fields, "domain": domain, "reviewer": "Fixture observer", "annotations_complete": "yes"})
    bundle = approval.parent / "review"
    with publish(bundle, "fixture") as stage:
        write_json(stage / "inventory.json", witnesses)
    with publish(approval, "fixture") as stage:
        write_json(stage / "review_receipt.json", {"bundle_sha256": checksum(bundle / "_complete.json")})
        rules = {camera: dict(bottom_fraction=.1, reviewer="Fixture observer", evidence="Layout witness")
                 for camera in ("A", "B", "C", "M", "D", "E")}
        (stage / "crop_rules.yaml").write_text(yaml.safe_dump({"layouts": rules}), encoding="utf-8")
        write_csv(stage / "illumination_review.csv", approved_frames, (*FRAME_FIELDS, "image_sha256", "label_sha256"))
    return cfg, assets, approval, processed


def run_screen(cfg, output, approval):
    return dry_run(cfg, output, [approval], 4, cli.ROOT / "scripts/gan_screening_audit.html", {"commit": "fixture"})


def test_screen_and_prepare_use_only_safe_train_rows(screened, tmp_path):
    cfg, assets, approval, _ = screened
    screen = tmp_path / "screen"
    report = run_screen(cfg, screen, approval)
    assert report["eligible_images"] == {"day": 2, "night_color": 2, "night_ir": 2}
    assert report["balanced_pairs"]["color"]["human_verified_validation"] == 2
    assert report["balanced_pairs"]["ir"]["human_verified_validation"] == 0
    assert report["balanced_pairs"]["color"]["signed_train_before_duplicate_screen"] == 0
    rows = {r["filename"]: r for r in read_json(screen / "decisions.json")}
    assert rows["dup.png"]["duplicate_reference"] == "test_day/test.png"
    assert rows["clipped.png"]["reason"] == "crop_clips_box"
    assert rows["bad_size.png"]["reason"] == rows["unknown.png"]["reason"] == "unverified_camera_crop"
    assert rows["invalid.png"]["reason"] == "invalid_label"
    assert rows["border.png"]["reason"] == "ambiguous_illumination"
    assert {rows[name]["reason"] for name in ("mixed_a.png", "mixed_b.png")} == {"mixed_style_layout"}
    audit = read_json(screen / "targeted_audit/sample.json")
    assert {card["stratum"] for card in audit} == {"accepted", "rejected", "borderline"}
    assert all(card["filename"] != "test.png" and not card["filename"].startswith("val_") for card in audit)
    assert cli.validation_config(cfg, screen, tmp_path / "outputs", "color", 2)["verified_review_only"]
    with pytest.raises(ValueError, match="supports 0 pairs"):
        cli.validation_config(cfg, screen, tmp_path / "outputs", "ir", 2)
    target = tmp_path / "dataset"
    assert prepare_dataset(cfg, screen, "color", 8, target) == 2
    manifest = read_json(target / "manifest.json")
    assert {row["domain"] for row in manifest} == {"day", "night_color"}
    for row in manifest:
        assert row["cohort"] == COHORT and "reviewer" not in row and "annotations_complete" not in row
        assert read_boxes(target / row["label"], 5)[0] == pytest.approx(row["projected_boxes"][0])
        with Image.open(target / row["image"]) as image:
            assert image.size == (96, 65)
    with pytest.raises(FileExistsError):
        prepare_dataset(cfg, screen, "color", 8, target)
    assets["test"][0].write_bytes(assets["a"][0].read_bytes())
    with pytest.raises(ValueError, match="changed since duplicate screening"):
        prepare_dataset(cfg, screen, "color", 8, tmp_path / "new_dataset")


def test_stale_human_approval_cannot_mark_reference_verified(screened, tmp_path):
    cfg, assets, approval, _ = screened
    write_boxes(assets["val_a"][1], [(2, .5, .5, .2, .2)])
    report = run_screen(cfg, tmp_path / "screen", approval)
    assert report["balanced_pairs"]["color"]["human_verified_validation"] == 1
    assert report["ignored_review_records"]["unbound_frame_decision"] == 1


def test_audit_is_bound_to_the_cohort_and_adverse_findings_block_training(screened, tmp_path):
    cfg, _, approval, _ = screened
    dry = tmp_path / "screen"
    run_screen(cfg, dry, approval)
    cards = read_json(dry / "targeted_audit/sample.json")
    selected = [dict(id=row["id"], illumination="pass", annotations="pass", crop="pass") for row in cards
                if row["stratum"] == "accepted" and row["audit_domain"] in {"day", "night_color"}]
    decisions = tmp_path / "observations.json"
    write_json(decisions, dict(reviewer="Fixture observer", observations=selected))
    ok = tmp_path / "audit"
    ingest_audit(dry, decisions, ok)
    assert audit_clearance(dry, ok, "color")
    with pytest.raises(ValueError, match="pending or adverse"):
        audit_clearance(dry, ok, "ir")
    selected[0]["annotations"] = "fail"
    write_json(decisions, dict(reviewer="Fixture observer", observations=selected))
    adverse = tmp_path / "audit_failure"
    ingest_audit(dry, decisions, adverse)
    with pytest.raises(ValueError, match="pending or adverse"):
        audit_clearance(dry, adverse, "color")
    selected[0]["annotations"] = "uncertain"
    write_json(decisions, dict(reviewer="Fixture observer", observations=selected))
    uncertain = tmp_path / "audit_uncertain"
    summary = ingest_audit(dry, decisions, uncertain)
    with pytest.raises(ValueError, match="pending or adverse"):
        audit_clearance(dry, uncertain, "color")
    assert any(row["measure"] == "annotations:uncertain" for row in summary["counts"])
    assert read_json(adverse / "observations.json")["observations"][0]["annotations"] == "fail"
    assert read_json(uncertain / "observations.json")["observations"][0]["annotations"] == "uncertain"


def test_screened_detector_export_requires_explicit_animal_and_box_approval(screened, tmp_path):
    _, assets, _, processed = screened
    image, label = assets["a"]
    folder = tmp_path / "translation"
    translated = folder / "fake" / "sample.png"
    translated.parent.mkdir(parents=True)
    shutil.copyfile(image, translated)
    geometry = bottom_crop((96, 72), 0)
    write_boxes(folder / "labels" / "sample.txt", read_boxes(label, 5))
    row = dict(split="train_day", generated_name=translated.name, source_image=str(image), source_label=str(label),
               cohort=COHORT, output_size=[96, 72], geometry=geometry.as_dict(), input_label="labels/sample.txt",
               sha256=checksum(translated), source_sha256=checksum(image), source_label_sha256=checksum(label),
               label_sha256=checksum(folder / "labels" / "sample.txt"), parent_checkpoint_sha256=digest("fixture checkpoint"))
    row["review_token"] = digest(row)
    manifest = folder / "manifest.json"
    write_json(manifest, [row])
    review = folder / "review.csv"
    decision = dict(generated_name=translated.name, decision="accept", reviewer="Fixture observer",
                    sha256=checksum(translated), review_token=row["review_token"])
    cfg = {"_root": tmp_path, "_paths": {"processed": processed}}
    write_csv(review, [decision], tuple(decision))
    with pytest.raises(ValueError, match="explicit animal, box and annotation approval"):
        make_synthetic_dataset(cfg, "auto_fixture", translated.parent, manifest, review)
    decision.update(animal_preserved="yes", boxes_align="yes", annotations_complete="yes")
    write_csv(review, [decision], tuple(decision))
    with pytest.raises(ValueError, match="including animal identity"):
        make_synthetic_dataset(cfg, "auto_fixture", translated.parent, manifest, review)
    decision["animal_identity_verified"] = "yes"
    write_csv(review, [decision], tuple(decision))
    with pytest.raises(ValueError, match="published synthetic quality receipt"):
        make_synthetic_dataset(cfg, "auto_fixture", translated.parent, manifest, review)
    quality = tmp_path / "quality"
    with publish(quality, "fixture") as stage:
        write_json(stage / "summary.json", dict(protocol="gan_synthetic_quality_v1", human_verification_required=True,
                   lineage=dict(scope="train_translation", verification_level="human_audited_input_cohort"),
                   translated_directory=str(translated.parent), manifest_sha256=checksum(manifest), detector=dict(validated=True)))
        write_json(stage / "results.json", [dict(generated_name=translated.name, generated_sha256=checksum(translated),
                   review_token=row["review_token"], status="automatically_screened_candidate", reasons=[], human_verified=False,
                   detector_agreement=dict(passed=True))])
    assert make_synthetic_dataset(cfg, "auto_fixture", translated.parent, manifest, review, quality_receipt=quality)["used"] == 1


def test_checkpoint_registry_can_resume_without_overwriting_verified_files(tmp_path):
    run = tmp_path / "v2_color_full"
    (run / "data").mkdir(parents=True)
    write_json(run / "data" / "plan.json", {"cohort": COHORT})
    model = run / "checkpoints" / run.name
    model.mkdir(parents=True)
    for network in cli.NETWORKS:
        with ZipFile(model / f"5_net_{network}.pth", "w") as path:
            path.writestr("state", "fixture bytes")
    (model / "10_net_G_A.pth").write_bytes(b"partial checkpoint")
    cli.checkpoint_registry(run, 10, 5)
    assert (run / "checkpoint-receipts/5/checkpoint.json").is_file()
    assert not (run / "checkpoint-receipts/10").exists()
    cli.checkpoint_registry(run, 10, 5)
    (model / "5_net_G_A.pth").write_bytes(b"changed checkpoint bytes")
    with pytest.raises(ValueError, match="Checksum changed"):
        cli.checkpoint_registry(run, 10, 5)


def test_projection_uses_measured_two_epoch_throughput():
    estimate = cli.benchmark_estimate(42, 200, 1600, 50)
    assert estimate["completed_steps"] == 400
    assert estimate["steps_per_second"] == pytest.approx(400 / 42)
    assert estimate["projected_training_seconds"] == 8400


def test_benchmark_and_larger_stage_bind_artifacts_and_reuse_completion(screened, tmp_path, monkeypatch):
    cfg, _, approval, _ = screened
    cfg["paths"]["v1_checkpoints"] = tmp_path / "v1"
    cfg["paths"]["v1_checkpoints"].mkdir()
    (cfg["paths"]["v1_checkpoints"] / "40_net_G_A.pth").write_bytes(b"historical V1")
    study = tmp_path / "experiment"
    dry = study / "cpu_screen"
    run_screen(cfg, dry, approval)
    prepare_dataset(cfg, dry, "color", 2, study / "datasets/color/version")
    cards = read_json(dry / "targeted_audit/sample.json")
    observations = tmp_path / "decisions.json"
    write_json(observations, dict(reviewer="Fixture observer", observations=[
        dict(id=row["id"], illumination="pass", annotations="pass", crop="pass") for row in cards
        if row["stratum"] == "accepted" and row["audit_domain"] in {"day", "night_color"}]))
    ingest_audit(dry, observations, study / "audits/checked")

    @contextmanager
    def fake_guard(stage, logs):
        attempt = logs / stage
        attempt.mkdir(parents=True)
        yield attempt

    calls = []

    def fake_train(options, style, mode):
        plan = options["cycle_gan"]
        schedule, every = plan[f"{mode}_epochs"], plan["save_every"]
        calls.append((style, mode, schedule, every))
        assert plan["screened_provenance"]
        run = options["paths"]["results"] / "runs" / f"v2_{style}_{mode}"
        model = run / "checkpoints" / run.name
        model.mkdir(parents=True)
        (run / "data").mkdir()
        (run / "training.log").write_text("Fake trainer\n", encoding="utf-8")
        write_json(run / "data/plan.json", {"cohort": COHORT})
        write_json(run / "data/selection.json", {"A": [1, 2], "B": [3, 4]})
        for epoch in range(every, sum(schedule) + 1, every):
            for network in cli.NETWORKS:
                with ZipFile(model / f"{epoch}_net_{network}.pth", "w") as path:
                    path.writestr("state", f"{epoch}:{network}")

    monkeypatch.setattr(cli, "guarded", fake_guard)
    monkeypatch.setattr(cli, "train", fake_train)
    common = dict(style="color", dataset_id="version", audit_id="checked", limit=2, v1_init=False)
    version = {"config_sha256": "fixture", "code_sha256": {}}
    benchmark = SimpleNamespace(**common, stage="benchmark", run_id="bench", target_limit=2, target_epochs=10)
    cli.training(cfg, benchmark, study, dry, version)
    full = SimpleNamespace(**common, stage="train", run_id="larger", benchmark_id="bench", epochs=(5, 5), count=2)
    cli.training(cfg, full, study, dry, version)
    cli.training(cfg, full, study, dry, version)
    assert calls == [("color", "pilot", (1, 1), 1), ("color", "full", (5, 5), 5)]
    latest = study / "training/larger"
    assert read_json(latest / "recipe/run.json")["validation_count"] == 2
    assert cli.model_checkpoint(latest, "color", 5)[-1].name == "5_net_G_A.pth"


def test_layout_review_rescreens_only_the_exact_group_and_keeps_old_approvals(screened, tmp_path):
    cfg, _, approval, _ = screened
    dry = tmp_path / "screen"
    run_screen(cfg, dry, approval)
    review = tmp_path / "layout_bundle"
    ranked, selected = build_review(cfg, dry, review, 12, 4)
    assert ranked == selected == 2
    assert len(list((review / "sheets").glob("*.png"))) == 2
    groups = {row["camera"]: row for row in read_json(review / "inventory.json")}
    larger = groups["A"]
    assert larger["dimensions"] == [120, 72]
    assert larger["potential"]["0.0"]["day"] == 1
    decisions = tmp_path / "layout-decisions.csv"
    publication = tmp_path / "layout-decisions"
    write_csv(decisions, [dict(group_id=larger["group_id"], decision="approve", bottom_fraction="0.06",
                              reviewer="Fixture observer", evidence="All four displayed boundaries checked")], DECISION_FIELDS)
    with pytest.raises(ValueError, match="displayed crop fraction"):
        ingest_layouts(cfg, dry, review, decisions, publication)
    write_csv(decisions, [dict(group_id=larger["group_id"], decision="approve", bottom_fraction="0",
                              reviewer="Fixture observer", evidence="Clean full frame for this framing")], DECISION_FIELDS)
    summary = ingest_layouts(cfg, dry, review, decisions, publication)
    assert (summary["approved_layouts"], summary["pending_layouts"], summary["frame_approvals"]) == (1, 1, 0)
    roots, lineage = rescreen_inputs(cfg, dry, review, publication)
    assert roots[0] == approval
    new = tmp_path / "new-screen"
    dry_run(cfg, new, roots, 3, cli.ROOT / "scripts/gan_screening_audit.html", lineage)
    old_frames = {r["filename"]: r for r in read_json(dry / "decisions.json")}
    new_frames = {r["filename"]: r for r in read_json(new / "decisions.json")}
    assert old_frames["bad_size.png"]["reason"] == "unverified_camera_crop"
    assert new_frames["bad_size.png"]["reason"] is None
    assert new_frames["bad_size.png"]["crop_evidence"]["fraction"] == 0
    assert new_frames["a.png"]["crop_evidence"]["fraction"] == .1
    assert new_frames["unknown.png"]["reason"] == "unverified_camera_crop"
    assert new_frames["dup.png"]["reason"] == "near_duplicate"
    assert new_frames["mixed_a.png"]["reason"] == "mixed_style_layout"
    assert read_json(new / "summary.json")["validation_images"] == read_json(dry / "summary.json")["validation_images"]


def test_layout_ranking_discounts_hidden_mixed_and_tiny_candidates():
    def frame(name, location, day, domain, reason, box=(0, .5, .5, .2, .2)):
        return dict(split="train_day" if day else "train_night", filename=name, location=location,
                    layout="shared", dimensions=[100, 100], domain=domain, heuristic_domain=domain,
                    reason=reason, boxes=[box])

    gap = "unverified_camera_crop"
    rows = [frame("ready", "known", True, "day", None), frame("expand", "new_night", False, "night_ir", gap),
            frame("mixed_1", "mixed", False, "night_ir", gap), frame("mixed_2", "mixed", False, "night_color", gap),
            frame("tiny", "tiny", False, "night_color", gap, (0, .5, .5, .01, .01)),
            frame("another_day", "day", True, "day", gap)]
    result = rank_layouts(rows, 12)
    assert result[0]["camera"] == "new_night"
    assert result[0]["marginal_pairs"]["night_ir"] == 1
    assert sum(row["shortlisted"] for row in result) == 2
    assert {row["camera"]: row["blocked_by_other_rules"] for row in result if not row["shortlisted"]} == {"mixed": 2, "tiny": 1}


def test_focused_crop_shows_both_outcomes_and_clipped_witness_does_not_block_approval(screened, tmp_path):
    cfg, _, approval, _ = screened
    for path_key, field in (("subset", "location"), ("camera_layouts", "layout")):
        path = cfg["paths"][path_key]
        name = "file_name" if path_key == "subset" else "filename"
        rows = list(read_csv(path, (name, field)))
        for row in rows:
            if row[name] == "clipped.png":
                row[field] = "unknown"
        write_csv(path, rows, tuple(rows[0]))
    dry, review = tmp_path / "screen", tmp_path / "focused_review"
    run_screen(cfg, dry, approval)
    build_review(cfg, dry, review, 12, 4, focus_crop=.05)
    group = next(row for row in read_json(review / "inventory.json") if row["camera"] == "unknown")
    assert {w["filename"]: w["sample_role"] for w in group["witnesses"]} == {
        "unknown.png": "recoverable", "clipped.png": "crop_clips_box"}
    for role in ("recoverable", "crop_clips_box"):
        assert (review / "sheets" / f"{group['group_id']}_{role}_001.png").is_file()
    decisions, publication = tmp_path / "layout-decisions.csv", tmp_path / "layout-decisions"
    write_csv(decisions, [dict(group_id=group["group_id"], decision="approve", bottom_fraction="0.05",
                               reviewer="Fixture observer", evidence="Bottom strip consistent across both witnesses")], DECISION_FIELDS)
    assert ingest_layouts(cfg, dry, review, decisions, publication)["frame_approvals"] == 0
    roots, lineage = rescreen_inputs(cfg, dry, review, publication)
    final = tmp_path / "rescreened"
    dry_run(cfg, final, roots, 3, cli.ROOT / "scripts/gan_screening_audit.html", lineage)
    frames = {row["filename"]: row for row in read_json(final / "decisions.json")}
    assert frames["unknown.png"]["reason"] is None
    assert frames["clipped.png"]["reason"] == "crop_clips_box"


def test_session_selection_and_ir_receipts(screened, tmp_path):
    cfg, assets, approval, _ = screened
    dry = tmp_path / "screen"
    run_screen(cfg, dry, approval)
    rows = read_json(dry / "decisions.json")
    day_rows = [r for r in rows if r["filename"] in {"a.png", "b.png", "clipped.png"}]
    info = tmp_path / "sessions.csv"
    captures = [dict(file_name="a.png", season="S1", sequence_id="burst", datetime="2025-02-03 09:30:00"),
                dict(file_name="b.png", season="S1", sequence_id="burst", datetime="2025-02-03 09:31:00"),
                dict(file_name="clipped.png", season="S1", sequence_id="", datetime="2025-02-04 09:30:00")]
    write_csv(info, captures, tuple(captures[0]))
    examples = representative(dict(frames=day_rows, candidate_rows=day_rows), capture_metadata(info), 2, 42)
    assert {r["session_source"] for r in examples} == {"sequence", "capture_day_proxy"}
    extra = tmp_path / "prior-ir"
    with publish(extra, "fixture prior approvals") as stage:
        fields = (*FRAME_FIELDS, "image_sha256", "label_sha256")
        write_csv(stage / "illumination_review.csv", [dict(split="train_night", filename=f"{name}.png",
                  domain="night_ir", reviewer="Prior human reviewer", annotations_complete="yes",
                  image_sha256=checksum(assets[name][0]), label_sha256=checksum(assets[name][1]))
                  for name in ("ir_a", "mixed_a")], fields)
    report, frames = ir_diagnosis(dry, read_json(dry / "summary.json"), rows, [extra])
    assert report["ir_queue_fates"] == {"eligible": 2, "mixed_style_layout": 1}
    assert {r["fate"] for r in report["verified_ir_fates"] if r["binding"] == "hash_match"} == {"eligible", "mixed_style_layout"}
    frame = next(r for r in frames if r["filename"] == "mixed_a.png")
    assert frame["mixed_style_layout"] is True
    assert frame["matching_signed_sources"] == [str(extra)]
    assert frame["ir_decision_applied_or_reference"] is False


def test_audit_remediation_excludes_session_and_duplicates_and_requires_new_peer_audit(screened, tmp_path):
    cfg, assets, approval, _ = screened
    subset = cfg["paths"]["subset"]
    rows = list(read_csv(subset, ("file_name",)))
    for row in rows:
        row["sequence_id"] = "affected" if row["file_name"] in {"a.png", "dup.png"} else "other"
    fields = tuple(rows[0])
    rows.append({**next(row for row in rows if row["file_name"] == "a.png"), "file_name": "later_duplicate.png", "sequence_id": "later"})
    write_csv(subset, rows, fields)
    source, label = assets["a"]
    shutil.copyfile(source, source.with_name("later_duplicate.png"))
    shutil.copyfile(label, label.with_name("later_duplicate.txt"))
    queue = cfg["paths"]["candidates"] / "day.csv"
    candidate_fields = ("split", "filename")
    write_csv(queue, [*read_csv(queue, candidate_fields), dict(split="train_day", filename="later_duplicate.png")], candidate_fields)
    cfg["paths"]["camera_layouts"].write_text(cfg["paths"]["camera_layouts"].read_text(encoding="utf-8")
                                              + "train_day,later_duplicate.png,A\n", encoding="utf-8")

    dry = tmp_path / "old"
    run_screen(cfg, dry, approval)
    audit, observations = tmp_path / "targeted_01", tmp_path / "observations.json"
    initial = read_json(dry / "targeted_audit/sample.json")
    write_json(observations, dict(reviewer="Human reviewer", observations=[dict(
        id=card["id"], illumination="pass", crop="pass", annotations="uncertain" if card["filename"] == "a.png" else "pass",
        notes="Species obscured" if card["filename"] == "a.png" else "") for card in initial]))
    ingest_audit(dry, observations, audit)
    with pytest.raises(ValueError, match="pending or adverse"):
        audit_clearance(dry, audit, "color")

    review = tmp_path / "remediation"
    assert build_remediation(cfg, dry, audit, review) == 1
    assert (review / "original-observations.json").read_bytes() == (audit / "observations.json").read_bytes()
    issue = read_json(review / "findings.json")[0]
    triage = tmp_path / "triage.csv"
    decision = dict(id=issue["id"], annotation_issue="uncertain_species", reviewer="Human reviewer",
                    investigation_notes="Related sequence shares poor visibility")
    write_csv(triage, [decision], tuple(decision))
    plan = remediation_plan(cfg, dry, audit, review, triage, "new")
    assert {row["filename"] for row in plan["quarantine"]} == {"a.png", "dup.png"}
    new = tmp_path / "new"
    report = dry_run(cfg, new, [approval], 3, cli.ROOT / "scripts/gan_screening_audit.html", {}, remediation=plan)
    assert report["eligible_images"]["day"] == 1
    decisions = {row["filename"]: row for row in read_json(new / "decisions.json")}
    assert decisions["later_duplicate.png"]["reason"] == "near_duplicate_of_quarantine"
    assert decisions["dup.png"]["reason"] == "audit_quarantine"
    assert next(row for row in read_json(dry / "decisions.json") if row["filename"] == "dup.png")["duplicate_reference"] == "test_day/test.png"
    new_cards = read_json(new / "targeted_audit/sample.json")
    assert {card["id"] for card in initial}.isdisjoint(card["id"] for card in new_cards)
    assert any(card["filename"] == "b.png" and "remediation_same_camera_peer" in card["flags"] for card in new_cards)
    with pytest.raises(ValueError, match="belongs to a different CPU screen"):
        audit_clearance(new, audit, "color")
    with pytest.raises(ValueError, match="Invalid audit observation"):
        ingest_audit(new, observations, tmp_path / "replayed")

    write_json(observations, dict(reviewer="Human reviewer", observations=[dict(
        id=card["id"], illumination="pass", crop="pass", annotations="pass") for card in new_cards]))
    new_audit = tmp_path / "new_audit"
    ingest_audit(new, observations, new_audit)
    assert audit_clearance(new, new_audit, "color")


def test_exploratory_admission_reproduces_screen_and_never_clears_detector_export(screened, tmp_path, monkeypatch):
    cfg, assets, approval, _ = screened
    study = tmp_path / "remediated"
    dry = study / "cpu_screen"
    dataset = study / "datasets/color/balanced_v1"
    receipt = study / "exploratory_admissions/image_only_v1"
    rejected_image, rejected_label = assets["unknown"]
    version = dict(code_sha256={"fixture.py": digest("code")}, config_sha256=digest("config"), commit="fixture")
    plan = dict(scope="fixture", findings=[], affected_cameras=["unknown"], sessions={}, old_screen_sha256="prior",
                source_audit_sha256="audit", review_sha256="review", triage_sha256="triage",
                quarantine=[dict(split="train_day", filename=rejected_image.name, image_sha256=checksum(rejected_image),
                                 label_sha256=checksum(rejected_label), triggers=[{"id": "original"}])])
    dry_run(cfg, dry, [approval], 2, cli.ROOT / "scripts/gan_screening_audit.html", version, remediation=plan)
    prepare_dataset(cfg, dry, "color", 2, dataset)
    with pytest.raises(ValueError, match="Expected exactly 3 pairs"):
        admit(cfg, study, dry, dataset, "color", receipt, version, 3)
    evidence = admit(cfg, study, dry, dataset, "color", receipt, version, 2)
    assert evidence["human_audit_clearance_used"] is False and evidence["detector_export_allowed"] is False
    assert evidence["observed_audit_publications"] == [] and evidence["quarantine_count"] == 1
    assert evidence["dataset_sha256"] == checksum(dataset / "_complete.json")

    @contextmanager
    def fake_guard(stage, logs):
        raise RuntimeError("GPU admission guard reached")
        yield

    monkeypatch.setattr(cli, "guarded", fake_guard)
    args = SimpleNamespace(style="color", dataset_id="balanced_v1", limit=2, stage="benchmark", run_id="probe",
                           v1_init=False, audit_id=None, exploratory_admission_id="image_only_v1", target_limit=2, target_epochs=50)
    with pytest.raises(RuntimeError, match="GPU admission guard reached"):
        cli.training(cfg, args, study, dry, version)
    recipe = read_json(study / "training/probe/recipe/run.json")
    assert "audit_sha256" not in recipe and recipe["exploratory_admission"]["detector_export_allowed"] is False
    monkeypatch.setattr(cli, "model_checkpoint", lambda *args: (recipe, None, None))
    with pytest.raises(ValueError, match="no synthetic detector translation"):
        cli.translate_for_review(cfg, SimpleNamespace(style="color", epoch=5, run_id="probe"), study, dry)

    sample = read_json(dry / "targeted_audit/sample.json")
    card = next(row for row in sample if row["stratum"] == "accepted")
    observed = tmp_path / "new_observations.json"
    write_json(observed, dict(reviewer="Human reviewer", observations=[dict(id=card["id"], illumination="pass",
               annotations="uncertain", crop="pass", notes="Unverified")]))
    ingest_audit(dry, observed, study / "audits/partial")
    with pytest.raises(ValueError, match="Published adverse accepted-frame observations require remediation"):
        cli.training(cfg, args, study, dry, version)


def test_exploratory_admission_rejects_pixel_changes_even_with_resealed_prepared_receipt(screened, tmp_path):
    from gan_exploratory_admission import verify_membership
    from gan_v2_data import pool_index

    cfg, _, approval, _ = screened
    dry, dataset = tmp_path / "screen", tmp_path / "dataset"
    run_screen(cfg, dry, approval)
    prepare_dataset(cfg, dry, "color", 2, dataset)
    item = read_json(dataset / "manifest.json")[0]
    picture = dataset / item["image"]
    with Image.open(picture) as image:
        corrupted = Image.new("RGB", image.size, "red")
    corrupted.save(picture)
    marker = read_json(dataset / "_complete.json")
    marker["files"][item["image"]] = checksum(picture)
    write_json(dataset / "_complete.json", marker)
    with pytest.raises(ValueError, match="Prepared pixels differ"):
        verify_membership(dataset, read_json(dry / "decisions.json"), "color", 2, pool_index(cfg))
