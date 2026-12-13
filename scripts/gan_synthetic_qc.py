"""Run post-training GAN synthetic quality checks without touching training receipts."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from gan_synthetic_qc import check_package
from gan_v2_data import load_v2
from gan_v2_screening import key_of, verify_sources
from scripts.gan_layout_review import output_path
from scripts.gan_screened import model_checkpoint
from src.scene_generation.storage import assert_file, checksum, read_json, safe_id, stage_input


def quality_inputs(cfg, study, base, epoch, translation_count):
    dry = study / "cpu_screen"
    dry_hash = stage_input(dry)
    verify_sources(cfg, dry)
    recipe = read_json(base / "recipe" / "run.json")
    recipe, run, checkpoint = model_checkpoint(base, recipe["style"], epoch)
    if recipe["dry_run_sha256"] != dry_hash:
        raise ValueError("The checkpoint does not belong to the selected screening study")
    comparison = base / "results" / "matched-validation" / str(epoch)
    comparison_hash = stage_input(comparison)
    matched = read_json(comparison / "comparison.json")
    checkpoint_hash = checksum(checkpoint)
    if (matched["dry_run_sha256"] != dry_hash or matched["v2_sha256"] != checkpoint_hash
            or matched["evaluation"] != "standalone_matched_validation" or matched["epoch"] != epoch):
        raise ValueError("Matched validation refers to a different checkpoint or screen")
    for path, expected in matched["artifacts"].items():
        assert_file(path, expected)
    if translation_count is not None:
        if translation_count < 1 or recipe.get("exploratory_admission") or not recipe.get("audit_sha256"):
            raise ValueError("Only a human-audited GAN run can enter training-translation QC")
        package = base / "translation-review" / f"{epoch}_n{translation_count}"
        selection = read_json(run / "data" / "selection.json")["A"][:translation_count]
        selected = {key_of(row): row for row in selection}
        expected = set(selected)
        scope, verification = "train_translation", "human_audited_input_cohort"
    else:
        package = base / "results" / "validation" / run.name / str(epoch)
        samples = base / "results" / "evaluation" / run.name / f"{epoch}_n{matched['count']}_paired" / "sample_manifest.json"
        assert_file(samples, matched["artifacts"][str(samples)])
        expected = {key_of(row) for row in read_json(samples)["generated"]}
        scope, verification = "validation_diagnostics", "automatically_screened_exploratory" if recipe.get("exploratory_admission") else "human_audited_input_cohort"
    if not (package / "_complete.json").is_file():
        raise ValueError(f"Run the existing inference or translation-review stage first: {package}")
    inference = read_json(package / "inference.json")
    rows = read_json(package / "manifest.json")
    if (inference["sha256"] != checkpoint_hash or inference["checkpoint"] != str(checkpoint)
            or inference["size"] != 256 or {key_of(row) for row in rows} != expected or len(rows) != len(expected)):
        raise ValueError("Translation package checkpoint or membership differs from its publication")
    if scope == "validation_diagnostics" and rows != read_json(samples)["generated"]:
        raise ValueError("Validation translations differ from the frozen comparison inventory")
    if scope == "train_translation" and any(row["geometry"]["crop"] != selected[key_of(row)]["geometry"]["crop"] for row in rows):
        raise ValueError("Training translations differ from the approved staged crop")
    return package, recipe["style"], dict(scope=scope, verification_level=verification, epoch=epoch,
           checkpoint_sha256=checkpoint_hash, matched_validation_sha256=comparison_hash, dry_run_sha256=dry_hash,
           recipe_sha256=stage_input(base / "recipe"), inference_marker_sha256=checksum(package / "_complete.json"),
           source_inventory={key_of(row): row for row in read_json(dry / "source_inventory.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/gan_v2.yaml")
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--epoch", required=True, type=int)
    parser.add_argument("--qc-id", required=True)
    parser.add_argument("--translation-count", type=int, help="Published training package size, strict pathway only")
    parser.add_argument("--detector-root", type=Path)
    parser.add_argument("--detector-run", type=Path, help="Full model folder path for the requested detector root")
    args = parser.parse_args()
    if bool(args.detector_root) != bool(args.detector_run):
        parser.error("Provide both the independent detector results root and model folder")
    cfg = load_v2(args.config)
    study = output_path(ROOT / "results" / "gan_auto", safe_id(args.study_id))
    base = output_path(study, "training", safe_id(args.run_id))
    package, style, lineage = quality_inputs(cfg, study, base, args.epoch, args.translation_count)
    target = output_path(study, "synthetic_quality", safe_id(args.qc_id))
    detector = (args.detector_root.resolve(), args.detector_run.resolve()) if args.detector_root else None
    summary = check_package(package, target, style, lineage, detector)
    print(f"QC publication {target}: {summary['status_counts']}")


if __name__ == "__main__":
    main()
