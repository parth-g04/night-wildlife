"""Measure a read-only CycleGAN dataset expansion hypothesis on CPU."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from gan_expansion_inventory import run_inventory
from gan_v2_data import load_v2
from scripts.gan_layout_review import output_path
from src.scene_generation.storage import assert_file, read_json, safe_id, stage_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--inventory-id", required=True)
    parser.add_argument("--baseline-run", help="Completed color full run to compare actual training and validation crops")
    args = parser.parse_args()
    study = output_path(ROOT / "results/gan_auto", safe_id(args.study_id))
    dry = study / "cpu_screen"
    selection, validation = None, None
    if args.baseline_run:
        baseline = output_path(study, "training", safe_id(args.baseline_run))
        stage_input(baseline / "recipe")
        recipe = read_json(baseline / "recipe/run.json")
        if recipe["dry_run_sha256"] != stage_input(dry) or recipe["style"] != "color" or recipe["epochs"] != [25, 25]:
            raise ValueError("Baseline does not match this screened study's 50-epoch colour recipe")
        run = baseline / "results/runs/v2_color_full"
        selection = run / "data/selection.json"
        receipt = run / "checkpoint-receipts/50"
        stage_input(receipt)
        assert_file(run / "data/plan.json", read_json(receipt / "checkpoint.json")["plan_sha256"])
        validation = baseline / "results/evaluation/v2_color_full" / f"50_n{recipe['validation_count']}_paired/sample_manifest.json"
        matched = baseline / "results/matched-validation/50"
        stage_input(matched)
        assert_file(validation, read_json(matched / "comparison.json")["artifacts"][str(validation)])
    out = output_path(study, "expansion_inventories", safe_id(args.inventory_id))
    report = run_inventory(load_v2("configs/gan_v2.yaml"), dry, out, selection, validation)
    print(f"Published CPU-only inventory {out} with {report['balanced_color_pairs']} counterfactual color pairs")


if __name__ == "__main__":
    main()
