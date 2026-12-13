"""Run a separate exploratory V1-initialized V3 control or structure experiment."""

import argparse
from math import isfinite
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from gan_v2_cycle import NETWORKS, train, upstream_run
from gan_v2_data import load_v2
from scripts.gan_layout_review import output_path
from scripts.gan_screened import repository, training
from src.scene_generation.storage import assert_file, read_json, safe_id, stage_input


def structured_launch(cfg, script, args, logfile, seed, *, lock_fd=None):
    from gan_v3_structure import UPSTREAM

    controls = cfg["cycle_gan"]["v3_controls"]
    if script != "train.py" or cfg["cycle_gan"]["commit"] != UPSTREAM:
        raise ValueError("The opt-in structure adapter supports only the pinned CycleGAN trainer")
    data = Path(args[args.index("--dataroot")+1])
    bootstrap = (f"sys.path[:0] = {[str(ROOT), str(ROOT / 'src')]!r}\n"
                 "from gan_v3_structure import install\n"
                 f"install({controls['structure_weight']!r}, {controls['animal_weight']!r}, {str(data / 'selection.json')!r})")
    upstream_run(cfg, script, args, logfile, seed, lock_fd=lock_fd, bootstrap=bootstrap)


def controlled_train(cfg, style, mode):
    controls = cfg["cycle_gan"]["v3_controls"]
    train(cfg, style, mode, launch=structured_launch if controls["structure_weight"] else None)


def matched_reference(cfg, study, args):
    warm = output_path(study, "training", safe_id(args.reference_warm_run))
    receipt = stage_input(warm / "recipe")
    stage_input(warm / "training_complete")
    recipe = read_json(warm / "recipe/run.json")
    dataset = output_path(study, "datasets", "color", safe_id(args.dataset_id))
    if (recipe["style"] != "color" or recipe["mode"] != "full" or recipe["seed"] != cfg["seed"]
            or recipe["dataset_sha256"] != stage_input(dataset)
            or recipe["dry_run_sha256"] != stage_input(study / "cpu_screen")
            or recipe["train_pairs"] != args.limit or not recipe.get("exploratory_admission")
            or args.stage == "train" and recipe["validation_count"] != args.count):
        raise ValueError("V3 control must use the completed warm reference's cohort, membership, seed and validation count")
    initial = recipe["v1_initialization"]
    expected = {str(cfg["paths"]["v1_checkpoints"] / f"40_net_{name}.pth") for name in NETWORKS}
    if initial.keys() != expected:
        raise ValueError("V3 requires the warm reference's exact four V1 epoch-40 network paths")
    for path, expected_hash in initial.items():
        assert_file(path, expected_hash)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset-id", default="balanced_v1")
    parser.add_argument("--exploratory-admission-id", required=True)
    parser.add_argument("--reference-warm-run", required=True)
    parser.add_argument("--limit", type=int, default=126)
    parser.add_argument("--learning-rate", type=float, default=.0002)
    parser.add_argument("--structure-weight", type=float, default=0.)
    parser.add_argument("--animal-weight", type=float, default=0.)
    stages = parser.add_subparsers(dest="stage", required=True)
    bench = stages.add_parser("benchmark")
    bench.add_argument("--target-limit", type=int, default=126)
    bench.add_argument("--target-epochs", type=int, default=15)
    full = stages.add_parser("train")
    full.add_argument("--benchmark-id", required=True)
    full.add_argument("--count", required=True, type=int)
    full.add_argument("--epochs", type=int, nargs=2, default=[10, 5], metavar=("CONSTANT", "DECAY"))
    args = parser.parse_args()
    if (not all(isfinite(x) for x in (args.learning_rate, args.structure_weight, args.animal_weight))
            or not 0 < args.learning_rate < 1 or min(args.structure_weight, args.animal_weight) < 0
            or (args.animal_weight and not args.structure_weight)):
        parser.error("Use a positive learning rate, nonnegative loss weights, and animal weighting only with active structure loss")
    config = ROOT / "configs/gan_v2.yaml"
    cfg = load_v2(config)
    study = output_path(ROOT / "results/gan_auto", safe_id(args.study_id))
    args.style, args.v1_init, args.audit_id = "color", True, None
    controls = dict(protocol="exploratory_v3_structure_v1", learning_rate=args.learning_rate,
                    structure_weight=args.structure_weight, animal_weight=args.animal_weight, experimental_scope="gan_images_only",
                    reference_warm_recipe_sha256=matched_reference(cfg, study, args))
    training(cfg, args, study, study / "cpu_screen", repository(config),
             controls=controls, train_operation=controlled_train)


if __name__ == "__main__":
    main()
