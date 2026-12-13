"""CPU compatibility and matched-design preflight for an exploratory V1 warm-start."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from gan_v2_cycle import NETWORKS, checkpoint_complete
from gan_v2_data import load_v2, upstream_dir
from scripts.gan_layout_review import output_path
from scripts.gan_screened import repository
from src.scene_generation.storage import assert_file, checksum, digest, publish, read_json, safe_id, stage_input, write_json


def comparable_baseline(cfg, study, baseline, dataset):
    stage_input(baseline / "recipe")
    recipe = read_json(baseline / "recipe/run.json")
    stage_input(baseline / "training_complete")
    if (recipe["style"], recipe["mode"], recipe["epochs"], recipe["save_every"]) != ("color", "full", [25, 25], 5):
        raise ValueError("The completed comparison baseline must use color, 25+25 epochs and five-epoch checkpointing")
    if recipe["v1_initialization"] or not recipe.get("exploratory_admission"):
        raise ValueError("The comparison baseline must be the fresh exploratory run")
    admission = Path(recipe["exploratory_admission"]["path"])
    if (admission.parent != study / "exploratory_admissions" or stage_input(admission) != recipe["exploratory_admission"]["receipt_sha256"]
            or stage_input(dataset) != recipe["dataset_sha256"] or stage_input(study / "cpu_screen") != recipe["dry_run_sha256"]):
        raise ValueError("Baseline image membership, admission, or validation study changed")
    run = baseline / "results/runs/v2_color_full"
    selected = read_json(run / "data/selection.json")
    if set(selected) != {"A", "B"} or any(len(rows) != recipe["train_pairs"] for rows in selected.values()):
        raise ValueError("Baseline selected image count disagrees with the recorded recipe")
    if recipe["seed"] != cfg["seed"] or Path(read_json(run / "data/plan.json")["dataset"]) != dataset:
        raise ValueError("Baseline seed or dataset differs from the requested warm-start recipe")
    records = []
    protocol = baseline / "results/validation-protocol"
    protocol_hash = stage_input(protocol)
    for epoch in range(5, 51, 5):
        checkpoint = run / "checkpoint-receipts" / str(epoch)
        stage_input(checkpoint)
        comparison = baseline / "results/matched-validation" / str(epoch)
        comparison_hash = stage_input(comparison)
        validation = read_json(comparison / "comparison.json")
        hashes = read_json(checkpoint / "checkpoint.json")["network_sha256"]
        if set(hashes) != {f"{epoch}_net_{name}.pth" for name in NETWORKS}:
            raise ValueError(f"Baseline epoch {epoch} has an incomplete checkpoint receipt")
        for name, expected in hashes.items():
            assert_file(run / "checkpoints/v2_color_full" / name, expected)
        if (validation["evaluation"] != "standalone_matched_validation" or validation["count"] != recipe["validation_count"]
                or validation["v1_sha256"] != recipe["validation_v1_sha256"] or validation["dry_run_sha256"] != recipe["dry_run_sha256"]
                or validation["v2_sha256"] != hashes[f"{epoch}_net_G_A.pth"]):
            raise ValueError(f"Published baseline validation disagrees with its epoch-{epoch} configuration")
        for path, expected in validation["artifacts"].items():
            assert_file(path, expected)
        records.append({"epoch": epoch, "comparison_sha256": comparison_hash})
    return dict(admission_id=admission.name, dataset_id=dataset.name, pairs=recipe["train_pairs"], count=recipe["validation_count"],
                baseline_recipe_sha256=stage_input(baseline / "recipe"), baseline_selection_sha256=checksum(run / "data/selection.json"),
                v1_generator_sha256=recipe["validation_v1_sha256"], validation_protocol_sha256=protocol_hash,
                baseline_validation=records, implementation_sha256=recipe["implementation_sha256"], seed=recipe["seed"])


def verify_v1_networks(cfg, expected_generator):
    import torch

    source = cfg["paths"]["v1_checkpoints"]
    if not checkpoint_complete(source, 40):
        raise ValueError("V1 warm-start requires four readable epoch-40 network archives")
    upstream = upstream_dir(cfg)
    spec = spec_from_file_location("_gan_warmstart_networks", upstream / "models/networks.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    norm = module.get_norm_layer("instance")
    result = {}
    for name in NETWORKS:
        path = source / f"40_net_{name}.pth"
        expected = checksum(path)
        if name == "G_A" and expected != expected_generator:
            raise ValueError("V1 G_A differs from the baseline's evaluation generator")
        if name.startswith("G_"):
            model = module.ResnetGenerator(3, 3, 64, norm_layer=norm, use_dropout=False, n_blocks=9)
        else:
            model = module.NLayerDiscriminator(3, ndf=64, n_layers=3, norm_layer=norm)
        # Match the current pinned loader's strict, unwrapped weights contract.
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        assert_file(path, expected)
        result[name] = dict(path=str(path), sha256=expected, parameters=sum(parameter.numel() for parameter in model.parameters()))
        del state, model
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--dataset-id", default="balanced_v1")
    parser.add_argument("--receipt-id", required=True)
    args = parser.parse_args()
    config = ROOT / "configs/gan_v2.yaml"
    cfg = load_v2(config)
    study = output_path(ROOT / "results/gan_auto", safe_id(args.study_id))
    design = comparable_baseline(cfg, study, output_path(study, "training", safe_id(args.baseline_run)),
                                 output_path(study, "datasets", "color", safe_id(args.dataset_id)))
    version = repository(config)
    if design["implementation_sha256"] != digest([version["config_sha256"], version["code_sha256"]]):
        raise ValueError("The warm-start trainer implementation differs from the completed baseline")
    design.update(baseline_run=args.baseline_run, v1_initialization=verify_v1_networks(cfg, design["v1_generator_sha256"]),
                  software=version, schedule=dict(constant=25, decay=25, save_every=5),
                  reset=["Adam optimizer state", "scheduler state starting at epoch 1", "replay buffers", "iteration and epoch counters", "random stream seeded from the V2 seed"])
    output = output_path(study, "warmstart_preflight", safe_id(args.receipt_id))
    with publish(output, digest(design)) as stage:
        write_json(stage / "design.json", design)
    print(f"Verified all four V1 networks on CPU; matched design: {output / 'design.json'}")


if __name__ == "__main__":
    main()
