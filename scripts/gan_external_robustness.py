"""Run an external, provenance-bound image-only challenge separate from validation and test."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from gan_priority_review import filter_duplicates
from gan_v2_data import PoolImage, load_v2, pool_index, upstream_dir
from scripts.gan_illumination_diagnostic import image_metrics
from scripts.gan_layout_review import output_path
from scripts.gan_screened import model_checkpoint
from src.demo_inference import decode_upload
from src.gan_inference import NightTranslator
from src.scene_generation.storage import assert_file, checksum, csv_rows, digest, publish, read_json, safe_id, stage_input, write_json

FIELDS = ("id", "image", "sha256", "source", "license", "capture_domain")


def independent_inventory(manifest, pool):
    inputs = {}
    challenge = {}
    for row in csv_rows(manifest, FIELDS):
        name = safe_id(row["id"])
        if name in inputs or not row["source"] or not row["license"] or row["capture_domain"] not in {"camera_trap", "wildlife_photo"}:
            raise ValueError(f"External input needs a unique ID, source, license and capture domain: {name}")
        image = (manifest.parent / row["image"]).resolve()
        assert_file(image, row["sha256"])
        decode_upload(image.read_bytes())
        key = "train_external_probe", name
        challenge[key] = PoolImage(key[0], image, image, row["source"])
        inputs[name] = {**row, "image": str(image)}
    if not inputs:
        raise ValueError("Provide at least one external challenge image")
    # The shared matcher expects a filename-based pool key. Use its actual path names internally.
    by_pool_key = {entry.key: inputs[name] for (_, name), entry in challenge.items()}
    if len(by_pool_key) != len(inputs):
        raise ValueError("External challenge image basenames must be unique")
    combined = {**pool, **{entry.key: entry for entry in challenge.values()}}
    known_train = [key for key in pool if key[0] in {"train_day", "train_night", "train_dusk"}]
    decisions = [{"split": split, "filename": filename} for split, filename in by_pool_key]
    kept, rejected = filter_duplicates(combined, decisions, quarantine=known_train)
    selected = [by_pool_key[(row["split"], row["filename"])] for row in kept]
    omitted = [{**row, "id": by_pool_key[(row["split"], row["filename"])]["id"]} for row in rejected]
    return selected, omitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-id", required=True)
    parser.add_argument("--checkpoint", nargs=3, action="append", metavar=("LABEL", "RUN_ID", "EPOCH"), default=[])
    args = parser.parse_args()
    cfg = load_v2("configs/gan_v2.yaml")
    study = output_path(ROOT / "results/gan_auto", safe_id(args.study_id))
    dry_hash = stage_input(study / "cpu_screen")
    upstream = upstream_dir(cfg)
    entries, rejects = independent_inventory(args.manifest.resolve(), pool_index(cfg))
    paths = {"v1_e40": cfg["paths"]["v1_checkpoints"] / "40_net_G_A.pth"}
    for label, run_id, epoch_value in args.checkpoint:
        label, epoch = safe_id(label), int(epoch_value)
        if label in paths:
            parser.error(f"Duplicate checkpoint label: {label}")
        base = output_path(study, "training", safe_id(run_id))
        recipe, _, checkpoint = model_checkpoint(base, "color", epoch)
        validation = base / "results" / "matched-validation" / str(epoch)
        stage_input(validation)
        record = read_json(validation / "comparison.json")
        if (recipe["dry_run_sha256"] != dry_hash or record["v2_sha256"] != checksum(checkpoint)
                or record["evaluation"] != "standalone_matched_validation"):
            raise ValueError("External comparisons require an already published colour validation checkpoint")
        paths[label] = checkpoint
    hashes = {label: checksum(path) for label, path in paths.items()}
    output = output_path(study, "external_robustness", safe_id(args.output_id))
    with publish(output, digest([entries, rejects, hashes, dry_hash])) as stage:
        results = []
        for label, path in paths.items() if entries else ():
            model = NightTranslator(path, upstream=upstream, device="cpu", version="v1" if label == "v1_e40" else "v2")
            if model.metadata["sha256"] != hashes[label]:
                raise ValueError("Checkpoint changed during external evaluation")
            folder = stage / label
            folder.mkdir()
            for row in entries:
                assert_file(row["image"], row["sha256"])
                original = decode_upload(Path(row["image"]).read_bytes())
                generated, _ = model.translate(original)
                generated.save(folder / f"{row['id']}.png")
                results.append(dict(id=row["id"], capture_domain=row["capture_domain"], model=label,
                                    **image_metrics(generated, model.preprocess(original))))
            del model
        write_json(stage / "comparison.json", dict(protocol="external_image_robustness_diagnostic", validation_or_test=False,
                   checkpoints=hashes, examples=entries, rejected_near_duplicates=rejects, observations=results,
                   limits="Separate qualitative domain-shift challenge. Perceptual screening against project image pools is approximate. No detector labels or semantic approval."))
    print(f"Published external robustness diagnostics at {output}")


if __name__ == "__main__":
    main()
