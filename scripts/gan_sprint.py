"""Independent stages for the nighttime wildlife GAN deadline sprint."""
import argparse
from contextlib import ExitStack
from hashlib import file_digest
from itertools import islice
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import monotonic
from uuid import uuid4

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from common import load_config, resolve_repo_path
from gan_detector_handoff import handoff
from gan_inference import NightTranslator
from gan_priority_review import build_review, ingest
from gan_v2_audit import sheet
from gan_v1_sprint import review_package, translate, v1_inventory
from gan_v2_cycle import (checkpoint_complete, eligible_layouts, infer, ranked_validation, source_rows, train,
                          v2_inference)
from gan_v2_data import (build_directory, digest, layouts, load_v2, log, pool_index, read_json,
                         reusable, reviewed_illumination, upstream_dir, write_json)
from gan_v2_quality import evaluate, record_preservation
from hardware import check_gpu, machine
from make_synthetic_dataset import sha256
from prepare_gan_v2 import prepare
from src.demo_artifacts import published_document, read_gan_v2_release
from src.scene_generation.storage import assert_file, publish, safe_id
from src.submission_detectors import submission_gpu_slot


def admission(device):
    import torch

    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if torch.device(device).type == "cuda":
        check_gpu(device, machine(ROOT))
    return device


def v2_config(cfg, root, args):
    run = root / "v2" / safe_id(args.v2_run)
    return {**cfg, "paths": {**cfg["paths"], "dataset": run / "dataset", "results": run / "results"},
            "cycle_gan": {**cfg["cycle_gan"], "pilot_limit": args.pilot_limit,
                          "pilot_epochs": args.epochs, "save_every": 1, "workers": 0,
                          "validation_limit": args.count, "reviewed_validation_layouts_only": True}}


def preflight(cfg, root, device):
    upstream_dir(cfg)
    pool_count = len(v1_inventory(cfg))
    checkpoint = cfg["paths"]["v1_checkpoints"] / "40_net_G_A.pth"
    checksum = sha256(checkpoint)
    resources = machine(ROOT)
    if not resources["torch"].get("version"):
        raise RuntimeError(f"PyTorch is unavailable: {resources['torch']}")
    if root.exists() and not root.is_dir():
        raise ValueError(f"Sprint output must be a directory: {root}")
    volume = next(path for path in (root, *root.parents) if path.is_dir())
    log("preflight", root=root, train_day=pool_count, checkpoint=checkpoint, sha256=checksum,
        device=admission(device), free_gib=round(shutil.disk_usage(volume).free / 2**30, 2),
        torch=resources["torch"], rollout="review snapshot can start as soon as an item completes")


def app_smoke(cfg, root, device, image=None, *, fresh=False):
    source = resolve_repo_path(image) if image else v1_inventory(cfg)[0].image
    checkpoint = cfg["paths"]["v1_checkpoints"] / "40_net_G_A.pth"
    upstream = upstream_dir(cfg)
    selected_device = admission(device)
    input_hash = sha256(source)
    checkpoint_hash = sha256(checkpoint)
    signature = digest([1, input_hash, checkpoint_hash, cfg["cycle_gan"]["commit"], selected_device])
    name = f"{signature[:12]}-fresh-{uuid4().hex}" if fresh else signature[:12]
    output = root / "app_smoke" / name
    cached = reusable(output, signature)
    if not cached:
        translator = NightTranslator(checkpoint, upstream=upstream, device=selected_device)
        with build_directory(output, signature) as stage, source.open("rb") as upload:
            if translator.metadata["sha256"] != checkpoint_hash:
                raise ValueError("Application checkpoint changed before inference")
            if file_digest(upload, "sha256").hexdigest() != input_hash:
                raise ValueError("Application input changed before inference")
            upload.seek(0)
            image, metadata = translator.translate(upload)
            if image.size != (256, 256) or image.mode != "RGB":
                raise ValueError(f"Unexpected application output: {image.mode} {image.size}")
            image.save(stage / "night.png")
            write_json(stage / "metadata.json", metadata)
            write_json(stage / "verification.json", {"input_sha256": input_hash, "checkpoint_sha256": checkpoint_hash,
                                                      "output_sha256": sha256(stage / "night.png")})
    log("application_smoke", image=output / "night.png", cached=cached, input_sha256=input_hash,
        output_sha256=sha256(output / "night.png"), metadata=read_json(output / "metadata.json"))


def evaluate_pilot(cfg, epoch, count, compare_v1, style="ir", mode="pilot", match_inputs=False):
    if compare_v1 and style != "ir" and not match_inputs:
        raise ValueError("The matched V1 reference workflow currently supports IR")
    name = f"v2_{style}_{mode}"
    results = cfg["paths"]["results"]
    run = results / "runs" / name
    if not checkpoint_complete(run / "checkpoints" / name, epoch):
        raise FileNotFoundError(f"Complete V2 {style} epoch {epoch} required under {run}")
    if read_json(run / "data" / "plan.json").get("cohort") == "automatically_screened":
        raise ValueError("Use gan_screened.py to evaluate the automatically screened cohort")
    admission("cuda:0")
    pool = pool_index(cfg)
    entries = ranked_validation(cfg, pool)
    if len(entries) != count:
        raise ValueError(f"Approve crops for at least {count} validation-day images. Found {len(entries)}")
    references = [pool[key] for key, domain in reviewed_illumination(cfg, pool).items()
                  if key[0] == "val_night" and domain == f"night_{style}"]
    approved = sum(1 for _ in eligible_layouts(cfg, pool, references))
    if approved < count:
        raise ValueError(f"Review at least {count} {style} validation references. Found {approved}")
    v2_inference(cfg, style, mode, epoch)
    metrics = evaluate(cfg, "v2", style, mode, epoch, count, paired=True)
    log("v2_metrics", style=style, file=metrics, values=read_json(metrics))
    checkpoint = run / "checkpoints" / name / f"{epoch}_net_G_A.pth"
    inference = results / "validation" / name / str(epoch) / "inference.json"
    info = read_json(inference)
    assert_file(checkpoint, info["sha256"])
    if Path(info["checkpoint"]).resolve() != checkpoint.resolve():
        raise ValueError("Validation inference does not refer to the requested checkpoint")
    plan = run / "data" / "plan.json"
    release = run / "checkpoint-publications" / f"{epoch}_n{count}"
    receipt = dict(version="v2", epoch=epoch, style=style, direction="AtoB", size=info["size"],
                   commit=info["commit"], checkpoint=checkpoint.relative_to(run).as_posix(), sha256=info["sha256"],
                   plan_sha256=sha256(plan), inference_sha256=sha256(inference), metrics_sha256=sha256(metrics))
    if release.exists():
        if published_document(release, "checkpoint.json", read_json(release / "_complete.json")) != receipt:
            raise ValueError("Published V2 checkpoint receipt differs from validation")
    else:
        with publish(release, digest(receipt)) as stage:
            write_json(stage / "checkpoint.json", receipt)
    log("v2_demo_checkpoint_published", publication=release, checkpoint=checkpoint)
    if compare_v1:
        compare_root = results / (f"compare_v1_{style}_matched" if match_inputs else "compare_v1") / "40"
        if match_inputs and info["size"] != 256:
            raise ValueError("Matched V1 inputs require the native 256px checkpoint protocol")
        infer(cfg, list(source_rows(cfg, entries, 256, layouts(cfg, pool) if match_inputs else None)), 256,
              cfg["paths"]["v1_checkpoints"] / "40_net_G_A.pth", compare_root)
        baseline = evaluate(cfg, "v1", style, mode, 40, count, paired=True,
                            v1_ir_reference=not match_inputs, matched_v1=match_inputs)
        log("matched_v1_metrics", file=baseline, values=read_json(baseline))
        if match_inputs:
            matched_grid(results / "matched_grids" / name / f"{epoch}_n{count}", baseline, metrics)


def matched_grid(output, baseline, current):
    sources = [path.parent / "sample_manifest.json" for path in (baseline, current)]
    left, right = (read_json(path) for path in sources)
    keys = lambda rows: [(row["source_image"], row["geometry"]) for row in rows]
    if keys(left["generated"]) != keys(right["generated"]) or left["reference"] != right["reference"]:
        raise ValueError("Matched GAN evaluations use different inventories or geometry")
    signature = digest([sha256(path) for path in (*sources, baseline, current)])
    if reusable(output, signature):
        return
    with build_directory(output, signature) as stage:
        def examples():
            for a, b in islice(zip(left["generated"], right["generated"]), 24):
                paths = [Path(left["generated_root"]) / a["input_image"],
                         Path(left["generated_root"]) / "fake" / a["generated_name"],
                         Path(right["generated_root"]) / "fake" / b["generated_name"]]
                cells = []
                for label, path in zip(("Matched input", "V1 epoch 40", "V2 checkpoint"), paths):
                    with Image.open(path) as image:
                        cells.append((label, image.convert("RGB")))
                yield cells
        sheet(stage / "comparison.png", examples(), 3)


def summary(root, package, export_name, cfg):
    report = root / "handoffs" / export_name / "validation" / "report.json"
    results = cfg["paths"]["results"]
    log("sprint_summary", root=root, published_v1_items=len(list((root / "items").glob("v1_*/_complete.json"))),
        review_package=package / "index.html" if package.is_dir() else None,
        dataset_report=report if report.is_file() else None,
        v2_prepared=(cfg["paths"]["dataset"] / "_complete.json").is_file(),
        v2_checkpoints=sorted(results.glob("runs/v2_ir_pilot/checkpoints/v2_ir_pilot/*_net_G_A.pth")),
        metrics=[dict(path=path, **read_json(path)) for path in sorted(results.glob("evaluation/*/*/metrics.json"))],
        application_smokes=sorted(root.glob("app_smoke/*/metadata.json")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/gan_v2.yaml")
    parser.add_argument("--root", default="results/gan_deadline/v1_epoch40_seed42")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--package", default="first500")
    parser.add_argument("--export-name", default="first500")
    parser.add_argument("--v2-run", default="ir_deadline")
    parser.add_argument("--v2-approvals", help="Published prioritized-review approvals directory")
    parser.add_argument("--style", choices=("ir", "color"), help="Defaults to the verified recommendation or legacy IR")
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("preflight").add_argument("--device", default="auto")
    generation = stages.add_parser("v1-translate")
    generation.add_argument("--limit", choices=("250", "500", "1000", "full"), default="500")
    generation.add_argument("--batch-size", type=int, default=8)
    generation.add_argument("--device", default="auto")
    stages.add_parser("review-package")
    export = stages.add_parser("export-approved")
    export.add_argument("--review", required=True)
    export.add_argument("--dgx-config", default="configs/dgx.yaml")
    export.add_argument("--detector-config", default="configs/detector_experiments.yaml")
    stages.add_parser("v2-prepare")
    review = stages.add_parser("v2-review-bundle")
    review.add_argument("--train-frames", type=int, default=32, help="Shortlist per training domain")
    review.add_argument("--validation-frames", type=int, default=24, help="Shortlist per validation split")
    review.add_argument("--per-layout", type=int, default=8, help="Maximum per layout and queue")
    review.add_argument("--scalable", action="store_true", help="Balance camera locations and publish an offline reviewer")
    approved = stages.add_parser("v2-ingest")
    approved.add_argument("--frames", required=True)
    approved.add_argument("--crops", required=True)
    approved.add_argument("--deduplicate", action="store_true", help="Screen near duplicates against the complete held-out inventory")
    pilot = stages.add_parser("v2-pilot")
    pilot.add_argument("--pilot-limit", type=int, default=150)
    pilot.add_argument("--epochs", type=int, nargs=2, default=[1, 1], metavar=("CONSTANT", "DECAY"))
    full = stages.add_parser("v2-fit", help="Train the full 25+25 epoch schedule on a balanced verified inventory")
    full.add_argument("--train-limit", type=int, default=1600)
    full.add_argument("--save-every", type=int, choices=(5, 10), default=5)
    full.add_argument("--v1-init-epoch", type=int)
    quality = stages.add_parser("v2-evaluate")
    quality.add_argument("--epoch", type=int, default=2)
    quality.add_argument("--count", type=int, default=32)
    quality.add_argument("--compare-v1", action="store_true")
    quality.add_argument("--match-v1-inputs", action="store_true")
    quality.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    preservation = stages.add_parser("v2-record-preservation")
    preservation.add_argument("--mode", choices=("pilot", "full"), default="full")
    preservation.add_argument("--epoch", type=int, required=True)
    preservation.add_argument("--count", type=int, required=True)
    preservation.add_argument("--decisions", required=True)
    translate_v2 = stages.add_parser("v2-translate-train")
    translate_v2.add_argument("--epoch", type=int, required=True)
    translate_v2.add_argument("--count", type=int, required=True, help="Sample count on the published validation receipt")
    translate_v2.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    app = stages.add_parser("app-smoke")
    app.add_argument("--device", default="cpu")
    app.add_argument("--image", help="Use this file as a simulated application upload")
    app.add_argument("--fresh", action="store_true", help="Run inference and retain the result alongside cached smokes")
    stages.add_parser("summary")
    args = parser.parse_args(argv)
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.setdefault("WANDB_MODE", "disabled")
    resources = ExitStack()
    try:
        if args.stage in {"v2-pilot", "v2-fit", "v2-evaluate", "v2-translate-train"}:
            resources.enter_context(submission_gpu_slot())
        cfg = load_v2(args.config)
        root = resolve_repo_path(args.root)
        for source in cfg["paths"].values():
            if source == root or root in source.parents or source in root.parents:
                raise ValueError(f"Sprint root overlaps an existing GAN input or output: {source}")
        package = root / "review" / safe_id(args.package)
        export_name = safe_id(args.export_name)
        args.count = getattr(args, "count", 32)
        args.epochs = getattr(args, "epochs", [1, 1])
        args.pilot_limit = getattr(args, "pilot_limit", 150)
        pilot_cfg = v2_config(cfg, root, args)
        pilot_cfg["seed"] = args.seed
        cfg["seed"] = args.seed
        workspace = pilot_cfg["paths"]["dataset"].parent
        style = args.style or "ir"
        if args.v2_approvals:
            approvals = resolve_repo_path(args.v2_approvals)
            marker = read_json(approvals / "_complete.json")
            recommendations = published_document(approvals, "summary.json", marker)
            for key, filename in (("illumination_review", "illumination_review.csv"), ("crop_rules", "crop_rules.yaml")):
                source = approvals / filename
                assert_file(source, marker["files"][filename])
                pilot_cfg["paths"][key] = source
            pilot_cfg["verified_review_only"] = True
            pilot_cfg["balanced_validation"] = bool(recommendations.get("deduplicated"))
            style = args.style or recommendations["preferred_domain"]
            if not style or min(recommendations["domains"][style][key] for key in ("train_pairs", "validation_pairs")) < 2:
                raise ValueError("At least two verified training and validation pairs are needed for this domain")
            log("verified_domain", style=style, review=approvals, **recommendations["domains"][style])
        log("stage_start", stage=args.stage, root=root)
        if args.stage == "preflight":
            preflight(cfg, root, args.device)
        elif args.stage == "v1-translate":
            translate(cfg, root, 0 if args.limit == "full" else int(args.limit), args.seed,
                      args.batch_size, args.device, admission)
        elif args.stage == "review-package":
            review_package(root, package, ROOT / "scripts/gan_review.html")
        elif args.stage == "export-approved":
            report = handoff(load_config(args.dgx_config), cfg, root, package, resolve_repo_path(args.review),
                             export_name, args.detector_config, args.seed)
            log("validated_detector_dataset", report=report)
        elif args.stage == "v2-review-bundle":
            if min(args.train_frames, args.validation_frames, args.per_layout) < 1:
                raise ValueError("Review budgets must be positive")
            output = build_review(pilot_cfg, workspace / "review", args.train_frames, args.validation_frames,
                                  args.per_layout, scalable=args.scalable)
            log("prioritized_review_ready", review=output)
        elif args.stage == "v2-ingest":
            values = ingest(pilot_cfg, workspace / "review", resolve_repo_path(args.frames),
                            resolve_repo_path(args.crops), workspace / "approvals", deduplicate=args.deduplicate)
            log("verified_review_published", approvals=workspace / "approvals", **values)
        elif args.stage == "v2-prepare":
            prepare(pilot_cfg, style=style)
        elif args.stage in {"v2-pilot", "v2-fit"}:
            if platform.system() != "Linux":
                raise RuntimeError("V2 pilot training runs on the Linux DGX")
            if min(*args.epochs, args.pilot_limit) < 1:
                raise ValueError("Pilot size and both epoch counts must be positive")
            dataset = pilot_cfg["paths"]["dataset"]
            if not (dataset / "_complete.json").is_file():
                raise FileNotFoundError(f"Run v2-prepare with reviewed {style} inputs first: {dataset}")
            mode = "full" if args.stage == "v2-fit" else "pilot"
            if mode == "full":
                if not pilot_cfg.get("balanced_validation") or args.train_limit < 2 or (args.v1_init_epoch is not None and args.v1_init_epoch < 1):
                    raise ValueError("Full training requires deduplicated review approvals and valid schedule inputs")
                pilot_cfg["cycle_gan"].update(full_epochs=(25, 25), balanced_limit=args.train_limit,
                                               save_every=args.save_every, v1_init_epoch=args.v1_init_epoch)
            device = admission("cuda:0")
            run = pilot_cfg["paths"]["results"] / "runs" / f"v2_{style}_{mode}"
            fresh = not (run / "training.log").exists()
            start = monotonic()
            train(pilot_cfg, style, mode)
            if fresh and (run / "training.log").is_file():
                selected = read_json(run / "data" / "selection.json")
                duration = monotonic()-start
                write_json(run / "benchmark.json", dict(elapsed_seconds=duration, device=device, style=style,
                           epochs=50 if mode == "full" else sum(args.epochs), day_images=len(selected["A"]), night_images=len(selected["B"]),
                           steps_per_epoch=max(map(len, selected.values())), plan_sha256=sha256(run / "data/plan.json")))
        elif args.stage == "v2-evaluate":
            if args.count < 2 or args.epoch < 1:
                raise ValueError("Evaluation needs at least two samples and a positive checkpoint epoch")
            evaluate_pilot(pilot_cfg, args.epoch, args.count, args.compare_v1 or args.match_v1_inputs,
                           style, args.mode, args.match_v1_inputs)
        elif args.stage == "v2-record-preservation":
            results = pilot_cfg["paths"]["results"]
            model = f"v2_{style}_{args.mode}"
            identity = f"{args.epoch}_n{args.count}"
            summary = record_preservation(results / "evaluation" / model / f"{identity}_paired",
                       results / "validation" / model / str(args.epoch), resolve_repo_path(args.decisions),
                       results / "human_preservation" / model / identity)
            log("human_preservation_published", **summary)
        elif args.stage == "v2-translate-train":
            release = workspace / "results" / "runs" / f"v2_{style}_{args.mode}" / "checkpoint-publications" / f"{args.epoch}_n{args.count}"
            receipt = read_gan_v2_release(release)
            assert_file(receipt["checkpoint"], receipt["sha256"])
            admission("cuda:0")
            v2_inference(pilot_cfg, style, args.mode, args.epoch, training=True)
        elif args.stage == "app-smoke":
            app_smoke(cfg, root, args.device, args.image, fresh=args.fresh)
        else:
            summary(root, package, export_name, pilot_cfg)
    except KeyboardInterrupt:
        log("stage_interrupted", stage=args.stage)
        return 130
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, yaml.YAMLError,
            subprocess.CalledProcessError) as exc:
        log("stage_failed", stage=args.stage, error=str(exc))
        return 1
    finally:
        resources.close()
    log("stage_complete", stage=args.stage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
