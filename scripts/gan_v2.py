"""Command-line entry points for the Serengeti GAN V2 workflow."""
import argparse
from pathlib import Path
import subprocess
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gan_v2_audit import audit
from gan_v2_cycle import MODES, STYLES, compare, train, v2_inference
from gan_v2_data import load_v2, log, preflight
from gan_v2_quality import evaluate
from prepare_gan_v2 import prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/gan_v2.yaml")
    stages = parser.add_subparsers(dest="stage", required=True)
    preflight_args = stages.add_parser("preflight")
    preflight_args.add_argument("--local", action="store_true", help="Check fixture data without DGX or V1")
    audit_args = stages.add_parser("audit")
    audit_args.add_argument("--kind", choices=("both", "camera", "crop"), default="both")
    stages.add_parser("prepare")
    stages.add_parser("compare")
    for stage in ("pilot", "full"):
        train_args = stages.add_parser(stage)
        train_args.add_argument("--style", choices=STYLES, default="ir")
    for stage in ("validate", "translate-train"):
        inference = stages.add_parser(stage)
        inference.add_argument("--style", choices=STYLES, default="ir")
        inference.add_argument("--mode", choices=MODES, default="pilot")
        inference.add_argument("--epoch", type=int, required=True)
    quality = stages.add_parser("evaluate")
    quality.add_argument("--version", choices=("v1", "v2"), default="v2")
    quality.add_argument("--style", choices=(*STYLES, "mixed"), default="ir")
    quality.add_argument("--mode", choices=MODES, default="pilot")
    quality.add_argument("--epoch", type=int, required=True)
    quality.add_argument("--count", type=int, help="Equal number of real and generated samples")
    quality.add_argument("--paired-structure", action="store_true")
    args = parser.parse_args(argv)

    try:
        cfg = load_v2(args.config)
        log("stage_start", stage=args.stage, config=args.config)
        if args.stage == "preflight":
            preflight(cfg, args.local)
        elif args.stage == "audit":
            audit(cfg, camera=args.kind != "crop", impact=args.kind != "camera")
        elif args.stage == "prepare":
            prepare(cfg)
        elif args.stage == "compare":
            compare(cfg)
        elif args.stage in MODES:
            train(cfg, args.style, args.stage)
        elif args.stage in {"validate", "translate-train"}:
            v2_inference(cfg, args.style, args.mode, args.epoch, training=args.stage == "translate-train")
        else:
            evaluate(cfg, args.version, args.style, args.mode, args.epoch, args.count, args.paired_structure)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, yaml.YAMLError,
            subprocess.CalledProcessError) as exc:
        log("stage_failed", stage=args.stage, error=str(exc))
        return 1
    log("stage_complete", stage=args.stage)
    return 0


def standalone(description, *stage):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config", nargs="?", default="configs/gan_v2.yaml")
    return main(["--config", parser.parse_args().config, *stage])


if __name__ == "__main__":
    raise SystemExit(main())
