"""Review crop geometry for a completed automatically screened CycleGAN study."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from gan_layout_review import build_review, ingest_layouts, rescreen_inputs
from gan_v2_audit import CROP_FRACTIONS
from gan_v2_data import load_v2
from gan_v2_screening import dry_run
from scripts.gan_screened import repository
from src.scene_generation.storage import checksum, safe_id


def output_path(root, *parts):
    output = root.joinpath(*parts)
    if output.resolve() != output:
        raise ValueError(f"Layout review and study outputs cannot use symlinked paths: {output}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/gan_v2.yaml")
    parser.add_argument("--study-id", required=True, help="Existing automatically screened study")
    stages = parser.add_subparsers(dest="stage", required=True)
    build = stages.add_parser("build")
    build.add_argument("--review-id", required=True)
    build.add_argument("--max-layouts", type=int, default=12)
    build.add_argument("--per-layout", type=int, default=4)
    build.add_argument("--focus-crop", type=float, choices=CROP_FRACTIONS,
                       help="Separate recoverable and crop-clipped witnesses at this bottom fraction")
    build.add_argument("--ir-approvals", type=Path, action="append", default=[], help="Published prior IR frame approvals to trace")
    ingest = stages.add_parser("ingest")
    ingest.add_argument("--review-id", required=True)
    ingest.add_argument("--decisions", type=Path, required=True)
    ingest.add_argument("--approval-id", required=True)
    rerun = stages.add_parser("rescreen")
    rerun.add_argument("--review-id", required=True)
    rerun.add_argument("--approval-id", required=True)
    rerun.add_argument("--new-study-id", required=True)
    rerun.add_argument("--audit-per-stratum", type=int, default=5)
    args = parser.parse_args()
    config = (ROOT / args.config).resolve()
    cfg = load_v2(config)
    results = ROOT / "results" / "gan_auto"
    study = output_path(results, safe_id(args.study_id))
    dry = study / "cpu_screen"
    review_path = (safe_id(args.study_id), "layout_review", safe_id(args.review_id))
    review = output_path(results, *review_path, "bundle")
    if args.stage == "build":
        groups, selected = build_review(cfg, dry, review, args.max_layouts, args.per_layout,
                                        [path.resolve() for path in args.ir_approvals], focus_crop=args.focus_crop)
        print(f"Ranked {groups} layouts and packaged {selected} for review in {review}. See ir_diagnosis.json.")
        return
    approval = output_path(results, *review_path, "decisions", safe_id(args.approval_id))
    if args.stage == "ingest":
        summary = ingest_layouts(cfg, dry, review, args.decisions, approval)
        print(f"Published {summary['approved_layouts']} geometry-only approvals in {approval}.")
        return
    if (dry / "remediation.json").is_file():
        raise ValueError("Use the audit remediation rescreen to carry forward this study's quarantine")
    new_study = output_path(results, safe_id(args.new_study_id))
    if new_study.exists():
        raise FileExistsError(f"Choose a fresh study ID. Existing study retained at {new_study}")
    if any(source == new_study or source in new_study.parents or new_study in source.parents for source in cfg["paths"].values()):
        raise ValueError("The new screening study overlaps a configured input or historical output")
    roots, lineage = rescreen_inputs(cfg, dry, review, approval)
    version = repository(config)
    version.update(layout_review_lineage=lineage,
                   layout_review_code_sha256={path: checksum(ROOT / path) for path in (
                       "scripts/gan_layout_review.py", "src/gan_layout_review.py")})
    report = dry_run(cfg, new_study / "cpu_screen", roots, args.audit_per_stratum,
                     ROOT / "scripts" / "gan_screening_audit.html", version)
    print(f"Screened {report['candidate_images']} candidates under {new_study}. See cpu_screen/summary.json.")


if __name__ == "__main__":
    main()
