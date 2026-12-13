"""Create and rescreen a GAN V2 quarantine from a published adverse audit."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from gan_audit_remediation import build_remediation, remediation_plan
from gan_layout_review import approval_roots, rescreen_inputs
from gan_v2_data import load_v2
from gan_v2_screening import dry_run
from scripts.gan_layout_review import output_path
from scripts.gan_screened import repository
from src.scene_generation.storage import checksum, read_json, safe_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/gan_v2.yaml")
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--audit-id", required=True)
    parser.add_argument("--remediation-id", required=True)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("build")
    rescreen = stages.add_parser("rescreen")
    rescreen.add_argument("--triage", type=Path, required=True)
    rescreen.add_argument("--new-study-id", required=True)
    rescreen.add_argument("--layout-review-id")
    rescreen.add_argument("--layout-approval-id")
    rescreen.add_argument("--audit-per-stratum", type=int, default=5)
    args = parser.parse_args()
    config = (ROOT / args.config).resolve()
    cfg = load_v2(config)
    results = ROOT / "results" / "gan_auto"
    study = output_path(results, safe_id(args.study_id))
    dry = study / "cpu_screen"
    audit = output_path(study, "audits", safe_id(args.audit_id))
    review = output_path(study, "remediation", safe_id(args.remediation_id))
    if args.stage == "build":
        print(f"Published {build_remediation(cfg, dry, audit, review)} accepted-frame findings in {review}")
        return
    new = output_path(results, safe_id(args.new_study_id))
    if new.exists():
        raise FileExistsError(f"Choose a fresh study ID. Existing study retained at {new}")
    if any(source == new or source in new.parents or new in source.parents for source in cfg["paths"].values()):
        raise ValueError("The new screening study overlaps a configured source or historical output")
    if bool(args.layout_review_id) != bool(args.layout_approval_id):
        parser.error("Supply both layout review and layout approval IDs to expand crop coverage")
    version = repository(config)
    version["remediation_code_sha256"] = {path: checksum(ROOT / path) for path in (
        "scripts/gan_audit_remediation.py", "src/gan_audit_remediation.py")}
    plan = remediation_plan(cfg, dry, audit, review, args.triage, args.new_study_id)
    if args.layout_review_id:
        layout = output_path(study, "layout_review", safe_id(args.layout_review_id))
        roots, lineage = rescreen_inputs(cfg, dry, layout / "bundle",
                                        output_path(layout, "decisions", safe_id(args.layout_approval_id)))
        version["layout_review_lineage"] = lineage
    else:
        roots = approval_roots(read_json(dry / "summary.json"))
    report = dry_run(cfg, new / "cpu_screen", roots, args.audit_per_stratum,
                     ROOT / "scripts" / "gan_screening_audit.html", version, remediation=plan)
    print(f"Screen published at {new}. Quarantined {report['remediation']['quarantined_frames']} frames. Review the new audit.")


if __name__ == "__main__":
    main()
