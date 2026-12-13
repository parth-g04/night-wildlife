"""Versioned CPU verification for exploratory image-only GAN training."""

from collections import Counter

from PIL import Image, ImageChops

from gan_geometry import Geometry
from gan_layout_review import approval_roots
from gan_v2_data import candidate_index, layouts, pool_index
from gan_v2_screening import (AUDIT_CHECKS, COHORT, RULESET, approvals_snapshot, inventory_hashes, key_of,
                              screen_inventory, source_contract, verify_sources)
from prepare_gan_v2 import verify_prepared
from src.scene_generation.storage import checksum, digest, publish, read_json, stage_input, stage_ready, write_json

PROTOCOL = "gan_image_only_exploratory_v1"


def recorded_audits(workspace, dry, dry_hash):
    """An unfinished audit is allowed. A published adverse finding requires remediation."""
    accepted = {row["id"]: row for row in read_json(dry / "targeted_audit" / "sample.json") if row["stratum"] == "accepted"}
    evidence = []
    for marker in sorted((workspace / "audits").glob("*/_complete.json")):
        audit = marker.parent
        token = stage_input(audit)
        summary = read_json(audit / "summary.json")
        if summary["cohort"] != COHORT or summary["dry_run_sha256"] != dry_hash:
            raise ValueError(f"Audit in this study has a different cohort or screen: {audit}")
        observed = read_json(audit / "observations.json")["observations"]
        adverse = [accepted[row["id"]]["filename"] for row in observed if row["id"] in accepted
                   and any(row.get(check) != "pass" for check in AUDIT_CHECKS)]
        if adverse:
            raise ValueError(f"Published adverse accepted-frame observations require remediation: {audit}: {', '.join(adverse[:5])}")
        evidence.append(dict(path=str(audit), sha256=token, observed_count=len(observed)))
    return evidence


def checked_context(workspace, dry, dataset, style):
    if any(path.resolve() != path for path in (workspace, dry, dataset)):
        raise ValueError("Exploratory admission requires canonical study, screen, and dataset paths")
    dry_hash = stage_input(dry)
    dataset_hash = stage_input(dataset)
    report = read_json(dry / "summary.json")
    info = read_json(dataset / "screening.json")
    if (report["cohort"] != COHORT or report["rules"] != RULESET or info["cohort"] != COHORT
            or info["dry_run"] != str(dry) or info["dry_run_sha256"] != dry_hash or info["style"] != style):
        raise ValueError("Prepared dataset is not from the recorded screening study and requested style")
    if not (dry / "remediation.json").is_file() or not report.get("remediation"):
        raise ValueError("Exploratory admission requires a published remediated study")
    return dry_hash, dataset_hash, report, info


def verify_membership(dataset, rows, style, pairs, pool):
    domains = ("day", f"night_{style}")
    manifest = verify_prepared(dataset, required=domains)
    if Counter(row["domain"] for row in manifest) != {domain: pairs for domain in domains}:
        raise ValueError("Prepared inventory does not match the exact balanced counts")
    accepted = {key_of(row): row for row in rows if row["reason"] is None}
    files = []
    for row in manifest:
        key = key_of(row)
        source = accepted.get(key)
        if source is None:
            raise ValueError(f"Prepared image is not currently eligible: {key}")
        expected = {**source, "source_image": source["image"], "source_label": source["label"],
                    "image": row["image"], "label": row["label"], "class_ids": [box[0] for box in source["boxes"]]}
        if digest(expected) != digest(row):
            raise ValueError(f"Prepared row differs from its exact screened source: {key}")
        with Image.open(pool[key].image) as original, Image.open(dataset / row["image"]) as prepared:
            rebuilt = Geometry(**row["geometry"]).apply(original.convert("RGB"))
            if ImageChops.difference(rebuilt, prepared.convert("RGB")).getbbox() is not None:
                raise ValueError(f"Prepared pixels differ from the approved source crop: {key}")
        files.append([*key, row["image_sha256"], checksum(dataset / row["image"])])
    return digest(sorted(files))


def admit(cfg, workspace, dry, dataset, style, output, version, expected_pairs):
    dry_hash, dataset_hash, report, info = checked_context(workspace, dry, dataset, style)
    if expected_pairs < 2 or info["actual_pairs"] != expected_pairs:
        raise ValueError(f"Expected exactly {expected_pairs} pairs, found {info['actual_pairs']}")
    audits = recorded_audits(workspace, dry, dry_hash)
    verify_sources(cfg, dry)
    pool = pool_index(cfg)
    inventory = read_json(dry / "source_inventory.json")
    assets = {key_of(row): row for row in inventory}
    assigned = layouts(cfg, pool)
    rules, verified, observations, approvals, _ = approvals_snapshot(approval_roots(report), pool, assets, assigned,
                                                                     float(cfg.get("min_retained_box_area", .8)))
    remediation = read_json(dry / "remediation.json")
    quarantine = {key_of(row): row for row in remediation["quarantine"]}
    if (not quarantine or len(quarantine) != report["remediation"]["quarantined_frames"]
            or remediation["scope"] != report["remediation"]["scope"]):
        raise ValueError("Remediation quarantine is missing or inconsistent")
    rows, validation, _ = screen_inventory(pool, assets, candidate_index(cfg, pool), assigned, rules, verified, observations, quarantine)
    if digest(rows) != digest(read_json(dry / "decisions.json")) or approvals != report["approvals"]:
        raise ValueError("Independent screen did not reproduce the published decisions and crop evidence")
    membership = verify_membership(dataset, rows, style, expected_pairs, pool)
    if inventory != inventory_hashes(pool_index(cfg)) or source_contract(cfg) != read_json(dry / "source_contract.json"):
        raise ValueError("Source inputs changed during admission")
    if dry_hash != stage_input(dry) or dataset_hash != stage_input(dataset) or audits != recorded_audits(workspace, dry, dry_hash):
        raise ValueError("Published study inputs changed during admission")
    evidence = dict(protocol=PROTOCOL, verification_level="automatically_screened_exploratory", cohort=COHORT,
                    grants=["unpaired_cyclegan_benchmark", "unpaired_cyclegan_training"], detector_export_allowed=False,
                    human_audit_clearance_used=False, observed_audit_publications=audits, style=style, actual_pairs=expected_pairs,
                    dataset=str(dataset), dataset_sha256=dataset_hash, prepared_image_inventory_sha256=membership,
                    dry_run_sha256=dry_hash, source_inventory_sha256=checksum(dry / "source_inventory.json"),
                    screen_decisions_sha256=checksum(dry / "decisions.json"), remediation_sha256=checksum(dry / "remediation.json"),
                    remediation_lineage={key: remediation[key] for key in ("scope", "old_screen_sha256", "source_audit_sha256",
                                                                          "review_sha256", "triage_sha256")},
                    screening_provenance=report["repository"], approval_publications=approvals, quarantine_count=len(quarantine),
                    scope="image_only", validation_source_counts=dict(Counter(row["domain"] for row in validation)),
                    checks=["source and prepared checksums", "exact pixels and balanced membership", "approved crop and full box retention",
                            "illumination and mixed style screening", "quarantine and train/validation/test near-duplicate isolation"],
                    limitations=["No training-frame semantic or annotation-completeness certification",
                                 "Boxes and classes are screening and sampling metadata, not GAN targets",
                                 "Illumination and perceptual matching are heuristic; results are exploratory"], software=version)
    signature = digest(evidence)
    if not stage_ready(output, signature):
        with publish(output, signature) as stage:
            write_json(stage / "admission.json", evidence)
    return evidence


def admission_evidence(workspace, dry, dataset, style, receipt, dry_hash, dataset_hash, version, actual_pairs):
    if receipt.resolve() != receipt:
        raise ValueError("Exploratory admission receipt path may not be symlinked")
    token = stage_input(receipt)
    evidence = read_json(receipt / "admission.json")
    software = evidence["software"]
    if (evidence["protocol"] != PROTOCOL or evidence["verification_level"] != "automatically_screened_exploratory"
            or evidence["detector_export_allowed"] is not False or evidence["human_audit_clearance_used"] is not False
            or evidence["dataset"] != str(dataset) or evidence["style"] != style or evidence["actual_pairs"] != actual_pairs
            or evidence["dry_run_sha256"] != dry_hash or evidence["dataset_sha256"] != dataset_hash
            or any(software[key] != version[key] for key in ("config_sha256", "code_sha256"))):
        raise ValueError("Exploratory admission does not match the prepared dataset, screen, or implementation")
    recorded_audits(workspace, dry, dry_hash)
    return dict(protocol=PROTOCOL, verification_level=evidence["verification_level"], receipt_sha256=token,
                path=str(receipt), detector_export_allowed=False)
