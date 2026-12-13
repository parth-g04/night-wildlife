"""Preserve adverse audit evidence and define a conservative GAN quarantine."""

from collections import Counter, defaultdict
from pathlib import Path
import shutil

from gan_layout_review import capture_metadata, group_of, read_screen
from gan_v2_screening import AUDIT_CHECKS, COHORT, key_of
from src.scene_generation.storage import checksum, csv_rows, digest, publish, read_json, stage_input, write_csv, write_json


ANNOTATION_ISSUES = ("confirmed_annotation_failure", "uncertain_species", "incomplete_annotations", "unresolved")
DECISION_FIELDS = ("id", "annotation_issue", "reviewer", "investigation_notes")
FINDING_FIELDS = ("id", "split", "filename", "camera", "layout", "audit_domain", "illumination", "annotations", "crop",
                  "original_notes", "session_source", "session", "quarantine_scope")


def findings(dry, audit, rows, captures):
    audit_hash = stage_input(audit)
    summary = read_json(audit / "summary.json")
    if summary["cohort"] != COHORT or summary["dry_run_sha256"] != stage_input(dry):
        raise ValueError("The audit receipt belongs to a different screen")
    observations = {row["id"]: row for row in read_json(audit / "observations.json")["observations"]}
    baseline = {key_of(row): row for row in rows}
    issues = []
    for card in read_json(dry / "targeted_audit" / "sample.json"):
        if card["stratum"] != "accepted":
            continue
        observed = observations.get(card["id"], {})
        checks = {name: observed.get(name, "missing") for name in AUDIT_CHECKS}
        if all(status == "pass" for status in checks.values()):
            continue
        split = "train_day" if card["audit_domain"] == "day" else "train_night"
        row = baseline[(split, card["filename"])]
        if row["reason"] is not None or row["location"] != card["location"] or row["domain"] != card["audit_domain"]:
            raise ValueError(f"An accepted audit card disagrees with the source inventory: {card['id']}")
        capture = captures[Path(row["filename"]).stem.casefold()]
        scope = "camera" if not capture["session"] or "remediation_same_camera_peer" in card["flags"] else "session"
        if scope != "camera" and checks["crop"] != "pass":
            scope = "layout_and_session"
        issues.append(dict(id=card["id"], split=split, filename=row["filename"], camera=row["location"],
                           layout=row["layout"], dimensions=row["dimensions"], audit_domain=row["domain"], **checks,
                           original_notes=observed.get("notes", ""), session_source=capture["session_source"],
                           session=capture["session"], quarantine_scope=scope))
    if not issues:
        raise ValueError("No adverse or unresolved accepted frames found in this audit")
    return audit_hash, issues


def build_remediation(cfg, dry, audit, output):
    screen_hash, _, rows = read_screen(cfg, dry)
    captures = capture_metadata(cfg["paths"]["subset"])
    audit_hash, issues = findings(dry, audit, rows, captures)
    with publish(output, digest([screen_hash, audit_hash, issues])) as stage:
        write_json(stage / "source.json", dict(screen_sha256=screen_hash, audit_sha256=audit_hash))
        shutil.copyfile(audit / "observations.json", stage / "original-observations.json")
        write_json(stage / "findings.json", issues)
        write_csv(stage / "findings.csv", ({name: row[name] for name in FINDING_FIELDS} for row in issues), FINDING_FIELDS)
        write_csv(stage / "triage.template.csv", ({"id": row["id"]} for row in issues), DECISION_FIELDS)
    return len(issues)


def remediation_plan(cfg, dry, audit, review, triage_file, new_study):
    screen_hash, _, rows = read_screen(cfg, dry)
    review_hash = stage_input(review)
    captures = capture_metadata(cfg["paths"]["subset"])
    audit_hash, issues = findings(dry, audit, rows, captures)
    if read_json(review / "source.json") != dict(screen_sha256=screen_hash, audit_sha256=audit_hash):
        raise ValueError("Remediation triage belongs to a different screen or audit")
    if checksum(review / "original-observations.json") != checksum(audit / "observations.json"):
        raise ValueError("Original audit observations changed")
    by_id = {row["id"]: row for row in issues}
    triage_hash = checksum(triage_file)
    triage = {}
    for decision in csv_rows(triage_file, DECISION_FIELDS):
        identifier = decision["id"]
        if (identifier not in by_id or identifier in triage or not decision["reviewer"] or not decision["investigation_notes"]):
            raise ValueError(f"A unique, named investigation with notes is required for {identifier}")
        expected = ("",) if by_id[identifier]["annotations"] == "pass" else ANNOTATION_ISSUES
        if decision["annotation_issue"] not in expected:
            raise ValueError(f"Invalid or missing annotation issue for {identifier}: choose from {expected}")
        triage[identifier] = {key: decision[key] for key in DECISION_FIELDS}
    if triage.keys() != by_id.keys() or checksum(triage_file) != triage_hash:
        raise ValueError("Triage must include every adverse accepted finding and remain unchanged during ingestion")

    parent = read_json(dry / "remediation.json") if (dry / "remediation.json").exists() else {}
    quarantine = {key_of(row): row for row in parent.get("quarantine", [])}
    by_camera = defaultdict(list)
    for issue in issues:
        by_camera[issue["camera"]].append(issue)
    sessions, scope_counts = {}, Counter()
    for row in rows:
        key = key_of(row)
        capture = captures[Path(row["filename"]).stem.casefold()]
        sessions["/".join(key)] = [capture["session_source"], capture["session"]]
        triggers = []
        for issue in by_camera[row["location"]]:
            same_frame = key == key_of(issue)
            same_session = (capture["session_source"], capture["session"]) == (issue["session_source"], issue["session"])
            same_layout = bool(row["dimensions"]) and group_of(row) == (issue["camera"], issue["layout"], tuple(issue["dimensions"]))
            scope = issue["quarantine_scope"]
            if same_frame or scope == "camera" or same_session or not capture["session"] or (scope == "layout_and_session" and same_layout):
                triggers.append(dict(source_audit_sha256=audit_hash, id=issue["id"], cause=scope,
                                     relation="observed_frame" if same_frame else "related_frame"))
                scope_counts["observed_frame" if same_frame else "related_frame"] += 1
        if triggers:
            evidence = quarantine.get(key, {})
            quarantine[key] = dict(split=key[0], filename=key[1], image_sha256=row["image_sha256"],
                                   label_sha256=row["label_sha256"], triggers=[*evidence.get("triggers", []), *triggers])
    return dict(scope=digest([screen_hash, audit_hash, review_hash, triage_hash, new_study]), old_screen_sha256=screen_hash,
                source_audit_sha256=audit_hash, review_sha256=review_hash, triage_sha256=triage_hash,
                findings=[{**issue, "triage": triage[issue["id"]]} for issue in issues],
                affected_cameras=sorted(set(by_camera) | set(parent.get("affected_cameras", []))),
                trigger_counts=dict(scope_counts), quarantine=list(quarantine.values()), sessions=sessions)
