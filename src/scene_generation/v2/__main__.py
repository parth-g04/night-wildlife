"""Read-only V1 reuse, resumable CPU rendering and human-gated V2 export."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import platform
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from PIL import Image
import yaml

from ...common import resolve_repo_path
from ..composition import Rejected
from ..exporters import export_scenes
from ..review import CHECKS, ReviewPending, bundle, decisions
from ..storage import (assert_file, checksum, digest, initialize_run, load_config, publish,
                       read_json, stage_input, stage_ready, write_json)
from .assets import eligibility, lineage
from .quality import assess, common_checks, comparison_sheets, compatibility, distribution, proposals, screen
from .render import SceneGenerator
from .review import package, resolved_subset

DEFAULT = "configs/scene_generation_cross_dataset_v2.yaml"
STAGES = ("preflight", "reuse", "asset-quality", "review-assets", "usable-assets", "compatibility", "layouts", "compose", "screen",
          "validate", "review-scenes", "compare", "export", "status", "pilot")


def log(**record):
    print(json.dumps(record, default=str, sort_keys=True), flush=True)


def settings(config, profile, output=None):
    path = resolve_repo_path(config)
    options = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = resolve_repo_path(options["base_config"])
    original = load_config(base)
    cfg = {**original, **options, "base_config": base}
    cfg["layout"] = {**cfg["layout"], "max_animals": cfg.get("max_animals", cfg["layout"]["max_animals"])}
    cfg["source_run"] = resolve_repo_path(cfg["source_run"])
    destination = resolve_repo_path(output or cfg["output"])
    if profile == "smoke" and output is None:
        destination = destination.with_name(destination.name + "_smoke")
    cfg["output"] = destination
    protected = [cfg["source_run"], original["output"], path, base]
    protected.extend(value for spec in cfg["datasets"].values() for value in spec.values()
                     if isinstance(value, Path))
    for source in protected:
        if destination == source or source in destination.parents or destination in source.parents:
            raise ValueError(f"V2 output overlaps protected input or V1 output: {source}")
    budget = cfg[profile]
    placement, screening = cfg["placement"], cfg["screening"]
    if (not 1 <= budget["target"] <= budget["budget"] or not 1 <= cfg["layout"]["max_animals"] <= 5
            or not 0 <= cfg["negative_fraction"] < .5 or not 0 <= placement["ground_margin"] < .5
            or placement["attempts"] < 1 or not 0 < placement["min_visibility"] <= 1
            or not 0 <= placement["max_overlap"] < 1 or not 0 <= screening["near_duplicate_distance"] <= 7
            or not 0 < placement["far_height"] < placement["near_height"]
            or not 0 <= placement["jitter"] < 1 or placement["perspective_exponent"] <= 0
            or min(screening["max_asset_reuse"], screening["max_background_reuse"], screening["detector_quota"]) < 1):
        raise ValueError("Invalid V2 scene, placement, or diversity budget")
    cfg["profile"] = profile
    cfg["identity"] = digest([checksum(path), checksum(base), str(destination), profile])
    return cfg


def metric_totals(rows, cfg):
    return dict(ground_contact_violations=sum(row["contact_violations"] for row in rows),
                truncation_flags=sum(row["truncation_flags"] for row in rows),
                overlap_violations=sum(row["max_mask_overlap"] > cfg["placement"]["max_overlap"] for row in rows),
                illumination_mismatch_flags=sum(row["max_luma_delta"] > cfg["screening"]["warn_luma_delta"]
                                                for row in rows), measured_scenes=len(rows))


def v1_runtime(root):
    totals = {}
    for path in sorted((root / "logs").glob("*/event.json")):
        event = read_json(path)
        stage = event.get("stage")
        if stage in {"layouts", "compose", "validate", "review-scenes"} and not (
                event.get("exit_code") or event.get("reused")):
            elapsed = datetime.fromisoformat(event["finished_at"]) - datetime.fromisoformat(event["started_at"])
            totals[stage] = elapsed.total_seconds()
    return totals or None


class Run:
    def __init__(self, cfg):
        self.cfg, self.root = cfg, cfg["output"]
        self.work = self.root / "scene-work"
        directory = Path(__file__).parent
        code = [*directory.glob("*.py"), *directory.parent.glob("*.py")]
        self.code = digest({p.relative_to(directory.parent).as_posix(): checksum(p) for p in code})
        self.verified = {}
        self._lineage = None
        self._generator = None

    def source(self):
        if self._lineage is None:
            self._lineage = lineage(self.cfg)
        return self._lineage

    def stage(self, name):
        if name not in self.verified:
            folder = self.root / name
            stage_input(folder)
            marker = read_json(folder / "_complete.json")
            recipe = marker["recipe"]
            if recipe["configuration"] != self.cfg["identity"] or recipe["implementation"] != self.code:
                raise ValueError(f"Configuration or implementation changed for {folder}. Choose a new --output.")
            for parent, value in recipe["inputs"].items():
                if parent.startswith("stage:") and self.stage(parent[6:]) != value:
                    raise ValueError(f"Stale stage dependency: {name}: {parent}")
                if parent == "source" and self.source()[0] != value:
                    raise ValueError("V1 inputs changed since reuse")
                if parent == "asset_review_sha256":
                    assert_file(self.root / "asset-decisions.csv", value)
            self.verified[name] = digest([marker["signature"], {
                key: value for key, value in marker["files"].items() if key != "runtime.json"}])
        return self.verified[name]

    def items(self, name):
        self.stage(name)
        return read_json(self.root / name / "items.json")

    def output(self, name, action, *, parents=(), inputs=None):
        recipe = dict(configuration=self.cfg["identity"], implementation=self.code,
                      inputs={**{f"stage:{stage}": self.stage(stage) for stage in parents}, **(inputs or {})})
        path = self.root / name
        signature = digest(recipe)
        if not stage_ready(path, signature):
            started = monotonic()
            with publish(path, signature, recipe=recipe) as work:
                action(work)
                write_json(work / "runtime.json", {"seconds": round(monotonic()-started, 3)})
            log(stage=name, output=path)
        else:
            log(stage=name, output=path, reused=True)

    def preflight(self):
        fingerprints, animals, backgrounds, held = self.source()
        log(stage="preflight", device="cpu", python=platform.python_version(), output=self.root,
            source=self.cfg["source_run"], animals=len(animals), backgrounds=len(backgrounds), held_out=len(held),
            fingerprints=fingerprints, free_bytes=shutil.disk_usage(self.root).free)

    def reuse(self):
        checks, animals, backgrounds, _ = self.source()
        self.output("reuse", lambda path: write_json(path / "items.json", dict(
            animals=animals, backgrounds=backgrounds, source_checksums=checks)), inputs={"source": checks})

    def asset_quality(self):
        def save(path):
            rows, report = eligibility(self.cfg, self.items("reuse")["animals"])
            write_json(path / "items.json", rows)
            write_json(path / "report.json", report)
            log(stage="asset-quality", **report)
        self.output("asset-quality", save, parents=("reuse",))

    def review_assets(self):
        assets = {row["id"]: row for row in self.items("reuse")["animals"]}
        screened = self.items("asset-quality")
        source = self.cfg["source_run"]
        cards = []
        for row in screened:
            if not row["eligible"]:
                continue
            asset = assets[row["id"]]
            original = source / "mask-work" / asset["folder"]
            files = [original / asset["source_preview"], source / "assets" / asset["rgba"],
                     original / asset["overlay"]]
            cards.append(dict(id=row["id"], record=row, files=files,
                              bound=[*files, source / "assets" / asset["mask"]],
                              description=f"{row['category']} | {row['illumination']} | "
                              f"{', '.join(row['warnings']) or 'No measured warnings'}"))
        def save(path):
            cutouts = path / "cutouts"
            cutouts.mkdir()
            for card in cards:
                with Image.open(card["files"][1]) as picture:
                    rgba = picture.convert("RGBA")
                    matte = Image.new("RGB", rgba.size, (112, 120, 126))
                    matte.paste(rgba, mask=rgba.getchannel("A"))
                preview = cutouts / f"{card['id']}.png"
                matte.save(preview)
                card["files"][1] = preview
                card["bound"].append(preview)
            bundle("masks", cards, path, self.cfg["review"])
            html = path / "index.html"
            html.write_text(html.read_text(encoding="utf-8").replace(
                CHECKS["masks"], "Compare the source and cutout. Confirm the category and that the full visible "
                "animal and plausible ground support are present. Reject cropped bodies, missing anatomy, "
                "and cases you cannot verify. Check Confirm all checks only after this inspection."),
                encoding="utf-8")
        self.output("review-assets", save, parents=("asset-quality",))

    def usable_assets(self):
        candidates = self.items("review-assets")
        reviewed, counts = {}, {"accepted": 0, "pending": len(candidates), "rejected": 0}
        inputs = {}
        if candidates:
            with TemporaryDirectory(dir=self.root) as directory:
                reviewed, counts = resolved_subset(self.root / "review-assets", self.root / "asset-decisions.csv",
                                                    Path(directory), kind="masks", require_accept=False)
            if not reviewed and counts["pending"]:
                raise ReviewPending("No confirmed usable cutouts yet. Finish reviewing any promising candidates.")
            inputs["asset_review_sha256"] = counts["source_decisions_sha256"]
        real = {row["id"]: row for row in self.items("asset-quality")}
        by_class = Counter(real[key]["category"] for key in reviewed)
        missing = sorted(set(self.cfg["datasets"][self.cfg["animal_dataset"]]["classes"].values()) - by_class.keys())
        def save(path):
            write_json(path / "items.json", reviewed)
            write_json(path / "report.json", {**counts, "usable_by_class": dict(by_class), "missing_classes": missing})
        self.output("usable-assets", save, parents=("review-assets",), inputs=inputs)

    def generator(self):
        if self._generator is None:
            data = self.items("reuse")
            accepted = self.items("usable-assets")
            animals = [{**row, "anatomy_review": accepted[row["id"]]}
                       for row in data["animals"] if row["id"] in accepted]
            self._generator = SceneGenerator(self.cfg, animals, data["backgrounds"],
                                             {a["id"]: a for a in self.items("asset-quality")})
        return self._generator

    def compatibility(self):
        def save(path):
            pairs, report = compatibility(self.generator())
            write_json(path / "report.json", report)
            write_json(path / "pairs.json", {key: {"assets": [row["id"] for row in assets], "capacity": capacity}
                                             for key, (assets, capacity) in pairs.items()})
        self.output("compatibility", save, parents=("usable-assets",))

    def layouts(self):
        self.review_assets()
        self.usable_assets()
        self.compatibility()
        readiness = read_json(self.root / "compatibility/report.json")
        if not readiness["positive_ready"]:
            raise ValueError(f"No eligible positive asset/background pairing. Inspect {self.root / 'asset-quality/report.json'} "
                             f"and {self.root / 'usable-assets/report.json'} and "
                             f"{self.root / 'compatibility/report.json'} for coverage.")
        records = read_json(self.root / "compatibility/pairs.json")
        generator = self.generator()
        pairs = {key: ([generator.assets[asset] for asset in record["assets"]], record["capacity"])
                 for key, record in records.items()}
        def save(path):
            budget = self.cfg[self.cfg["profile"]]["budget"]
            rows, failures = proposals(generator, budget, pairs)
            write_json(path / "items.json", rows)
            write_json(path / "rejections.json", failures)
            log(stage="layouts", attempted=budget, feasible=len(rows))
        self.output("layouts", save, parents=("compatibility",))

    def compose(self):
        layouts = self.items("layouts")
        generator = self.generator()
        def save(path):
            rows, failures, fingerprints = [], [], {}
            for i, layout in enumerate(layouts, 1):
                dest = self.work / layout["id"]
                signature = digest([self.stage("layouts"), layout])
                try:
                    if not stage_ready(dest, signature):
                        with publish(dest, signature) as work:
                            generator.save(layout, work)
                    rows.append(read_json(dest / "scene.json"))
                    fingerprints[layout["id"]] = checksum(dest / "_complete.json")
                except Rejected as exc:
                    failures.append({"id": layout["id"], "reason": str(exc)})
                if i % 25 == 0:
                    log(stage="compose", processed=i, total=len(layouts))
            write_json(path / "items.json", rows)
            write_json(path / "rejections.json", failures)
            write_json(path / "work.json", fingerprints)
        self.output("compose", save, parents=("layouts",))

    def work_checks(self, scenes):
        expected = read_json(self.root / "compose/work.json")
        for scene in scenes:
            key = scene["id"]
            if stage_input(self.work / key) != expected[key]:
                raise ValueError(f"Changed scene work artifact: {key}")

    def screen(self):
        scenes = self.items("compose")
        self.work_checks(scenes)
        def save(path):
            target = self.cfg[self.cfg["profile"]]["target"]
            chosen, report = screen(self.generator(), scenes, self.work, self.source()[3], target)
            layout_by_id = {row["id"]: row for row in self.items("layouts")}
            for row in report:
                layout = layout_by_id[row["id"]]
                row.update(requested_count=layout["requested_count"], actual_count=layout["expected_count"],
                           placement_retries=layout["placement_retries"])
            failed = [row for name in ("layouts", "compose")
                      for row in read_json(self.root / name / "rejections.json")]
            report.extend(dict(id=row["id"], status="automatically_excluded", measurements={}, flags=[],
                               exclusion_reasons=[row["reason"]], requested_count=row.get("requested_count"),
                               placement_retries=row.get("placement_retries", [])) for row in failed)
            totals = dict(attempted=len(report), generated=len(scenes), review_target=target,
                          review_candidates=len(chosen), shortfall=target-len(chosen),
                          positive_review_candidates=sum(bool(scene["instances"]) for scene in chosen),
                          negative_review_candidates=sum(not scene["instances"] for scene in chosen),
                          reduced_count_renders=sum(row.get("requested_count", 0) > row.get("actual_count", 0)
                                                    for row in report if "actual_count" in row),
                          statuses=dict(Counter(row["status"] for row in report)),
                          reasons=dict(Counter(reason for row in report for reason in row["exclusion_reasons"])),
                          review_distribution=distribution(chosen),
                          missing_review_categories=sorted(set(self.cfg["datasets"][self.cfg["animal_dataset"]]
                              ["classes"].values()) - distribution(chosen)["category_counts"].keys()))
            write_json(path / "items.json", chosen)
            write_json(path / "report.json", {"aggregate": totals, "scenes": report})
            log(stage="screen", **totals)
        self.output("screen", save, parents=("compose",))
        if not read_json(self.root / "screen/report.json")["aggregate"]["positive_review_candidates"]:
            raise ValueError(f"No positives passed screening. Inspect {self.root / 'screen/report.json'}.")

    def validate(self):
        rows = self.items("screen")
        if not any(scene["instances"] for scene in rows):
            raise ValueError("Validation requires a positive screened scene")
        self.work_checks(rows)
        def save(path):
            for scene in rows:
                _, _, reasons = assess(scene, self.work / scene["id"], self.generator())
                if reasons:
                    raise ValueError(f"Invalid screened scene {scene['id']}: {reasons}")
            write_json(path / "items.json", rows)
        self.output("validate", save, parents=("screen",))

    def review_scenes(self):
        rows = self.items("validate")
        self.work_checks(rows)
        reports = {row["id"]: row for row in read_json(self.root / "screen/report.json")["scenes"]}
        cards = []
        for scene in rows:
            ident, bg = scene["id"], scene["background"]
            directory = self.work / ident
            report = reports[ident]
            files = [directory / scene[key] for key in ("image", "overlay")]
            classes = [obj["class"] for obj in scene["instances"]]
            cards.append(dict(id=ident, record={"scene": scene, "screening": report}, files=files,
                              description=f"{scene['illumination']} | {len(classes)} animals | "
                              f"{', '.join(classes) or 'confirmed-background candidate'} | "
                              f"{bg['id']} at {bg['source']['location']} | {', '.join(report['flags']) or 'no flags'}",
                              bound=[*files, directory / scene["layout"],
                                     *(directory / obj[key] for obj in scene["instances"]
                                       for key in ("mask", "full_mask"))],
                              filters=dict(species=sorted(set(classes)) or ["negative"],
                                           flags=report["flags"], priority=report["review_priority"]),
                              measurements=report["measurements"]))
        self.output("review-candidates", lambda path: package(cards, path, self.cfg), parents=("validate",))

    def compare(self):
        new = self.items("validate")
        self.work_checks(new)
        root = self.cfg["source_run"]
        v1 = {}
        for name in ("layouts", "compose", "validate", "review-scenes", "export"):
            if (root / name / "_complete.json").is_file():
                v1[name] = stage_input(root / name)
        if "compose" in v1:
            for ident, fingerprint in read_json(root / "compose/work.json").items():
                if stage_input(root / "scene-work" / ident) != fingerprint:
                    raise ValueError(f"Changed V1 comparison render: {ident}")
        old = read_json(root / "compose/items.json") if "compose" in v1 else []
        report = read_json(self.root / "screen/report.json")
        def save(path):
            old_measures = []
            for scene in old:
                with Image.open(root / "backgrounds" / scene["background"]["image"]) as image:
                    background = np.asarray(image.convert("RGB"))
                old_measures.append(common_checks(scene, root / "scene-work" / scene["id"], background, self.cfg))
            published = read_json(root / "export/provenance.json")["scenes"] if "export" in v1 else None
            version_one = dict(generated=len(old) if "compose" in v1 else None,
                               attempted=read_json(root / "layouts/report.json")["requested"] if "layouts" in v1 else None,
                               automatically_excluded=sum(len(read_json(root / name / "rejections.json"))
                                                          for name in ("compose", "validate") if name in v1)
                               if "validate" in v1 else None,
                               review_candidates=len(read_json(root / "review-scenes/items.json"))
                               if "review-scenes" in v1 else None,
                               approved=len(published) if published is not None else None,
                               runtime_seconds=v1_runtime(root), **distribution(old),
                               **metric_totals(old_measures, self.cfg))
            measures = [row["measurements"] for row in report["scenes"] if row["measurements"]]
            agg = report["aggregate"]
            version_two = dict(generated=agg["generated"], attempted=agg["attempted"],
                               automatically_excluded=agg["statuses"].get("automatically_excluded", 0),
                               review_candidates=len(new), approved=None, approval_report="../export/report.json",
                               runtime_seconds={name: read_json(self.root / name / "runtime.json")["seconds"]
                                                for name in ("layouts", "compose", "screen", "validate",
                                                             "review-candidates")},
                               **distribution(new), **metric_totals(measures, self.cfg))
            write_json(path / "report.json", dict(v1=version_one, v2=version_two,
                       measurement_scope="All measurable rendered candidates. Distribution for V2 review candidates."))
            comparison_sheets(old, new, root / "scene-work", self.work, path)
        self.output("compare", save, parents=("review-candidates",), inputs={"v1_comparison": v1})

    def export(self, review_file):
        rows = self.items("validate")
        self.stage("review-candidates")
        source_checks, _, _, _ = self.source()
        with TemporaryDirectory(prefix=".scene-receipts-", dir=self.root) as directory:
            tmp = Path(directory)
            approved, counts = resolved_subset(self.root / "review-candidates", review_file, tmp)
            chosen = [scene for scene in rows if scene["id"] in approved]
            if len(chosen) != len(approved):
                raise ValueError("Resolved approvals reference nonvalidated scenes")
            if not any(scene["instances"] for scene in chosen):
                raise ReviewPending("Experiment E requires at least one human-approved positive scene")
            self.work_checks(chosen)
            source = self.cfg["source_run"]
            for kind in ("masks", "backgrounds", "scenes"):
                original = (tmp if kind == "scenes" else source) / f"review-{kind}" / "items.json"
                self.output(f"review-{kind}", lambda path: shutil.copyfile(original, path / "items.json"),
                            inputs={"review_receipt_sha256": checksum(original)})
            def copy_decisions(target):
                shutil.copyfile(tmp / "scenes.csv", target / "scenes.csv")
                for kind in ("masks", "backgrounds"):
                    dest = target / f"{kind}.csv"
                    shutil.copyfile(source / "approvals" / dest.name, dest)
                    assert_file(dest, source_checks[f"{kind}_approval_sha256"])
            self.output("approvals", copy_decisions, inputs={"source": source_checks, "decisions": counts})
        binding = {}
        for kind in ("masks", "backgrounds", "scenes"):
            receipt = self.root / f"review-{kind}"
            binding[f"review-{kind}"] = stage_input(receipt)
            _, binding[f"{kind}_approval_sha256"] = decisions(receipt, self.root / "approvals" / f"{kind}.csv", kind)
        neg = sum(not scene["instances"] for scene in chosen)
        quota = self.cfg["screening"]["detector_quota"]
        report = {**counts, **distribution(chosen), "negative_count": neg, "negative_fraction": neg/len(chosen),
                  "configured_detector_quota": quota, "detector_shortfall": max(0, quota-len(chosen)),
                  "matched_count": min(quota, len(chosen))}
        detector_source = resolve_repo_path("configs/detector_experiments.yaml")
        binding["detector_config_sha256"] = checksum(detector_source)
        def save(path):
            export_scenes(self.cfg, chosen, approved, self.work, path)
            write_json(path / "report.json", report)
            if (self.root / "compare/report.json").is_file():
                comparison = read_json(self.root / "compare/report.json")
                comparison["v2"]["approved"] = len(chosen)
                comparison["v2"]["approval_report"] = "report.json"
                write_json(path / "comparison.json", comparison)
            detector = yaml.safe_load(detector_source.read_text(encoding="utf-8"))
            assert_file(detector_source, binding["detector_config_sha256"])
            detector["output"] = str(self.root / "detector-runs")
            detector["scene_config"] = str(self.cfg["base_config"])
            detector["datasets"][self.cfg["animal_dataset"]]["reviewed_sources"]["copy_paste"] = {
                "kind": "scenes", "path": str(self.root / "export")}
            detector["sampling"]["synthetic_quotas"]["matched"].update(
                count=report["matched_count"], negative_fraction=report["negative_fraction"])
            (path / "detector.yaml").write_text(yaml.safe_dump(detector), encoding="utf-8")
        self.output("export", save, parents=("review-candidates",), inputs=binding)
        log(stage="export", **report)

    def status(self):
        def summary(name, filename="report.json"):
            path = self.root / name / filename
            return read_json(path) if path.is_file() else None
        screen_report = summary("screen")
        comparison = summary("compare")
        exported = summary("export")
        if comparison:
            comparison["v2"]["approved"] = exported["accepted"] if exported else None
        log(stage="status", output=self.root, assets=summary("asset-quality"), usable_assets=summary("usable-assets"),
            compatibility=summary("compatibility"),
            screening=screen_report["aggregate"] if screen_report else None,
            comparison=comparison, export=exported)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--profile", choices=("smoke", "pilot"), default="pilot")
    parser.add_argument("--output", help="Use a separate versioned output directory")
    parser.add_argument("--review", help="Scene decisions CSV, default OUTPUT/scene-decisions.csv")
    parser.add_argument("stages", choices=STAGES, nargs="+")
    args = parser.parse_args(argv)
    stages = [stage for name in args.stages for stage in (
        ("preflight", "reuse", "asset-quality", "layouts", "compose", "screen", "validate",
         "review-scenes", "compare", "status") if name == "pilot" else (name,))]
    stage = "configuration"
    try:
        run = Run(settings(args.config, args.profile, args.output))
        if stages != ["status"]:
            initialize_run(run.root)
        for stage in stages:
            if stage == "export":
                run.export(resolve_repo_path(args.review) if args.review else run.root / "scene-decisions.csv")
            else:
                getattr(run, stage.replace("-", "_"))()
    except ReviewPending as exc:
        log(stage=stage, error=str(exc), status="review_pending")
        return 3
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        log(stage=stage, error=str(exc), status="failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
