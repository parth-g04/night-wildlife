"""Resumable scene generation CLI for Linux and Windows."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
from time import monotonic

from ..hardware import check_gpu, machine

from .composition import Rejected, geometry, index, random_layouts, render_scene, validate_scene
from .datasets import load_sources, metadata_headers, overlap_audit, select_candidates
from .exporters import export_scenes
from .library import (SamPredictor, extract_assets, prepare_backgrounds, segment,
                      segmentation_identity)
from .review import ReviewPending, bundle, decisions
from .storage import (checksum, digest, initialize_run, load_config, publish, read_json,
                      stage_input, stage_ready, write_json)

STAGES = ("preflight", "inspect-datasets", "select-candidates", "segment", "review-masks",
          "assets", "backgrounds", "review-backgrounds", "layouts", "compose", "validate",
          "review-scenes", "export", "diffusion", "sam-smoke", "status")


class Run:
    def __init__(self, cfg, args):
        self.cfg, self.args = cfg, args
        self.root = cfg["output"]
        code = [*Path(__file__).parent.glob("*.py"), Path(__file__).parents[1] / "hardware.py"]
        self.code_sha = digest({path.name: checksum(path) for path in code})
        self.inputs = {}
        self.outputs = []
        self.reused = False
        self.verified = {}

    def path(self, stage):
        return self.root / stage

    def require(self, *stages):
        for stage in stages:
            self.inputs[stage] = self.verify_stage(stage)

    def verify_stage(self, stage):
        if stage in self.verified:
            return self.verified[stage]
        path = self.path(stage)
        actual = stage_input(path)
        recipe = read_json(path / "_complete.json")["recipe"]
        if (recipe["configuration"] != self.cfg["config_sha256"] or recipe["implementation"] != self.code_sha):
            raise ValueError(f"Configuration or implementation changed for {path}. Use a new output version.")
        for name, expected in recipe["inputs"].items():
            if name in STAGES and self.verify_stage(name) != expected:
                raise ValueError(f"{stage} references changed stage {name}")
            if name.endswith("_approval_sha256"):
                kind = name.removesuffix("_approval_sha256")
                approval = self.path("approvals") / f"{kind}.csv"
                found = checksum(approval) if approval.is_file() else None
                if found != expected:
                    raise ReviewPending(f"{stage} uses a different {kind} approval CSV. Restore it or use a new version.")
        self.verified[stage] = actual
        return actual

    def get(self, stage, filename="items.json"):
        return read_json(self.path(stage) / filename)

    def signature(self):
        return digest([self.cfg["config_sha256"], self.code_sha, self.inputs])

    def output(self, stage, action):
        path = self.path(stage)
        self.outputs.append(str(path))
        signature = self.signature()
        if stage_ready(path, signature):
            self.reused = True
            return
        recipe = {"configuration": self.cfg["config_sha256"], "implementation": self.code_sha,
                  "inputs": self.inputs}
        with publish(path, signature, recipe=recipe) as temp:
            action(temp)

    def approve(self, name):
        stage = f"review-{name}"
        self.require(stage)
        filename = self.root / "approvals" / f"{name}.csv"
        accepted, fingerprint = decisions(self.path(stage), filename, name)
        self.inputs[f"{name}_approval_sha256"] = fingerprint
        return accepted

    def libraries(self, approvals):
        assets = index(self.get("assets"))
        backgrounds = index([{**item, "review_status": "accept", "approval": approvals[item["id"]],
                              "ground": approvals[item["id"]]["ground"] or item["ground"]}
                             for item in self.get("backgrounds") if item["id"] in approvals])
        if not backgrounds:
            raise ReviewPending("No approved backgrounds. Review more genuine training candidates in a new version.")
        return backgrounds, assets

    def preflight(self):
        resources = machine(self.root)
        active = {self.cfg["animal_dataset"], self.cfg["background_dataset"]}
        missing = []
        for name in sorted(active):
            spec = self.cfg["datasets"][name]
            for key in ("root", "split_manifest", "illumination_dir", "manifest"):
                if spec.get(key) and not spec[key].exists():
                    missing.append(str(spec[key]))
        # Snapshot resources for every invocation, including failures.
        write_json(self.event_dir / "resources.json", resources)
        self.outputs.append(str(self.event_dir / "resources.json"))
        print(json.dumps({"resources": resources, "missing_sources": missing}, indent=2))
        if missing:
            raise FileNotFoundError("Missing configured source paths: " + ", ".join(missing))

    def inspect_datasets(self):
        active = sorted(set(self.args.dataset or ()) |
                        {self.cfg["animal_dataset"], self.cfg["background_dataset"]})
        if self.args.metadata_only:
            selected = self.args.dataset or active
            report = {name: metadata_headers(self.cfg["datasets"][name]) for name in selected}
            write_json(self.event_dir / "metadata.json", report)
            self.outputs.append(str(self.event_dir / "metadata.json"))
            print(json.dumps(report, indent=2))
            return
        entries = []
        started = monotonic()

        def progress(dataset, processed, total):
            print(json.dumps({"stage": "inspect-datasets", "dataset": dataset, "processed": processed,
                              "total": total, "elapsed_seconds": round(monotonic() - started, 1)}), flush=True)

        for name in active:
            entries.extend(load_sources(name, self.cfg["datasets"][name], self.root, progress))
        report = overlap_audit(entries, self.cfg["review"]["near_duplicate_distance"])
        report["counts"] = [{"dataset": key[0], "split": key[1], "style": key[2], "count": count}
                            for key, count in sorted(Counter((r["dataset"], r["split"], r["illumination"])
                                                             for r in entries).items())]
        self.inputs["inventory_sha256"] = digest(entries)
        self.inputs["split_manifests"] = {name: checksum(self.cfg["datasets"][name]["split_manifest"])
                                          for name in active}

        def save(temp):
            write_json(temp / "items.json", entries)
            write_json(temp / "report.json", report)

        self.output("inspect-datasets", save)
        print(json.dumps({**{k: v for k, v in report.items() if k not in {"examples", "blocked_training_ids"}},
                          "blocked_training_count": len(report["blocked_training_ids"]),
                          "report": str(self.path("inspect-datasets") / "report.json")}, indent=2))

    def select_candidates(self):
        self.require("inspect-datasets")
        blocked = set(self.get("inspect-datasets", "report.json")["blocked_training_ids"])
        selected = select_candidates(self.cfg, self.get("inspect-datasets"), blocked)
        self.output("select-candidates", lambda temp: write_json(temp / "items.json", selected))
        print(json.dumps({"selected_class_counts": selected["class_counts"],
                          "candidate_backgrounds": len(selected["backgrounds"]),
                          "background_styles": selected["background_styles"],
                          "background_locations": selected["background_locations"],
                          "background_shortfall": selected["background_shortfall"]}))

    def gpu_gate(self, device):
        if str(device).startswith("cuda"):
            resources = machine(self.root)
            write_json(self.event_dir / "resources.json", resources)
            check_gpu(device, resources, self.args.allow_busy_gpu)

    def sam_smoke(self):
        import math
        from PIL import Image
        from .library import save_mask
        if self.args.sam_image is None or self.args.sam_box is None:
            raise ValueError("SAM smoke requires --sam-image and --sam-box X1 Y1 X2 Y2")
        settings = {**self.cfg["segmentation"], "backend": "sam2", "device": self.args.sam_device}
        self.gpu_gate(settings["device"])
        identity = segmentation_identity(settings)
        with Image.open(self.args.sam_image) as opened:
            image = opened.convert("RGB")
        x1, y1, x2, y2 = self.args.sam_box
        if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise ValueError("Pixel prompt is outside the smoke image")
        predictor = SamPredictor(settings, Path(identity["checkpoint"]))
        predictor.set_image(image)
        mask, score = predictor.predict(self.args.sam_box)
        if mask.shape != (image.height, image.width) or not mask.any() or not math.isfinite(score):
            raise ValueError("SAM smoke returned invalid geometry or an empty mask")
        save_mask(self.event_dir / "mask.png", mask)
        report = {"confidence": score, "mask_area": int(mask.sum()), "model": identity,
                  "source_sha256": checksum(self.args.sam_image)}
        write_json(self.event_dir / "sam_smoke.json", report)
        print(json.dumps(report))

    def segment(self):
        self.require("select-candidates")
        candidates = self.get("select-candidates")["animals"]
        if not candidates:
            raise ValueError("No training animal candidates with eligible nighttime illumination")
        self.inputs["segmentation"] = segmentation_identity(self.cfg["segmentation"])

        def save(temp):
            if self.cfg["segmentation"]["backend"] == "sam2":
                self.gpu_gate(self.cfg["segmentation"]["device"])
            items = segment(self.cfg, candidates, self.path("mask-work"), self.signature(),
                            self.inputs["segmentation"])
            write_json(temp / "items.json", items)
            write_json(temp / "work.json", self.verify_work("mask-work", {item["folder"] for item in items}))

        self.output("segment", save)

    def verify_work(self, stage, ids):
        return {key: stage_input(self.path(stage) / key) for key in sorted(ids)}

    def work_input(self, stage, work):
        expected = self.get(stage, "work.json")
        actual = self.verify_work(work, expected.keys())
        if actual != expected:
            raise ValueError(f"Published {stage} points to changed work artifacts")

    def review_masks(self):
        self.require("segment")
        self.work_input("segment", "mask-work")
        cards = []
        for item in self.get("segment"):
            path = self.path("mask-work") / item["folder"]
            cards.append({"id": item["id"], "record": item,
                          "files": [path / item["source_preview"], path / item["overlay"]],
                          "bound": [path / item[key] for key in ("source_preview", "overlay", "mask")],
                          "description": f"{item['class']} | {item['source']['illumination']} | "
                                         f"SAM score {item['quality_score']} | {item['quality']['flags']}"})
        self.output("review-masks", lambda temp: bundle("masks", cards, temp, self.cfg["review"]))

    def assets(self):
        self.require("segment")
        self.work_input("segment", "mask-work")
        approvals = self.approve("masks")
        self.output("assets", lambda temp: write_json(temp / "items.json", extract_assets(
            self.cfg, self.get("segment"), approvals, self.path("mask-work"), temp)))

    def backgrounds(self):
        self.require("select-candidates")
        self.output("backgrounds", lambda temp: write_json(temp / "items.json", prepare_backgrounds(
            self.cfg, self.get("select-candidates")["backgrounds"], temp)))

    def review_backgrounds(self):
        self.require("backgrounds")
        path = self.path("backgrounds")
        cards = []
        for item in self.get("backgrounds"):
            files = [path / item["source_preview"]] if item["source_preview"] else []
            files.extend(path / item[key] for key in ("image", "ground_preview"))
            cards.append({"id": item["id"], "record": item, "files": files,
                          "description": f"{item['illumination']} | {item['source']['location']} | "
                                         f"{item['method']} | ground {item['ground']} | {item['flags']}"})
        self.output("review-backgrounds", lambda temp: bundle("backgrounds", cards, temp, self.cfg["review"]))

    def large_run(self, count):
        if count > 100 and (self.cfg.get("allow_large_launch") is not True or not self.args.allow_large):
            raise ValueError("More than 100 scenes require allow_large_launch: true and --allow-large")

    def layouts(self):
        self.require("assets", "backgrounds")
        self.approve("masks")
        backgrounds, assets = self.libraries(self.approve("backgrounds"))
        if self.args.manual_layouts:
            path = self.args.manual_layouts
            self.inputs["manual_layout_sha256"] = checksum(path)
            layouts = read_json(path)
            self.large_run(len(layouts))
            index(layouts)
            for layout in layouts:
                geometry(self.cfg, layout, backgrounds, assets, self.path("assets"))
            if checksum(path) != self.inputs["manual_layout_sha256"]:
                raise ValueError("Manual layout input changed while reading")
            report = {"requested": len(layouts), "generated": len(layouts), "mode": "manual"}
        else:
            self.large_run(self.cfg["layout"]["count"])
            layouts, report = random_layouts(self.cfg, backgrounds, assets, self.path("assets"))
        if not layouts:
            raise ValueError(f"No valid layouts: {report}")

        def save(temp):
            write_json(temp / "items.json", layouts)
            write_json(temp / "report.json", report)

        self.output("layouts", save)
        print(json.dumps({key: value for key, value in report.items() if key != "rejected"}))

    def compose(self):
        self.require("layouts", "assets", "backgrounds")
        self.approve("masks")
        backgrounds, assets = self.libraries(self.approve("backgrounds"))
        layouts = self.get("layouts")
        self.large_run(len(layouts))

        def save(temp):
            rendered, rejected = [], []
            for layout in layouts:
                target = self.path("scene-work") / layout["id"]
                signature = digest([self.signature(), layout])
                try:
                    if not stage_ready(target, signature):
                        with publish(target, signature) as work:
                            render_scene(self.cfg, layout, backgrounds, assets, self.path("backgrounds"),
                                         self.path("assets"), work)
                    rendered.append(read_json(target / "scene.json"))
                except Rejected as exc:
                    rejected.append({"id": layout["id"], "reason": str(exc)})
            write_json(temp / "items.json", rendered)
            write_json(temp / "rejections.json", rejected)
            write_json(temp / "work.json", self.verify_work("scene-work", {item["id"] for item in rendered}))

        self.output("compose", save)

    def validate(self):
        self.require("compose", "assets", "backgrounds")
        self.work_input("compose", "scene-work")
        self.approve("masks")
        backgrounds, assets = self.libraries(self.approve("backgrounds"))

        def save(temp):
            valid, rejected, exact = [], [], {}
            bands = defaultdict(list)
            for scene in self.get("compose"):
                directory = self.path("scene-work") / scene["id"]
                try:
                    validate_scene(self.cfg, scene, directory, backgrounds, assets, self.path("assets"))
                    image_sha = checksum(directory / scene["image"])
                    if image_sha in exact:
                        raise Rejected(f"Exact duplicate image of {exact[image_sha]}")
                except (Rejected, OSError, ValueError) as exc:
                    rejected.append({"id": scene["id"], "reason": str(exc)})
                    continue
                exact[image_sha] = scene["id"]
                code = scene["phash"]
                keys = [(n, (code >> (n * 8)) & 255) for n in range(8)]
                near = {key for band in keys for key, prior in bands[band]
                        if (prior ^ code).bit_count() <= self.cfg["review"]["near_duplicate_distance"]}
                for band in keys:
                    bands[band].append((scene["id"], code))
                valid.append({**scene, "near_duplicate_candidates": sorted(near)[:25]})
            write_json(temp / "items.json", valid)
            write_json(temp / "rejections.json", rejected)

        self.output("validate", save)

    def review_scenes(self):
        self.require("validate", "compose")
        self.work_input("compose", "scene-work")
        cards = []
        for item in self.get("validate"):
            path = self.path("scene-work") / item["id"]
            cards.append({"id": item["id"], "record": item, "files": [path / item["image"], path / item["overlay"]],
                          "bound": [path / item["image"], path / item["overlay"], path / item["layout"],
                                    *(path / inst[key] for inst in item["instances"] for key in ("mask", "full_mask"))],
                          "description": f"{item['illumination']} | {[i['class'] for i in item['instances']]} | "
                                         f"background dataset {item['background']['source']['dataset']} | "
                                         f"near duplicates: {item['near_duplicate_candidates']}"})
        self.output("review-scenes", lambda temp: bundle("scenes", cards, temp, self.cfg["review"]))

    def export(self):
        self.require("validate", "compose", "assets", "backgrounds")
        self.work_input("compose", "scene-work")
        self.approve("masks")
        self.approve("backgrounds")
        approvals = self.approve("scenes")
        scenes = [item for item in self.get("validate") if item["id"] in approvals]
        self.large_run(len(scenes))
        if not scenes:
            raise ReviewPending("No structurally valid scenes were approved for export")
        self.output("export", lambda temp: export_scenes(self.cfg, scenes, approvals, self.path("scene-work"), temp))

    def diffusion(self):
        if self.args.review_diffusion:
            self.require("diffusion")
            approvals, fingerprint = decisions(self.path("diffusion") / "review",
                                               self.path("approvals") / "diffusion.csv", "diffusion")
            self.inputs["diffusion_approval_sha256"] = fingerprint

            def save(temp):
                records = self.get("diffusion")
                write_json(temp / "items.json", [
                    item if item["status"] == "rejected" else
                    {**item, "status": "accept" if item["id"] in approvals else "reject",
                     "approval": approvals.get(item["id"])} for item in records
                ])

            self.output("diffusion-review", save)
            return
        if not self.args.run_diffusion:
            raise ValueError("Launch optional diffusion explicitly with --run-diffusion")
        self.gpu_gate(self.cfg["diffusion"]["device"])
        self.require("export", "compose")
        self.work_input("compose", "scene-work")
        self.inputs["diffusion_limit"] = self.args.diffusion_limit
        from .diffusion import refine
        exported = self.get("export", "provenance.json")["scenes"]
        self.output("diffusion", lambda temp: refine(self.cfg, exported, self.path("scene-work"), temp,
                                                     self.args.diffusion_limit))

    def status(self):
        report = {}
        logs = sorted(self.path("logs").glob("*/event.json"), key=lambda p: p.stat().st_mtime_ns)
        events = [read_json(p) for p in logs]
        completed = {event["stage"] for event in events if event["exit_code"] == 0}
        for stage in (*STAGES[:-1], "diffusion-review"):
            marker = self.path(stage) / "_complete.json"
            report[stage] = {"published": marker.is_file(), "successful_invocation": stage in completed}
            if stage.startswith("review-"):
                report[stage]["decisions_present"] = (self.root / "approvals" / (stage[7:] + ".csv")).is_file()
        print(json.dumps({"output": str(self.root), "stages": report,
                          "recent_attempts": events[-8:]}, indent=2))

    def run(self, stage):
        self.inputs, self.outputs, self.reused = {}, [], False
        self.verified = {}
        log_dir = self.path("logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        self.event_dir = Path(tempfile.mkdtemp(prefix=f"{stage}-", dir=log_dir))
        started = datetime.now(timezone.utc).isoformat()
        event = {"stage": stage, "started_at": started, "config_sha256": self.cfg["config_sha256"],
                 "implementation_sha256": self.code_sha, "inputs": self.inputs, "outputs": self.outputs}
        write_json(self.event_dir / "started.json", event)
        code = 0
        try:
            getattr(self, stage.replace("-", "_"))()
        except ReviewPending as exc:
            code = 3
            event["error"] = str(exc)
        except KeyboardInterrupt:
            code = 130
            event["error"] = "Interrupted"
        except Exception as exc:
            code = 1
            event["error"] = f"{type(exc).__name__}: {exc}"
        event.update(exit_code=code, reused=self.reused, finished_at=datetime.now(timezone.utc).isoformat())
        write_json(self.event_dir / "event.json", event)
        print(json.dumps(event), file=sys.stderr if code else sys.stdout, flush=True)
        return code


def main(argv=None):
    parser = argparse.ArgumentParser(description="Research pipeline for reviewed wildlife Copy-Paste scenes. "
                                     "Stages run in order and stop on failure or pending review (exit 3).")
    parser.add_argument("--config", default="configs/scene_generation.yaml", help="YAML configuration")
    parser.add_argument("--dataset", action="append", help="Inspect an additional dataset")
    parser.add_argument("--metadata-only", action="store_true", help="Read CSV headers/counts without source images")
    parser.add_argument("--manual-layouts", type=Path, help="Read a JSON list of explicitly specified layouts")
    parser.add_argument("--allow-busy-gpu", action="store_true", help="Approve a CUDA operation after reviewing busy or incomplete telemetry")
    parser.add_argument("--sam-image", type=Path, help="Local source for the real SAM smoke test")
    parser.add_argument("--sam-box", type=float, nargs=4, help="Pixel xyxy prompt for the SAM smoke test")
    parser.add_argument("--sam-device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--allow-large", action="store_true", help="Explicitly permit a configured run over 100 scenes")
    diffusion = parser.add_mutually_exclusive_group()
    diffusion.add_argument("--run-diffusion", action="store_true", help="Explicitly launch optional local-model refinement")
    diffusion.add_argument("--review-diffusion", action="store_true", help="Record decisions for completed refinement candidates")
    parser.add_argument("--diffusion-limit", type=int, default=4, help="Maximum positive scenes to refine")
    parser.add_argument("stages", nargs="+", choices=STAGES, help="Independent stages or an ordered batch")
    args = parser.parse_args(argv)
    if args.diffusion_limit < 1:
        parser.error("--diffusion-limit must be positive")
    try:
        cfg = load_config(args.config)
        run = Run(cfg, args)
        initialize_run(run.root)
        (run.root / "approvals").mkdir(exist_ok=True)
        for stage in args.stages:
            code = run.run(stage)
            if code:
                return code
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
