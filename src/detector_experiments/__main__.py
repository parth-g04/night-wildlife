"""Command-line driver for versioned detector experiments."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from time import monotonic

import yaml

from ..common import ROOT, resolve_repo_path
from ..gan_geometry import write_boxes
from ..hardware import check_gpu, machine
from ..scene_generation.datasets import split_index
from ..scene_generation.storage import (assert_file, checksum, digest, publish, read_json, safe_id,
                                         stage_input, stage_ready, write_json)
from ..scene_generation.storage import load_config as scene_config
from .adapters import dependencies, infer, load_prediction_model, train
from .metrics import evaluator
from .registry import (approved_scenes, real_inventory, source_lookup, synthetic_inventory,
                       training_eligibility, validate_shift, validate_stress)
from .sampling import distribution, sample_experiment

STAGES = ("preflight", "inspect-datasets", "prepare", "smoke", "train", "evaluate", "compare", "report", "status")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def code_digest():
    src = Path(__file__).parents[1]
    files = [*Path(__file__).parent.glob("*.py"), *(src / "scene_generation").glob("*.py"),
             src / "hardware.py", src / "gan_geometry.py"]
    return digest({str(path.relative_to(src)): checksum(path) for path in files})


@contextmanager
def training_lock(work):
    lock = work / "_running.lock"
    try:
        with lock.open("x", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "started": utc_now()}, stream)
    except FileExistsError as exc:
        raise RuntimeError(f"Training workspace is locked: {lock}") from exc
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def prepare_view(selected, temp, target, classes, mode):
    records = {}
    for split, rows in selected.items():
        image_dir, label_dir = temp / "images" / split, temp / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        prepared = []
        for row in rows:
            path = Path(row["image"])
            assert_file(path, row["source_sha256"])
            if row["label"]:
                assert_file(Path(row["label"]), row["label_sha256"])
            ident = safe_id(row["id"])
            name = f"{ident}{path.suffix.lower()}"
            target_image = image_dir / name
            if mode == "symlink":
                # Prevent Ultralytics from trying to repair a truncated JPEG via a link.
                if path.suffix.lower() in {".jpg", ".jpeg"}:
                    with path.open("rb") as stream:
                        stream.seek(-2, os.SEEK_END)
                        if stream.read() != b"\xff\xd9":
                            raise ValueError(f"JPEG does not have its expected end marker: {path}")
                target_image.symlink_to(path.resolve())
            elif mode == "copy":
                shutil.copyfile(path, target_image)
            else:
                raise ValueError(f"Unsupported link mode: {mode}")
            write_boxes(label_dir / f"{ident}.txt", row["boxes"])
            prepared.append({**row, "prepared_image": str(target / "images" / split / name)})
        records[split] = prepared
    data = {"path": str(target), "train": "images/train", "val": "images/val",
            "test": "images/test", "names": classes}
    (temp / "dataset.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    write_json(temp / "items.json", records)


class Runner:
    def __init__(self, args):
        self.args = args
        config = resolve_repo_path(args.config)
        self.cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
        detector = self.cfg["detectors"].get(args.detector)
        if not detector or detector["family"] not in {"yolo", "rtdetr", "fasterrcnn"}:
            raise ValueError(f"Unknown detector or adapter: {args.detector}. Available: {', '.join(self.cfg['detectors'])}")
        if args.experiment not in self.cfg["experiments"]:
            raise ValueError(f"Unknown detector experiment: {args.experiment}")
        self.initial = None if args.scratch else resolve_repo_path(detector["weights"])
        if self.initial and {"train", "smoke"}.intersection(args.stages):
            if not self.initial.is_file() or not self.initial.stat().st_size:
                raise FileNotFoundError(f"Explicit nonempty local pretrained weights required: {self.initial}")
        self.scene = scene_config(self.cfg["scene_config"])
        self.root = resolve_repo_path(args.output or self.cfg["output"])
        for spec in self.scene["datasets"].values():
            for key in ("root", "manifest", "split_manifest"):
                path = spec.get(key)
                if path and (self.root == path or self.root in path.parents or path in self.root.parents):
                    raise ValueError(f"Detector output overlaps dataset input: {path}")
        self.root.mkdir(parents=True, exist_ok=True)
        marker = self.root / "_detector_run.json"
        if not marker.is_file():
            if any(self.root.iterdir()):
                raise ValueError(f"Detector output is occupied: {self.root}")
            with marker.open("x", encoding="utf-8") as stream:
                json.dump({"pipeline": "detector_experiments", "schema": 1}, stream)
        if read_json(marker) != {"pipeline": "detector_experiments", "schema": 1}:
            raise ValueError(f"Unrecognized detector experiment directory: {self.root}")
        self.profile = args.profile or ("smoke" if "smoke" in args.stages else "pilot")
        settings = self.cfg["evaluation"]
        if (not 1 <= settings["max_detections"] <= 300 or not 0 < settings["match_iou"] <= 1
                or not settings["validation_thresholds"]
                or any(not settings["score_floor"] <= value <= 1 for value in settings["validation_thresholds"])):
            raise ValueError("Invalid detector evaluation thresholds")
        self.classes = self.scene["datasets"][args.dataset]["classes"]
        self.dataset_settings = self.cfg["datasets"][args.dataset]
        self.code = code_digest()
        self.signature = digest([checksum(config), self.scene["config_sha256"], self.code])
        self.data_root = (self.root / safe_id(args.dataset) / safe_id(args.experiment) /
                          f"seed_{args.seed}" / self.profile)
        self.prepared = self.data_root / "prepared"
        self.model_root = self.data_root / safe_id(args.detector)
        self.training = self.model_root / "training"
        self.reals = {}
        self.inputs, self.outputs = {}, []

    def execute(self, stage):
        logs = self.root / "logs"
        logs.mkdir(exist_ok=True)
        self.event_dir = Path(tempfile.mkdtemp(prefix=f"{stage}-", dir=logs))
        self.inputs, self.outputs = {}, []
        event = {"stage": stage, "started": utc_now(), "configuration_implementation": self.signature,
                 "dataset": self.args.dataset, "experiment": self.args.experiment,
                 "detector": self.args.detector, "seed": self.args.seed, "profile": self.profile}
        write_json(self.event_dir / "started.json", event)
        code = 0
        try:
            getattr(self, stage.replace("-", "_"))()
        except KeyboardInterrupt:
            code = 130
            event["error"] = "Interrupted"
        except Exception as exc:
            code = 1
            event["error"] = f"{type(exc).__name__}: {exc}"
        event.update(exit_code=code, finished=utc_now(), inputs=self.inputs, outputs=self.outputs)
        write_json(self.event_dir / "event.json", event)
        print(json.dumps(event), file=sys.stderr if code else sys.stdout, flush=True)
        return code

    def publish(self, path, signature, operation):
        self.outputs.append(str(path))
        if not stage_ready(path, signature):
            with publish(path, signature, recipe={"run_signature": self.signature, "inputs": self.inputs}) as temp:
                operation(temp)

    def verify(self, path):
        marker = path / "_complete.json"
        if marker.is_file():
            recipe = read_json(marker)["recipe"]
            if recipe["run_signature"] != self.signature:
                raise ValueError(f"Changed detector configuration or implementation for {path}")
            for name, expected in recipe["inputs"].get("split_manifests", {}).items():
                assert_file(self.scene["datasets"][name]["split_manifest"], expected)
        value = stage_input(path)
        self.inputs[str(path)] = value
        return value

    def registered(self, name):
        if name not in self.reals:
            started = monotonic()

            def progress(dataset, processed, total):
                print(json.dumps({"stage": "detector-inventory", "dataset": dataset, "processed": processed,
                                  "total": total, "elapsed_seconds": round(monotonic() - started, 1)}), flush=True)

            self.reals[name] = real_inventory(name, self.scene["datasets"][name], self.cfg["datasets"][name], progress)
        return self.reals[name]

    def actual(self, dataset):
        rows = self.registered(dataset)
        spec = self.scene["datasets"][dataset]
        established, _ = split_index(spec)
        return [row for row in rows if row["image_id"].casefold() in established]

    def lookup(self, synthetic_name=None, stress=False):
        names = {self.args.dataset}
        source = (self.dataset_settings.get("stress") if stress else
                  self.dataset_settings["reviewed_sources"].get(synthetic_name, {}))
        if isinstance(source, str):
            source = {"path": source, "kind": "scenes"}
        if source and source.get("kind") == "scenes":
            manifest = read_json(resolve_repo_path(source["path"]) / "provenance.json")
            for item in manifest["scenes"]:
                scene = item["scene"]
                names.add(scene["background"]["source"]["dataset"])
                names.update(obj["source"]["dataset"] for obj in scene["instances"])
        if source and source.get("kind") == "reviewed":
            manifest = read_json(resolve_repo_path(source["path"]) / "manifest.json")
            names.update(src["dataset"] for item in manifest["items"] for src in item["sources"])
        return source_lookup([row for name in sorted(names) for row in self.registered(name)])

    def preflight(self):
        resources = machine(self.root)
        flags = {name: find_spec(name) is not None for name in ("torchvision", "ultralytics", "pycocotools", "matplotlib")}
        weights = {name: resolve_repo_path(spec["weights"]).is_file() for name, spec in self.cfg["detectors"].items()}
        write_json(self.event_dir / "resources.json", {**resources, "dependencies": flags, "weights_present": weights})
        self.outputs.append(str(self.event_dir / "resources.json"))
        print(json.dumps({**resources, "dependencies": flags, "weights_present": weights}, indent=2))

    def inspect_datasets(self):
        rows = self.actual(self.args.dataset)
        report = {split: distribution([row for row in rows if row["split"] == split], self.classes)
                  for split in ("train", "val", "test")}
        report["dataset"] = self.args.dataset
        report["annotation"] = self.dataset_settings["annotation"]
        report["reviewed_sources"] = {key: resolve_repo_path(value["path"]).is_dir()
                                      for key, value in self.dataset_settings["reviewed_sources"].items()}
        write_json(self.event_dir / "inventory_summary.json", report)
        self.outputs.append(str(self.event_dir / "inventory_summary.json"))
        print(json.dumps(report, indent=2))

    def prepare(self):
        dataset, arm = self.args.dataset, self.cfg["experiments"][self.args.experiment]
        source = arm.get("synthetic")
        lookup = self.lookup(source) if source else {}
        real = self.actual(dataset)
        spec = self.scene["datasets"][dataset]
        synthetic = synthetic_inventory(source, dataset, spec, self.dataset_settings, lookup, real,
                                        self.cfg.get("fixture_mode", False)) if source else []
        held = [row for row in real if row["split"] in {"val", "test"}]
        relevant_datasets = {key.split("/")[0] for row in synthetic for key in row["source_keys"]}
        for name in sorted((relevant_datasets - {"pixels", dataset}) & self.scene["datasets"].keys()):
            held.extend(row for row in self.actual(name) if row["split"] in {"val", "test"})
        candidates = [row for row in real if row["split"] == "train" and row["period"] in arm["real"]]
        distance = self.cfg["sampling"]["near_duplicate_distance"]
        clean_real, clean_synth, report = training_eligibility(candidates, synthetic, lookup, held,
                                                               distance, self.classes)
        def membership(rows):
            return digest(sorted((row["id"], row["source_sha256"], row["label_sha256"]) for row in rows))

        report["held_out_fingerprints"] = {name: {
            split: membership([row for row in held if row["dataset"] == name and row["split"] == split])
            for split in ("val", "test")} for name in sorted({dataset, *relevant_datasets} - {"pixels"})}
        diagnostics = self.event_dir / "exclusions.json"
        write_json(diagnostics, report)
        self.outputs.append(str(diagnostics))
        selected = sample_experiment(self.cfg, arm, [*clean_real, *(row for row in real if row["split"] != "train")],
                                     clean_synth, self.args.seed, self.profile)
        if self.args.experiment == "E" and not any(row["kind"] != "real" and row["boxes"]
                                                   for row in selected["train"]):
            raise ValueError("Experiment E requires positive eligible synthetic scenes")
        validate_shift(selected["train"], held, distance)
        report["sampled_synthetic"] = sum(row["kind"] != "real" for row in selected["train"])
        report["configured_synthetic_quota"] = self.cfg["sampling"]["synthetic_quotas"].get(arm.get("quota"))
        report["sampled_held_out_fingerprints"] = {split: membership(selected[split]) for split in ("val", "test")}
        write_json(diagnostics, report)
        self.inputs["inventory"] = digest(selected)
        self.inputs["holdout"] = membership(held)
        self.inputs["split_manifests"] = {name: checksum(self.scene["datasets"][name]["split_manifest"])
                                          for name in report["held_out_fingerprints"]}
        self.inputs["eligibility"] = digest([report, membership([*clean_real, *clean_synth])])
        signature = digest([self.signature, self.args.dataset, self.args.experiment, self.args.seed,
                            self.profile, self.inputs])

        def save(temp):
            prepare_view(selected, temp, self.prepared, self.classes, self.cfg["link_mode"])
            write_json(temp / "exclusions.json", report)
            write_json(temp / "composition.json", {
                "arm": arm, "dataset": dataset, "profile": self.profile, "seed": self.args.seed,
                "annotation": self.dataset_settings["annotation"],
                "eligibility": {"excluded": len(report["excluded"]), "eligible_synthetic": len(clean_synth),
                                "sampled_synthetic": report["sampled_synthetic"]},
                "splits": {split: distribution(rows, self.classes) for split, rows in selected.items()},
                "split_fingerprints": {split: digest([(row["id"], row["source_sha256"], row["label_sha256"])
                                                      for row in rows])
                                       for split, rows in selected.items()},
            })

        self.publish(self.prepared, signature, save)
        print(json.dumps(read_json(self.prepared / "composition.json"), indent=2))

    def settings(self, with_training=True):
        common = self.cfg["training"]
        detector = self.cfg["detectors"][self.args.detector]
        device = self.args.device or common["device"]
        if device != "cpu" and device != "cuda" and not (device.startswith("cuda:") and device[5:].isdigit()):
            raise ValueError("Use cpu, cuda or cuda:N for the detector device")
        resource = machine(self.root)
        write_json(self.event_dir / "resources.json", resource)
        self.outputs.append(str(self.event_dir / "resources.json"))
        check_gpu(device, resource, self.args.allow_busy_gpu)
        cpu_count = max(1, int(resource["effective_cpu_count"] or 1))
        if with_training:
            available = resource["effective_ram_bytes"]
            disk = resource["disk_free_bytes"]
            if available and available < common.get("min_ram_gib", 3) * 1024**3:
                raise RuntimeError("Effective system RAM is below the configured training minimum")
            if disk < common.get("min_disk_gib", 2) * 1024**3:
                raise RuntimeError("Writable storage is below the configured training minimum")
        return {**self.cfg["evaluation"], **detector, **common[self.profile], "device": device,
                "num_classes": len(self.classes), "seed": self.args.seed, "workers": min(
                    max(0, cpu_count - 1), common["workers"], 4),
                "cpu_threads": min(cpu_count, 8), "optimizer": detector.get("optimizer", "SGD"),
                "warmup_images": 2, "data_yaml": str(self.prepared / "dataset.yaml")}

    def smoke(self):
        if self.profile != "smoke":
            raise ValueError("Use --profile smoke for the two-epoch smoke stage")
        self.fit()

    def train(self):
        if self.profile == "smoke":
            raise ValueError("Use the smoke stage for a smoke profile")
        self.fit()

    def fit(self):
        if self.profile == "full" and not self.args.approve_full:
            raise ValueError("Full training requires explicit --approve-full")
        if self.args.scratch and self.profile != "smoke":
            raise ValueError("Scratch initialization is intended only for smoke tests")
        prepared_signature = self.verify(self.prepared)
        settings = self.settings()
        initial = self.initial
        self.inputs["initial_sha256"] = checksum(initial) if initial else None
        self.inputs["backend_versions"] = dependencies(settings["family"])
        if settings["family"] == "fasterrcnn":
            evaluator()
        signature = digest([self.signature, self.inputs, settings])
        if stage_ready(self.training, signature):
            self.outputs.append(str(self.training))
            return
        work = self.model_root / "work"
        work.mkdir(parents=True, exist_ok=True)
        with training_lock(work):
            guard = work / "plan.json"
            plan = {"signature": signature, "prepared_sha256": prepared_signature, "settings": settings}
            if guard.exists():
                if read_json(guard) != plan or not self.args.resume:
                    raise ValueError("Training work already exists. Resume with matching inputs or choose a new version.")
            else:
                write_json(guard, plan)
            completed = work / "finished.json"
            if completed.is_file():
                result = read_json(completed)
            else:
                best, last, history = train(settings, read_json(self.prepared / "items.json"), self.classes,
                                            work, initial, self.args.resume)
                result = {"best": str(best), "last": str(last), "history": history,
                          "best_sha256": checksum(best), "last_sha256": checksum(last)}
                write_json(completed, result)
            assert_file(Path(result["best"]), result["best_sha256"])
            assert_file(Path(result["last"]), result["last_sha256"])

            def save(temp):
                for name in ("best", "last"):
                    shutil.copyfile(result[name], temp / f"{name}.pt")
                shutil.copyfile(self.prepared / "composition.json", temp / "composition.json")
                write_json(temp / "history.json", result["history"])
                write_json(temp / "training.json", {"settings": settings, "prepared_sha256": prepared_signature,
                                                    "checkpoint_sha256": result["best_sha256"],
                                                    "backend_versions": self.inputs["backend_versions"]})

            self.publish(self.training, signature, save)

    def evaluate(self):
        from .reporting import evaluate_run
        prepared_signature = self.verify(self.prepared)
        self.verify(self.training)
        training = read_json(self.training / "training.json")
        if training["prepared_sha256"] != prepared_signature:
            raise ValueError("Checkpoint belongs to a different prepared split")
        evaluator()
        settings = self.settings(with_training=False)
        checkpoint = self.training / "best.pt"
        data = read_json(self.prepared / "items.json")
        supplemental = None
        kind = "test" if self.args.final_test else "validation"
        if self.args.stress:
            source = self.dataset_settings.get("stress")
            if not source:
                raise ValueError("Synthetic diagnostic blocked: configure a separately reserved approved scene export")
            path = resolve_repo_path(source if isinstance(source, str) else source["path"])
            stress = approved_scenes(self.args.dataset, self.scene["datasets"][self.args.dataset], path,
                                     self.lookup(stress=True), self.cfg.get("fixture_mode", False))
            validate_stress(data["train"], stress, self.cfg["sampling"]["near_duplicate_distance"])
            supplemental = [{**row, "split": "diagnostic", "prepared_image": row["image"]} for row in stress]
            self.inputs["reserved_stress"] = digest(supplemental)
            kind = "stress"
        if self.args.cross_map:
            supplemental = self.cross_inventory(data)
            settings["cross_annotation"] = self.inputs["target_annotation"]
            settings["harmonization"] = read_json(self.args.cross_map)
            kind = "cross"
        self.inputs["evaluation_device"] = settings["device"]
        sig = digest([self.signature, self.inputs, kind])
        target = self.model_root / f"evaluate_{kind}"

        def save(temp):
            import torch
            torch.set_num_threads(settings["cpu_threads"])
            model = load_prediction_model(settings, checkpoint)
            evaluate_run(temp, data, supplemental, settings, self.classes, checkpoint, kind,
                         lambda rows: infer(settings["family"], model, rows, settings),
                         read_json(self.prepared / "composition.json"), self.dataset_settings["annotation"])

        self.publish(target, sig, save)

    def cross_inventory(self, data):
        mapping = read_json(self.args.cross_map)
        dataset = mapping["target_dataset"]
        if dataset == self.args.dataset or not mapping.get("reviewer") or not mapping.get("annotation_review"):
            raise ValueError("Cross evaluation requires separate dataset and reviewed annotation harmonization")
        native = self.scene["datasets"][dataset]["classes"]
        current = {name: key for key, name in self.classes.items()}
        allowed = {(name, name) for name in set(self.classes.values()) & set(native.values())}
        pairs = [(a, b) for a, b in mapping["classes"].items()]
        if not pairs or not set(pairs) <= allowed:
            raise ValueError("Cross evaluation only supports reviewed, identical native category names")
        by_target = {key: current[mapping["classes"][name]] for key, name in native.items() if name in mapping["classes"]}
        rows = [row for row in self.actual(dataset) if row["split"] == "test"]
        validate_shift(data["train"], rows, self.cfg["sampling"]["near_duplicate_distance"])
        selected = [{**row, "boxes": [[by_target[box[0]], *box[1:]] for box in row["boxes"]],
                     "prepared_image": row["image"]} for row in rows
                    if all(box[0] in by_target for box in row["boxes"])]
        if not any(row["boxes"] for row in selected):
            raise ValueError("Cross evaluation has no reviewed shared-class positive inventory")
        self.inputs["mapping_sha256"] = checksum(self.args.cross_map)
        self.inputs["target_inventory"] = digest(selected)
        self.inputs["target_annotation"] = self.cfg["datasets"][dataset]["annotation"]
        return selected

    def compare(self):
        from .reporting import comparison
        result = comparison(self.root, list(self.cfg["experiments"]), list(self.cfg["detectors"]),
                            self.args.dataset, self.profile, self.args.seed)
        write_json(self.event_dir / "comparison.json", result)
        self.outputs.append(str(self.event_dir / "comparison.json"))
        for row in result["runs"]:
            if row["status"] != "not_run":
                print(json.dumps(row))

    def report(self):
        from .reporting import comparison, plots
        result = comparison(self.root, list(self.cfg["experiments"]), list(self.cfg["detectors"]),
                            self.args.dataset, self.profile, self.args.seed)
        signature = digest([self.signature, result])
        target = self.root / "reports" / f"{self.args.dataset}_{self.profile}_{self.args.seed}_{signature[:12]}"
        self.publish(target, signature, lambda temp: plots(temp, result))

    def status(self):
        recent = sorted((self.root / "logs").glob("*/event.json"), key=lambda p: p.stat().st_mtime_ns)
        print(json.dumps({"dataset": self.args.dataset, "run": str(self.model_root),
                          "prepared": (self.prepared / "_complete.json").exists(),
                          "trained": (self.training / "_complete.json").exists(),
                          "evaluations": sorted(path.parent.name for path in self.model_root.glob("evaluate_*/_complete.json")),
                          "recent": [read_json(p) for p in recent[-8:]]}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/detector_experiments.yaml")
    parser.add_argument("--output", help="Use a separate versioned detector output directory")
    parser.add_argument("--dataset", default="serengeti")
    parser.add_argument("--experiment", default="A", help="One explicit experiment ID per invocation")
    parser.add_argument("--detector", default="yolov8m", help="One detector adapter per invocation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", choices=("smoke", "pilot", "full"))
    parser.add_argument("--device", help="cpu, cuda, or cuda:N")
    parser.add_argument("--approve-full", action="store_true", help="Explicitly launch configured full training")
    parser.add_argument("--allow-busy-gpu", action="store_true", help="Authorize use of an occupied or partially visible GPU")
    parser.add_argument("--scratch", action="store_true", help="Smoke-only initialization without pretrained weights")
    parser.add_argument("--resume", action="store_true", help="Continue a matching interrupted training workspace")
    evaluate_mode = parser.add_mutually_exclusive_group()
    evaluate_mode.add_argument("--final-test", action="store_true", help="Evaluate held-out real test data")
    evaluate_mode.add_argument("--stress", action="store_true", help="Evaluate a reserved synthetic scene export")
    evaluate_mode.add_argument("--cross-map", type=Path, help="Explicitly reviewed cross-dataset class mapping JSON")
    parser.add_argument("stages", nargs="+", choices=STAGES)
    args = parser.parse_args(argv)
    try:
        runner = Runner(args)
        for stage in args.stages:
            code = runner.execute(stage)
            if code:
                return code
    except (OSError, KeyError, ValueError, TypeError, yaml.YAMLError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
