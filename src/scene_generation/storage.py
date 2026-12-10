"""Configuration and immutable scene-run artifacts."""
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import yaml

from ..common import resolve_repo_path


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
        raise ValueError(f"Invalid artifact ID: {value!r}")
    return value


def load_config(path):
    path = resolve_repo_path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["output"] = resolve_repo_path(cfg["output"])
    active = {cfg["animal_dataset"], cfg["background_dataset"]}
    if len(active) > 1 and cfg["allow_cross_dataset_backgrounds"] is not True:
        raise ValueError("Cross-dataset backgrounds require explicit configuration approval")
    for name, spec in cfg["datasets"].items():
        safe_id(name)
        for key in ("root", "split_manifest", "illumination_dir", "manifest"):
            if spec.get(key):
                spec[key] = resolve_repo_path(spec[key])
                out = cfg["output"]
                source = spec[key]
                if source == out or source in out.parents or out in source.parents:
                    raise ValueError(f"Output overlaps dataset source: {source}")
        classes = spec["classes"]
        if sorted(classes) != list(range(len(classes))) or len(set(classes.values())) != len(classes):
            raise ValueError(f"{name} needs explicit unique names and contiguous YOLO IDs")
        if not spec.get("provenance"):
            raise ValueError(f"{name} requires annotation provenance")
        if name in active and spec["adapter"] == "iwildcam" and not spec.get("manifest"):
            raise ValueError("iWildCam needs a normalized manifest after schema and split inspection")
    if not active <= cfg["datasets"].keys():
        raise ValueError("Unknown animal/background dataset")
    layout = cfg["layout"]
    if not 1 <= layout["max_animals"] <= 5 or not 0 <= layout["negatives"] < layout["count"]:
        raise ValueError("Invalid scene count, negative count or max animal count")
    if not 0 < layout["min_visible"] <= 1 or not 0 <= layout["max_pair_overlap"] < 1:
        raise ValueError("Invalid occlusion constraints")
    if not set(layout["styles"]) <= {"ir", "rgb"} or not layout["styles"]:
        raise ValueError("Layouts require an IR or RGB nighttime style")
    if min(layout["attempts"], layout["max_side"], layout["min_visible_pixels"],
           cfg["selection"]["per_class"], cfg["selection"]["backgrounds"],
           cfg["review"]["thumbnail_size"], cfg["review"]["page_size"]) < 1:
        raise ValueError("Selection, image, retry and review limits must be positive")
    low, high = layout["scale"]
    if not 0 < low <= high:
        raise ValueError("Invalid asset scale range")
    cfg["config_sha256"] = checksum(path)
    return cfg


def initialize_run(root):
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "_scene_run.json"
    if not marker.exists():
        if any(root.iterdir()) and not marker.exists():
            raise FileExistsError(f"Output is already occupied by another run: {root}")
        try:
            with marker.open("x", encoding="utf-8") as stream:
                json.dump({"pipeline": "scene_generation", "schema": 1}, stream)
        except FileExistsError:
            pass
    if read_json(marker) != {"pipeline": "scene_generation", "schema": 1}:
        raise ValueError(f"Unrecognized scene output: {root}")


def csv_rows(path, fields):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed CSV row at {path}:{reader.line_num}")
            yield {key: value.strip() for key, value in row.items()}


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def assert_file(path, expected):
    if checksum(path) != expected:
        raise ValueError(f"Checksum changed: {path}")


def verified_files(directory, manifest):
    for filename, expected in manifest.items():
        assert_file(directory / filename, expected)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def stage_ready(path, signature):
    if not path.exists():
        return False
    marker = read_json(path / "_complete.json")
    if marker["signature"] != signature:
        raise ValueError(f"Inputs changed for {path}. Use a new output version.")
    verified_files(path, marker["files"])
    return True


@contextmanager
def publish(path, signature, recipe=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as temporary:
        stage = Path(temporary) / "output"
        stage.mkdir()
        yield stage
        files = {p.relative_to(stage).as_posix(): checksum(p)
                 for p in stage.rglob("*") if p.is_file()}
        write_json(stage / "_complete.json", {"signature": signature, "files": files, "recipe": recipe})
        if path.exists():
            raise FileExistsError(path)
        stage.rename(path)


def stage_input(path):
    marker = path / "_complete.json"
    if not marker.is_file():
        raise ValueError(f"Required stage is incomplete: {path}")
    verified_files(path, read_json(marker)["files"])
    return checksum(marker)
