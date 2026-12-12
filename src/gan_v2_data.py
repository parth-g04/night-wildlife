"""Configuration, validated pool metadata, and reproducible V2 artifacts."""
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

from PIL import Image
import yaml

from common import ROOT, resolve_repo_path
from gan_geometry import images_in, read_boxes, unique_stems

CLASSES = ("antelope", "big_cat", "elephant", "hyena", "jackal")
DOMAINS = {"day": "train_day", "night_ir": "train_night", "night_color": "train_night",
           "review_day": "train_day", "review_night": "train_night"}
V1_EPOCHS = (10, 20, 30, 40, 50)


def log(event, **fields):
    print(json.dumps({"event": event, **fields}, default=str, sort_keys=True), flush=True)


def load_v2(config):
    cfg = yaml.safe_load(resolve_repo_path(config).read_text(encoding="utf-8"))
    cfg["paths"] = {key: resolve_repo_path(value) for key, value in cfg["paths"].items()}
    class_doc = yaml.safe_load(resolve_repo_path(cfg["classes_file"]).read_text(encoding="utf-8"))
    classes = tuple(sorted(class_doc))
    if classes != CLASSES or not all(isinstance(v, list) and v for v in class_doc.values()):
        raise ValueError(f"Expected YOLO class IDs {dict(enumerate(CLASSES))}, got {classes}")
    paths = cfg["paths"]
    for key in ("dataset", "results"):
        target = paths[key]
        for other, source in paths.items():
            if other != key and (target == source or target in source.parents or source in target.parents):
                raise ValueError(f"Output {key}={target} overlaps {other}={source}")
    return cfg


def read_csv(path, required):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(required) <= set(reader.fieldnames or ()):
            raise ValueError(f"{path} needs columns: {', '.join(required)}")
        yield from reader


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, newline="", encoding="utf-8",
                                     delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, columns)
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8",
                                     delete=False) as stream:
        json.dump(data, stream, indent=2, sort_keys=True, default=str)
        temporary = Path(stream.name)
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(paths):
    return [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(set(paths))]


def digest(value):
    return hashlib.sha256(json.dumps(value, default=str, sort_keys=True).encode()).hexdigest()


def reusable(output, signature):
    if not output.exists():
        return False
    marker = output / "_complete.json"
    if not marker.is_file() or read_json(marker).get("signature") != signature:
        raise FileExistsError(f"Existing output has different or incomplete inputs: {output}. Use a new output path.")
    log("reuse", output=output)
    return True


@contextmanager
def build_directory(output, signature):
    """Publish completed immutable outputs on the same filesystem."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        stage = Path(temporary) / "output"
        stage.mkdir()
        yield stage
        write_json(stage / "_complete.json", {"signature": signature})
        if output.exists():
            raise FileExistsError(f"Output appeared during publication: {output}")
        stage.rename(output)


@dataclass(frozen=True)
class PoolImage:
    pool: str
    image: Path
    label: Path
    location: str

    @property
    def key(self):
        return self.pool, self.image.name


def pool_index(cfg, *, allow_missing_train_day_labels=False):
    paths = cfg["paths"]
    subset = {}
    locations = defaultdict(set)
    for row in read_csv(paths["subset"], ("file_name", "split", "period", "location")):
        split = row["split"]
        location = row["location"].strip()
        if split not in {"train", "val", "test"} or not location:
            raise ValueError(f"Invalid subset split/location: {row}")
        locations[location].add(split)
        stem = Path(row["file_name"].replace("\\", "/")).stem.casefold()
        if stem in subset:
            raise ValueError(f"Duplicate processed stem in subset: {stem}")
        subset[stem] = (f"{split}_{row['period']}", location)
    overlaps = [site for site, splits in locations.items() if len(splits) > 1]
    if overlaps:
        raise ValueError(f"Locations cross train/validation/test: {overlaps[:10]}")

    pool = paths["pool"]
    if not pool.is_dir():
        raise FileNotFoundError(f"Processed pool missing: {pool}")
    expected = cfg.get("expected_pool_counts", {})
    folders = set(expected) | {"train_day", "train_night", "val_day", "val_night"}
    folders.update(p.name for p in pool.iterdir() if p.is_dir() and
                   p.name in {f"{s}_{t}" for s in ("train", "val", "test") for t in ("day", "night", "dusk")})
    ran = {}
    stems = set()
    for name in sorted(folders):
        directory = pool / name
        images = images_in(directory / "images")
        labels_dir = directory / "labels"
        labels = unique_stems(p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
        image_index = unique_stems(images)
        if image_index.keys() != labels.keys():
            missing = sorted(image_index.keys() - labels.keys())
            orphan = sorted(labels.keys() - image_index.keys())
            if orphan or name != "train_day" or not allow_missing_train_day_labels:
                raise ValueError(f"{name}: missing labels {missing[:10]}, orphan labels {orphan[:10]}")
        if name in expected and len(images) != expected[name]:
            raise ValueError(f"{name}: expected {expected[name]} images, found {len(images)}")
        for stem, path in image_index.items():
            source_pool, location = subset.get(stem, (None, None))
            if name == "train_simnight":
                if source_pool != "train_day":
                    raise ValueError(f"Simulated image has no train_day source: {path}")
            elif source_pool != name or stem in stems:
                raise ValueError(f"Missing, misassigned, or duplicate pool source: {path}")
            else:
                stems.add(stem)
            label = labels.get(stem, labels_dir / f"{path.stem}.txt")
            for asset in (path, label):
                if not asset.resolve().is_relative_to(directory.resolve()):
                    raise ValueError(f"Pool asset resolves outside its split: {asset}")
            ran[(name, path.name)] = PoolImage(name, path, label, location)
    return ran


def candidate_index(cfg, pool):
    result = {}
    for domain, split in DOMAINS.items():
        path = cfg["paths"]["candidates"] / f"{domain}.csv"
        count = 0
        for row in read_csv(path, ("filename", "split")):
            key = split, row["filename"]
            if row["split"] != split or key not in pool or key in result:
                raise ValueError(f"{path}: unknown, misassigned, or duplicate candidate {row}")
            result[key] = domain
            count += 1
        expected = cfg.get("expected_candidate_counts", {}).get(domain, count)
        if count != expected:
            raise ValueError(f"{path}: expected {expected} candidates, found {count}")
    training = {key for key in pool if key[0] in {"train_day", "train_night"}}
    if result.keys() != training:
        raise ValueError(f"Candidate CSVs must partition train_day and train_night; missing {len(training - result.keys())}")
    return result


def reviewed_illumination(cfg, pool):
    path = cfg["paths"].get("illumination_review")
    if path is None:
        raise FileNotFoundError("Configure paths.illumination_review with reviewed image decisions")
    review = {}
    for row in read_csv(path, ("split", "filename", "domain", "reviewer", "annotations_complete")):
        key = row["split"], row["filename"]
        domain = row["domain"]
        allowed = {"day", "exclude"} if key[0] in {"train_day", "val_day"} else {"night_ir", "night_color", "exclude"}
        if (key not in pool or key in review or key[0] not in {"train_day", "train_night", "val_day", "val_night"}
                or domain not in allowed or not row["reviewer"].strip()):
            raise ValueError(f"{path}: invalid or duplicate illumination decision {row}")
        strict = cfg.get("verified_review_only", False)
        if (strict or key[0].startswith("train_")) and domain != "exclude" and row["annotations_complete"] != "yes":
            raise ValueError(f"Confirm target annotation completeness for approved image {key}")
        if strict and domain != "exclude":
            entry = pool[key]
            for column, asset in (("image_sha256", entry.image), ("label_sha256", entry.label)):
                with asset.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if row.get(column) != actual:
                    raise ValueError(f"Verified review asset changed: {asset}")
        review[key] = domain
    return review


def layouts(cfg, pool):
    path = cfg["paths"].get("camera_layouts")
    result = {}
    if path and path.is_file():
        for row in read_csv(path, ("split", "filename", "layout")):
            key = row["split"], row["filename"]
            if key not in pool or key in result or not row["layout"].strip():
                raise ValueError(f"{path}: invalid or duplicate camera layout {row}")
            result[key] = row["layout"].strip()
    return result


def layout_for(entry, dimensions, assigned):
    w, h = dimensions
    return assigned.get(entry.key, f"{entry.location}:{w}x{h}")


def upstream_dir(cfg):
    path = cfg["paths"]["upstream"]
    for script in ("train.py", "test.py"):
        if not (path / script).is_file():
            raise FileNotFoundError(f"Pinned CycleGAN checkout missing: {path / script}")
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if head != cfg["cycle_gan"]["commit"]:
        raise ValueError(f"CycleGAN commit is {head}, expected {cfg['cycle_gan']['commit']}")
    if subprocess.check_output(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                               text=True).strip():
        raise ValueError(f"CycleGAN has local tracked changes: {path}")
    return path


def require_cuda():
    if platform.system() != "Linux":
        raise RuntimeError("Run CUDA stages on the Linux DGX environment")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("This stage requires CUDA on the DGX")
    torch.empty(1, device="cuda:0").add_(1).item()
    return {"torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "vram_gib": torch.cuda.get_device_properties(0).total_memory / 2**30}


def ram_gib():
    if Path("/proc/meminfo").is_file():
        info = Path("/proc/meminfo").read_text().splitlines()
        return int(next(line.split()[1] for line in info if line.startswith("MemTotal:"))) / 2**20
    if os.name == "nt":
        import ctypes
        kib = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kib)):
            return kib.value / 2**20
    raise RuntimeError("Unable to measure system RAM")


def preflight(cfg, local=False):
    pool = pool_index(cfg)
    candidates = candidate_index(cfg, pool)
    empty = defaultdict(int)
    for entry in pool.values():
        with Image.open(entry.image) as image:
            image.load()
        empty[entry.pool] += not read_boxes(entry.label, len(CLASSES))
    info = {"python": platform.python_version(), "pillow": version("Pillow"), "numpy": version("numpy"),
            "pyyaml": version("PyYAML"), "ram_gib": ram_gib(), "cpu_count": os.cpu_count()}
    if not local:
        info.update(require_cuda())
        upstream_dir(cfg)
        import torchvision
        import ultralytics
        import dominate
        info.update(torchvision=torchvision.__version__, ultralytics=ultralytics.__version__,
                    dominate=version("dominate"))
        if not cfg["paths"]["v1_dataset"].is_dir():
            raise FileNotFoundError(cfg["paths"]["v1_dataset"])
        for side, name in (("A", "train_day"), ("B", "train_night")):
            staged = images_in(cfg["paths"]["v1_dataset"] / f"train{side}")
            expected = {entry.image.resolve() for entry in pool.values() if entry.pool == name}
            if {path.resolve() for path in staged} != expected or len(staged) != len(expected):
                raise ValueError(f"V1 train{side} does not match {name}")
        for epoch in V1_EPOCHS:
            checkpoint = cfg["paths"]["v1_checkpoints"] / f"{epoch}_net_G_A.pth"
            if not checkpoint.is_file() or not checkpoint.stat().st_size:
                raise FileNotFoundError(f"Missing or empty V1 checkpoint: {checkpoint}")
        for package, expected in cfg.get("environment", {}).get("versions", {}).items():
            if info.get(package) != expected:
                raise RuntimeError(f"{package}: expected {expected}, found {info.get(package)}")
    thresholds = cfg.get("environment", {})
    if info["ram_gib"] < thresholds.get("min_ram_gib", 0):
        raise RuntimeError(f"Insufficient system RAM: {info['ram_gib']:.1f} GiB")
    for key in ("dataset", "results"):
        target = cfg["paths"][key]
        ancestor = next(p for p in (target, *target.parents) if p.is_dir())
        free = shutil.disk_usage(ancestor).free / 2**30
        if free < thresholds.get("min_free_gib", 0):
            raise RuntimeError(f"Insufficient storage at {target}: {free:.1f} GiB free")
        info[f"{key}_free_gib"] = free
    log("preflight_complete", environment=info, images_by_pool=Counter(entry.pool for entry in pool.values()),
        candidates_by_domain=Counter(candidates.values()), empty_labels=empty,
        classes=dict(enumerate(CLASSES)), local=local)
