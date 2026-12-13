"""Pinned upstream CycleGAN training and traceable inference."""
from collections import Counter, defaultdict, deque
from itertools import islice
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image

from gan_geometry import Geometry, bottom_crop, images_in, read_boxes, write_boxes
from gan_v2_audit import annotate, sheet
from gan_v2_data import (CLASSES, V1_EPOCHS, build_directory, digest, fingerprint, layout_for, layouts,
                         log, pool_index, read_json, require_cuda, reusable, reviewed_illumination, upstream_dir, write_csv,
                         write_json)
from make_synthetic_dataset import sha256
from prepare_gan_v2 import crop_rules, verify_prepared

STYLES = ("ir", "color")
MODES = ("pilot", "full")
NETWORKS = ("G_A", "G_B", "D_A", "D_B")
SEEDED_SCRIPT = """
import random, runpy, sys
import numpy as np
import torch
seed = int(sys.argv.pop(1))
script = sys.argv.pop(1)
sys.argv[0] = script
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
runpy.run_path(script, run_name='__main__')
"""


def size_for(cfg):
    size = int(cfg["cycle_gan"].get("size", 256))
    if size < 32 or size % 4:
        raise ValueError("CycleGAN size must be a multiple of four and at least 32")
    return size


def cycle_options(size):
    return ["--direction", "AtoB", "--netG", "resnet_9blocks", "--norm", "instance",
            "--preprocess", "resize", "--load_size", str(size), "--crop_size", str(size),
            "--no_flip", "--no_dropout", "--batch_size", "1"]


def upstream_run(cfg, script, args, logfile, seed, *, lock_fd=None, bootstrap=""):
    upstream = upstream_dir(cfg)
    env = os.environ.copy()
    # Use one visible GPU, including when launched from a scheduler environment.
    for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        env.pop(key, None)
    env["PYTHONHASHSEED"] = str(seed)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    code = SEEDED_SCRIPT.replace("runpy.run_path", f"{bootstrap}\nrunpy.run_path", 1) if bootstrap else SEEDED_SCRIPT
    command = [sys.executable, "-u", "-c", code, str(seed), script, *map(str, args)]
    log("cyclegan_start", script=script, transcript=logfile, args=args)
    with logfile.open("a", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=upstream, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                pass_fds=() if lock_fd is None else (lock_fd,))
    if result.returncode:
        with logfile.open(encoding="utf-8", errors="replace") as stream:
            tail = deque(stream, maxlen=20)
        raise RuntimeError(f"{script} failed ({result.returncode}) at {logfile}\n{''.join(tail)}")


def diverse_sample(rows, limit, seed, *, rank_all=False):
    """Round-robin rare classes and locations with deterministic seeded tie-breaking."""
    rows = sorted(rows, key=lambda row: row["image"])
    if not rank_all and limit >= len(rows):
        return rows
    limit = min(limit, len(rows))
    if limit < 1:
        raise ValueError("Pilot limit must be positive")
    rng = random.Random(seed)
    rng.shuffle(rows)
    frequency = Counter(c for row in rows for c in set(row["class_ids"]))
    buckets = defaultdict(lambda: defaultdict(deque))
    for row in rows:
        primary = min(row["class_ids"], key=lambda c: (frequency[c], c))
        buckets[primary][row["location"]].append(row)
    queues = {}
    for cls, sites in sorted(buckets.items(), key=lambda pair: (frequency[pair[0]], pair[0])):
        locations = sorted(sites)
        rng.shuffle(locations)
        queues[cls] = deque(sites[site] for site in locations)
    selected = []
    while len(selected) < limit:
        for sites in queues.values():
            if sites and len(selected) < limit:
                images = sites.popleft()
                selected.append(images.popleft())
                if images:
                    sites.append(images)
    return selected


def checkpoint_complete(root, epoch):
    for network in NETWORKS:
        path = root / f"{epoch}_net_{network}.pth"
        try:
            with ZipFile(path) as archive:
                if not archive.namelist() or archive.testzip() is not None:
                    return False
        except (OSError, BadZipFile):
            return False
    return True


def train(cfg, style="ir", mode="pilot", *, launch=None):
    import fcntl

    options = cfg["cycle_gan"]
    paths = cfg["paths"]
    dataset = paths["dataset"]
    if not (dataset / "_complete.json").is_file():
        raise FileNotFoundError(f"Run prepare with approved rules first: {dataset}")
    manifest = verify_prepared(dataset, required=("day", f"night_{style}")
                               if mode == "pilot" or options.get("balanced_limit") else None)
    pool = pool_index(cfg)
    for row in manifest:
        source = pool.get((row["split"], row["filename"]))
        if (source is None or str(source.image) != row["source_image"] or source.location != row["location"]
                or str(source.label) != row["source_label"]):
            raise ValueError(f"Prepared source is no longer in its train split: {row['source_image']}")
    seed = int(cfg["seed"])
    size = size_for(cfg)
    constant, decay = map(int, options[f"{mode}_epochs"])
    total = constant + decay
    every = int(options.get("save_every", 1))
    workers = int(options.get("workers", 0))
    lr = float(options.get("learning_rate", .0002))
    if min(constant, decay, every) < 1 or total % every or not 0 <= workers <= 2 or not 0 < lr < 1:
        raise ValueError("Invalid CycleGAN schedule, checkpoint frequency, workers, or learning rate")
    by_side = {}
    balanced_limit = options.get("balanced_limit")
    if balanced_limit:
        balanced_limit = min(balanced_limit, *(sum(row["domain"] == domain for row in manifest)
                                               for domain in ("day", f"night_{style}")))
    for side, domain in (("A", "day"), ("B", f"night_{style}")):
        rows = [row for row in manifest if row["domain"] == domain]
        limit = balanced_limit or (int(options.get("pilot_limit", 1000)) if mode == "pilot" else len(rows))
        by_side[side] = diverse_sample(rows, limit, seed, rank_all=bool(balanced_limit))
    log("training_selection", style=style, epochs=total, day=len(by_side["A"]),
        night=len(by_side["B"]), steps_per_epoch=max(map(len, by_side.values())))
    name = f"v2_{style}_{mode}"
    run = paths["results"] / "runs" / name
    data = run / "data"
    checkpoints = run / "checkpoints"
    model = checkpoints / name
    initial = {}
    if epoch := options.get("v1_init_epoch"):
        source_root = paths["v1_checkpoints"]
        if not checkpoint_complete(source_root, epoch):
            raise ValueError(f"V1 initialization needs all four intact epoch-{epoch} network files")
        initial = {network: source_root / f"{epoch}_net_{network}.pth" for network in NETWORKS}
    require_cuda()
    upstream_dir(cfg)
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Run already active: {run}") from exc
        assets = [dataset / row["image"] for rows in by_side.values() for row in rows]
        plan = dict(commit=options["commit"], seed=seed, size=size, constant_epochs=constant,
                    decay_epochs=decay, save_every=every, workers=workers, learning_rate=lr,
                    dataset=str(dataset), style=style, mode=mode)
        if provenance := options.get("screened_provenance"):
            plan.update(cohort="automatically_screened", screened_provenance=provenance)
        if controls := options.get("v3_controls"):
            plan["v3_controls"] = controls
        if initial:
            plan["v1_initialization"] = {key: {"path": str(path), "sha256": sha256(path)} for key, path in initial.items()}
        signature = digest([2, plan, by_side, fingerprint(assets)])
        if not reusable(data, signature):
            if model.exists():
                raise FileExistsError(f"Existing checkpoints without matching staged data: {model}")
            with build_directory(data, signature) as stage:
                for side, rows in by_side.items():
                    folder = stage / f"train{side}"
                    folder.mkdir()
                    for row in rows:
                        source = dataset / row["image"]
                        (folder / source.name).symlink_to(source)
                write_json(stage / "selection.json", by_side)
                write_json(stage / "plan.json", plan)
        for side, rows in by_side.items():
            if {p.resolve() for p in images_in(data / f"train{side}")} != {
                    dataset / row["image"] for row in rows}:
                raise ValueError(f"Unexpected staged training inputs in train{side}")
        previous = next((epoch for epoch in range(total, 0, -every)
                         if checkpoint_complete(model, epoch)), 0)
        if previous == total:
            log("training_complete", run=run, epoch=total, reused=True)
            return
        if options.get("screened_provenance") and model.is_dir():
            # Upstream rewrites these filenames. Preserve interrupted checkpoint writes and the
            # previous latest alias while continuing from a complete numbered checkpoint.
            partial = [path for path in model.glob("*_net_*.pth")
                       if (prefix := path.name.split("_", 1)[0]) == "latest"
                       or prefix.isdigit() and int(prefix) > previous]
            if partial:
                archive = run / "interrupted-checkpoints" / uuid4().hex
                archive.mkdir(parents=True)
                for path in partial:
                    path.rename(archive / path.name)
        args = [*cycle_options(size), "--model", "cycle_gan", "--dataset_mode", "unaligned",
                "--dataroot", data, "--netD", "basic", "--n_epochs", constant,
                "--n_epochs_decay", decay, "--num_threads", workers, "--save_epoch_freq", every,
                "--save_latest_freq", 1000, "--lr", lr, "--lr_policy", "linear", "--gan_mode", "lsgan",
                "--checkpoints_dir", checkpoints, "--name", name, "--no_html"]
        if previous:
            args.extend(("--continue_train", "--epoch", previous, "--epoch_count", previous+1))
        elif initial:
            model.mkdir(parents=True, exist_ok=True)
            for key, source in initial.items():
                target = model / f"v1init_net_{key}.pth"
                if not target.exists():
                    with source.open("rb") as original, target.open("xb") as copied:
                        shutil.copyfileobj(original, copied)
                if sha256(target) != plan["v1_initialization"][key]["sha256"]:
                    raise ValueError(f"V1 initialization staging failed: {target}")
            args.extend(("--continue_train", "--epoch", "v1init", "--epoch_count", 1))
        (launch or upstream_run)(cfg, "train.py", args, run / "training.log", seed+previous, lock_fd=lock.fileno())
        if not checkpoint_complete(model, total):
            raise RuntimeError(f"Final checkpoint set is missing or damaged: {model}, epoch {total}")
        log("training_complete", run=run, epoch=total, resumed_from=previous)


def ranked_validation(cfg, pool):
    rows = [entry for entry in pool.values() if entry.pool == "val_day"]
    if cfg.get("verified_review_only"):
        review = reviewed_illumination(cfg, pool)
        rows = [entry for entry in rows if review.get(entry.key) == "day"]
    rows = list(eligible_layouts(cfg, pool, rows))
    rows = rank_validation_locations(cfg, rows)
    limit = int(cfg["cycle_gan"].get("validation_limit", 0))
    if limit < 0 or not rows:
        raise ValueError("Validation needs val_day images and a nonnegative limit")
    return rows[:limit] if limit else rows


def rank_validation_locations(cfg, rows):
    rows = list(rows)
    rng = random.Random(cfg["seed"])
    rng.shuffle(rows)
    if not cfg.get("balanced_validation"):
        return rows
    sites = defaultdict(deque)
    for entry in rows:
        sites[entry.location].append(entry)
    active = deque(sites.values())
    ranked = []
    while active:
        queue = active.popleft()
        ranked.append(queue.popleft())
        if queue:
            active.append(queue)
    return ranked


def eligible_layouts(cfg, pool, rows):
    if not cfg["cycle_gan"].get("reviewed_validation_layouts_only"):
        yield from rows
        return
    assigned = layouts(cfg, pool)
    rules = crop_rules(cfg["paths"]["crop_rules"])
    for entry in rows:
        with Image.open(entry.image) as image:
            if layout_for(entry, image.size, assigned) in rules:
                yield entry


def source_rows(cfg, entries, size, assigned):
    rules = crop_rules(cfg["paths"]["crop_rules"]) if assigned is not None else {}
    for entry in entries:
        with Image.open(entry.image) as image:
            dimensions = image.size
        layout = layout_for(entry, dimensions, assigned or {})
        if assigned is not None and layout not in rules:
            raise ValueError(f"No approved crop for {entry.pool} layout {layout}: {entry.image}")
        geometry = bottom_crop(dimensions, rules.get(layout, 0), size)
        yield dict(split=entry.pool, source_image=str(entry.image), source_label=str(entry.label),
                   filename=entry.image.name, layout=layout, location=entry.location,
                   geometry=geometry.as_dict())


def photometry(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))
        saturation = np.asarray(image.convert("HSV"))[:, :, 1]
        return dict(brightness=float(gray.mean()), contrast=float(gray.std()),
                    saturation=float(saturation.mean()))


def infer(cfg, rows, size, checkpoint, output):
    """Run upstream single-direction test and publish separated real and fake PNGs."""
    if not rows:
        raise ValueError("No inference images selected")
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise FileNotFoundError(f"Missing or empty generator checkpoint: {checkpoint}")
    epoch = checkpoint.name.split("_", 1)[0]
    limit = int(cfg["cycle_gan"].get("sheet_limit", 24))
    if limit < 1:
        raise ValueError("sheet_limit must be positive")
    assets = [Path(row[k]) for row in rows for k in ("source_image", "source_label")]
    assets.extend(Path(row["prepared_image"]) for row in rows if "prepared_image" in row)
    training = all(row["split"] == "train_day" for row in rows)
    signature = digest([3 if training else 2, cfg["cycle_gan"]["commit"], cfg["seed"], size, limit, rows,
                        fingerprint([checkpoint, *assets])])
    if reusable(output, signature):
        return read_json(output / "manifest.json")
    require_cuda()
    with build_directory(output, signature) as stage:
        work = stage / "work"
        inputs = work / "inputs"
        model = work / "checkpoints" / "generator"
        model.mkdir(parents=True)
        inputs.mkdir()
        (model / checkpoint.name).symlink_to(checkpoint)
        manifest = []
        for i, row in enumerate(rows, 1):
            geometry = Geometry(**row["geometry"])
            source = Path(row["source_image"])
            stem = f"{i:05d}_{source.stem[:85]}"
            label_rel = f"labels/{stem}.txt"
            with Image.open(source) as decoded:
                if tuple(geometry.original) != decoded.size:
                    raise ValueError(f"Original source geometry changed: {source}")
                if row.get("prepared_image"):
                    (inputs / f"{stem}.png").symlink_to(row["prepared_image"])
                elif (tuple(geometry.crop) == (0, 0, *decoded.size)
                        and source.suffix.lower() in {".jpg", ".jpeg", ".png"}):
                    (inputs / f"{stem}{source.suffix.lower()}").symlink_to(source)
                else:
                    decoded.convert("RGB").crop(tuple(geometry.crop)).save(inputs / f"{stem}.png")
            boxes = read_boxes(Path(row["source_label"]), len(CLASSES))
            clipped = [pair[0] for box in boxes if (pair := geometry.box(box))[0] is not None]
            write_boxes(stage / label_rel, clipped)
            manifest.append(dict(**row, generated_name=f"{stem}_fake.png", input_label=label_rel,
                                 input_image=f"real/{stem}_real.png", output_size=[size, size]))
        args = [*cycle_options(size), "--model", "test", "--model_suffix", "_A", "--dataroot", inputs,
                "--name", "generator", "--phase", "inference", "--checkpoints_dir", work / "checkpoints",
                "--results_dir", work / "results", "--num_test", len(rows), "--epoch", epoch,
                "--aspect_ratio", 1, "--eval"]
        # Persistent transcript survives an interrupted or failed inference.
        transcript = output.parent / f"{output.name}.{stage.parent.name}.log"
        upstream_run(cfg, "test.py", args, transcript, int(cfg["seed"]))
        produced = work / "results" / "generator" / f"inference_{epoch}" / "images"
        wanted = {row["generated_name"] for row in manifest}
        wanted.update(Path(row["input_image"]).name for row in manifest)
        if {path.name for path in images_in(produced)} != wanted:
            raise ValueError(f"Unexpected upstream output names/count at {produced}")
        (stage / "fake").mkdir()
        (stage / "real").mkdir()
        statistics = []
        reviews = []
        for row in manifest:
            filename = row["generated_name"]
            real = stage / row["input_image"]
            fake = stage / "fake" / filename
            shutil.move(produced / filename, fake)
            shutil.move(produced / real.name, real)
            for kind, path in (("original_preprocessed", real), ("translated", fake)):
                with Image.open(path) as image:
                    if image.size != (size, size):
                        raise ValueError(f"Incorrect upstream output dimensions: {path}")
                    image.verify()
                statistics.append(dict(filename=row["filename"], generated_name=filename,
                                       kind=kind, **photometry(path)))
            image_hash = sha256(fake)
            review = dict(generated_name=filename, sha256=image_hash, decision="", reviewer="")
            if training:
                row.update(sha256=image_hash, source_sha256=sha256(Path(row["source_image"])),
                           source_label_sha256=sha256(Path(row["source_label"])), label_sha256=sha256(stage / row["input_label"]))
                row["review_token"] = digest(row)
                review["review_token"] = row["review_token"]
            reviews.append(review)
        write_csv(stage / "photometry.csv", statistics,
                  ["filename", "generated_name", "kind", "brightness", "saturation", "contrast"])
        fields = ["generated_name", "sha256", "decision", "reviewer"] + (["review_token"] if training else [])
        if training and any(row.get("cohort") == "automatically_screened" for row in manifest):
            fields.extend(("animal_preserved", "boxes_align", "annotations_complete", "animal_identity_verified"))
        write_csv(stage / "preservation_review_template.csv", reviews, fields)
        write_json(stage / "manifest.json", manifest)
        write_json(stage / "inference.json", {"checkpoint": str(checkpoint), "sha256": sha256(checkpoint),
                   "epoch": epoch, "commit": cfg["cycle_gan"]["commit"], "size": size, "options": args})
        sheet(stage / "contact.png", review_rows(stage, islice(manifest, limit)), 3)
        shutil.rmtree(work)
    log("inference_complete", output=output, epoch=epoch, images=len(rows))
    return manifest


def review_rows(root, rows):
    for row in rows:
        with Image.open(root / row["input_image"]) as im:
            original = im.convert("RGB")
        with Image.open(root / "fake" / row["generated_name"]) as im:
            fake = im.convert("RGB")
        boxes = read_boxes(root / row["input_label"], len(CLASSES))
        yield [(row["filename"], annotate(original, boxes)), ("Actual translation", fake),
               ("Expected box alignment", annotate(fake, boxes))]


def compare(cfg):
    paths = cfg["paths"]
    pool = pool_index(cfg)
    rows = list(source_rows(cfg, ranked_validation(cfg, pool), 256, None))
    root = paths["results"] / "compare_v1"
    for epoch in V1_EPOCHS:
        infer(cfg, rows, 256, paths["v1_checkpoints"] / f"{epoch}_net_G_A.pth", root / str(epoch))

    def comparisons():
        manifest = read_json(root / str(V1_EPOCHS[0]) / "manifest.json")
        for row in islice(manifest, int(cfg["cycle_gan"].get("sheet_limit", 24))):
            with Image.open(root / str(V1_EPOCHS[0]) / row["input_image"]) as image:
                cells = [(row["filename"], image.convert("RGB"))]
            for epoch in V1_EPOCHS:
                with Image.open(root / str(epoch) / "fake" / row["generated_name"]) as image:
                    cells.append((f"Epoch {epoch}", image.convert("RGB")))
            yield cells

    sheet(root / "comparison.png", comparisons(), 6, tile=(225, 180))
    log("comparison_complete", output=root, epochs=V1_EPOCHS, images=len(rows))


def v2_inference(cfg, style, mode, epoch, training=False):
    paths = cfg["paths"]
    pool = pool_index(cfg)
    assigned = layouts(cfg, pool)
    name = f"v2_{style}_{mode}"
    run = paths["results"] / "runs" / name
    checkpoint = run / "checkpoints" / name / f"{epoch}_net_G_A.pth"
    plan = read_json(run / "data" / "plan.json")
    size = plan["size"]
    if plan["commit"] != cfg["cycle_gan"]["commit"]:
        raise ValueError(f"Configured CycleGAN commit differs from the training plan: {run}")
    if training:
        if plan.get("cohort") == "automatically_screened":
            raise ValueError("Use the distinct screening translation review workflow for this cohort")
        manifest = verify_prepared(paths["dataset"], required=("day", f"night_{style}"))
        entries = []
        for row in manifest:
            if row["domain"] == "day":
                entry = pool[(row["split"], row["filename"])]
                if str(entry.image) != row["source_image"]:
                    raise ValueError(f"Prepared source changed: {row['source_image']}")
                entries.append(entry)
    else:
        entries = ranked_validation(cfg, pool)
    rows = list(source_rows(cfg, entries, size, assigned))
    if training:
        if plan["dataset"] != str(paths["dataset"]):
            raise ValueError(f"Configured dataset differs from the training plan: {run}")
        expected = {row["source_image"]: row for row in manifest}
        for row in rows:
            prepared = expected[row["source_image"]]
            geometry = Geometry(**row["geometry"])
            if tuple(geometry.crop) != tuple(prepared["geometry"]["crop"]):
                raise ValueError("Approved crop rules changed after the training dataset was built")
            original_boxes = read_boxes(row["source_label"], len(CLASSES))
            projected = [geometry.box(box)[0] for box in original_boxes]
            prepared_boxes = read_boxes(paths["dataset"] / prepared["label"], len(CLASSES))
            if (len(projected) != len(prepared_boxes) or any(
                    box is None or any(abs(a-b) > 1e-9 for a, b in zip(box, saved))
                    for box, saved in zip(projected, prepared_boxes))):
                raise ValueError(f"Source labels changed since preparation: {row['source_label']}")
            row["prepared_image"] = str(paths["dataset"] / prepared["image"])
    stage = "train_translations" if training else "validation"
    infer(cfg, rows, size, checkpoint, paths["results"] / stage / name / str(epoch))
