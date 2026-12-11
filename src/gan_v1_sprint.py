"""Resumable training-only V1 translation and checksum-bound review snapshots."""
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
from PIL import Image

from gan_geometry import bottom_crop, images_in, read_boxes, write_boxes
from gan_inference import NightTranslator, open_rgb
from gan_v2_audit import annotate, sheet
from gan_v2_cycle import diverse_sample
from gan_v2_data import (CLASSES, build_directory, digest, log, pool_index, read_json, reusable,
                         upstream_dir, write_json)
from make_synthetic_dataset import sha256


@contextmanager
def generation_lock(root):
    # The DGX releases this advisory lock even when a worker is killed.
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Generation already active: {root}") from exc
        yield


def v1_inventory(cfg):
    paths = cfg["paths"]
    v1_cfg = {**cfg, "expected_pool_counts": {key: value for key, value in
              cfg.get("expected_pool_counts", {}).items() if key != "train_simnight"}}
    expected = {entry.image.name: entry for entry in pool_index(v1_cfg, allow_missing_train_day_labels=True).values()
                if entry.pool == "train_day"}
    links = images_in(paths["v1_dataset"] / "trainA")
    if not links or {link.name for link in links} != expected.keys():
        raise ValueError("V1 trainA differs from the validated train_day pool")
    for link in links:
        if link.resolve() != expected[link.name].image.resolve():
            raise ValueError(f"V1 trainA source mismatch: {link}")
    return list(expected.values())


def labels_for(path):
    try:
        boxes = read_boxes(path, len(CLASSES))
    except (ValueError, OSError):
        return [], "invalid_or_missing_annotations"
    return boxes, "" if boxes else "missing_annotations"


def v1_selection(entries, limit, seed):
    labeled, missing = [], []
    for entry in entries:
        boxes, _ = labels_for(entry.label)
        if boxes:
            labeled.append(dict(image=str(entry.image), class_ids=sorted({box[0] for box in boxes}),
                                location=entry.location, entry=entry))
        else:
            missing.append(entry)
    limit = limit or len(labeled) + len(missing)
    selected = [row["entry"] for row in diverse_sample(labeled, limit, seed, rank_all=True)] if labeled else []
    return selected + sorted(missing, key=lambda entry: entry.image)[:limit - len(selected)]


def output_row(entry, checkpoint_sha, seed, commit):
    with Image.open(entry.image) as image:
        geometry = bottom_crop(image.size, 0, 256)
    source = entry.image.resolve()
    name = f"v1_{digest(source.name)[:16]}"
    boxes, flag = labels_for(entry.label)
    return dict(split="train_day", source_image=str(source), source_label=str(entry.label.resolve()),
                filename=source.name, location=entry.location, geometry=geometry.as_dict(),
                output_size=[256, 256], generated_name=f"{name}.png", input_label=f"labels/{name}.txt",
                source_sha256=sha256(source),
                source_label_sha256=sha256(entry.label) if entry.label.is_file() else None,
                checkpoint_sha256=checkpoint_sha, epoch=40, commit=commit, seed=seed,
                annotation_count=len(boxes), annotation_flag=flag,
                class_ids=sorted({box[0] for box in boxes}))


def verified_item(path, expected=None):
    row = read_json(path / "item.json")
    if expected is not None and digest({k: row[k] for k in expected}) != digest(expected):
        raise ValueError(f"Existing translation has different inputs: {path}")
    if (not (path / "_complete.json").is_file()
            or sha256(path / "image.png") != row["sha256"]
            or sha256(path / "label.txt") != row["label_sha256"]):
        raise ValueError(f"Invalid saved translation: {path}")
    with Image.open(path / "image.png") as image:
        image.load()
        if image.size != tuple(row["output_size"]):
            raise ValueError(f"Invalid saved image geometry: {path}")
    return row


def translate(cfg, root, limit, seed, batch_size, device, admission):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    checkpoint = cfg["paths"]["v1_checkpoints"] / "40_net_G_A.pth"
    upstream = upstream_dir(cfg)
    checksum = sha256(checkpoint)
    commit = cfg["cycle_gan"]["commit"]
    entries = v1_selection(v1_inventory(cfg), limit, seed)
    with generation_lock(root):
        recipe = dict(checkpoint_sha256=checksum, epoch=40, seed=seed, commit=commit, size=256)
        plan = root / "recipe.json"
        if plan.exists() and read_json(plan) != recipe:
            raise ValueError(f"Generation recipe changed. Choose a new --root: {root}")
        if not plan.exists():
            write_json(plan, recipe)
        pending = []
        for entry in entries:
            row = output_row(entry, checksum, seed, commit)
            target = root / "items" / Path(row["generated_name"]).stem
            if target.exists():
                previous = read_json(target / "item.json")
                if digest({k: previous[k] for k in row}) != digest(row):
                    raise ValueError(f"Existing translation inputs changed. Use a new --root: {target}")
                try:
                    verified_item(target, row)
                    continue
                except (OSError, ValueError):
                    quarantine = root / "damaged" / f"{target.name}-{monotonic():.9f}"
                    quarantine.parent.mkdir(exist_ok=True)
                    target.rename(quarantine)
                    log("damaged_item_preserved", path=quarantine)
            pending.append((target, row))
        completed = len(entries) - len(pending)
        log("v1_selection", selected=len(entries), reused=completed, pending=len(pending))
        if not pending:
            return
        model = NightTranslator(checkpoint, upstream=upstream, device=admission(device))
        if model.metadata["sha256"] != checksum:
            raise RuntimeError("Checkpoint changed during loading")
        started = monotonic()
        batch_size = min(batch_size, 2) if model.device.type == "cpu" else batch_size
        cursor = 0
        while cursor < len(pending):
            batch = pending[cursor:cursor + batch_size]
            try:
                generated = model.translate_batch([row["source_image"] for _, row in batch])
            except model.torch.cuda.OutOfMemoryError:
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size // 2)
                generated = None
            if generated is None:
                model.torch.cuda.empty_cache()
                log("cuda_batch_reduced", batch_size=batch_size)
                continue
            for (target, row), image in zip(batch, generated, strict=True):
                label = Path(row["source_label"])
                boxes, flag = labels_for(label)
                if (flag != row["annotation_flag"] or (sha256(label) if label.is_file() else None)
                        != row["source_label_sha256"] or sha256(Path(row["source_image"])) != row["source_sha256"]):
                    raise ValueError(f"Source changed during inference: {row['source_image']}")
                geometry = bottom_crop(tuple(row["geometry"]["original"]), 0, 256)
                with build_directory(target, digest(row)) as stage:
                    image.save(stage / "image.png")
                    write_boxes(stage / "label.txt", [geometry.box(box)[0] for box in boxes])
                    write_json(stage / "item.json", {**row, "sha256": sha256(stage / "image.png"),
                                                     "label_sha256": sha256(stage / "label.txt")})
            cursor += len(batch)
            elapsed = monotonic() - started
            log("v1_progress", completed=completed + cursor, total=len(entries),
                remaining_seconds=round(elapsed / cursor * (len(pending) - cursor)))


def advisory(original, generated):
    original = original.resize(generated.size, Image.Resampling.BICUBIC)
    gray = np.asarray(generated.convert("L"), dtype=np.float32)
    source = np.asarray(original.convert("L"), dtype=np.float32)
    saturation = np.asarray(generated.convert("HSV"))[:, :, 1].mean()
    flags = []
    if gray.mean() > 105 and saturation > 35:
        flags.append("daylight_like")
    if gray.mean() < 24 or (gray <= 8).mean() > .75:
        flags.append("excessively_dark")
    if gray.mean() > 220 or (gray >= 247).mean() > .75:
        flags.append("excessively_bright")
    if gray.std() < 3:
        flags.append("possible_severe_corruption_or_uniform_output")
    edges = [np.hypot(*np.gradient(array)).ravel() for array in (source, gray)]
    if min(edge.std() for edge in edges) < 1e-6 or np.corrcoef(*edges)[0, 1] < .25:
        flags.append("potential_structural_degradation")
    return flags


def review_package(root, output, template):
    items = []
    excluded = []
    for path in sorted((root / "items").glob("v1_*")):
        try:
            row = verified_item(path)
        except (OSError, ValueError, KeyError) as exc:
            log("advisory_corrupt_output_excluded", path=path, error=str(exc))
            excluded.append(dict(item=path.name, flag="corrupt_or_changed_output", error=str(exc)))
            continue
        items.append((path, {**row, "review_token": digest(row)}))
    if not items:
        raise ValueError(f"No complete V1 translations at {root}")
    duplicates = Counter(row["sha256"] for _, row in items)
    signature = digest([1, [row for _, row in items], excluded, sha256(template)])
    if reusable(output, signature):
        return
    with build_directory(output, signature) as stage:
        cards = []
        started = monotonic()
        for folder in ("fake", "labels", "original", "boxed"):
            (stage / folder).mkdir()
        for index, (saved, row) in enumerate(items, 1):
            source = Path(row["source_image"])
            if sha256(source) != row["source_sha256"]:
                raise ValueError(f"Source changed before review: {source}")
            original = open_rgb(source)
            name = row["generated_name"]
            shutil.copy2(saved / "image.png", stage / "fake" / name)
            shutil.copy2(saved / "label.txt", stage / row["input_label"])
            original.save(stage / "original" / name)
            generated = open_rgb(saved / "image.png")
            boxes = read_boxes(saved / "label.txt", len(CLASSES))
            annotate(generated, boxes).save(stage / "boxed" / name)
            flags = advisory(original, generated)
            if row["annotation_flag"]:
                flags.append(row["annotation_flag"])
            if duplicates[row["sha256"]] > 1:
                flags.append("duplicate_output")
            cards.append(dict(generated_name=name, filename=row["filename"], sha256=row["sha256"],
                              review_token=row["review_token"], flags=flags,
                              annotation_count=row["annotation_count"]))
            if index % 50 == 0:
                elapsed = monotonic() - started
                log("review_preview_progress", completed=index, total=len(items),
                    remaining_preview_seconds=round(elapsed / index * (len(items) - index)))
        sheet(stage / "contact.png",
              ([(card["filename"] if kind == "original" else kind,
                 open_rgb(stage / kind / card["generated_name"])) for kind in ("original", "fake", "boxed")]
               for card in cards), 3, tile=(188, 148), page_size=12)
        write_json(stage / "manifest.json", [row for _, row in items])
        write_json(stage / "screening.json", {"advisory_only": True, "cards": cards, "excluded": excluded})
        payload = json.dumps({"id": signature, "cards": cards}, ensure_ascii=True).replace("<", "\\u003c")
        (stage / "index.html").write_text(template.read_text(encoding="utf-8").replace(
            "__REVIEW_DATA__", payload), encoding="utf-8")
    log("review_package_complete", path=output / "index.html", images=len(items))
