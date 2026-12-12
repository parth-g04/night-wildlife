"""Comparable FID/KID and optional paired structure on held-out validation frames."""
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
from math import isfinite
from pathlib import Path

import numpy as np
from PIL import Image

from gan_geometry import Geometry, images_in, read_boxes
from gan_v2_audit import sheet
from gan_v2_cycle import eligible_layouts, rank_validation_locations, review_rows, source_rows
from gan_v2_data import (CLASSES, build_directory, digest, fingerprint, layouts, log, pool_index, read_csv,
                         read_json, require_cuda, reusable, reviewed_illumination, write_csv, write_json)
from make_synthetic_dataset import sha256

METRIC_VERSIONS = {"torchmetrics": "1.9.0", "torch-fidelity": "0.3.0"}
WEIGHTS_PREFIX = "6726825d"
METRIC_SIZE = 256


def select_evaluation(cfg, style, root, count, pool):
    if not (root / "_complete.json").is_file():
        raise FileNotFoundError(f"Complete validation inference is required: {root}")
    validation_day = {str(entry.image): entry for entry in pool.values() if entry.pool == "val_day"}
    rows = read_json(root / "manifest.json")
    names = set()
    sources = set()
    for row in rows:
        source = row["source_image"]
        name = row["generated_name"]
        if (row["split"] != "val_day" or source not in validation_day or source in sources
                or Path(name).name != name or name.casefold() in names
                or row["location"] != validation_day[source].location):
            raise ValueError(f"Unsafe or duplicate evaluation input: {row}")
        names.add(name.casefold())
        sources.add(source)
    if names != {path.name.casefold() for path in images_in(root / "fake")}:
        raise ValueError(f"Missing or untracked validation translations: {root}")
    nights = [entry for entry in pool.values() if entry.pool == "val_night"]
    if style != "mixed":
        review = reviewed_illumination(cfg, pool)
        nights = [entry for entry in nights if review.get(entry.key) == f"night_{style}"]
        nights = list(eligible_layouts(cfg, pool, nights))
    nights.sort(key=lambda entry: entry.image.name)
    # The same reference sample and generated source ordering are used across
    # epochs for a fixed style, seed, and count.
    nights = rank_validation_locations(cfg, nights)
    available = min(len(rows), len(nights))
    count = available if count is None else count
    if count < 2 or count > available:
        raise ValueError(f"Need at least 2 balanced samples; requested {count}, "
                         f"have {len(rows)} generated and {len(nights)} real {style} validation images")
    assigned = layouts(cfg, pool) if style != "mixed" else None
    refs = list(source_rows(cfg, nights[:count], METRIC_SIZE, assigned))
    return rows[:count], refs


def image_batch(paths_and_geometry):
    arrays = []
    for path, geometry in paths_and_geometry:
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        if geometry is not None:
            image = Geometry(**geometry).apply(image, Image.Resampling.BICUBIC)
        else:
            image = image.resize((METRIC_SIZE, METRIC_SIZE), Image.Resampling.BICUBIC)
        arrays.append(np.asarray(image))
    return np.stack(arrays).transpose(0, 3, 1, 2)


def calculate(cfg, generated, references, kid_size):
    try:
        versions = {pkg: version(pkg) for pkg in METRIC_VERSIONS}
    except PackageNotFoundError as exc:
        raise RuntimeError("Install requirements-gan-v2.txt before running FID/KID") from exc
    if versions != METRIC_VERSIONS:
        raise RuntimeError(f"Metric version mismatch: {versions}; expected {METRIC_VERSIONS}")
    import torch
    from torch_fidelity.feature_extractor_inceptionv3 import URL_INCEPTION_V3
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance

    device_info = require_cuda()
    weights = Path(torch.hub.get_dir()) / "checkpoints" / URL_INCEPTION_V3.rsplit("/", 1)[-1]
    if not weights.exists():
        log("metric_weights_download", url=URL_INCEPTION_V3, destination=weights)
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(URL_INCEPTION_V3, str(weights), hash_prefix=WEIGHTS_PREFIX)
    checksum = sha256(weights)
    if not checksum.startswith(WEIGHTS_PREFIX):
        raise ValueError(f"Inception weights failed checksum verification: {weights}")
    device = "cuda:0"
    torch.manual_seed(int(cfg["seed"]))
    fid = FrechetInceptionDistance(feature=2048, normalize=False,
                                   feature_extractor_weights_path=str(weights), antialias=False).to(device)
    kid = KernelInceptionDistance(feature=fid.inception, subset_size=kid_size,
                                 subsets=50, normalize=False).to(device)
    with torch.inference_mode():
        for real, records in ((True, references), (False, generated)):
            for index in range(0, len(records), 8):
                batch = torch.from_numpy(image_batch(records[index:index+8])).to(device)
                fid.update(batch, real=real)
                kid.update(batch, real=real)
        fid_value = float(fid.compute())
        mean, std = map(float, kid.compute())
    if not all(map(isfinite, (fid_value, mean, std))):
        raise RuntimeError("FID/KID produced non-finite values")
    return dict(fid=fid_value, kid_mean=mean, kid_std=std, software=versions,
                device=device_info, feature_extractor="torch-fidelity Inception v3 compat, pool3 (2048)",
                weights_sha256=checksum, weights_url=URL_INCEPTION_V3,
                feature_resize="TensorFlow-compatible bilinear to 299x299",
                input_resize="RGB uint8, PIL bicubic to 256x256 after approved reference crop where applicable",
                kid_subset_size=kid_size, kid_subsets=50)


def paired_structure(root, rows, *, boxes=False):
    from skimage.metrics import structural_similarity
    for row in rows:
        with Image.open(root / row["input_image"]) as original, Image.open(
                root / "fake" / row["generated_name"]) as generated:
            if original.size != generated.size or min(original.size) < 7:
                raise ValueError(f"Incompatible paired structure sample: {row['generated_name']}")
            a, b = np.asarray(original.convert("L")), np.asarray(generated.convert("L"))
            score = float(structural_similarity(a, b, data_range=255))
            if not isfinite(score):
                raise RuntimeError(f"Non-finite paired structural score: {row['generated_name']}")
        result = dict(generated_name=row["generated_name"], grayscale_ssim=score)
        if boxes:
            values = []
            height, width = a.shape
            for _, x, y, w, h in read_boxes(root / row["input_label"], len(CLASSES)):
                area = np.s_[max(0, int((y-h/2)*height)):min(height, round((y+h/2)*height)),
                             max(0, int((x-w/2)*width)):min(width, round((x+w/2)*width))]
                if min(a[area].shape) >= 7:
                    values.append(float(structural_similarity(a[area], b[area], data_range=255)))
            result.update(measurable_boxes=len(values), mean_box_ssim=float(np.mean(values)) if values else None)
        yield result


def record_preservation(evaluation, inference, decisions_file, output):
    """Summarize human decisions on the exact published validation outputs."""
    expected_fields = ("generated_name", "sha256", "animal_preserved", "boxes_align", "reviewer")
    signatures = [read_json(stage / "_complete.json")["signature"] for stage in (evaluation, inference)]
    manifest = read_json(evaluation / "sample_manifest.json")
    if Path(manifest["generated_root"]).resolve() != inference.resolve():
        raise ValueError("Human review refers to a different inference publication")
    records = manifest["generated"]
    indexed = {row["generated_name"] for row in records}
    template = {row["generated_name"]: row["sha256"] for row in read_csv(
        evaluation / "visual_review.template.csv", expected_fields)}
    if indexed != template.keys() or len(indexed) != len(records):
        raise ValueError("Review template differs from the evaluated validation inventory")
    decisions = {}
    for row in read_csv(decisions_file, expected_fields):
        name = row["generated_name"]
        animal, boxes, reviewer = (row[key].strip() for key in expected_fields[2:])
        if not (animal or boxes or reviewer):
            continue
        if (name not in indexed or Path(name).name != name or name in decisions or not reviewer
                or animal not in {"yes", "no"} or boxes not in {"yes", "no"}
                or row["sha256"] != template[name] or sha256(inference / "fake" / name) != template[name]):
            raise ValueError(f"Invalid or stale human preservation decision: {name}")
        decisions[name] = row
    if not decisions:
        raise ValueError("Record at least one explicit human preservation decision")
    summary = dict(validation_images=len(indexed), reviewed=len(decisions), pending=len(indexed)-len(decisions),
                   animal_preserved=sum(r["animal_preserved"].strip() == "yes" for r in decisions.values()),
                   boxes_aligned=sum(r["boxes_align"].strip() == "yes" for r in decisions.values()),
                   both_pass=sum(r["animal_preserved"].strip() == r["boxes_align"].strip() == "yes" for r in decisions.values()),
                   evaluation=str(evaluation), inference=str(inference), decisions_sha256=sha256(decisions_file))
    signature = digest([signatures, sha256(evaluation / "sample_manifest.json"), summary, decisions])
    if not reusable(output, signature):
        with build_directory(output, signature) as stage:
            write_json(stage / "summary.json", summary)
            write_csv(stage / "decisions.csv", decisions.values(), expected_fields)
    return summary


def evaluate(cfg, version_name, style, mode, epoch, count=None, paired=False, *, v1_ir_reference=False, matched_v1=False):
    base = cfg["paths"]["results"]
    if version_name == "v1":
        if style != "mixed" and not (style == "ir" and v1_ir_reference) and not (matched_v1 and style in {"ir", "color"}):
            raise ValueError("Use --style mixed for the unlabeled mixed-domain V1 model")
        tag = f"v1_matched_{style}" if matched_v1 else "v1_against_ir" if v1_ir_reference else "v1_mixed"
        root = base / (f"compare_v1_{style}_matched" if matched_v1 else "compare_v1") / str(epoch)
    else:
        if style == "mixed":
            raise ValueError("V2 evaluation requires a verified IR or color reference domain")
        name = f"v2_{style}_{mode}"
        tag = name
        root = base / "validation" / name / str(epoch)
    rows, refs = select_evaluation(cfg, style, root, count, pool_index(cfg))
    generated = [(root / "fake" / row["generated_name"], None) for row in rows]
    references = [(Path(row["source_image"]), row["geometry"]) for row in refs]
    paired_inputs = [root / row["input_image"] for row in rows] if paired else []
    assets = [path for path, _ in generated+references] + paired_inputs + [root / "manifest.json"]
    output = base / "evaluation" / tag / f"{epoch}_n{len(rows)}{'_paired' if paired else ''}"
    box_diagnostics = cfg.get("balanced_validation", False) and paired
    if box_diagnostics:
        assets.extend(root / row["input_label"] for row in rows)
    signature = digest([3 if box_diagnostics else 2, rows, refs, cfg["seed"], cfg["cycle_gan"].get("sheet_limit", 24),
                        METRIC_VERSIONS, fingerprint(assets)])
    if reusable(output, signature):
        return output / "metrics.json"
    with build_directory(output, signature) as stage:
        metrics = calculate(cfg, generated, references, min(len(rows), 100))
        if paired:
            structure = list(paired_structure(root, rows, boxes=box_diagnostics))
            fields = ["generated_name", "grayscale_ssim"]
            if box_diagnostics:
                fields += ["measurable_boxes", "mean_box_ssim"]
                order = sorted(zip(structure, rows), key=lambda pair: (
                    pair[0]["mean_box_ssim"] if pair[0]["mean_box_ssim"] is not None else 2, pair[0]["grayscale_ssim"]))
                sheet(stage / "inspect_low_structure.png", review_rows(root, (row for _, row in order[:15])), 3)
                write_csv(stage / "visual_review.template.csv", (dict(generated_name=row["generated_name"],
                          sha256=sha256(root / "fake" / row["generated_name"]), animal_preserved="", boxes_align="",
                          reviewer="") for row in rows), ["generated_name", "sha256", "animal_preserved", "boxes_align", "reviewer"])
            write_csv(stage / "paired_structure.csv", structure, fields)
            metrics["mean_grayscale_ssim"] = sum(row["grayscale_ssim"] for row in structure) / len(structure)
            metrics["software"]["scikit-image"] = version("scikit-image")
        metrics.update(samples_per_domain=len(rows), seed=cfg["seed"], model=tag, epoch=epoch,
                       small_sample_fid=len(rows) <= 2048)
        write_json(stage / "metrics.json", metrics)
        write_json(stage / "sample_manifest.json", {"generated_root": root, "generated": rows, "reference": refs})
        sheet(stage / "preservation.png",
              review_rows(root, islice(rows, int(cfg["cycle_gan"].get("sheet_limit", 24)))), 3)
    log("evaluation_complete", output=output, count=len(rows))
    return output / "metrics.json"
