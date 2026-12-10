"""Box-prompt masks, review-gated assets and background candidates."""
from collections import Counter
from contextlib import nullcontext
import math
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version

import numpy as np
from PIL import Image, ImageDraw

from ..common import resolve_repo_path
from .datasets import phash, source_image, training
from .storage import checksum, digest, publish, read_json, stage_ready, write_json


def yolo_xyxy(box, size):
    _, x, y, w, h = box
    width, height = size
    return (max(0, (x - w / 2) * width), max(0, (y - h / 2) * height),
            min(width, (x + w / 2) * width), min(height, (y + h / 2) * height))


def mask_box(mask):
    if mask.ndim != 2:
        raise ValueError("Expected a two-dimensional instance mask")
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    if not len(xs):
        raise ValueError("Empty instance mask")
    return [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1]


def save_mask(path, mask):
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def load_mask(path, size):
    with Image.open(path) as image:
        pixels = np.asarray(image)
        if image.mode != "L" or image.size != tuple(size) or not np.isin(pixels, [0, 255]).all():
            raise ValueError(f"Invalid binary mask or dimensions: {path}")
        return pixels == 255


def pixel_slice(box):
    x1, y1, x2, y2 = box
    return (slice(math.floor(y1), math.ceil(y2)), slice(math.floor(x1), math.ceil(x2)))


def overlay(image, masks, boxes):
    preview = image.copy()
    color = Image.new("RGB", image.size, "#45fa9a")
    for mask in masks:
        preview.paste(color, mask=Image.fromarray(mask.astype(np.uint8) * 80))
    draw = ImageDraw.Draw(preview)
    for box, label in boxes:
        draw.rectangle(box, outline="#ffb039", width=max(2, image.width // 450))
        x, y = box[:2]
        draw.text((x + 2, y + 2), label.encode("ascii", "replace").decode(), fill="white", stroke_width=2)
    return preview


class FixturePredictor:
    """Deterministic rectangle masks for tests only."""

    def set_image(self, image):
        self.size = image.size

    def predict(self, box):
        mask = np.zeros(self.size[::-1], dtype=bool)
        mask[pixel_slice(box)] = True
        return mask, None


class SamPredictor:
    def __init__(self, settings, checkpoint):
        try:
            import torch
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise RuntimeError("SAM 2.1 is optional locally. See DGX setup in docs/SCENE_GENERATION.md.") from exc
        self.torch = torch
        self.device = torch.device(settings["device"])
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Configured SAM CUDA device is unavailable")
        self.model = SAM2ImagePredictor(build_sam2(settings["model_config"], str(checkpoint),
                                                    device=str(self.device)))

    def context(self):
        if self.device.type == "cuda" and self.torch.cuda.is_bf16_supported():
            return self.torch.autocast("cuda", dtype=self.torch.bfloat16)
        return nullcontext()

    def set_image(self, image):
        with self.torch.inference_mode(), self.context():
            self.model.set_image(np.asarray(image))

    def predict(self, box):
        with self.torch.inference_mode(), self.context():
            masks, scores, _ = self.model.predict(box=np.array(box, dtype=np.float32),
                                                  multimask_output=True)
        best = int(np.argmax(scores))
        return masks[best].astype(bool), float(scores[best])


def segmentation_identity(settings):
    backend = settings["backend"]
    if backend == "fixture":
        if settings["device"] != "cpu":
            raise ValueError("Fixture segmentation requires CPU")
        return {"backend": backend}
    if backend != "sam2":
        raise ValueError(f"Unknown segmentation backend: {backend}")
    checkpoint = resolve_repo_path(settings["checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM checkpoint missing: {checkpoint}")
    try:
        version_name = version("SAM-2")
    except PackageNotFoundError as exc:
        raise RuntimeError("Install optional SAM 2.1 using docs/SCENE_GENERATION.md") from exc
    return {"backend": backend, "checkpoint": str(checkpoint),
            "checkpoint_sha256": checksum(checkpoint), "package_version": version_name,
            "model_config": settings["model_config"], "device": settings["device"]}


def assess(mask, box, settings):
    area = int(mask.sum())
    if not area:
        return {"area": 0, "flags": ["empty_mask"], "mask_box": None}
    boxed = mask_box(mask)
    inside = int(mask[pixel_slice(box)].sum())
    boundary = (mask[0].sum() + mask[-1].sum() + mask[1:-1, 0].sum() + mask[1:-1, -1].sum())
    box_area = (box[2] - box[0]) * (box[3] - box[1])
    intersection = max(0, min(box[2], boxed[2]) - max(box[0], boxed[0])) * max(
        0, min(box[3], boxed[3]) - max(box[1], boxed[1]))
    iou = intersection / (box_area + (boxed[2] - boxed[0]) * (boxed[3] - boxed[1]) - intersection)
    flags = []
    if area < settings["min_area"]:
        flags.append("small_mask")
    if iou < settings["min_box_iou"] or inside / area < settings["min_mask_inside_box"]:
        flags.append("mask_box_inconsistent")
    if boundary / area > settings["max_border_fraction"]:
        flags.append("severe_boundary_truncation")
    return {"area": area, "mask_box": boxed, "mask_box_iou": iou, "mask_inside_box": inside / area,
            "boundary_fraction": float(boundary / area), "flags": flags}


def segment(cfg, candidate_groups, work, signature, identity):
    settings = cfg["segmentation"]
    classes = cfg["datasets"][cfg["animal_dataset"]]["classes"]
    predictor = None
    result = []
    for group in candidate_groups:
        row = group["source"]
        training(row)
        image = source_image(row)
        target = work / row["id"]
        entry_signature = digest([signature, group, identity])
        if not stage_ready(target, entry_signature):
            if predictor is None:
                predictor = (FixturePredictor() if settings["backend"] == "fixture" else
                             SamPredictor(settings, Path(identity["checkpoint"])))
            predictor.set_image(image)
            with publish(target, entry_signature) as temp:
                records = []
                for index, prompt in enumerate(row["boxes"]):
                    pixel_box = yolo_xyxy(prompt, image.size)
                    mask, score = predictor.predict(pixel_box)
                    if mask.shape != (image.height, image.width):
                        raise ValueError(f"Predictor returned incorrect dimensions: {row['id']}")
                    stats = assess(mask, pixel_box, settings)
                    asset_id = f"{row['id']}_{index:04d}"
                    selected = index in group["indices"]
                    item = {"id": asset_id, "source": row, "source_class_id": prompt[0],
                            "class": classes[prompt[0]], "original_box": list(prompt),
                            "pixel_box": list(pixel_box), "quality_score": score, "quality": stats,
                            "mask": f"{asset_id}.png", "overlay": f"{asset_id}_overlay.jpg",
                            "source_preview": "source.jpg", "segmentation": identity,
                            "review_status": "pending", "selected": selected}
                    # Keep just the current and previous mask in memory while checking overlaps.
                    for previous in records:
                        if not min(stats["area"], previous["quality"]["area"]):
                            continue
                        other = load_mask(temp / previous["mask"], image.size)
                        overlap = int(np.count_nonzero(mask & other)) / min(stats["area"], previous["quality"]["area"])
                        if overlap >= settings["max_mask_overlap"]:
                            flag = "duplicate_mask" if np.array_equal(mask, other) else "excessive_mask_overlap"
                            for record in (item, previous):
                                flags = record["quality"]["flags"]
                                if flag not in flags:
                                    flags.append(flag)
                    save_mask(temp / item["mask"], mask)
                    if selected:
                        preview = overlay(image, [mask], [(pixel_box, item["class"])])
                        preview.thumbnail((900, 900))
                        preview.save(temp / item["overlay"], quality=88)
                    records.append(item)
                preview = image.copy()
                preview.thumbnail((900, 900))
                preview.save(temp / "source.jpg", quality=88)
                for item in records:
                    if not item["selected"]:
                        (temp / item["mask"]).unlink()
                write_json(temp / "items.json", [item for item in records if item["selected"]])
        result.extend({**item, "folder": target.name} for item in read_json(target / "items.json"))
    return result


def extract_assets(cfg, items, decisions, work, temp):
    records, by_class, by_location = [], Counter(), Counter()
    seen = set()
    for item in items:
        approval = decisions.get(item["id"])
        if approval is None:
            continue
        if item["quality"]["flags"]:
            raise ValueError(f"Structurally invalid mask cannot be accepted: {item['id']}")
        if item["segmentation"]["backend"] == "fixture" and not cfg.get("fixture_mode", False):
            raise ValueError("Fixture masks require explicit fixture_mode and are unsuitable for research exports")
        row = item["source"]
        training(row)
        image = source_image(row)
        mask = load_mask(work / item["folder"] / item["mask"], image.size)
        box = mask_box(mask)
        x1, y1, x2, y2 = box
        mask = mask[y1:y2, x1:x2]
        rgb = np.asarray(image.crop(box)).copy()
        rgb[~mask] = 0
        key = digest([mask.shape, rgb.tobytes().hex(), np.packbits(mask).tobytes().hex()])
        if key in seen:
            continue
        seen.add(key)
        rgba = Image.fromarray(rgb)
        rgba.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
        asset_id = item["id"]
        style = row["illumination"]
        folder = temp / style
        folder.mkdir(exist_ok=True)
        asset_path, mask_path = f"{style}/{asset_id}.png", f"{style}/{asset_id}_mask.png"
        rgba.save(temp / asset_path)
        save_mask(temp / mask_path, mask)
        asset = {**item, "candidate_mask": item["mask"], "rgba": asset_path, "mask": mask_path,
                 "species": approval["species"] or None, "location": row["location"],
                 "illumination": style, "size": list(rgba.size), "original_size": row["size"],
                 "crop_box": box, "review_status": "accept", "approval": approval}
        records.append(asset)
        by_class[item["class"]] += 1
        by_location[row["location"]] += 1
    if not records:
        raise ValueError("No approved usable animal assets")
    write_json(temp / "report.json", {"per_class": dict(by_class), "per_location": dict(by_location)})
    return records


def validate_ground(value):
    if (len(value) != 4 or not all(math.isfinite(x) for x in value)
            or not (0 <= value[0] < value[2] <= 1 and 0 <= value[1] < value[3] <= 1)):
        raise ValueError(f"Invalid normalized ground rectangle: {value}")
    return list(value)


def inpaint_background(image, row, settings):
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Optional background inpainting requires OpenCV") from exc
    mask = np.zeros((image.height, image.width), dtype=np.uint8)
    padding = settings["inpaint_padding"]
    for prompt in row["boxes"]:
        left, top, right, bottom = yolo_xyxy(prompt, image.size)
        box = (max(0, left - padding), max(0, top - padding),
               min(image.width, right + padding), min(image.height, bottom + padding))
        mask[pixel_slice(box)] = 255
    return Image.fromarray(cv2.inpaint(np.asarray(image), mask, settings["inpaint_radius"], cv2.INPAINT_TELEA))


def prepare_backgrounds(cfg, rows, temp):
    settings = cfg["backgrounds"]
    items = []
    for row in rows:
        training(row)
        image = source_image(row)
        method = "empty_photo"
        source_preview = None
        if not row["image_level_empty"]:
            if not settings["allow_inpaint"] or not row["boxes"]:
                raise ValueError("Background lacks explicit image-level empty annotation")
            preview = image.copy()
            preview.thumbnail((900, 900))
            source_preview = f"{row['id']}_source.jpg"
            preview.save(temp / source_preview, quality=88)
            image = inpaint_background(image, row, settings)
            method = "opencv_telea_box_removal"
        image.thumbnail((cfg["layout"]["max_side"],) * 2, Image.Resampling.LANCZOS)
        grey = np.asarray(image.convert("L"), dtype=np.float32)
        core = grey[1:-1, 1:-1]
        sharpness = float(np.var(grey[:-2, 1:-1] + grey[2:, 1:-1] +
                                 grey[1:-1, :-2] + grey[1:-1, 2:] - 4 * core)) if core.size else 0.0
        bright = float((grey >= 250).mean())
        flags = []
        if sharpness < settings["min_sharpness"]:
            flags.append("possible_severe_blur")
        if bright > settings["max_bright_fraction"]:
            flags.append("possible_overexposure")
        filename = f"{row['id']}.png"
        image.save(temp / filename)
        ground = validate_ground(settings["ground"])
        ground_preview = f"{row['id']}_ground.jpg"
        guide = image.copy()
        scaled = [round(value * dimension) for value, dimension in zip(ground, image.size * 2)]
        ImageDraw.Draw(guide).rectangle(scaled, outline="#45fa9a", width=max(2, guide.width // 450))
        guide.thumbnail((1100, 1100))
        guide.save(temp / ground_preview, quality=88)
        items.append({"id": row["id"], "source": row, "image": filename, "size": list(image.size),
                      "illumination": row["illumination"], "method": method,
                      "review_status": "pending", "ground": ground,
                      "source_preview": source_preview, "ground_preview": ground_preview,
                      "sharpness": sharpness, "bright_fraction": bright, "flags": flags,
                      "phash": phash(image)})
    return items
