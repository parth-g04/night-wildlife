"""Layout sampling and mask-exact, depth-ordered Copy-Paste rendering."""
from collections import Counter
import math
import random

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .datasets import phash, training
from .library import load_mask, mask_box, overlay, save_mask, validate_ground
from .storage import read_json, safe_id, write_json


class Rejected(ValueError):
    """A layout or rendered scene violates a quality constraint."""


def index(items):
    result = {}
    for item in items:
        key = safe_id(item["id"])
        if key in result:
            raise ValueError(f"Duplicate artifact: {key}")
        result[key] = item
    return result


def approved(item):
    training(item["source"])
    if item["review_status"] != "accept" or not item["approval"]["reviewer"]:
        raise Rejected(f"Unapproved library item: {item['id']}")


def placement(asset, obj, background, settings):
    scale = obj["scale"]
    x, y = obj["position"]
    ground = validate_ground(background["ground"])
    if not all(math.isfinite(value) for value in (scale, x, y)):
        raise Rejected("Non-finite position/scale")
    if not ground[0] <= x <= ground[2] or not ground[1] <= y <= ground[3]:
        raise Rejected("Foot anchor outside approved ground")
    if not settings["scale"][0] <= scale <= settings["scale"][1]:
        raise Rejected("Scale outside approved bounds")
    width, height = background["size"]
    sw, sh = (max(1, round(value * scale)) for value in asset["size"])
    left, bottom = round(x * width - sw / 2), round(y * height)
    if (left < 0 or bottom - sh < 0 or left + sw > width or bottom > height
            or not settings["height_fraction"][0] <= sh / height <= settings["height_fraction"][1]):
        raise Rejected("Animal outside frame or implausible image-relative height")
    return left, bottom - sh, sw, sh


def transform(asset, obj, background, settings, asset_dir, render):
    left, top, width, height = placement(asset, obj, background, settings)
    mask = Image.fromarray(load_mask(asset_dir / asset["mask"], asset["size"]))
    if obj.get("reflect", False):
        mask = ImageOps.mirror(mask)
    patch = np.asarray(mask.resize((width, height), Image.Resampling.NEAREST), dtype=bool)
    full = np.zeros(tuple(background["size"][::-1]), dtype=bool)
    full[top:top + height, left:left + width] = patch
    if not render:
        return full, None
    with Image.open(asset_dir / asset["rgba"]) as image:
        rgba = image.convert("RGBA")
    if obj.get("reflect", False):
        rgba = ImageOps.mirror(rgba)
    rgba = rgba.resize((width, height), Image.Resampling.LANCZOS)
    # Feather within the binary silhouette. Exterior pixels have exactly zero alpha.
    alpha = Image.fromarray(patch.astype(np.uint8) * 255)
    if settings["edge_feather"]:
        soft = np.asarray(alpha.filter(ImageFilter.GaussianBlur(settings["edge_feather"])))
        alpha = Image.fromarray(np.where(patch, np.maximum(soft, 128), 0).astype(np.uint8))
    rgba.putalpha(alpha)
    return full, (rgba, left, top)


def geometry(cfg, layout, backgrounds, assets, asset_dir, render=False):
    safe_id(layout["id"])
    settings = cfg["layout"]
    background = backgrounds.get(layout["background_id"])
    if background is None:
        raise Rejected("Unknown or unapproved background")
    approved(background)
    if background["source"]["dataset"] != cfg["background_dataset"]:
        raise Rejected("Background dataset mismatch")
    style = layout["illumination"]
    if style != background["illumination"] or style not in settings["styles"]:
        raise Rejected("Background illumination is incompatible")
    objects = layout["objects"]
    if (type(layout["expected_count"]) is not int or type(layout["seed"]) is not int
            or len(objects) != layout["expected_count"] or len(objects) > settings["max_animals"]):
        raise Rejected("Incorrect object count or layout seed")
    ids = [obj["asset_id"] for obj in objects]
    depths = [obj["depth"] for obj in objects]
    if len(set(ids)) != len(ids) or len(set(depths)) != len(depths) or any(type(x) is not int for x in depths):
        raise Rejected("Duplicate asset or invalid depth ordering")
    sorted_objects, masks, patches = sorted(objects, key=lambda obj: obj["depth"]), [], []
    for obj in sorted_objects:
        asset = assets.get(obj["asset_id"])
        if asset is None:
            raise Rejected("Unknown or unapproved asset")
        approved(asset)
        if asset["source"]["dataset"] != cfg["animal_dataset"]:
            raise Rejected("Source dataset mismatch")
        if asset["illumination"] != style or obj["category_id"] != asset["source_class_id"]:
            raise Rejected("Asset category or illumination is incompatible")
        if type(obj.get("reflect", False)) is not bool:
            raise Rejected("Reflection must be Boolean")
        full, patch = transform(asset, obj, background, settings, asset_dir, render)
        area = int(full.sum())
        if not area:
            raise Rejected("Empty transformed mask")
        for other in masks:
            shared = int(np.count_nonzero(full & other))
            if shared / min(area, int(other.sum())) > settings["max_pair_overlap"]:
                raise Rejected("Excessive pairwise overlap")
        masks.append(full)
        patches.append(patch)
    covered = np.zeros(tuple(background["size"][::-1]), dtype=bool)
    visible_masks = []
    for full in reversed(masks):
        visible = full & ~covered
        area = int(visible.sum())
        if area < settings["min_visible_pixels"] or area / int(full.sum()) < settings["min_visible"]:
            raise Rejected("Complete occlusion or insufficient visible area")
        covered |= full
        visible_masks.append(visible)
    return background, sorted_objects, masks, visible_masks[::-1], patches


def sample_objects(cfg, rng, number, selected, background):
    x1, y1, x2, y2 = background["ground"]
    settings = cfg["layout"]
    close_together = number % 4 == 0 and len(selected) > 1
    center_x = rng.uniform(x1, x2)
    center_y = rng.uniform(y1, y2)
    objects = []
    for asset in selected:
        if close_together:
            x = min(x2, max(x1, center_x + rng.uniform(-0.095, 0.095)))
            y = min(y2, max(y1, center_y + rng.uniform(-0.10, 0.10)))
        else:
            x, y = rng.uniform(x1, x2), rng.uniform(y1, y2)
        prior = settings["relative_size"].get(asset["class"], 1)
        perspective = (y - y1) / (y2 - y1)
        desired_height = background["size"][1] * (0.10 + 0.16 * perspective) * prior
        scale = desired_height / asset["size"][1] * rng.uniform(0.72, 1.28)
        low, high = settings["scale"]
        scale = min(high, max(low, scale))
        objects.append({"asset_id": asset["id"], "category_id": asset["source_class_id"],
                        "position": [x, y], "scale": scale, "reflect": rng.random() < 0.5})
    objects.sort(key=lambda obj: obj["position"][1])
    for depth, obj in enumerate(objects):
        obj["depth"] = depth
    return objects


def random_layouts(cfg, backgrounds, assets, asset_dir):
    settings = cfg["layout"]
    root_rng = random.Random(cfg["seed"])
    by_background = {}
    for key, background in backgrounds.items():
        by_background[key] = [a for a in assets.values() if a["illumination"] == background["illumination"]]
    pairs = [(key, options) for key, options in sorted(by_background.items()) if options]
    if not pairs:
        raise ValueError("No approved background shares illumination with any approved asset")
    classes = sorted({a["source_class_id"] for _, options in pairs for a in options})
    layouts, failures = [], []
    used = set()
    positive_number = settings["count"] - settings["negatives"]
    for number in range(settings["count"]):
        seed = root_rng.getrandbits(64)
        rng = random.Random(seed)
        negative = number >= positive_number
        scene_id = f"scene_{number + 1:05d}"
        requested_count = 1 + (number // len(classes) + number) % settings["max_animals"]
        requested_class = classes[number % len(classes)]
        unseen = [key for key in sorted(backgrounds) if key not in used]
        if negative and not unseen:
            failures.append({"id": scene_id, "reason": "No distinct approved background for additional negative"})
            continue
        for attempt in range(settings["attempts"]):
            if negative:
                key = rng.choice(unseen)
                selected = []
            else:
                options_for_class = [(key, options) for key, options in pairs
                                     if any(a["source_class_id"] == requested_class for a in options)]
                key, options = rng.choice(options_for_class)
                class_options = [a for a in options if a["source_class_id"] == requested_class]
                mixed = (number // settings["max_animals"]) % 2 == 1 and requested_count > 1
                others = [a for a in options if a["source_class_id"] != requested_class]
                max_count = max(1, requested_count - attempt * requested_count // settings["attempts"])
                selected = [rng.choice(class_options)]
                if mixed and others and max_count >= 2:
                    selected.append(rng.choice(others))
                candidates = options if mixed else class_options
                remaining = [asset for asset in candidates if asset not in selected]
                selected.extend(rng.sample(remaining, min(max_count - len(selected), len(remaining))))
            background = backgrounds[key]
            objects = sample_objects(cfg, rng, number, selected, background)
            layout = {"id": scene_id, "background_id": key, "seed": seed, "objects": objects,
                      "expected_count": len(objects), "illumination": background["illumination"]}
            try:
                geometry(cfg, layout, backgrounds, assets, asset_dir)
            except Rejected as exc:
                last_error = str(exc)
                continue
            layouts.append(layout)
            if negative:
                used.add(key)
            break
        else:
            failures.append({"id": scene_id, "reason": last_error})
    represented = {obj["category_id"] for layout in layouts for obj in layout["objects"]}
    return layouts, {"rejected": failures, "counts": dict(Counter(row["expected_count"] for row in layouts)),
                     "unrepresented_compatible_class_ids": sorted(set(classes) - represented),
                     "unrepresented_approved_class_ids": sorted({a["source_class_id"] for a in assets.values()} - represented),
                     "requested": settings["count"], "generated": len(layouts)}


def xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def yolo_row(category, bbox, size):
    x, y, w, h = bbox
    width, height = size
    return category, (x + w / 2) / width, (y + h / 2) / height, w / width, h / height


def coco_rle(mask):
    flat = mask.ravel(order="F")
    changes = np.flatnonzero(flat[:-1] != flat[1:]) + 1
    lengths = np.diff(np.r_[0, changes, len(flat)]).tolist()
    return {"size": list(mask.shape), "counts": ([0] if flat[0] else []) + lengths}


def render_scene(cfg, layout, backgrounds, assets, background_dir, asset_dir, temp):
    background, ordered, full, visible, patches = geometry(cfg, layout, backgrounds, assets, asset_dir, True)
    with Image.open(background_dir / background["image"]) as original:
        image = original.convert("RGB")
    if list(image.size) != background["size"]:
        raise ValueError("Background size changed")
    instances, boxes = [], []
    classes = cfg["datasets"][cfg["animal_dataset"]]["classes"]
    covered = np.zeros((image.height, image.width), dtype=bool)
    for number, (obj, original, shown, patch) in enumerate(zip(ordered, full, visible, patches)):
        rgba, left, top = patch
        overlap = (covered & original)[top:top + rgba.height, left:left + rgba.width]
        if overlap.any():
            alpha = np.asarray(rgba.getchannel("A"))
            rgba.putalpha(Image.fromarray(np.where(overlap, 255, alpha).astype(np.uint8)))
        image.paste(rgba, (left, top), rgba)
        covered |= original
        mask_name, full_name = f"visible_{number}.png", f"full_{number}.png"
        save_mask(temp / mask_name, shown)
        save_mask(temp / full_name, original)
        cat = obj["category_id"]
        box = mask_box(shown)
        boxes.append((box, classes[cat]))
        asset = assets[obj["asset_id"]]
        instances.append({"asset_id": obj["asset_id"], "category_id": cat, "class": classes[cat],
                          "bbox": xywh(box), "visible_area": int(shown.sum()), "original_area": int(original.sum()),
                          "mask": mask_name, "full_mask": full_name, "source": asset["source"],
                          "asset_approval": asset["approval"]})
    image.save(temp / "image.png")
    preview = overlay(image, visible, boxes)
    preview.thumbnail((900, 900))
    preview.save(temp / "overlay.jpg", quality=89)
    write_json(temp / "layout.json", layout)
    info = {"id": layout["id"], "method": "controlled_mask_based_copy_paste",
            "background": background, "instances": instances, "size": list(image.size),
            "image": "image.png", "overlay": "overlay.jpg", "layout": "layout.json",
            "phash": phash(image), "illumination": layout["illumination"],
            "review_status": "pending", "seed": layout["seed"]}
    write_json(temp / "scene.json", info)
    return info


def validate_scene(cfg, scene, directory, backgrounds, assets, asset_dir):
    layout = read_json(directory / scene["layout"])
    if layout["id"] != scene["id"] or layout["seed"] != scene["seed"]:
        raise Rejected("Layout/scene identity mismatch")
    background, ordered, full, visible, _ = geometry(cfg, layout, backgrounds, assets, asset_dir)
    if background != scene["background"] or layout["illumination"] != scene["illumination"]:
        raise Rejected("Background or illumination provenance mismatch")
    with Image.open(directory / scene["image"]) as image:
        image.load()
        if list(image.size) != background["size"] or list(image.size) != scene["size"] or phash(image) != scene["phash"]:
            raise Rejected("Invalid scene image dimensions or hash")
    if len(scene["instances"]) != len(ordered):
        raise Rejected("Layout/instance count mismatch")
    for obj, instance, original, shown in zip(ordered, scene["instances"], full, visible):
        asset = assets[obj["asset_id"]]
        if (obj["asset_id"] != instance["asset_id"] or obj["category_id"] != instance["category_id"]
                or asset["class"] != instance["class"] or asset["source"] != instance["source"]
                or asset["approval"] != instance["asset_approval"]):
            raise Rejected("Instance provenance or category mismatch")
        if (not np.array_equal(original, load_mask(directory / instance["full_mask"], scene["size"]))
                or not np.array_equal(shown, load_mask(directory / instance["mask"], scene["size"]))):
            raise Rejected("Stored masks differ from layout geometry")
        if (instance["bbox"] != xywh(mask_box(shown)) or int(shown.sum()) != instance["visible_area"]
                or int(original.sum()) != instance["original_area"]):
            raise Rejected("Mask and annotation mismatch")
