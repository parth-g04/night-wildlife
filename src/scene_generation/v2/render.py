"""Ground-aware mask placement, local harmonization, and visible annotations."""
from functools import lru_cache
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..composition import Rejected, approved, xywh, yolo_row
from ..datasets import phash
from ..library import load_mask, mask_box, overlay, save_mask
from ..storage import digest, safe_id, write_json
from .assets import contact


def perspective_height(y, ground, cfg, prior):
    d = max(0, min(1, (y - ground[1]) / (ground[3] - ground[1])))
    return prior * (cfg["far_height"] + (cfg["near_height"] - cfg["far_height"])
                    * d ** cfg["perspective_exponent"])


def source_keys(item):
    row = item["source"]
    return {(row["dataset"], row["image_id"].casefold()), ("pixels", row["pixel_sha256"])}


def luma(rgb):
    return rgb @ np.array([.299, .587, .114], dtype=np.float32)


def border(mask, name, width=3):
    binary = Image.fromarray(mask.astype(np.uint8) * 255)
    method = ImageFilter.MinFilter if name == "inner" else ImageFilter.MaxFilter
    morph = np.asarray(binary.filter(method(width))) > 0
    return (mask & ~morph) if name == "inner" else (morph & ~mask)


def harmonize(rgb, mask, background, usable, style, settings, seed):
    foreground = rgb.astype(np.float32)
    local = background[usable].astype(np.float32)
    if len(local) < 32:
        raise Rejected("Insufficient unobstructed background samples")
    source = luma(foreground[mask])
    reference = luma(local)
    low, high = np.percentile(reference, [15, 85])
    target = float(np.clip(np.median(reference) + (7 if style == "ir" else 3), 22, 215))
    source_median = float(np.median(source))
    gain = float(np.clip((high-low) / max(np.ptp(np.percentile(source, [15, 85])), 10),
                         *settings["contrast_range"]))
    offset = float(np.clip((target-source_median) * settings["luma_strength"], -75, 65))
    gamma = float(np.clip(1 + (source_median-target) / 500, *settings["gamma_range"]))
    incoming = luma(foreground)
    tone = np.clip((incoming-source_median)*gain + source_median + offset, 0, 255)
    tone = (tone / 255) ** gamma * 255
    # Soft highlight and shadow compression retains small variations near the limits.
    tone = np.where(tone < 16, 8 + tone/2, np.where(tone > 239, 239 + (tone-239)/2, tone))
    if style == "ir":
        result = np.repeat(tone[:, :, None], 3, axis=2)
        delta = np.zeros(3)
    else:
        ref_chroma = local - reference[:, None]
        src_chroma = foreground[mask] - source[:, None]
        delta = np.clip((np.median(ref_chroma, axis=0) - np.median(src_chroma, axis=0))
                        * settings["channel_strength"], -16, 16)
        chroma = foreground - incoming[:, :, None] + delta
        headroom = np.minimum(tone-4, 251-tone)[:, :, None]
        result = tone[:, :, None] + np.clip(chroma, -headroom, headroom)
    shifts = np.abs(reference - np.median(reference))
    noise = float(np.clip(np.percentile(shifts, 20) * .12, 0, 2))
    result += np.random.default_rng(seed).normal(0, noise, mask.shape)[:, :, None]
    result = np.clip(result, 0, 255)
    return result, dict(samples=len(local), local_luma=float(np.median(reference)),
                        original_luma=source_median, matched_luma=float(np.median(luma(result[mask]))),
                        contrast_gain=gain, luma_offset=offset, gamma=gamma, channel_delta=delta.tolist(),
                        noise_sigma=noise, style=style)


class SceneGenerator:
    """Reusable generator. Construct with `load_generator` to verify published inputs."""

    def __init__(self, cfg, animals, backgrounds, measurements):
        self.cfg = cfg
        self.assets = {a["id"]: a for a in animals if measurements[a["id"]]["eligible"]}
        self.backgrounds = {bg["id"]: bg for bg in backgrounds}
        self.measurements = measurements

    @lru_cache(maxsize=64)
    def asset(self, key):
        item = self.assets[key]
        directory = self.cfg["source_run"] / "assets"
        with Image.open(directory / item["rgba"]) as picture:
            rgba = picture.convert("RGBA")
        mask = Image.fromarray(load_mask(directory / item["mask"], item["size"]).astype(np.uint8)*255)
        return rgba, mask

    @lru_cache(maxsize=32)
    def background(self, key):
        item = self.backgrounds[key]
        with Image.open(self.cfg["source_run"] / "backgrounds" / item["image"]) as picture:
            image = picture.convert("RGB")
        if list(image.size) != item["size"]:
            raise ValueError("Background dimensions changed")
        return np.asarray(image)

    def bounds(self, background):
        x0, y0, x1, y1 = background["ground"]
        margin = self.cfg["placement"]["ground_margin"]
        return x0+(x1-x0)*margin, y0+(y1-y0)*margin, x1-(x1-x0)*margin, y1-(y1-y0)*margin

    def compatible(self, item, background):
        if (item["source"]["dataset"] != self.cfg["animal_dataset"]
                or background["source"]["dataset"] != self.cfg["background_dataset"]
                or item["illumination"] != background["illumination"]
                or source_keys(item) & source_keys(background)):
            return False
        rules = self.cfg["placement"]
        _, top, _, bottom = self.bounds(background)
        prior = self.cfg["layout"]["relative_size"].get(item["class"], 1)
        width, height = background["size"]
        aw, ah = item["size"]
        lower = max((rules["min_dimensions"][0]-.5)/aw, (rules["min_dimensions"][1]-.5)/ah)
        upper = min(rules["max_upscale"], (width-2)/aw, rules["max_height_fraction"]*height/ah)
        smallest = perspective_height(top, background["ground"], rules, prior)*height/ah*(1-rules["jitter"])
        largest = perspective_height(bottom, background["ground"], rules, prior)*height/ah*(1+rules["jitter"])
        return max(lower, smallest) <= min(upper, largest)

    def geometry(self, layout, render=False):
        safe_id(layout["id"])
        bg = self.backgrounds[layout["background_id"]]
        approved(bg)
        rules = self.cfg["placement"]
        w, h = bg["size"]
        source = self.background(bg["id"])
        x0, y0, x1, y1 = self.bounds(bg)
        objects = layout["objects"]
        style = layout["illumination"]
        if (style != bg["illumination"] or len(objects) != layout["expected_count"]
                or len(objects) > self.cfg["layout"]["max_animals"]):
            raise Rejected("Incompatible style or requested count")
        ordered = sorted(objects, key=lambda obj: (obj["position"][1], obj["position"][0]))
        if len({obj["asset_id"] for obj in ordered}) != len(ordered):
            raise Rejected("Repeated asset")
        used_sources = source_keys(bg)
        masks, patches, anchors = [], [], []
        max_overlap = 0
        for obj in ordered:
            item = self.assets[obj["asset_id"]]
            approved(item)
            if not self.compatible(item, bg) or item["source_class_id"] != obj["category_id"]:
                raise Rejected("Incompatible asset class or illumination")
            keys = source_keys(item)
            if keys & used_sources:
                raise Rejected("Repeated original source image")
            used_sources.update(keys)
            x, y = obj["position"]
            if not x0 <= x <= x1 or not y0 <= y <= y1:
                raise Rejected("Contact outside safe ground")
            if any(np.hypot(x-xp, y-yp) < rules["min_spacing"] for xp, yp in anchors):
                raise Rejected("Insufficient contact spacing")
            prior = self.cfg["layout"]["relative_size"].get(item["class"], 1)
            fraction = perspective_height(y, bg["ground"], rules, prior) * obj["scale_jitter"]
            if not 1-rules["jitter"] <= obj["scale_jitter"] <= 1+rules["jitter"]:
                raise Rejected("Scale jitter outside configured limits")
            scale = h*fraction / item["size"][1]
            sw, sh = (round(side*scale) for side in item["size"])
            if (scale > rules["max_upscale"] or sh/h > rules["max_height_fraction"]
                    or sw < rules["min_dimensions"][0] or sh < rules["min_dimensions"][1]):
                raise Rejected("Perspective size outside configured bounds")
            rgb, binary = self.asset(item["id"])
            if obj["reflect"]:
                binary = binary.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            patch = np.asarray(binary.resize((sw, sh), Image.Resampling.NEAREST)) > 0
            ax, ay, support = contact(patch)
            cx, cy = round(x*(w-1)), round(y*(h-1))
            left, top = cx-ax, cy-ay
            if left <= 0 or top <= 0 or left+sw >= w or top+sh >= h:
                raise Rejected("Frame truncation")
            fy, fx = np.where(patch)
            foot = fx[fy >= ay-max(1, round(sh*.04))] + left
            if foot.min() < x0*(w-1) or foot.max() > x1*(w-1):
                raise Rejected("Footprint crosses approved ground boundary")
            support_band = source[max(0, cy-1):cy+4, foot.min():foot.max()+1]
            contact_edge = float(np.percentile(np.abs(np.diff(luma(support_band), axis=0)), 90))
            if contact_edge > rules["max_ground_edge"] or support < self.cfg["asset_quality"]["min_contact_support"]:
                raise Rejected("Uncertain ground contact or unsuitable local boundary")
            full = np.zeros((h, w), dtype=bool)
            full[top:top+sh, left:left+sw] = patch
            for other in masks:
                overlap = int((other & full).sum()) / min(int(other.sum()), int(full.sum()))
                max_overlap = max(max_overlap, overlap)
                if overlap > rules["max_overlap"]:
                    raise Rejected("Transformed masks overlap excessively")
            masks.append(full)
            anchors.append((x, y))
            resized = rgb.resize((sw, sh), Image.Resampling.LANCZOS).convert("RGB") if render else None
            patches.append((left, top, resized, patch, dict(contact_px=[cx, cy], ground_edge=contact_edge,
                            contact_support=support, height_fraction=sh/h, scale=scale)))
        covered = np.zeros((h, w), dtype=bool)
        visible = []
        for full in reversed(masks):
            shown = full & ~covered
            if shown.sum() < self.cfg["layout"]["min_visible_pixels"] or shown.sum()/full.sum() < rules["min_visibility"]:
                raise Rejected("Insufficient visible instance area")
            covered |= full
            visible.append(shown)
        return ordered, masks, visible[::-1], patches, max_overlap

    def layout(self, *, categories, background_id, seed, placements=None, scene_id=None, asset_ids=None):
        bg = self.backgrounds[background_id]
        rng = random.Random(seed)
        categories = list(categories)
        if (len(categories) > self.cfg["layout"]["max_animals"]
                or (placements is not None and len(placements) != len(categories))):
            raise ValueError("Check the configured animal count and provide one position per animal")
        if asset_ids is not None and len(asset_ids) != len(categories):
            raise ValueError("Provide one asset per category")
        limits = self.cfg["placement"]
        for _ in range(limits["attempts"]):
            used, objects = source_keys(bg), []
            x0, y0, x1, y1 = self.bounds(bg)
            for i, category in enumerate(categories):
                options = [a for _, a in sorted(self.assets.items()) if a["class"] == category
                           and (asset_ids is None or a["id"] == asset_ids[i])
                           and self.compatible(a, bg) and not source_keys(a) & used]
                if not options:
                    raise Rejected(f"Insufficient reviewed {category} assets for {bg['illumination']}")
                asset = rng.choice(options)
                used.update(source_keys(asset))
                point = placements[i] if placements is not None else (rng.uniform(x0, x1), rng.uniform(y0, y1))
                objects.append(dict(asset_id=asset["id"], category_id=asset["source_class_id"],
                                    position=list(point), scale_jitter=rng.uniform(1-limits["jitter"], 1+limits["jitter"]),
                                    reflect=bool(rng.getrandbits(1))))
            result = dict(id=scene_id or f"v2_{digest([seed, background_id, objects])[:16]}", seed=seed,
                          background_id=background_id, illumination=bg["illumination"],
                          expected_count=len(categories), objects=objects)
            try:
                self.geometry(result)
                return result
            except Rejected as exc:
                failure = str(exc)
        raise Rejected(failure)

    def render(self, layout):
        objects, full, visible, patches, overlap = self.geometry(layout, render=True)
        background = self.backgrounds[layout["background_id"]]
        original = self.background(background["id"])
        image = Image.fromarray(original.copy())
        style = layout["illumination"]
        union = np.logical_or.reduce(full) if full else np.zeros(original.shape[:2], dtype=bool)
        composed = np.zeros(original.shape[:2], dtype=bool)
        instances, boxes = [], []
        settings = self.cfg["appearance"]
        for i, (obj, patch_info, shown, mask) in enumerate(zip(objects, patches, visible, full)):
            left, top, rgb, patch, metrics = patch_info
            h, w = patch.shape
            pad = max(8, round(max(h, w)*.14))
            xa, ya = max(0, left-pad), max(0, top-pad)
            xb, yb = min(image.width, left+w+pad), min(image.height, top+h+pad)
            result, applied = harmonize(np.asarray(rgb), patch, original[ya:yb, xa:xb],
                                        ~union[ya:yb, xa:xb], style, settings, layout["seed"]+i)
            local_patch = original[top:top+h, left:left+w]
            edge = border(patch, "inner")
            result[edge] = .85*result[edge] + .15*local_patch[edge]
            alpha = Image.fromarray(patch.astype(np.uint8)*255)
            radius = float(np.clip(min(h, w)*settings["edge_radius_fraction"], .45, 1.8))
            soft = np.asarray(alpha.filter(ImageFilter.GaussianBlur(radius)))
            prior = composed[top:top+h, left:left+w]
            alpha = Image.fromarray(np.where(patch, np.where(prior, 255, np.maximum(soft, 151)), 0)
                                    .astype(np.uint8))
            shadow = settings["shadow_strength"] * (1 if style == "rgb" else .45)
            cx, cy = metrics["contact_px"]
            hw, hh = max(3, round(w*.20)), max(1, round(h*.024))
            shaded = Image.new("L", (2*hw+5, 2*hh+5))
            ImageDraw.Draw(shaded).ellipse((2, 2, 2*hw+2, 2*hh+2), fill=round(255*shadow))
            shaded = shaded.filter(ImageFilter.GaussianBlur(.8))
            image.paste((0, 0, 0), (cx-hw-2, cy-hh-1, cx+hw+3, cy+hh+4), shaded)
            image.paste(Image.fromarray(result.astype(np.uint8)), (left, top), alpha)
            composed |= mask
            animal = self.assets[obj["asset_id"]]
            box = mask_box(shown)
            boxes.append((box, animal["class"]))
            instances.append(dict(asset_id=animal["id"], category_id=obj["category_id"], **{
                "class": animal["class"]}, bbox=xywh(box), visible_area=int(shown.sum()),
                original_area=int(mask.sum()), mask=f"visible_{i}.png", full_mask=f"full_{i}.png",
                source=animal["source"], asset_approval=animal["approval"], placement=metrics,
                anatomy_review=animal["anatomy_review"],
                asset_warnings=self.measurements[animal["id"]]["warnings"],
                appearance={**applied, "edge_radius": radius, "shadow_strength": shadow}))
        scene = dict(id=layout["id"], method="controlled_mask_based_copy_paste", version=2,
                     background=background, instances=instances, size=list(image.size), image="image.png",
                     overlay="overlay.png", layout="layout.json", phash=phash(image), illumination=style,
                     pair_overlap=overlap, review_status="pending", seed=layout["seed"])
        return image, overlay(image, visible, boxes), scene, full, visible

    def generate(self, *, categories, background_id, seed=42, style=None, placements=None):
        """Return PIL image, full-size overlay, YOLO boxes, COCO-style boxes and provenance."""
        if style is not None and style != self.backgrounds[background_id]["illumination"]:
            raise ValueError("Select a reviewed background with the requested illumination")
        layout = self.layout(categories=categories, background_id=background_id, seed=seed, placements=placements)
        image, annotated, scene, _, _ = self.render(layout)
        return dict(image=image, annotated=annotated, scene=scene, layout=layout,
                    yolo=[yolo_row(row["category_id"], row["bbox"], scene["size"]) for row in scene["instances"]],
                    coco=[dict(category_id=row["category_id"]+1, bbox=row["bbox"], area=row["visible_area"])
                          for row in scene["instances"]])

    def save(self, layout, dest):
        image, annotated, scene, full, visible = self.render(layout)
        image.save(dest / scene["image"])
        annotated.save(dest / scene["overlay"])
        for item, mask, shown in zip(scene["instances"], full, visible):
            save_mask(dest / item["full_mask"], mask)
            save_mask(dest / item["mask"], shown)
        write_json(dest / scene["layout"], layout)
        write_json(dest / "scene.json", scene)
