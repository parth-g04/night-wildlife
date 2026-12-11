"""Deterministic proposal, common image checks, and diversity selection."""
from collections import Counter, defaultdict
import random

import numpy as np
from PIL import Image, ImageDraw

from ..composition import Rejected, xywh
from ..datasets import image_details, overlap_audit
from ..library import load_mask, mask_box
from ..storage import read_json
from .assets import contact
from .render import border, luma, source_keys


def distinct_assets(options):
    used = set()
    for asset in options:
        keys = source_keys(asset)
        if not keys & used:
            yield asset
            used.update(keys)


def compatibility(generator):
    cfg = generator.cfg
    pairs = {}
    report = {}
    for style in cfg["layout"]["styles"]:
        assets = [a for _, a in sorted(generator.assets.items()) if a["illumination"] == style]
        backgrounds = []
        for key, bg in sorted(generator.backgrounds.items()):
            if bg["illumination"] != style:
                continue
            options = [a for a in assets if generator.compatible(a, bg)]
            capacity = min(cfg["layout"]["max_animals"], sum(1 for _ in distinct_assets(options)))
            pairs[key] = (options, capacity)
            backgrounds.append(dict(id=key, dataset=bg["source"]["dataset"],
                                    location=bg["source"]["location"], compatible_assets=len(options),
                                    compatible_asset_ids=[a["id"] for a in options],
                                    max_distinct_animals=capacity))
        report[style] = dict(eligible_assets=len(assets), eligible_backgrounds=len(backgrounds),
                             positive_compatible_backgrounds=sum(b["max_distinct_animals"] > 0 for b in backgrounds),
                             backgrounds=backgrounds)
    available = {asset["class"] for options, _ in pairs.values() for asset in options}
    return pairs, {"positive_ready": any(capacity for _, capacity in pairs.values()), "by_style": report,
                   "missing_compatible_classes": sorted(
                       set(cfg["datasets"][cfg["animal_dataset"]]["classes"].values()) - available)}


def proposals(generator, budget, pairs=None):
    cfg = generator.cfg
    if pairs is None:
        pairs, _ = compatibility(generator)
    max_count = max((capacity for _, capacity in pairs.values()), default=0)
    rng = random.Random(cfg["seed"])
    categories = sorted({a["class"] for a in generator.assets.values()})
    backgrounds, animals, locations, counts, classes, style_uses = (Counter() for _ in range(6))
    negative_bgs = set()
    layouts, failures = [], []
    for n in range(budget):
        ident = f"v2_{n+1:04d}"
        negative = (n == 0 or int(n*cfg["negative_fraction"]) > int((n-1)*cfg["negative_fraction"]))
        if not cfg["negative_fraction"]:
            negative = False
        seed = rng.getrandbits(64)
        if negative and not set(pairs) - negative_bgs:
            failures.append(dict(id=ident, reason="No compatible distinct approved background", negative=True))
            continue
        if not negative and not max_count:
            failures.append(dict(id=ident, reason="No eligible positive asset/background pairing", negative=False))
            continue
        wanted_count = 0 if negative else min(range(1, max_count+1), key=lambda count: (counts[count], count))
        wanted_class = min(categories, key=lambda cat: (classes[cat], cat)) if categories else None
        rejected_counts = []
        for count in (range(wanted_count, 0, -1) if wanted_count else (0,)):
            choices = [generator.backgrounds[key] for key, (_, cap) in sorted(pairs.items())
                       if (key not in negative_bgs if negative else cap >= count)]
            rng.shuffle(choices)
            choices.sort(key=lambda bg: (
                int(not negative and all(a["class"] != wanted_class for a in pairs[bg["id"]][0])),
                style_uses[bg["illumination"]], locations[bg["source"]["location"]], backgrounds[bg["id"]]))
            bg = choices[0]
            options = list(pairs[bg["id"]][0])
            rng.shuffle(options)
            options.sort(key=lambda a: (a["class"] != wanted_class, classes[a["class"]], animals[a["id"]]))
            chosen = list(distinct_assets(options))[:count]
            try:
                layout = generator.layout(categories=[a["class"] for a in chosen], background_id=bg["id"],
                                          seed=seed, scene_id=ident, asset_ids=[a["id"] for a in chosen])
            except Rejected as exc:
                rejected_counts.append({"count": count, "background": bg["id"], "reason": str(exc)})
                continue
            layouts.append({**layout, "requested_count": wanted_count, "placement_retries": rejected_counts})
            if negative:
                negative_bgs.add(bg["id"])
            for a in chosen:
                animals[a["id"]] += 1
                classes[a["class"]] += 1
            backgrounds[bg["id"]] += 1
            locations[bg["source"]["location"]] += 1
            style_uses[bg["illumination"]] += 1
            break
        else:
            failures.append(dict(id=ident, reason=rejected_counts[-1]["reason"], requested_count=wanted_count,
                                 placement_retries=rejected_counts, negative=negative))
        counts[wanted_count] += 1
    return layouts, failures


def common_checks(scene, directory, background, cfg):
    """Measurements defined identically for stored V1 and V2 masks and images."""
    with Image.open(directory / scene["image"]) as photo:
        rgb = np.asarray(photo.convert("RGB"), dtype=np.float32)
    if rgb.shape[:2] != tuple(scene["size"][::-1]) or background.shape != rgb.shape:
        raise Rejected("Image/background geometry mismatch")
    full = [load_mask(directory / row["full_mask"], scene["size"]) for row in scene["instances"]]
    visible = [load_mask(directory / row["mask"], scene["size"]) for row in scene["instances"]]
    union = np.logical_or.reduce(full) if full else np.zeros(rgb.shape[:2], bool)
    area, edge_delta, luma_delta, visibility, heights = [], [], [], [], []
    ground_bad = truncated = annotations_bad = missing_local = 0
    overlap = 0
    w, h = scene["size"]
    ground = scene["background"]["ground"]
    grey, bgrey = luma(rgb), luma(background.astype(np.float32))
    covered = np.zeros(rgb.shape[:2], bool)
    for i in range(len(full)-1, -1, -1):
        row, mask, shown = scene["instances"][i], full[i], visible[i]
        expected = mask & ~covered
        covered |= mask
        if (not mask.any() or not shown.any() or not np.array_equal(expected, shown)
                or mask.sum() != row["original_area"] or shown.sum() != row["visible_area"]
                or xywh(mask_box(shown)) != row["bbox"]):
            annotations_bad += 1
            continue
        cx, cy, _ = contact(mask)
        ground_bad += int(not (ground[0] <= cx/(w-1) <= ground[2] and ground[1] <= cy/(h-1) <= ground[3]))
        x0, y0, x1, y1 = mask_box(mask)
        truncated += int(x0 == 0 or y0 == 0 or x1 == w or y1 == h)
        heights.append((y1-y0)/h)
        pad = max(8, round(max(x1-x0, y1-y0)*.15))
        crop = np.s_[max(0, y0-pad):min(h, y1+pad), max(0, x0-pad):min(w, x1+pad)]
        nearby = bgrey[crop][~union[crop]]
        if len(nearby) < 32:
            missing_local += 1
        else:
            luma_delta.append(abs(float(np.median(grey[shown]))-float(np.median(nearby))))
        rim = border(shown[crop], "inner")
        outer = border(shown[crop], "outer") & ~union[crop]
        if rim.any() and outer.any():
            edge_delta.append(abs(float(np.median(grey[crop][rim]))-float(np.median(bgrey[crop][outer]))))
        visibility.append(float(shown.sum()/mask.sum()))
        area.append(int(shown.sum()))
        for other in full[:i]:
            if other.any():
                overlap = max(overlap, int((other & mask).sum())/min(int(other.sum()), int(mask.sum())))
    return dict(contact_violations=ground_bad, truncation_flags=truncated, invalid_annotations=annotations_bad,
                missing_local_samples=missing_local, max_mask_overlap=overlap, min_visibility=min(visibility, default=1),
                min_visible_area=min(area, default=0), height_fractions=heights,
                max_luma_delta=max(luma_delta, default=0), max_edge_delta=max(edge_delta, default=0))


def assess(scene, directory, generator):
    cfg = generator.cfg
    layout = read_json(directory / scene["layout"])
    objs, full, visible, patches, _ = generator.geometry(layout)
    if (len(objs) != len(scene["instances"]) or scene["id"] != layout["id"]
            or scene["seed"] != layout["seed"] or scene["illumination"] != layout["illumination"]
            or scene["background"] != generator.backgrounds[layout["background_id"]]):
        raise Rejected("Layout and scene provenance differ")
    for obj, item, patch, mask, shown in zip(objs, scene["instances"], patches, full, visible):
        source = generator.assets[obj["asset_id"]]
        if (item["asset_id"], item["source"], item["asset_approval"], item["category_id"],
                item["placement"], item["class"], item["anatomy_review"]) != (
                source["id"], source["source"], source["approval"], obj["category_id"], patch[4],
                source["class"], source["anatomy_review"]):
            raise Rejected("Instance provenance differs")
        if (not np.array_equal(mask, load_mask(directory / item["full_mask"], scene["size"]))
                or not np.array_equal(shown, load_mask(directory / item["mask"], scene["size"]))):
            raise Rejected("Stored mask differs from transformed asset geometry")
    background = generator.background(layout["background_id"])
    if not objs:
        with Image.open(directory / scene["image"]) as image:
            if not np.array_equal(image.convert("RGB"), background):
                raise Rejected("Negative image differs from the approved background")
    measures = common_checks(scene, directory, background, cfg)
    rules = cfg["screening"]
    flags = sorted({flag for row in scene["instances"] for flag in row["asset_warnings"]})
    reasons = [name for flag, name in (
        (measures["contact_violations"], "ground_contact_violation"),
        (measures["truncation_flags"], "frame_truncation"),
        (measures["invalid_annotations"], "annotation_mismatch"),
        (measures["max_mask_overlap"] > cfg["placement"]["max_overlap"], "mask_overlap_violation"),
        (measures["min_visibility"] < cfg["placement"]["min_visibility"], "low_visibility"),
        (measures["max_luma_delta"] > rules["max_luma_delta"], "severe_luminance_mismatch"),
    ) if flag]
    flags.extend(name for flag, name in (
        (measures["max_luma_delta"] > rules["warn_luma_delta"], "local_luminance_mismatch"),
        (measures["max_edge_delta"] > rules["warn_edge_delta"], "high_edge_contrast"),
        (measures["missing_local_samples"], "limited_local_background_samples"),
    ) if flag)
    return measures, flags, reasons


def screen(generator, scenes, work, held, target):
    cfg = generator.cfg
    rules = cfg["screening"]
    rows, candidates, image_info = {}, [], []
    for scene in scenes:
        ident = scene["id"]
        path = work / ident
        try:
            metrics, flags, reasons = assess(scene, path, generator)
        except (Rejected, ValueError, OSError, KeyError) as exc:
            metrics, flags, reasons = {}, [], [str(exc)]
        rows[ident] = dict(id=ident, measurements=metrics, flags=flags, exclusion_reasons=reasons,
                           status="automatically_excluded" if reasons else
                           ("closer_inspection" if flags else "eligible_for_review"))
        if not reasons:
            _, perceptual, pixel = image_details(path / scene["image"])
            if perceptual != scene["phash"]:
                raise ValueError(f"Changed rendered perceptual hash: {ident}")
            image_info.append(dict(id=ident, pixel_sha256=pixel, phash=perceptual, split="train", dataset="v2"))
            candidates.append(scene)
    blocked = set(overlap_audit([*held, *image_info], rules["near_duplicate_distance"])["blocked_training_ids"])
    fingerprints = {row["id"]: row["pixel_sha256"] for row in image_info}
    exact, thumbnails = set(), {}
    diverse = []
    for scene in sorted(candidates, key=lambda s: (len(rows[s["id"]]["flags"]), s["id"])):
        ident = scene["id"]
        row = rows[ident]
        if ident in blocked:
            row["exclusion_reasons"].append("held_out_pixel_or_perceptual_overlap")
        elif fingerprints[ident] in exact:
            row["exclusion_reasons"].append("duplicate_image")
        else:
            with Image.open(work / ident / scene["image"]) as im:
                thumb = np.asarray(im.convert("RGB").resize((48, 48)), dtype=np.float32)
            near = [key for key, (p, image) in thumbnails.items()
                    if (p ^ scene["phash"]).bit_count() <= rules["near_duplicate_distance"]
                    and np.abs(image-thumb).mean() <= rules["near_duplicate_mae"]]
            if near:
                row["exclusion_reasons"].append("near_duplicate_image")
                row["duplicate_of"] = near[0]
            else:
                exact.add(fingerprints[ident])
                thumbnails[ident] = (scene["phash"], thumb)
                diverse.append(scene)
        if row["exclusion_reasons"]:
            row["status"] = "automatically_excluded"
    use_asset, use_bg, use_class, use_location, use_style, use_count = (Counter() for _ in range(6))
    negative_target = min(target, round(target*cfg["negative_fraction"]))
    chosen = []
    for negative, limit in ((True, negative_target), (False, target-negative_target)):
        options = [scene for scene in diverse if (not scene["instances"]) == negative]
        for _ in range(limit):
            options = [scene for scene in options if use_bg[scene["background"]["id"]] < rules["max_background_reuse"]
                       and all(use_asset[i["asset_id"]] < rules["max_asset_reuse"] for i in scene["instances"])]
            if not options:
                break
            def order(scene):
                bg, instances = scene["background"], scene["instances"]
                return (len(rows[scene["id"]]["flags"]), use_style[scene["illumination"]],
                        use_count[len(instances)], min((use_class[i["class"]] for i in instances), default=0),
                        use_location[bg["source"]["location"]], use_bg[bg["id"]],
                        sum(use_asset[i["asset_id"]] for i in instances), scene["id"])
            scene = min(options, key=order)
            options.remove(scene)
            use_bg[scene["background"]["id"]] += 1
            use_location[scene["background"]["source"]["location"]] += 1
            use_style[scene["illumination"]] += 1
            use_count[len(scene["instances"])] += 1
            for item in scene["instances"]:
                use_asset[item["asset_id"]] += 1
                use_class[item["class"]] += 1
            chosen.append(scene)
    chosen.sort(key=lambda scene: (len(rows[scene["id"]]["flags"]), scene["id"]))
    for priority, scene in enumerate(chosen, 1):
        rows[scene["id"]]["review_priority"] = priority
    for scene in diverse:
        row = rows[scene["id"]]
        if "review_priority" not in row:
            if (use_bg[scene["background"]["id"]] >= rules["max_background_reuse"]
                    or any(use_asset[i["asset_id"]] >= rules["max_asset_reuse"] for i in scene["instances"])):
                row["flags"].append("reuse_cap_reached")
            row["selection_note"] = "outside_diversity_or_count_budget"
    return chosen, list(rows.values())


def distribution(scenes):
    return {"category_counts": dict(Counter(obj["class"] for s in scenes for obj in s["instances"])),
            "animal_counts": dict(Counter(len(s["instances"]) for s in scenes)),
            "illumination": dict(Counter(s["illumination"] for s in scenes)),
            "distinct_assets": len({obj["asset_id"] for s in scenes for obj in s["instances"]}),
            "distinct_backgrounds": len({s["background"]["id"] for s in scenes}),
            "distinct_locations": len({s["background"]["source"]["location"] for s in scenes})}


def comparison_sheets(old, new, v1_root, work, dest):
    for page, start in enumerate(range(0, min(len(old), len(new), 24), 6), 1):
        pairs = list(zip(old[start:start+6], new[start:start+6]))
        sheet = Image.new("RGB", (720, 200*len(pairs)), "#171d22")
        draw = ImageDraw.Draw(sheet)
        for row, pair in enumerate(pairs):
            for col, (item, root) in enumerate(zip(pair, (v1_root, work))):
                with Image.open(root / item["id"] / item["image"]) as im:
                    picture = im.convert("RGB")
                    picture.thumbnail((350, 174))
                sheet.paste(picture, (col*360, row*200+21))
                draw.text((col*360+3, row*200+3), f"V{col+1} {item['id']}", fill="white")
        sheet.save(dest / f"comparison_{page:02d}.jpg", quality=91)
