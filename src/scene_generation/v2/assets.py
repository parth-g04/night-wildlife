"""Measure approved masks and verify their V1 lineage."""
from collections import Counter, deque

import numpy as np
from PIL import Image, ImageDraw

from ..datasets import source_image, split_index, training
from ..library import load_mask, mask_box, validate_ground
from ..review import decisions
from ..storage import assert_file, digest, read_json, stage_input


def lineage(cfg):
    root = cfg["source_run"]
    stages = ("inspect-datasets", "segment", "assets", "backgrounds", "review-masks", "review-backgrounds")
    fingerprints = {name: stage_input(root / name) for name in stages}
    audit = read_json(root / "inspect-datasets/_complete.json")["recipe"]["inputs"]
    splits = {}
    for name in {cfg["animal_dataset"], cfg["background_dataset"]}:
        spec = cfg["datasets"][name]
        assert_file(spec["split_manifest"], audit["split_manifests"][name])
        splits[name] = split_index(spec)
    audit_report = read_json(root / "inspect-datasets/report.json")
    blocked = set(audit_report["blocked_training_ids"])
    records = read_json(root / "inspect-datasets/items.json")
    inventory = {row["id"]: row for row in records}
    if digest(records) != audit["inventory_sha256"] or len(inventory) != len(records):
        raise ValueError("V1 inventory differs from the audited inputs")

    def verify_source(row, dataset):
        training(row)
        if row["dataset"] != dataset or row["id"] in blocked or inventory.get(row["id"]) != row:
            raise ValueError(f"Source is outside the audited train inventory: {row['id']}")
        identities, locations = splits[dataset]
        location = row["location"]
        if locations.get(location) != "train" or identities.get(
                row["image_id"].casefold(), (location, "train")) != (location, "train"):
            raise ValueError(f"Held-out source ID or camera: {row['image_id']}")
        return source_image(row)

    approvals = {}
    for kind in ("masks", "backgrounds"):
        approvals[kind], fingerprints[f"{kind}_approval_sha256"] = decisions(
            root / f"review-{kind}", root / "approvals" / f"{kind}.csv", kind)
    asset_marker = read_json(root / "assets/_complete.json")
    background_marker = read_json(root / "backgrounds/_complete.json")
    recipe = asset_marker["recipe"]["inputs"]
    for name in ("segment", "review-masks", "masks_approval_sha256"):
        if recipe[name] != fingerprints[name]:
            raise ValueError(f"V1 assets reference changed {name}")
    background_recipe = read_json(root / "review-backgrounds/_complete.json")["recipe"]["inputs"]
    if background_recipe["backgrounds"] != fingerprints["backgrounds"]:
        raise ValueError("V1 background approvals refer to a different background stage")
    originals = {item["id"]: item for item in read_json(root / "segment/items.json")}
    mask_work = read_json(root / "segment/work.json")
    checked_folders = set()
    animals, backgrounds = [], []
    for asset in read_json(root / "assets/items.json"):
        if (not all(asset[key] in asset_marker["files"] for key in ("rgba", "mask"))
                or asset["approval"] != approvals["masks"].get(asset["id"])
                or asset["review_status"] != "accept" or asset["quality"]["flags"]
                or (asset["segmentation"]["backend"] == "fixture" and not cfg.get("fixture_mode"))):
            raise ValueError(f"Invalid V1 asset approval: {asset['id']}")
        image = verify_source(asset["source"], cfg["animal_dataset"])
        original = originals[asset["id"]]
        folder = root / "mask-work" / original["folder"]
        if original["folder"] not in checked_folders:
            if stage_input(folder) != mask_work[original["folder"]]:
                raise ValueError(f"Approved SAM mask work changed: {folder}")
            checked_folders.add(original["folder"])
        binary = load_mask(folder / original["mask"], image.size)
        cropped = load_mask(root / "assets" / asset["mask"], asset["size"])
        x0, y0, x1, y1 = asset["crop_box"]
        if (original["source"] != asset["source"] or original["source_class_id"] != asset["source_class_id"]
                or mask_box(binary) != asset["crop_box"]
                or not np.array_equal(binary[y0:y1, x0:x1], cropped)):
            raise ValueError(f"Approved SAM mask and extracted asset disagree: {asset['id']}")
        animals.append(asset)
    for bg in read_json(root / "backgrounds/items.json"):
        approval = approvals["backgrounds"].get(bg["id"])
        if approval is None:
            continue
        if bg["image"] not in background_marker["files"]:
            raise ValueError(f"Approved background is absent from its completed manifest: {bg['id']}")
        verify_source(bg["source"], cfg["background_dataset"])
        if bg["method"] != "empty_photo" or not bg["source"]["image_level_empty"]:
            continue
        backgrounds.append({**bg, "review_status": "accept", "approval": approval,
                            "ground": validate_ground(approval["ground"] or bg["ground"])})
    if not backgrounds:
        raise ValueError("No reviewed empty training background is available")
    held = [row for row in inventory.values() if row["split"] in {"val", "test"}]
    return fingerprints, animals, backgrounds, held


def longest_run(line):
    cuts = np.flatnonzero(np.diff(np.r_[False, line, False]))
    return int(np.max(cuts[1::2] - cuts[::2], initial=0))


def mask_defects(mask):
    # Flood the exterior at native resolution so resizing cannot close thin openings.
    # fromarray can expose read-only storage and Pillow's floodfill then returns without writing.
    padded = np.pad(mask, 1).astype(np.uint8) * 255
    flood = Image.frombytes("L", (padded.shape[1], padded.shape[0]), padded.tobytes())
    ImageDraw.floodfill(flood, (0, 0), 128)
    enclosed = int(np.count_nonzero(np.asarray(flood) == 0))
    foreground = int(mask.sum())
    sampled = Image.fromarray(mask.astype(np.uint8) * 255)
    sampled.thumbnail((128, 128), Image.Resampling.NEAREST)
    small = np.asarray(sampled) > 0
    remaining = np.pad(small, 1)
    total = int(remaining.sum())
    largest = 0
    for y, x in np.argwhere(remaining):
        if not remaining[y, x]:
            continue
        remaining[y, x] = False
        queue = deque([(y, x)])
        size = 0
        while queue:
            i, j = queue.popleft()
            size += 1
            for a, b in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
                if remaining[a, b]:
                    remaining[a, b] = False
                    queue.append((a, b))
        largest = max(largest, size)
    return 1 - largest / max(total, 1), enclosed / max(foreground + enclosed, 1)


def contact(mask):
    ys, xs = np.where(mask)
    if not len(ys):
        raise ValueError("Empty contact silhouette")
    bottom = int(ys.max())
    band = xs[ys >= bottom - max(1, round(mask.shape[0] * .04))]
    return int(np.median(band)), bottom, len(np.unique(band)) / mask.shape[1]


def measure(asset, directory, limits):
    mask = load_mask(directory / asset["mask"], asset["size"])
    if not mask.any():
        raise ValueError(f"Approved mask is empty: {asset['id']}")
    with Image.open(directory / asset["rgba"]) as picture:
        rgba = np.asarray(picture.convert("RGBA"))
    if rgba.shape[:2] != mask.shape or not np.array_equal(rgba[:, :, 3], mask.astype(np.uint8)*255):
        raise ValueError(f"Approved RGBA and mask differ: {asset['id']}")
    x1, y1, x2, y2 = asset["crop_box"]
    ow, oh = asset["original_size"]
    if (mask_box(mask) != [0, 0, mask.shape[1], mask.shape[0]]
            or not (0 <= x1 < x2 <= ow and 0 <= y1 < y2 <= oh)
            or [x2-x1, y2-y1] != asset["size"]):
        raise ValueError(f"Invalid approved crop geometry: {asset['id']}")
    sides = (mask[:, 0], mask[0], mask[:, -1], mask[-1])
    edges = [longest_run(line) / len(line) for line in sides]
    border = max((run for run, touches in zip(edges, (x1 == 0, y1 == 0, x2 == ow, y2 == oh))
                  if touches), default=0)
    fragments, holes = mask_defects(mask)
    anchor_x, anchor_y, support = contact(mask)
    gray = np.asarray(Image.fromarray(rgba[:, :, :3]).convert("L"), dtype=np.float32)
    inner = mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    laplace = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4*gray[1:-1, 1:-1]
    sharpness = float(laplace[inner].var()) if inner.any() else 0.0
    boundary = mask.copy()
    boundary[1:-1, 1:-1] &= ~inner
    edge_delta = abs(float(gray[boundary].mean()) - float(gray[mask].mean())) if boundary.any() else 0
    fill = float(mask.mean())
    edge_limit = (limits["elephant_max_crop_edge_run"] if asset["class"] == "elephant"
                  else limits["max_crop_edge_run"])
    reasons = [reason for condition, reason in (
        (border > limits["max_border_run"], "source_boundary_truncation"),
        (max(edges) > edge_limit, "large_straight_cutoff"),
        (fragments > limits["max_fragments"], "disconnected_fragments"),
        (holes > limits["max_holes"], "excessive_mask_holes"),
        (min(asset["size"]) < limits["min_side"] or mask.sum() < limits["min_pixels"], "small_asset"),
        (sharpness < limits["min_sharpness"], "low_internal_sharpness"),
        (not limits["min_fill"] <= fill <= limits["max_fill"], "implausible_fill"),
        (support < limits["min_contact_support"], "unreliable_contact_support"),
    ) if condition]
    warnings = []
    if max(edges) > .35 or border > .08 or (asset["class"] == "elephant" and fill > .72):
        warnings.append("possible_anatomical_incompleteness")
    if edge_delta > 24:
        warnings.append("possible_source_background_contamination")
    if support < .12:
        warnings.append("narrow_ground_contact")
    return dict(id=asset["id"], source_image_id=asset["source"]["image_id"], species=asset["species"],
                category=asset["class"], illumination=asset["illumination"], eligible=not reasons,
                reasons=reasons, warnings=warnings, approval=asset["approval"],
                measurements=dict(border_run=border, straight_runs=edges, fragments=fragments, holes=holes,
                                  contact=[anchor_x, anchor_y], contact_support=support, fill=fill,
                                  sharpness=sharpness, edge_luma_delta=edge_delta, pixels=int(mask.sum())))


def eligibility(cfg, animals):
    rows = [measure(asset, cfg["source_run"] / "assets", cfg["asset_quality"]) for asset in animals]
    counts = Counter(row["category"] for row in rows if row["eligible"])
    styles = {style: dict(Counter(row["category"] for row in rows
                                 if row["eligible"] and row["illumination"] == style))
              for style in cfg["layout"]["styles"]}
    return rows, {"screening_only": True, "eligible_by_class": dict(counts), "missing_classes": sorted(
        set(cfg["datasets"][cfg["animal_dataset"]]["classes"].values()) - counts.keys()),
        "approved_input_count": len(rows), "eligible_count": sum(counts.values()),
        "eligible_by_style_and_class": styles,
        "reasons": dict(Counter(reason for row in rows for reason in row["reasons"]))}
