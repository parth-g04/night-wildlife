"""Compare legacy and corrected mask topology on the verified V1 library."""

import argparse
from collections import Counter, deque
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, __version__ as pillow_version

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import resolve_repo_path
from src.scene_generation.library import load_mask
from src.scene_generation.storage import read_json
from src.scene_generation.v2.__main__ import DEFAULT, settings
from src.scene_generation.v2.assets import lineage, mask_defects

FOUR = ((0, 1), (1, 0), (0, -1), (-1, 0))
EIGHT = FOUR + ((1, 1), (1, -1), (-1, 1), (-1, -1))


def reference_holes(mask, neighbors=FOUR):
    """Count background unreachable from the padded exterior without Pillow flood fill."""
    unseen = ~np.pad(mask, 1)
    height, width = unseen.shape
    queue = deque([(0, 0)])
    unseen[0, 0] = False
    while queue:
        y, x = queue.popleft()
        for dy, dx in neighbors:
            i, j = y + dy, x + dx
            if 0 <= i < height and 0 <= j < width and unseen[i, j]:
                unseen[i, j] = False
                queue.append((i, j))
    return int(unseen.sum())


def fraction(holes, mask):
    return holes / max(int(mask.sum()) + holes, 1)


def diagnose(mask):
    sampled = Image.fromarray(mask.astype(np.uint8) * 255)
    sampled.thumbnail((128, 128), Image.Resampling.NEAREST)
    small = np.asarray(sampled) > 0
    padded = np.pad(small, 1).astype(np.uint8) * 255
    legacy = Image.fromarray(padded)
    writable = legacy.copy()
    readonly = bool(legacy.readonly)
    probe = Image.fromarray(padded.copy())
    try:
        probe.load()[0, 0] = 128
    except (ValueError, IndexError) as exc:
        seed_error = f"{type(exc).__name__}: {exc}"
    else:
        seed_error = None
    for image in (legacy, writable):
        ImageDraw.floodfill(image, (0, 0), 128)
    native_4 = reference_holes(mask)
    native_8 = reference_holes(mask, EIGHT)
    small_4 = reference_holes(small)
    legacy_zeros = int((np.asarray(legacy) == 0).sum())
    writable_zeros = int((np.asarray(writable) == 0).sum())
    fragments, current = mask_defects(mask)
    return {
        "native_size": list(mask.shape[::-1]), "thumbnail_size": list(small.shape[::-1]),
        "legacy_readonly": readonly, "legacy_seed_error": seed_error,
        "legacy_marked_exterior_pixels": int((np.asarray(legacy) == 128).sum()),
        "legacy_remaining_zero_pixels": legacy_zeros, "legacy_hole_fraction": fraction(legacy_zeros, small),
        "writable_thumbnail_hole_pixels": writable_zeros, "reference_thumbnail_4_hole_pixels": small_4,
        "reference_thumbnail_4_fraction": fraction(small_4, small),
        "reference_native_4_hole_pixels": native_4, "reference_native_8_hole_pixels": native_8,
        "reference_native_4_fraction": fraction(native_4, mask),
        "reference_native_8_fraction": fraction(native_8, mask),
        "current_hole_fraction": current, "current_fragment_fraction": fragments,
        "reference_agrees": writable_zeros == small_4 and current == fraction(native_4, mask),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--prior", help="Earlier V2 asset-quality/items.json to compare by asset ID")
    args = parser.parse_args(argv)
    cfg = settings(args.config, "pilot")
    checksums, assets, _, _ = lineage(cfg)
    prior_rows = read_json(resolve_repo_path(args.prior)) if args.prior else []
    prior = {row["id"]: row for row in prior_rows}
    limit = cfg["asset_quality"]["max_holes"]
    rows = []
    for asset in sorted(assets, key=lambda row: row["id"]):
        previous = prior.get(asset["id"])
        path = cfg["source_run"] / "assets" / asset["mask"]
        row = diagnose(load_mask(path, asset["size"]))
        recorded = previous["measurements"]["holes"] if previous else None
        row.update(id=asset["id"], mask=asset["mask"], category=asset["class"],
                   illumination=asset["illumination"], prior_hole_fraction=recorded,
                   prior_reasons=previous["reasons"] if previous else None,
                   prior_matches_legacy=abs(recorded-row["legacy_hole_fraction"]) < 1e-12
                   if recorded is not None else None)
        rows.append(row)
    totals = Counter()
    for row in rows:
        totals.update({
            "legacy_seed_write_failures": int(row["legacy_seed_error"] is not None),
            "legacy_hole_rejections": int(row["legacy_hole_fraction"] > limit),
            "corrected_hole_rejections": int(row["current_hole_fraction"] > limit),
            "thumbnail_changes_fraction": int(row["reference_thumbnail_4_fraction"]
                                              != row["reference_native_4_fraction"]),
            "thumbnail_changes_hole_presence": int(bool(row["reference_thumbnail_4_hole_pixels"])
                                                   != bool(row["reference_native_4_hole_pixels"])),
            "connectivity_changes_native_holes": int(row["reference_native_4_hole_pixels"]
                                                     != row["reference_native_8_hole_pixels"]),
            "prior_legacy_matches": int(row["prior_matches_legacy"] is True),
            "reference_disagreements": int(not row["reference_agrees"]),
        })
    print(json.dumps({"pillow": pillow_version, "numpy": np.__version__, "assets": len(rows),
                      "source_checksums": checksums, "hole_threshold": limit, "summary": dict(totals),
                      "prior_unmatched_asset_ids": sorted(prior.keys() - {row["id"] for row in rows}),
                      "items": rows}, indent=2))
    return int(bool(totals["reference_disagreements"]))


if __name__ == "__main__":
    raise SystemExit(main())
