"""Apply detector class mapping and location-disjoint train/val/test splits."""
from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from common import get_logger, main_config, resolve_repo_path, seed_everything


def load_class_map(cfg: dict) -> dict[str, list[str]]:
    class_path = cfg.get("subset", {}).get("classes_file")
    if not class_path:
        class_path = cfg.get("classes_file", "configs/classes.yaml")
    path = resolve_repo_path(class_path)
    if not path.is_file():
        raise FileNotFoundError(f"Classes file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        class_map = yaml.safe_load(f) or {}
    species_to_class = {}
    for detector_class, species_list in class_map.items():
        if isinstance(detector_class, str) and detector_class.startswith("#"):
            continue
        if not isinstance(species_list, list):
            raise ValueError(f"Class {detector_class} must map to a list of species names")
        for species in species_list:
            if str(species) in species_to_class:
                raise ValueError(f"Species {species} appears in more than one detector class")
            species_to_class[str(species).lower()] = detector_class
    return species_to_class


def split_locations(train_locations: list, val_locations: list, seed: int = 42) -> tuple[set[str], set[str], set[str]]:
    train = {str(location) for location in train_locations}
    val_candidates = {str(location) for location in val_locations}
    if train & val_candidates:
        raise ValueError("A location appears in both the train and val lists")
    rng = random.Random(seed)
    candidates = sorted(val_candidates)
    rng.shuffle(candidates)
    cut = len(candidates) // 2
    val = set(candidates[:cut])
    test = set(candidates[cut:])
    if train & val or train & test or val & test:
        raise AssertionError("Location-disjoint splits are required")
    return train, val, test


def select_subset(cfg: dict) -> dict:
    log = get_logger("select_subset", cfg)
    processed = cfg["_paths"]["processed"]
    manifest_path = processed / "serengeti_manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    species_to_class = load_class_map(cfg)
    raw = cfg["_paths"]["raw"]
    splits_path = raw / "SnapshotSerengetiSplits_v0.json"
    if not splits_path.is_file():
        raise FileNotFoundError(f"Splits JSON not found: {splits_path}")
    with splits_path.open("r", encoding="utf-8") as f:
        splits_doc = json.load(f)
    if "splits" not in splits_doc:
        raise ValueError("Splits JSON missing top-level 'splits'")
    split_data = splits_doc["splits"]
    if set(split_data) != {"train", "val"}:
        raise ValueError(
            f"Splits JSON structure differs: expected exactly train and val, got {sorted(split_data)}"
        )
    train_locations, val_locations, test_locations = split_locations(
        split_data["train"], split_data["val"], cfg.get("seed", 42)
    )

    subset_cfg = cfg.get("subset", {})
    max_per_class = int(subset_cfg.get("max_images_per_class", 3000))
    target_night = float(subset_cfg.get("min_night_fraction", 0.4))
    if max_per_class < 1:
        raise ValueError("max_images_per_class must be at least 1")
    if not 0 <= target_night <= 1:
        raise ValueError("min_night_fraction must be between 0 and 1")

    eligible = []
    dropped_unmapped = 0
    dropped_location = 0
    for row in rows:
        detector_class = species_to_class.get(row["species"].lower())
        if not detector_class:
            dropped_unmapped += 1
            continue
        location = str(row["location"])
        if location in train_locations:
            split = "train"
        elif location in val_locations:
            split = "val"
        elif location in test_locations:
            split = "test"
        else:
            dropped_location += 1
            continue
        accepted = dict(row)
        accepted["detector_class"] = detector_class
        accepted["split"] = split
        eligible.append(accepted)

    rng = random.Random(cfg.get("seed", 42))
    selected = []
    best_effort = {}
    for detector_class in sorted(set(row["detector_class"] for row in eligible)):
        class_rows = [row for row in eligible if row["detector_class"] == detector_class]
        main_rows = [row for row in class_rows if row["period"] in ("day", "night")]
        dusk_rows = [row for row in class_rows if row["period"] == "dusk"]
        night_rows = [row for row in main_rows if row["period"] == "night"]
        day_rows = [row for row in main_rows if row["period"] == "day"]
        rng.shuffle(night_rows)
        rng.shuffle(day_rows)
        rng.shuffle(dusk_rows)

        desired_night = min(len(night_rows), int(round(max_per_class * target_night)))
        chosen_night = night_rows[:desired_night]
        remaining_slots = max_per_class - len(chosen_night)
        chosen_day = day_rows[:remaining_slots]
        chosen_main = chosen_night + chosen_day
        if len(chosen_main) < max_per_class:
            extra_night = night_rows[len(chosen_night):]
            if extra_night:
                chosen_main.extend(extra_night[:max_per_class - len(chosen_main)])

        current_night = sum(row["period"] == "night" for row in chosen_main)
        actual_fraction = current_night / len(chosen_main) if chosen_main else 0.0
        available_fraction = len(night_rows) / len(main_rows) if main_rows else 0.0
        best_effort[detector_class] = {
            "target": target_night,
            "actual": round(actual_fraction, 4),
            "available": round(available_fraction, 4),
            "achievable": actual_fraction + 1e-9 >= target_night,
        }

        chosen_dusk = dusk_rows[:max(0, max_per_class - len(chosen_main))]
        selected.extend(chosen_main)
        selected.extend(chosen_dusk)

    subset_path = processed / "serengeti_subset.csv"
    fields = [
        "image_id", "file_name", "season", "location", "datetime", "hour",
        "period", "species", "n_animal_boxes", "detector_class", "split",
    ]
    with subset_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)

    summary = defaultdict(Counter)
    for row in selected:
        summary[row["detector_class"]][f"{row['split']}_{row['period']}"] += 1
    summary_path = processed / "serengeti_subset_summary.csv"
    periods = ("day", "dusk", "night")
    splits = ("train", "val", "test")
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", *[f"{split}_{period}" for split in splits for period in periods], "total"])
        for detector_class in sorted(summary):
            counts = [
                summary[detector_class][f"{split}_{period}"]
                for split in splits
                for period in periods
            ]
            writer.writerow([detector_class, *counts, sum(counts)])

    log.info(
        "Subset complete: rows=%d unmapped=%d outside_splits=%d night_targets=%s",
        len(selected), dropped_unmapped, dropped_location, best_effort,
    )
    print(f"Subset: {subset_path}")
    print(f"Summary: {summary_path}")
    print("Night fraction targets:")
    for detector_class, stats in sorted(best_effort.items()):
        status = "achieved" if stats["achievable"] else "best_effort"
        print(
            f"{detector_class}: target={stats['target']:.2f}, "
            f"actual={stats['actual']:.4f}, available={stats['available']:.4f} ({status})"
        )
    return {
        "rows": len(selected),
        "dropped_unmapped": dropped_unmapped,
        "dropped_location": dropped_location,
        "night_targets": best_effort,
    }


def main() -> None:
    cfg = main_config()
    seed_everything(cfg.get("seed", 42))
    select_subset(cfg)


if __name__ == "__main__":
    main()
