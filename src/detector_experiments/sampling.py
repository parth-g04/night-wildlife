"""Deterministic real-base, augmentation and replacement sampling."""
from collections import Counter, defaultdict, deque
import random


def distribution(rows, names):
    image_classes, objects = Counter(), Counter()
    for row in rows:
        labels = [names[box[0]] for box in row["boxes"]]
        image_classes.update(set(labels))
        objects.update(labels)
    return {"images": len(rows), "objects": sum(objects.values()),
            "negative_images": sum(not row["boxes"] for row in rows),
            "images_by_class": dict(image_classes), "objects_by_class": dict(objects),
            "kind": dict(Counter(row["kind"] for row in rows)),
            "conditions": dict(Counter(row.get("augmentation_condition", row["kind"]) for row in rows)),
            "period": dict(Counter(row["period"] for row in rows)),
            "illumination": dict(Counter(row.get("reviewed_illumination", row["illumination"]) for row in rows))}


def ranked_sample(rows, count, rng, *, stratify):
    if not 0 <= count <= len(rows):
        raise ValueError(f"Requested {count} images but only {len(rows)} are eligible")
    rows = sorted(rows, key=lambda row: row["id"])
    if count == len(rows):
        return rows
    if not stratify:
        return rng.sample(rows, count)
    queues = defaultdict(deque)
    rng.shuffle(rows)
    class_sizes = Counter(box[0] for row in rows for box in row["boxes"])
    for row in rows:
        anchor = min((box[0] for box in row["boxes"]), key=lambda cls: (class_sizes[cls], cls), default=-1)
        queues[(row["period"], row["illumination"], anchor)].append(row)
    order = sorted(queues)
    rng.shuffle(order)
    selected = []
    while len(selected) < count:
        for key in order:
            if queues[key]:
                selected.append(queues[key].popleft())
            if len(selected) == count:
                break
    return selected


def synthetic_sample(rows, quota, size, profile, rng, pilot_cap):
    ratio = quota.get("ratio")
    if ratio is not None and (ratio <= 0 or size == 0):
        raise ValueError("A positive synthetic ratio requires an established real base")
    count = quota.get("count", round(ratio * size) if ratio is not None else len(rows))
    if count < 1:
        raise ValueError("The configured synthetic quota rounds to zero")
    if profile == "smoke":
        count = min(count, max(1, size // 2) if size else 8, len(rows))
    elif profile == "pilot" and not quota:
        count = min(count, pilot_cap)
    if not quota.get("strict_negatives", False):
        count = min(count, len(rows))
    if count < 1:
        raise ValueError("No approved synthetic images available")
    if "negative_fraction" not in quota or profile == "smoke":
        return ranked_sample(rows, count, rng, stratify=True)
    fraction = quota["negative_fraction"]
    if not 0 <= fraction <= 1:
        raise ValueError("Negative fraction must be between zero and one")
    negatives = round(count * fraction)
    positive_rows, empty_rows = [row for row in rows if row["boxes"]], [row for row in rows if not row["boxes"]]
    if not quota.get("strict_negatives", False):
        # Preserve total size when an approved method cannot supply the requested mix.
        negatives = min(len(empty_rows), max(0, negatives))
        negatives = max(negatives, count - len(positive_rows))
    if negatives < 0 or negatives > count:
        raise ValueError("Insufficient positives and negatives for a size-matched run")
    return (ranked_sample(positive_rows, count - negatives, rng, stratify=True)
            + ranked_sample(empty_rows, negatives, rng, stratify=True))


def sample_experiment(cfg, arm, real, synthetic, seed, profile):
    settings = cfg["sampling"]
    real_train = [row for row in real if row["split"] == "train" and row["period"] in arm["real"]]
    val = [row for row in real if row["split"] == "val"]
    test = [row for row in real if row["split"] == "test"]
    if profile != "full":
        train_cap = settings[f"{profile}_train"]
        val_cap = settings[f"{profile}_val"]
        real_train = ranked_sample(real_train, min(train_cap, len(real_train)),
                                   random.Random(f"{seed}:real"), stratify=True)
        val = ranked_sample(val, min(val_cap, len(val)), random.Random(f"{seed}:validation"), stratify=True)
    quota = settings["synthetic_quotas"][arm["quota"]] if arm.get("quota") else {}
    if arm.get("ratio") is not None:
        quota = {**quota, "ratio": arm["ratio"]}
        quota.pop("count", None)
    generated = synthetic_sample(synthetic, quota, len(real_train), profile,
                                 random.Random(f"{seed}:synthetic"),
                                 settings["pilot_synthetic"]) if arm.get("synthetic") else []
    mode = arm.get("mode", "augmentation")
    if mode == "replacement":
        real_train = ranked_sample(real_train, len(real_train) - len(generated),
                                   random.Random(f"{seed}:replacement"), stratify=True)
    elif mode != "augmentation":
        raise ValueError(f"Unknown sampling mode: {mode}")
    train = real_train + generated
    if not train or not val or not test:
        raise ValueError("All detector inventories need train, validation and real test images")
    if not any(row["boxes"] for row in val):
        raise ValueError("Validation sample contains no positive annotations")
    return {"train": train, "val": val, "test": test}
