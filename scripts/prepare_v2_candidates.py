from pathlib import Path
from collections import Counter
import pandas as pd

root = Path("results/dataset_audit")
out = root / "v2_candidates"
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(root / "illumination_metrics.csv")

day = df[df["split"] == "train_day"].copy()
night = df[df["split"] == "train_night"].copy()

day_mask = (
    (day.mean_saturation >= 15)
    & (day.mean_brightness >= 65)
    & (day.dark_pixel_pct <= 35)
    & (day.bright_pixel_pct <= 50)
)

ir_mask = (
    (night.mean_saturation < 5)
    & (night.mean_brightness >= 15)
    & (night.dark_pixel_pct >= 30)
    & (night.bright_pixel_pct < 30)
)

color_mask = (
    (night.mean_saturation >= 15)
    & (night.mean_brightness >= 15)
    & (night.dark_pixel_pct >= 35)
    & (night.bright_pixel_pct <= 30)
)

groups = {
    "day": day[day_mask],
    "night_ir": night[ir_mask],
    "night_color": night[color_mask],
    "review_day": day[~day_mask],
    "review_night": night[~(ir_mask | color_mask)]
}

for name, group in groups.items():

    group.to_csv(out / f"{name}.csv", index=False)

    counts = Counter()

    for path in group["path"]:

        image = Path(path)

        label = (
            image.parent.parent
            / "labels"
            / f"{image.stem}.txt"
        )

        if not label.exists():
            counts["missing_label"] += 1
            continue

        classes = {
            int(line.split()[0])
            for line in label.read_text().splitlines()
            if line.strip()
        }

        counts.update(classes)

    print(f"\n{name}: {len(group)} images")

    names = {
        0: "antelope",
        1: "big_cat",
        2: "elephant",
        3: "hyena",
        4: "jackal"
    }

    for key, count in counts.items():
        print(names.get(key, key), count)

print("\nSaved candidate manifests:", out)
