from pathlib import Path
import sys
import pandas as pd
import cv2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gan_illumination import illumination_metrics

ROOT = (
    Path.home()
    / "shared_data/processed/night_wildlife/serengeti/pool"
)

OUT = Path("results/dataset_audit")
OUT.mkdir(parents=True, exist_ok=True)

rows = []
errors = []

for split in ["train_day", "train_night"]:

    folder = ROOT / split / "images"

    files = sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    print(f"\nAnalyzing {split}: {len(files)} images")

    for path in tqdm(files):

        image = cv2.imread(str(path))

        if image is None:
            errors.append(str(path))
            continue

        h, w = image.shape[:2]

        rows.append({
            "filename": path.name,
            "split": split,
            "path": str(path),
            "width": w,
            "height": h,
            **illumination_metrics(image),
        })

df = pd.DataFrame(rows)

assert not df.empty, "No images analyzed"

df.to_csv(
    OUT / "illumination_metrics.csv",
    index=False
)

metrics = [
    "mean_brightness",
    "median_brightness",
    "contrast",
    "mean_saturation",
    "dark_pixel_pct",
    "bright_pixel_pct",
    "low_saturation_pct"
]

summary = df.groupby("split")[metrics].agg(
    ["mean", "median", "std", "min", "max"]
)

summary.to_csv(OUT / "illumination_summary.csv")

(OUT / "read_errors.txt").write_text(
    "\n".join(errors)
)

print("\nImage counts:")
print(df.groupby("split").size())

print("\nMean statistics:")
print(df.groupby("split")[metrics].mean().round(2))

print("\nUnreadable images:", len(errors))
print("\nAudit completed:", OUT)
