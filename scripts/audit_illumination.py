from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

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

        # Analyze the central region to reduce the
        # influence of camera information strips.
        # Original images remain completely unchanged.
        content = image[
            int(h * 0.1):int(h * 0.9),
            int(w * 0.05):int(w * 0.95)
        ]

        gray = cv2.cvtColor(
            content, cv2.COLOR_BGR2GRAY
        )

        hsv = cv2.cvtColor(
            content, cv2.COLOR_BGR2HSV
        )

        saturation = hsv[:, :, 1]

        rows.append({
            "filename": path.name,
            "split": split,
            "path": str(path),
            "width": w,
            "height": h,
            "mean_brightness": float(gray.mean()),
            "median_brightness": float(np.median(gray)),
            "contrast": float(gray.std()),
            "mean_saturation": float(saturation.mean()),
            "dark_pixel_pct": float(
                (gray < 40).mean() * 100
            ),
            "bright_pixel_pct": float(
                (gray > 200).mean() * 100
            ),
            "low_saturation_pct": float(
                (saturation < 15).mean() * 100
            )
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
