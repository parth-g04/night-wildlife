from pathlib import Path
import pandas as pd
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("results/dataset_audit")

df = pd.read_csv(
    root / "illumination_metrics.csv"
)

day = df[df["split"] == "train_day"]
night = df[df["split"] == "train_night"]

groups = {
    "01_dark_day": (
        day.nsmallest(100, "mean_brightness"),
        "Dark Daytime Images"
    ),
    "02_bright_night": (
        night.nlargest(100, "mean_brightness"),
        "Bright Nighttime Images"
    ),
    "03_grayscale_day": (
        day.nsmallest(100, "mean_saturation"),
        "Low Saturation Daytime Images"
    ),
    "04_color_night": (
        night.nlargest(100, "mean_saturation"),
        "Colorful Nighttime Images"
    ),
    "05_random_day": (
        day,
        "Random Daytime Images"
    ),
    "06_random_night": (
        night,
        "Random Nighttime Images"
    )
}

for name, (subset, title) in groups.items():

    samples = subset.sample(
        n=min(20, len(subset)),
        random_state=42
    )

    samples.to_csv(
        root / f"{name}.csv",
        index=False
    )

    fig, axes = plt.subplots(
        4, 5, figsize=(16, 13)
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, (_, row) in zip(
        axes.flat, samples.iterrows()
    ):

        with Image.open(row["path"]) as image:
            ax.imshow(image.convert("RGB"))

        ax.set_title(
            f"B={row['mean_brightness']:.1f} "
            f"S={row['mean_saturation']:.1f}",
            fontsize=9
        )

    fig.suptitle(title, fontsize=18)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plt.savefig(
        root / f"{name}.jpg",
        dpi=160
    )

    plt.close()

    print("Saved:", name)

print("Visual audit completed.")
