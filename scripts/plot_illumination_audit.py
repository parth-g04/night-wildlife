from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("results/dataset_audit")

df = pd.read_csv(
    root / "illumination_metrics.csv"
)

metrics = {
    "mean_brightness": "Mean Brightness",
    "mean_saturation": "Color Saturation",
    "contrast": "Image Contrast",
    "dark_pixel_pct": "Dark Pixels (%)",
    "bright_pixel_pct": "Bright Pixels (%)",
    "low_saturation_pct": "Low Saturation Pixels (%)"
}

fig, axes = plt.subplots(
    3, 2, figsize=(14, 14)
)

for ax, (metric, title) in zip(
    axes.flat, metrics.items()
):

    for split, color, label in [
        ("train_day", "orange", "Day"),
        ("train_night", "navy", "Night")
    ]:

        values = df.loc[
            df["split"] == split, metric
        ]

        ax.hist(
            values,
            bins=40,
            alpha=0.5,
            density=True,
            color=color,
            label=label
        )

    ax.set_title(title)
    ax.set_xlabel(title)
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.2)

fig.suptitle(
    "Snapshot Serengeti - Illumination Audit",
    fontsize=18
)

plt.tight_layout(rect=[0, 0, 1, 0.96])

plt.savefig(
    root / "illumination_distributions.png",
    dpi=180
)

plt.close()

print("Distribution graphs saved.")
