from pathlib import Path
import random
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(
    "results/gan_preview/"
    "serengeti_cyclegan_full/test_50/images"
)

out = Path("results/visualizations")
out.mkdir(parents=True, exist_ok=True)

pairs = []

for real in sorted(root.glob("*_real.png")):
    fake = root / real.name.replace("_real.png", "_fake.png")

    if fake.exists():
        pairs.append((real, fake))

assert pairs, "No matching image pairs found"

random.seed(42)
pairs = random.sample(pairs, min(8, len(pairs)))

fig, axes = plt.subplots(
    len(pairs), 2,
    figsize=(10, 3 * len(pairs)),
    squeeze=False
)

for i, (real, fake) in enumerate(pairs):
    axes[i, 0].imshow(Image.open(real))
    axes[i, 1].imshow(Image.open(fake))

    axes[i, 0].set_title("Original daytime")
    axes[i, 1].set_title("CycleGAN-generated night")

    axes[i, 0].axis("off")
    axes[i, 1].axis("off")

fig.suptitle(
    "CycleGAN Day-to-Night Wildlife Translation\n"
    "Epoch 50 - Unseen Validation Images",
    fontsize=16
)

plt.tight_layout()
plt.savefig(
    out / "04_cyclegan_comparison.jpg",
    dpi=180
)
plt.close()

print("Saved:", out / "04_cyclegan_comparison.jpg")
