from pathlib import Path
import random
import cv2
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

random.seed(42)

ROOT = Path.home() / "shared_data/processed/night_wildlife/serengeti/pool"
OUT = Path("results/visualizations")
OUT.mkdir(parents=True, exist_ok=True)

with open("configs/classes.yaml") as f:
    CLASSES = list(yaml.safe_load(f).keys())

def images(folder):
    return sorted(
        p for p in folder.rglob("*")
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )

def read_image(path, boxes=False):
    img = cv2.imread(str(path))

    if img is None:
        raise ValueError(f"Unreadable: {path}")

    if boxes:
        label = path.parent.parent / "labels" / (path.stem + ".txt")
        h, w = img.shape[:2]

        if label.exists():
            for line in label.read_text().splitlines():
                c, x, y, bw, bh = map(float, line.split())

                x1 = int((x - bw / 2) * w)
                y1 = int((y - bh / 2) * h)
                x2 = int((x + bw / 2) * w)
                y2 = int((y + bh / 2) * h)

                name = CLASSES[int(c)]

                cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)

                cv2.putText(
                    img, name, (x1,max(15,y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0,255,0), 2
                )

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def grid(pool, filename, title):
    files = images(ROOT / pool / "images")

    if not files:
        print("No images found:", pool)
        return

    selected = random.sample(files, min(12, len(files)))

    fig, axes = plt.subplots(3, 4, figsize=(16, 10))

    for ax in axes.flat:
        ax.axis("off")

    for ax, path in zip(axes.flat, selected):
        ax.imshow(read_image(path, True))

    fig.suptitle(title, fontsize=20)
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=150)
    plt.close()

    print("Saved:", OUT / filename)

grid("train_day", "01_real_day.jpg", "Real Daytime Wildlife")
grid("train_night", "02_real_night.jpg", "Real Nighttime Wildlife")

day = images(ROOT / "train_day/images")
night = images(ROOT / "train_simnight/images")

night_map = {p.stem: p for p in night}

pairs = [(p, night_map[p.stem]) for p in day if p.stem in night_map]

if pairs:
    pairs = random.sample(pairs, min(6, len(pairs)))

    fig, axes = plt.subplots(2, len(pairs), figsize=(18, 7), squeeze=False)

    for i, (a, b) in enumerate(pairs):
        axes[0,i].imshow(read_image(a))
        axes[0,i].set_title("Original Day")
        axes[1,i].imshow(read_image(b))
        axes[1,i].set_title("Simulated Night")

        axes[0,i].axis("off")
        axes[1,i].axis("off")

    plt.suptitle("Day-to-Night Image Augmentation", fontsize=20)
    plt.tight_layout()
    plt.savefig(OUT / "03_augmentation.jpg", dpi=150)
    plt.close()

    print("Saved:", OUT / "03_augmentation.jpg")
else:
    print("No matching augmentation filenames found.")

print("Visualization complete.")
