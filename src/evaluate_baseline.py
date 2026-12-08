from pathlib import Path
import csv
import argparse
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--experiment", required=True)
args = parser.parse_args()

ROOT = Path.home() / "shared_data/processed/night_wildlife/serengeti"
OUT = Path("results/evaluation") / args.experiment
OUT.mkdir(parents=True, exist_ok=True)

weights = Path("results/models") / args.experiment / "weights/best.pt"
model = YOLO(str(weights))

results = []

for split in ["val_day", "val_night", "test_day", "test_dusk", "test_night"]:
    print(f"\nEvaluating {args.experiment} on {split}")

    metrics = model.val(
        data=str(ROOT / f"{split}.yaml"),
        split="val",
        imgsz=640,
        batch=16,
        device=0,
        workers=2,
        plots=True,
        project=str(OUT),
        name=split,
        exist_ok=True
    )

    row = {
        "experiment": args.experiment,
        "split": split,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map)
    }

    results.append(row)
    print(row)

with open(OUT / "metrics.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nEvaluation complete.")
print("Saved:", OUT / "metrics.csv")
