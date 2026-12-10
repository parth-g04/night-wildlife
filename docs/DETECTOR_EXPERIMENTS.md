# Detector experiments

The runner wraps YOLOv8m, RT-DETR-L and Faster R-CNN ResNet50-FPN behind a common
dataset and evaluation contract. It uses the native five Serengeti classes or
six iWildCam classes. iWildCam metrics measure agreement with MegaDetector and
image-level species-derived pseudo-labels. Empty frames are negative examples.

## DGX setup

Use the existing environment. Install only an optional metric package and
missing report dependencies. The commands below do not replace PyTorch,
torchvision, NumPy, CUDA or OpenCV.

```bash
cd ~/parth/night-wildlife
source .venv/bin/activate
python -c 'import torch, torchvision, ultralytics, numpy, yaml, PIL; print(torch.__version__, torchvision.__version__, ultralytics.__version__, numpy.__version__)'
python -m pip install --no-deps 'pycocotools==2.0.11'
python -c 'import matplotlib'  # if absent, explicitly install matplotlib in the existing environment
python -m pip check
```

For the first YOLO smoke run, fetch only the YOLOv8m weights. The other two
downloads are needed only for their selected runs. This setup leaves each
existing weight file in place.

```bash
mkdir -p checkpoints/detectors
fetch_weight() {
  local url="$1" destination="$2" temporary
  [[ ! -e "$destination" ]] || return 0
  temporary=$(mktemp "${destination}.partial.XXXXXX")
  curl -fL "$url" -o "$temporary" && mv -n "$temporary" "$destination"
}
fetch_weight https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m.pt checkpoints/detectors/yolov8m.pt
# Later, if running the other architectures
fetch_weight https://github.com/ultralytics/assets/releases/download/v8.4.0/rtdetr-l.pt checkpoints/detectors/rtdetr-l.pt
fetch_weight https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth checkpoints/detectors/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth
sha256sum checkpoints/detectors/*
```

The Ultralytics adapters use their native trainers, optimizer state, validation
fitness and epoch CSVs. RT-DETR uses an AdamW learning rate and disables strict
deterministic CUDA, whose backward path lacks deterministic support. Faster R-CNN
loads the official COCO model state into a frozen-normalization ResNet50-FPN,
replaces the prediction head, and selects its best epoch by validation COCO
mAP50-95. Its native targets reserve label 0 for background and shift wildlife
labels by one. It accepts empty targets. It preserves aspect ratio,
uses SGD with a cosine schedule, and stores optimizer, scheduler, AMP and RNG
state. Ultralytics' resize and augmentation defaults differ from torchvision's
plain image tensors plus the model's resizing. Record the settings when comparing
architectures. [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/) ?
[RT-DETR](https://docs.ultralytics.com/models/rtdetr/) ?
[torchvision Faster R-CNN](https://docs.pytorch.org/vision/master/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html)

## Registry and sampling

`configs/detector_experiments.yaml` points at the shared source configuration
and explicitly registers each synthetic method. The prepared artifact contains
checked source rows, source hashes, classes and independent counts of images,
objects and negatives. On DGX it links inspected images and writes a new
YOLO label view. On Windows set `link_mode: copy` where symlinks are unavailable.
iWildCam detector preparation uses the established subset and materialized native
YOLO files. Supplemental empties are available to the composition provenance
checks. The default scene config links to the normalized iWildCam manifest
built in the [scene runbook](SCENE_GENERATION.md).

- Serengeti day, dusk and night come from the location-disjoint original
  pool. Conventional simulated night inherits split and geometry from its
  corresponding train-day frame.
- Register CycleGAN V1 and V2 pools using the actual paths published by
  `make_synthetic_dataset.py`. The registry checks the approved manifest,
  reviewed image digest and box projection from the verified training label.
- Copy-Paste exports require the published export and its original three
  review bundles and CSVs. The registry verifies the approved source membership,
  checksums, native category map and final geometry. Register the cross-dataset
  and within-dataset exports as separate conditions.
- Refined diffusion or future methods can use `kind: reviewed`. Export a pool
  with `images/`, `labels/`, `manifest.json` and `review.csv`. The manifest
  contains `dataset`, `class_names` (native ID to name), and `items`. Each item
  contains `id`, `split`, `illumination` and `sources` from the verified source
  inventory. Sources must include dataset, image ID, source split, camera,
  image checksum and label checksum. Review rows have `id,checksum,decision,reviewer`.
  Calculate the token with `digest([dataset, item, image_sha256, label_sha256])`
  from `src.scene_generation.storage`. Accept only after an independent image
  and annotation review. The seam-refinement stage does not publish this export.

| Arm | Training data |
| --- | --- |
| A, B, D | Real day; real day plus conventional simulation; real day plus real night |
| C_V1, C_V2 | Same real-day base plus reviewed CycleGAN V1 or V2 |
| E | Real day plus approved Copy-Paste |
| E_REPLACE | Fixed-size real-day replacement with approved Copy-Paste |
| F, G | Real night plus Copy-Paste; real day and night plus Copy-Paste |
| H | Approved synthetic night only |
| I | Real day plus independently reviewed refined images |

Quota-based arms use a configurable synthetic count or per-arm `ratio`. Match
the count, seeds and real base across augmentation methods. Ranked sampling
uses observed period, illumination and foreground class, and the composition
report records distribution differences. A requested negative fraction is a
target unless `strict_negatives: true`. Insufficient total approved images
stop a matched arm. Smoke uses small fixtures or actual approved samples.
Pilot limits the real and validation inventory and caps uncapped synthetic
pools. Full experiments retain the complete real evaluation inventory.
Create a fresh `output` version after changing the configuration.

## Exact execution sequence

After approved scene export and local checkpoint setup:

```bash
cd ~/parth/night-wildlife
source .venv/bin/activate
bash scripts/run_detector_experiments.sh preflight
bash scripts/run_detector_experiments.sh --dataset serengeti inspect-datasets
bash scripts/run_detector_experiments.sh --dataset serengeti --experiment E \
  --detector yolov8m --profile smoke --seed 42 --device cpu prepare smoke evaluate
```

The smoke command performs two epochs on at most 16 real-day training frames
plus a capped approved synthetic subset and evaluates validation. CPU smoke
requires the local checkpoint unless explicitly started with `--scratch`.
For GPU smoke, use `--device cuda` and add `--allow-busy-gpu` only after
coordinating GPU occupancy with the operator. Preflight shows utilization,
used and free VRAM, visible processes, effective CPU/RAM and local dependencies.
Queue architecture runs sequentially.

```bash
bash scripts/run_detector_experiments.sh --experiment A --detector yolov8m --profile pilot --seed 42 prepare train evaluate
bash scripts/run_detector_experiments.sh --experiment E --detector yolov8m --profile pilot --seed 42 prepare train evaluate
bash scripts/run_detector_experiments.sh --experiment G --detector yolov8m --profile pilot --seed 42 prepare train evaluate

# An example explicitly authorized full run, after validating the pilot
bash scripts/run_detector_experiments.sh --experiment E --detector yolov8m --profile full --seed 42 --approve-full prepare train
bash scripts/run_detector_experiments.sh --experiment E --detector yolov8m --profile full --seed 42 --final-test evaluate

# Repeat chosen conditions with rtdetr_l and fasterrcnn_r50_fpn, one job at a time.
# Use --dataset iwildcam --experiment A (or D) for the native six-class dataset.
bash scripts/run_detector_experiments.sh --dataset serengeti --profile full --seed 42 compare report status
```

Rerun an interrupted training invocation with matching configuration, source
inventory, backend and model settings plus `--resume`. Ultralytics checkpoints
are kept before the final optimizer stripping. Faster R-CNN retains the current
best and last epoch. If a process was killed before cleanup, verify the PID in
the training work directory's `_running.lock` is gone before clearing the stale
lock. Completed `training/`, `prepared/` and `evaluate_*/` artifacts are immutable.
Use a new version for changed inputs. Logs distinguish a started attempt from
a recorded exit. CUDA driver jobs are never managed by the runner.

## Metrics, comparisons and diagnostic stress tests

Evaluate validation during development. Use `--final-test` once the
experiment protocol, data and model settings are fixed. The evaluator emits
native zero-based class IDs, model confidence and clipped source-pixel XYXY for
each prediction with its image ID, dimensions and split. It uses COCO's
101-point AP over IoU 0.50 through 0.95, with a low shared score floor and a
documented maximum of 100 predictions per image by default. Classes with
zero annotated objects have undefined AP. Duplicate detections compete for
one match and remaining predictions count as false positives. A global
confidence threshold is selected by maximum validation F1, breaking ties
toward a higher threshold. Operating metrics use descending confidence and
one-to-one matching at the configured IoU. Class-aware matches are assigned
first, followed by a wrong-class pass for the confusion matrix. Unmatched
objects and predictions use the background row or column. Count MAE includes
negative images. Latency is synchronized per single-image inference after
warm-up, includes model preprocessing/postprocessing, and excludes disk
decoding. Report device and software alongside latency. [COCO evaluator](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)

Reports use only completed artifacts and distinguish unavailable runs and
empty evaluation subsets. They group model comparisons by evaluation
inventory and store predictions, class-wise AP, PR curves, confusion matrices,
count errors, model size, latency and detection overlays. Optional reviewed
illumination CSVs use `image_id,sha256,style,reviewer,decision`. Report IR/RGB
metrics only for those reviewed real-night entries. Legacy test-night
mAP50 from the tracked baseline CSV is A 0.4857025914, B 0.5162562292 and
D 0.8951420720 under the historical Ultralytics evaluation protocol.

For stress testing, set the dataset's `stress` to a separately approved
Copy-Paste export and run `--stress evaluate`. Reserve disjoint source images
for animals and backgrounds before creating it. The loader checks training
source IDs, decoded hashes and near duplicates. The diagnostic reports recall
by animal count, composition, class, relative box area, illumination and visible
fraction, and counts false positives on empty scenes. It stops when independent
sources are unavailable. Use real held-out nights for the primary comparison.

Optional cross-dataset evaluation uses `--cross-map PATH evaluate`. The JSON
must contain `target_dataset`, `reviewer`, `annotation_review` (description of
the compatibility audit), and `classes` mapping target native names to compatible
source names. The built-in policy accepts identical native names after explicit
review, such as `{"elephant":"elephant"}`. Images annotated with any unmapped
category are excluded from this diagnostic comparison. The report records the
target pseudo-label provenance and audits image overlap with training.

## Minimal research order

1. Finish the cross-dataset 100-candidate scene pilot and all offline reviews.
2. Run YOLOv8m E for two smoke epochs with approved synthetic images.
3. Scale generation after reviewing the pilot's artifacts and class coverage.
4. Compare YOLO A, E and G. Include D as the corresponding real day/night base
   for G, and E_REPLACE for a fixed-size comparison. Use the historical result
   as context and rerun matched arms with the common evaluator.
5. On one agreed real reference and one matched synthetic arm, compare YOLOv8m,
   Faster R-CNN and RT-DETR-L across the same real validation and test inventories.
6. Add C_V1, C_V2 and I as their reviewed exports become available.

The 100-candidate pilot measures feasibility and annotation quality. Report
held-out real data and adequate matched replications before drawing conclusions
about augmentation benefits.

