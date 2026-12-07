# CODEX V3 Report

## 1. Files created, moved, or changed

### Rebuilt pipeline
- `src/build_manifest.py`
- `src/select_subset.py`
- `src/prepare_yolo.py`
- `src/augment_night.py`
- `src/export_gan_data.py`
- `src/make_synthetic_dataset.py`
- `src/run_experiment.py`
- `src/train_detector.py`
- `src/evaluate.py`
- `src/common.py`
- `src/generators/base.py`
- `src/generators/cyclegan.py`
- `src/generators/cut.py`
- `src/generators/munit.py`
- `src/generators/README.md`
- `src/datasets/base.py`
- `src/datasets/serengeti.py`
- `src/datasets/nkhotakota.py`
- `src/datasets/__init__.py`

### Configuration and operations
- `configs/classes.yaml`
- `configs/dgx.yaml`
- `configs/pc.yaml`
- `scripts/server_check.sh`
- `scripts/run_manifest.sh`
- `scripts/run_prepare.sh`
- `scripts/run_baselines.sh`
- `README.md`
- `.gitignore`
- `tests/test_pipeline.py`

### Legacy moves
The old CCT/ENA24-specific scripts were moved to `legacy/`:
- `legacy/download_data.py`
- `legacy/prepare_data.py`
- `legacy/analyze_data.py`
- `legacy/run_all.py`

Reusable `src/common.py` was retained and updated for configurable, expanded paths and logging.

## 2. Test results

Static compilation:
- `python -m compileall -q src tests`
- Result: passed

Dummy-data unit tests:
- `python -m unittest discover -s tests -v`
- Result: 6 tests passed
- Covered: species join, period boundaries, absolute/normalized bbox conversion, location-disjoint splits, class mapping, and synthetic label copying.

No dataset downloads, training runs, heavy/long jobs, or torch installation were performed during this refactor.

## 3. Exact commands to run on the server

Run from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
# PyTorch/Ultralytics are already supplied in the server venv; do not reinstall torch.
export PIP_USER=0
bash scripts/server_check.sh
bash scripts/run_manifest.sh configs/dgx.yaml
bash scripts/run_prepare.sh configs/dgx.yaml
```

Optional GAN preparation after a teammate implements a generator:

```bash
python src/export_gan_data.py configs/dgx.yaml --name <name> --size 256
python src/make_synthetic_dataset.py configs/dgx.yaml \
  --generator <name> \
  --translated-dir <processed>/gan/<name>/to_translate
```

Detector baselines:

```bash
bash scripts/run_baselines.sh configs/dgx.yaml
```

Evaluation:

```bash
python src/evaluate.py configs/dgx.yaml \
  --model A=results/models/A/weights/best.pt \
  --model B=results/models/B/weights/best.pt \
  --model D=results/models/D/weights/best.pt
```

The individual experiment runner is also available:

```bash
python src/run_experiment.py configs/dgx.yaml --experiment A
python src/run_experiment.py configs/dgx.yaml --experiment B
python src/run_experiment.py configs/dgx.yaml --experiment D
```

For long server jobs, see the tmux/nohup comments in `scripts/*.sh`.

## 4. Assumptions and uncertainties

- The Snapshot Serengeti bounding-box JSON has top-level `info`, `categories`, `annotations`, and `images`.
- The box category names are exactly `animal`, `person`, and `group`; a different category name fails clearly.
- Box bboxes are COCO `[x, y, width, height]`. Absolute boxes are asserted to be inside their image dimensions. Values in all four fields between `0` and `1.5` are treated as normalized and converted.
- Season JSON files contain `categories`, `images`, and `annotations`. Species category IDs are joined to species names by category ID. `image_id` is used first and `file_name` is used as fallback.
- Species annotations are assumed to be sequence-level rows as described. Unique species names are deduplicated before deciding that there is zero or more than one species label.
- The splits JSON is assumed to have exactly `{"splits": {"train": [...], "val": [...]}}`. Any changed structure fails with a clear error.
- The val list of locations is shuffled with seed 42 and split deterministically 50/50 by location. Odd location counts assign the first floor(n/2) locations to val and the remainder to test.
- Images in locations absent from train/val are counted and dropped.
- Dusk is retained in its own pool and excluded from main experiment metrics.
- Main subset selection prioritizes the requested night fraction and fills remaining class slots with day images, then uses remaining slots for dusk. The exact achievable night fraction is reported per class.
- The original image dimensions come from the bounding-box JSON. Resized files use the longest side of 1024 by default and JPEG quality 92.
- GAN export uses aspect-preserving thumbnail resize and center padding with black pixels to 256 or 512. This is documented so labels remain associated with the original object geometry.
- Ultralytics file lists and names are generated for each pool. Class names come from `configs/classes.yaml`.
- Generator implementations are placeholders and were not trained or executed.
- No server JSON files or images were available in this environment, so real dataset row counts and the actual per-class subset counts could not be verified.

## 5. Not done

- No real Snapshot Serengeti data was downloaded or inspected.
- No full 300 MB season JSON or split/box JSON was available locally.
- No actual manifest/subset counts were produced.
- CycleGAN, CUT, and MUNIT training and translation are intentionally TODO placeholders.
- No model training or real metric rows were generated.
- No GPU, CUDA, Ultralytics 8.4.x, or server environment was tested; only local static compilation and small dummy-data tests ran.
- Cross-dataset Nkhotakota support is a documented stub.
