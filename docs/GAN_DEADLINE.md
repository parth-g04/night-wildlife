# GAN deadline sprint

The sprint uses the existing V1 epoch-40 weights and the pinned CycleGAN checkout. Work from the DGX checkout after syncing the sprint files. The existing V1 model uses a bicubic square resize to 256 × 256, RGB normalization to [-1, 1], and the A→B generator. The same full-frame resize projects the boxes. Translations, review packages, detector runs, and the IR pilot each receive their own output paths.

## V1 translation and review

```bash
cd /home/labuser-AI-2/parth/night-wildlife
source .venv/bin/activate
S=results/gan_deadline/v1_epoch40_seed42
python scripts/gan_sprint.py preflight --device cuda:0
python scripts/gan_sprint.py v1-translate --limit 500 --batch-size 8 --device cuda:0
python scripts/gan_sprint.py review-package
```

The commands use seed 42. V1 preflight checks the checkpoint, pinned checkout, split inventory, trainA links, and GPU admission. If the GPU is occupied, wait for admission or use `--device cpu` on the DGX. Rerun with the same arguments to recover after interruption. The 250-, 500-, and 1000-image limits are nested, and `--limit full` covers the entire train-day pool. Valid images and sidecars are reused. A damaged image or sidecar is preserved under `$S/damaged` before its replacement is generated. Use a fresh `--root` for a different seed or checkpoint.

The first 500-image review package opens at `$S/review/first500/index.html`. Copy the whole `first500` directory to the reviewer’s machine and open the HTML from disk. Compare the original, translation, and expected boxes. Check that visible animals and counts are unchanged, boxes still align, and the result suits nighttime training. Use A/R for decisions and the arrow keys to navigate. Download `review.csv` and return it to `$S/review/first500/review.csv` on the DGX. The decision binds the reviewer, generated checksum, and source/annotation manifest token. The contact sheets and `screening.json` contain advisory signals. Severe decode or checksum failures appear in the exclusion log. Lighting, contrast, duplicate-byte, and grayscale edge heuristics can prioritize manual review.

To review while generation is underway, use a distinct snapshot name such as `python scripts/gan_sprint.py --package early review-package`. This reads only published items. Import the early review CSV into a later snapshot to carry forward matching decisions. Keep package and export names distinct when adding approvals so prior handoffs remain reproducible. The interface downloads only recorded decisions, and an export can proceed with any nonempty set of valid accepts.

## Detector handoff

```bash
python scripts/gan_sprint.py export-approved --review "$S/review/first500/review.csv"
D="$S/handoffs/first500"
bash scripts/run_detector_experiments.sh --config "$D/config/detector.yaml" \
  --dataset serengeti --experiment C_V1 --detector yolov8m --seed 42 \
  --profile full --device cuda:0 --approve-full --resume train evaluate
```

The export uses the existing approved translation importer and detector registry. The full data view contains all real daytime training images, all accepted translations, and the established real validation and test splits. Its YOLO configuration is `$D/detector/serengeti/C_V1/seed_42/full/prepared/dataset.yaml`. The report, provenance, and per-split COCO instances live in `$D/validation/`. COCO paths are relative to the prepared directory and use 1-based category IDs. The detector command trains with the approved view and evaluates on validation using the existing local YOLO weights and evaluator dependencies. The held-out test may be evaluated separately at final model selection using `--final-test evaluate` in place of `train evaluate`, without changing the profile, config, or seed. [Detector setup](DETECTOR_EXPERIMENTS.md)

## V2 IR pilot

Use the existing [audit and approval instructions](DATASET_V2.md#audit-and-approval-files). Reuse `results/gan_v2/audit/` and its crop and illumination examples. Use the existing candidate CSVs to prioritize day and IR training examples and inspect each selected source and its annotations. Aim for up to 150 approved training images per domain across the target classes and multiple camera locations, favoring layouts already reviewed. Approve a zero crop explicitly when appropriate. Record actual decisions in `configs/gan_v2_crops.local.yaml` and `configs/gan_v2_illumination.local.csv`. The evaluation needs at least 32 validation-day images from crop-approved layouts, and 32 individually reviewed IR validation-night images from crop-approved layouts. Choose a smaller common sample count if needed. FID is exploratory at this sample size. Color work can follow the existing V2 workflow separately.

```bash
python scripts/gan_sprint.py v2-prepare
python scripts/gan_sprint.py v2-pilot --pilot-limit 150 --epochs 1 1
python scripts/gan_sprint.py v2-evaluate --epoch 2 --count 32
```

The pilot caps each reviewed domain and uses the existing per-epoch checkpoint resume. Its training log is `$S/v2/ir_deadline/results/runs/v2_ir_pilot/training.log`. Watch it with `tail -f` in a second terminal. Repeat the same invocation to resume. If the approved input bundle or training schedule changes, pass a new global `--v2-run NAME` to all V2 stages. Evaluation writes the preview sheets first, then saves FID, KID, paired grayscale SSIM and the sample manifest. To compute a matched V1 baseline, append `--compare-v1` to the evaluation command. It uses the same validation source IDs and reviewed IR references, with V1’s own full-frame preprocessing. The historical mixed-domain V1 scores used a different reference set. The metrics require the existing `requirements-gan-v2.txt` packages and Inception weights.

## Application inference

```bash
python scripts/gan_sprint.py app-smoke --device cpu
python scripts/gan_sprint.py summary
```

Optional `--image /path/to/photo.jpg` uses a specified fixture as the upload. The smoke test writes the generated PNG and checkpoint metadata under `$S/app_smoke/`. Person 3 can cache the backend within the final Streamlit application.

To verify a fresh upload on DGX, set `PHOTO` to a local RGB photograph and run `python scripts/gan_sprint.py app-smoke --device cpu --image "$PHOTO" --fresh`. The result prints `"cached": false` and is saved beside earlier smokes with input, checkpoint, and output hashes.

```python
import streamlit as st
from src.gan_inference import NightTranslator

@st.cache_resource
def get_translator():
    return NightTranslator()

# uploaded_file is the application's existing Streamlit file upload.
if uploaded_file is not None:
    uploaded_file.seek(0)
    generated, metadata = get_translator().translate(uploaded_file)
    st.image(generated)
```

The default device is CPU. Use `device="cuda:0"` on an allocated GPU or `device="auto"` to select CUDA when available and otherwise use CPU. The backend needs Pillow, NumPy, PyTorch, torchvision and the pinned checkout’s network file. For V2, pass `NightTranslator(checkpoint=local_v2_generator, version="v2", size=trained_size, bottom_fraction=approved_fraction)`. Take the size from the run’s `data/plan.json`. Use the crop fraction approved for the input camera if known. An ordinary app upload defaults to a full-frame resize.

## MUNIT feasibility

The repository’s MUNIT adapter is a placeholder. The original NVIDIA implementation is unmaintained, documents Python 2.7/3.6, and hardcodes CUDA in its trainer. A rapid integration on Python 3.12 with the B200 stack is unverified and would require an isolated compatibility port before any pilot. Keep it outside this deadline’s execution path. [NVIDIA MUNIT README](https://github.com/NVlabs/MUNIT/blob/master/README.md) · [NVIDIA MUNIT trainer](https://github.com/NVlabs/MUNIT/blob/master/train.py)
