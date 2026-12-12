# NightWildlife submission runs on DGX

Use the existing checkout and virtual environment. [Start the CPU-only CycleGAN V2 review and benchmark workflow](GAN_V2_ACCELERATED.md) while the detector plans are being prepared. Run one GPU training or evaluation job at a time. The submission detector command serializes its own GPU jobs, and the existing runner checks admission before model work. Keep manual Streamlit tests and screenshots paused until development is complete.

## Matched 30-epoch D runs

The D plan validates the original eight-epoch YOLOv8m and Faster R-CNN publications, pins their pretrained weights, and prepares a fresh version from the same configuration. The new train, validation and test fingerprints, annotation protocol and held-out leakage receipt must agree before launch. The corrected RT-DETR reference is checked against the same exact inventory and its standalone validation publication. The configurations retain each architecture’s original optimization settings. In the default pilot these are SGD at `0.002`, batch 16 and FP32 for YOLOv8m, and the native SGD with cosine schedule at `0.005`, batch 4 and configured AMP for Faster R-CNN. The 30-epoch budget is the change for these two architectures. [Detector adapter](../src/detector_experiments/adapters.py)

```bash
cd /home/labuser-AI-2/parth/night-wildlife
source .venv/bin/activate
set -euo pipefail
DETECTORS=results/detector_experiments
BASE_ROOT="$DETECTORS/v1"
BASE_CFG=configs/detector_experiments.yaml
RTDETR_ROOT="$DETECTORS/rtdetr30_D_seed42_20261212T084025Z"
D30="$DETECTORS/d30_matched_$(date -u +%Y%m%dT%H%M%SZ)"
D_CFG="${D30}.yaml"
python -m src.submission_detectors plan --config "$BASE_CFG" --reference-root "$BASE_ROOT" \
  --corrected-rtdetr-root "$RTDETR_ROOT" --output "$D30" --config-out "$D_CFG" \
  --arms D --models yolov8m fasterrcnn_r50_fpn
python -m src.submission_detectors run --config "$D_CFG" prepare
python -m src.submission_detectors run --config "$D_CFG" --device cuda:0 train
```

Training is followed by standalone validation for each completed architecture before the next model is launched. Each GPU stage runs in a separate process so its CUDA context can be released at exit. Training, standalone validation, and CUDA final evaluation retry only the runner’s busy-GPU or incomplete-telemetry denial. This covers both training to validation and validation to the next model’s training. A listed compute process still blocks admission at zero utilization. The default interval is 10 seconds and the retry window is 120 seconds from the first denial. Each retry invokes the existing GPU guard. The deadline prevents new retries once it expires. A check already in progress can finish. The optional cooldown before each pending GPU stage defaults to zero.

```bash
python -m src.submission_detectors run --config "$D_CFG" --device cuda:0 \
  --gpu-cooldown 10 --gpu-retry-interval 10 --gpu-max-wait 120 train
```

Training writes `logs/submission-training-*/attempts.jsonl` and evaluation writes `logs/submission-evaluation-*/attempts.jsonl` under the versioned run. Each entry identifies the stage and links to that attempt’s `event.json` and `resources.json` when available. Set `--gpu-max-wait 0` for a single admission attempt. When the window expires, inspect those diagnostics and wait for the GPU to clear. Completed publications are retained. Other training and evaluation failures stop immediately.

To continue the sequence, rerun with the same config and device. `--resume train` skips completed training and validation publications, retries pending validation, and resumes interrupted training where needed. `validation` evaluates completed checkpoints that lack standalone results and skips models with no completed training publication.

```bash
python -m src.submission_detectors run --config "$D_CFG" --device cuda:0 --resume train
python -m src.submission_detectors run --config "$D_CFG" --device cuda:0 validation
```

Keep the plan and YAML beside the versioned output. Change `BASE_ROOT` and `BASE_CFG` only if the original pilot was published from a different exact source.

## Experiment E and remaining approved augmentation

Locate E’s completed preparation and standalone metrics independently from the export. Use the export actually registered by that E run. The inspector verifies the export and the bound human decisions, and reports actual positive and negative images, annotated class counts, human-recorded species where available, and source-asset and background reuse. The prepared inventory section shows what survived eligibility and sampling. A small or single-species export is a narrow augmentation trial. Record the actual coverage and avoid general claims about synthetic scenes.

```bash
find "$DETECTORS" results/scene_generation -path '*/E/seed_42/*/prepared/_complete.json' -print
find "$DETECTORS" results/scene_generation -path '*/E/seed_42/*/*/evaluate_validation/metrics.json' -print
find results/scene_generation -path '*/export/provenance.json' -print
# Set these to the actual published paths returned above.
E_EXPORT=results/scene_generation/pilot_cross_v2_anatomy_review/export
E_PREP="$(find "$DETECTORS" results/scene_generation -path '*/E/seed_42/*/prepared/_complete.json' -printf '%h\n' | sort)"
printf '%s\n' "$E_PREP"
# If multiple E preparations are listed, set E_PREP to the relevant single directory.
python -m src.submission_detectors inspect-scenes --export "$E_EXPORT" --prepared "$E_PREP"
```

If E’s training receipt exists and its standalone validation is still pending, use the exact config, output root, profile and architecture that produced the training receipt. For a standard scene-run YOLOv8m pilot published by the V2 exporter, the command is:

```bash
bash scripts/run_detector_experiments.sh --config "$E_EXPORT/detector.yaml" \
  --output "${E_EXPORT%/export}/detector-runs" --dataset serengeti --experiment E \
  --detector yolov8m --profile pilot --seed 42 --device cuda:0 evaluate
```

After inspecting the library, prepare E_REPLACE, F and G against exactly that reviewed export. E_REPLACE substitutes eligible synthetic images for part of the day training inventory. F adds scene images to real night. G adds them to real day and real night. The runner verifies approval, mask/box geometry and source provenance again and screens for leakage. Preparation can proceed on CPU. Launch training after reviewing the printed compositions. If the export is too narrow for the intended claim, keep the results exploratory or leave that arm pending. H needs a diverse and sufficiently large approved synthetic-only library. Diffusion additionally needs a reviewed export with the three scene receipts and geometry provenance. Both remain conditional.

```bash
SCENE30="$DETECTORS/scene_arms30_$(date -u +%Y%m%dT%H%M%SZ)"
SCENE_CFG="${SCENE30}.yaml"
python -m src.submission_detectors plan --config "$BASE_CFG" --reference-root "$BASE_ROOT" \
  --output "$SCENE30" --config-out "$SCENE_CFG" --scene-export "$E_EXPORT" \
  --arms E_REPLACE F G --models yolov8m
python -m src.submission_detectors run --config "$SCENE_CFG" prepare
python -m src.submission_detectors run --config "$SCENE_CFG" --device cuda:0 train
```

The augmentation comparison uses one fresh 30-epoch YOLOv8m plan for all eligible arms. It holds validation and test inventories constant with D and keeps original main and C_V1 publications discoverable. The addition arms can differ in training image count. The replacement comparison uses an explicit common synthetic count and verifies equal total training counts after leakage screening. Use a count actually supported by the sparsest reviewed pool. Record positive/negative composition even when total image counts match. If C_V2 review is pending, start with the eligible arms and create a new version when the C_V2 pool can join. Do not reuse the same version with a changed quota or pool.

```bash
C1_HANDOFF=results/gan_deadline/v1_epoch40_seed42/handoffs/first500
C1_POOL="$(python - "$C1_HANDOFF/config/detector.yaml" <<'PY'
import sys
from pathlib import Path
import yaml
d = yaml.safe_load(Path(sys.argv[1]).read_text())
print(d['datasets']['serengeti']['reviewed_sources']['cyclegan_v1']['path'])
PY
)"
AUG30="$DETECTORS/augmentation30_$(date -u +%Y%m%dT%H%M%SZ)"
AUG_CFG="${AUG30}.yaml"
python -m src.submission_detectors plan --config "$BASE_CFG" --reference-root "$BASE_ROOT" \
  --output "$AUG30" --config-out "$AUG_CFG" --scene-export "$E_EXPORT" --c-v1-pool "$C1_POOL" \
  --arms A B C_V1 E --models yolov8m
python -m src.submission_detectors run --config "$AUG_CFG" prepare
python -m src.submission_detectors run --config "$AUG_CFG" --device cuda:0 train
```

For C_V2, translate only training-day images from the verified GAN dataset. The sprint checks the selected checkpoint’s validation publication and GPU admission before publishing candidates for separate translation review. Set `SELECTED_EPOCH` using validation evidence and keep `COUNT` set to the selected validation receipt’s sample count. Only accepts from the returned preservation CSV enter the detector pool.

```bash
# Requires SPRINT, FEAS, APPROVALS, STYLE and COUNT from the GAN runbook. Set SELECTED_EPOCH explicitly.
GAN_RUN="$SPRINT/v2/$FEAS"
python scripts/gan_sprint.py --root "$SPRINT" --v2-run "$FEAS" --v2-approvals "$APPROVALS" \
  --style "$STYLE" v2-translate-train --epoch "$SELECTED_EPOCH" --count "$COUNT"
TRANSLATION="$GAN_RUN/results/train_translations/v2_${STYLE}_pilot/$SELECTED_EPOCH"
cp -n "$TRANSLATION/preservation_review_template.csv" "$TRANSLATION/preservation_review.csv"
# Retain rows with explicit accept/reject decisions and reviewer names. Remove pending rows and retain the review tokens.
GENERATOR="cyclegan_v2_${FEAS}_${STYLE}_e${SELECTED_EPOCH}"
python src/make_synthetic_dataset.py configs/dgx.yaml --partial --generator "$GENERATOR" \
  --translated-dir "$TRANSLATION/fake" --manifest "$TRANSLATION/manifest.json" \
  --review "$TRANSLATION/preservation_review.csv"
C2_POOL="$HOME/shared_data/processed/night_wildlife/serengeti/pool/train_synth_$GENERATOR"
MATCHED="$DETECTORS/augmentation30_replacement_$(date -u +%Y%m%dT%H%M%SZ)"
MATCH_CFG="${MATCHED}.yaml"
# Set MATCH_N to a count supported by every reviewed pool.
python -m src.submission_detectors plan --config "$BASE_CFG" --reference-root "$BASE_ROOT" \
  --output "$MATCHED" --config-out "$MATCH_CFG" --scene-export "$E_EXPORT" --c-v1-pool "$C1_POOL" \
  --c-v2-pool "$C2_POOL" --arms A B C_V1 E C_V2 --models yolov8m --matched-synthetic "$MATCH_N"
python -m src.submission_detectors run --config "$MATCH_CFG" prepare
python -m src.submission_detectors run --config "$MATCH_CFG" --device cuda:0 train
```

For matched duration with the original addition methods once C_V2 is eligible, use the same five-arm command with a new output and omit `--matched-synthetic`. The published comparison identifies both conditions by run and training composition.

## Freeze the final evaluation before opening test results

Use the standalone validation table and the same inventory and COCO protocol for selection. Record the criteria and the compared runs before looking at test outputs. Export and freeze one selected best checkpoint from the canonical trained run. The receipt binds its SHA-256, the training and prepared publications, the standalone validation receipt, annotation protocol, metric settings, confidence threshold and real test inventory. Final evaluation reuses the saved validation predictions and the frozen threshold, then runs inference on the test inventory. It publishes the normal `evaluate_test` stage with a link to the freeze receipt.

```bash
SELECTION_EVIDENCE="results/report_evidence/validation_$(date -u +%Y%m%dT%H%M%SZ)"
python -m src.report_evidence --results results --output "$SELECTION_EVIDENCE" --validation-only --dpi 300
# Review standalone validation and decide before running the commands below.
# Set these from validation, and use the exact original config for that run.
SELECT_ROOT="$D30"
SELECT_CFG="$D_CFG"
SELECT_ARCH=yolov8m
SELECT_RUN="$SELECT_ROOT/serengeti/D/seed_42/pilot/$SELECT_ARCH"
# Set CRITERION to the actual rationale and reference the standalone validation cohort.
python -m src.submission_detectors freeze --output "$SELECT_ROOT" --config "$SELECT_CFG" \
  --run "$SELECT_RUN" --criterion "$CRITERION"
python -m src.submission_detectors evaluate-frozen --output "$SELECT_ROOT" --config "$SELECT_CFG" --run "$SELECT_RUN"
EVIDENCE="results/report_evidence/submission_$(date -u +%Y%m%dT%H%M%SZ)"
python -m src.report_evidence --results results --output "$EVIDENCE" --dpi 300 --samples-per-stage 4
tar -czf "$EVIDENCE.tar.gz" -C "$(dirname "$EVIDENCE")" "$(basename "$EVIDENCE")"
```

Review `evidence_manifest.json` for discovered runs, absent publications and frozen-test provenance. `detector_runs.csv` reports configured epochs and measured stage duration where a matching successful event is available. `gan_benchmarks.csv` records the actual scoped V2 training timings. Synthetic counts and reuse come from the published export and preparation inventories. Keep historical, training-time validation, standalone validation and held-out final test results distinct in the report. [Evidence details](REPORT_EVIDENCE.md)
