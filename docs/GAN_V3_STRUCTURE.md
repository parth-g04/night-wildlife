# Structure-preserving CycleGAN V3 experiments

## Evidence and decision order

The operator reports that warm-start improved all three reported metrics over corresponding fresh V2 checkpoints and improved silhouettes, particularly for large animals. Warm V2 still loses fine detail and small animals and exhibits darkening, artificial flash, green casts and residual strip artifacts. Its reported median brightness at epoch 50 was 43.08 versus real colour night at 82.23. Warm outputs passing the colour-night heuristic 10/10 while the real colour-night references pass 5/10 is evidence against using the heuristic as the objective. The CPU strip probe recovered zero images. Its zero detections do not establish that strips are absent.

Transfer from V1 appears to improve preservation under this matched design. The cause of the remaining failures is unresolved. With 126 images per domain and 256-pixel inputs, sparse small-animal evidence, mixed exposure in the target, and loss of detail during resizing are plausible contributors. A GAN can satisfy reconstruction indirectly through the reverse mapping while its forward output degrades a subject. This makes a direct source-to-output structural term worth testing. No loss weight, camera strip, or optimizer setting has been isolated as the cause. The current comparison uses ten approved validation pairs. No official submission date is confirmed by the repository. [Pinned CycleGAN generator loss](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/models/cycle_gan_model.py#L136-L175)

| Order | Arm | Control variable | Compare |
| --- | --- | --- | --- |
| 0 | V1, fresh V2 and warm V2 as published | Existing evidence | Independent semantic checks on V1 40, fresh 50, warm 5, 10, 20 and 30 |
| 1 | V3 lower-LR control | `0.00005` versus `0.0002`, structure weight zero | Compare epochs 5 and 10 against the existing warm run during matched constant-LR windows |
| 2 | V3 normalized-gradient arm | Same `0.00005`, add structure weight `0.25` with uniform weighting | Compare to the lower-LR arm at 5, 10 and 15 |
| 3 | Optional targeted arm | Same optimizer and structure coefficient, change animal-region weight from zero to `1` | Only if the uniform arm retains night conversion and the semantic report supports targeting animal regions |

Use the exact existing 126-pair membership, seed and four epoch-40 V1 networks. Both new arms use ten constant epochs and five decay epochs, with checkpoints every five epochs. Compare the old 25+25 run only at the matched early windows. Use one new GPU experiment at a time. Judge brightness range and chromaticity against real nighttime images, structure and animal visibility across box sizes, and severe failure rates. Retain per-image evidence. Detector agreement and FID, KID and SSIM are supporting evidence.

The optional loss compares normalized signed gradients of the source day image and its own forward translation. Local gradient energy reduces sensitivity to additive brightness and contrast scaling. An energy floor avoids amplifying flat pixel noise. The loss has no pixelwise target-night match, brightness target, or image-wide colour objective. Optional animal weighting uses the exact crop-projected day boxes and the pinned 256×256 resize with no flips. Annotation classes are not optimization targets. The term contributes only through the day-to-night generator output. The code adds its gradient in a separate adapter without editing the pinned upstream checkout or changing network state keys. A zero weight takes the original upstream path. The consistency constraint can still discourage meaningful shadow changes or preserve unwanted strip edges. Inspect those cases before increasing its weight.

## DGX terminal 1 · deploy and run semantic evaluation

Run after any current GPU work has finished. The evaluator runs on CPU. Supply a leakage-screened, real-only Serengeti detector with a published standalone validation receipt and complete day and night sections. A real-only D run can qualify. Use its detector results root and the full trained model folder containing `training/` and `evaluate_validation/`. An augmented F or G model is unsuitable for this independent check. This tool reuses the published validation-selected confidence threshold and shows the detector's real-day and real-colour-night performance on the same crops that it checks for the GAN outputs. It measures class agreement conditional on localization, true-box and source-to-generated IoU, misses, unmatched predictions, confidence shifts and separate animal/background edge correlation. `box_size.csv` shows the small-box breakdown. Unmatched predictions are hallucination candidates and may instead be detector errors or missing source labels.

```bash
cd /home/labuser-AI-2/parth/night-wildlife
git fetch origin
git switch --detach origin/main
source .venv/bin/activate
set -euo pipefail

STUDY=screened_20261212T210446Z_audit_fix_20261213T075629Z
FRESH=review_20261213T135538Z_50
WARM=v1warm_20261213T154417Z_50
WORK="results/gan_auto/$STUDY"
TAG="v3_$(date -u +%Y%m%dT%H%M%SZ)"
read -r -p 'Real-only D results root: ' DETECTOR_ROOT
read -r -p 'Published real-only model folder: ' DETECTOR_RUN
SEM=(python -u scripts/gan_semantic_evaluation.py --study-id "$STUDY" --fresh-run "$FRESH" --warm-run "$WARM" \
  --count 10 --detector-root "$DETECTOR_ROOT" --detector-run "$DETECTOR_RUN")
"${SEM[@]}" --output-id "${TAG}_historical_comparison"
cat "$WORK/semantic_evaluation/${TAG}_historical_comparison/summary.csv"
```

Keep the ten-pair comparison fixed. If more camera-disjoint, human-verified colour validation data becomes available, publish a separate larger validation study and fixed checkpoint inventory before measuring it. The original matched validation and the held-out test retain their original roles. Real calibration on these ten matched crops does not establish full detector generalization. Set aside detector comparisons if the checkpoint's own day/night validity is inadequate or if the real references show severe class-specific misses.

## DGX terminal 1 · lower LR first, then the structure arm

These commands reverify the existing prepared dataset against the remediated screen and publish a new admission for this code version. They preserve all baseline and warm run receipts. Older interrupted V1/V2 jobs can still be resumed from their originally recorded implementation. Each new training invocation checks the exact warm reference dataset, V1 initialization hashes and validation count. Each full run requires its own matching throughput benchmark. GPU admission and the submission lock are shared with the stock trainer. Evaluation uses the same verified reference protocol and frozen V1 generator.

```bash
ADMISSION="${TAG}_admission"
GAN=(python -u scripts/gan_screened.py --study-id "$STUDY")
"${GAN[@]}" admit-exploratory --style color --dataset-id balanced_v1 \
  --admission-id "$ADMISSION" --expect-pairs 126

run_v3_arm() {
  local arm=$1 weight=$2 region=$3
  local run="${TAG}_${arm}" bench="${TAG}_${arm}_bench"
  local v3=(python -u scripts/gan_v3_train.py --study-id "$STUDY" --reference-warm-run "$WARM" \
    --exploratory-admission-id "$ADMISSION" --limit 126 --learning-rate 0.00005 \
    --structure-weight "$weight" --animal-weight "$region")
  "${v3[@]}" --run-id "$bench" benchmark --target-limit 126 --target-epochs 15
  python -m json.tool "$WORK/training/$bench/benchmark/measurement.json"
  "${v3[@]}" --run-id "$run" train --benchmark-id "$bench" --count 10 --epochs 10 5
  for epoch in 5 10 15; do
    "${GAN[@]}" evaluate --style color --run-id "$run" --count 10 --epoch "$epoch"
  done
}

run_v3_arm low_lr 0 0
"${SEM[@]}" --output-id "${TAG}_low_lr_semantics" \
  --additional-run low_lr_e05 "${TAG}_low_lr" 5 --additional-run low_lr_e10 "${TAG}_low_lr" 10
```

When the lower-LR control has been reviewed, run the uniform structure arm from the same shell. Stop adding variables if conversion remains weak or the independent measures show that the new constraint protects background edges while the subject still degrades.

```bash
run_v3_arm structure 0.25 0
"${SEM[@]}" --output-id "${TAG}_structure_semantics" \
  --additional-run low_lr_e10 "${TAG}_low_lr" 10 \
  --additional-run structure_e05 "${TAG}_structure" 5 \
  --additional-run structure_e10 "${TAG}_structure" 10 \
  --additional-run structure_e15 "${TAG}_structure" 15
```

Expect one GPU at 256×256 and batch one with four standard networks. The opt-in term adds grayscale gradients and local pooling to the forward generator update. It does not add a detector model or trainable network to GPU memory. Measure actual memory and throughput in the benchmark. At the supplied 9.68 updates/s, 252 updates take ~26 seconds, 630 take ~65 seconds, and a 1,890-update 15-epoch arm takes ~3 minutes 15 seconds before setup, evaluation and writes. The new loss throughput is unmeasured. A higher-resolution pilot is justified only if the matched analysis implicates loss of small details at 256; 512×512 has four times the spatial pixels and needs its own memory and throughput check. If direct consistency still leaves severe flash or global casts, consider a separate architecture whose learned residual acts primarily on luminance and whose chroma correction is bounded. Compare it as a new architecture with its own receipts and update budget.

## DGX terminal 2 · data inventory and external challenge

The existing iWildCam cross-dataset setup points to a normalized inventory and an established location/sequence split. It records illumination, source dimensions and annotation provenance. Its detector class mapping is different from Serengeti. Start with the actual local inventory and count colour, IR, unknown and conflicting metadata by split and location. Require established `train` membership and intact source hashes, reject shared locations or sequences, and screen near duplicates across each source and every protected inventory before proposing new training samples. Empty background frames may improve lighting diversity but do not provide positive animal-preservation supervision. Leave unknown illumination unclassified. No existing iWildCam files were merged into this experiment. [iWildCam adapter](../src/scene_generation/iwildcam.py) · [Configured split and provenance](../configs/scene_generation_cross_dataset.yaml)

Use lawful, provenance-recorded external daytime photos and camera-trap frames as separate challenge strata. Prepare a CSV with `id,image,sha256,source,license,capture_domain`; `capture_domain` is `camera_trap` or `wildlife_photo`. Choose the external inventory before viewing the outputs. Reuse it for the exact checkpoints selected on validation. The runner excludes near duplicates of Serengeti train/validation/test samples and other supplied challenges. It uses held-out pixels only for that overlap screen and writes no detector labels or final-test metrics. Use additional deduplication for any independent datasets that have already been introduced into the project.

```bash
python -u scripts/gan_external_robustness.py --study-id "$STUDY" \
  --manifest /path/to/licensed_challenge.csv --output-id "${TAG}_external" \
  --checkpoint warm10 "$WARM" 10 --checkpoint structure10 "${TAG}_structure" 10
```

Evaluate camera-trap and general wildlife photographs separately. Report lighting realism, motion or crop sensitivity, and animal preservation as descriptive challenge outcomes. No challenge output grants synthetic detector-export permission.
