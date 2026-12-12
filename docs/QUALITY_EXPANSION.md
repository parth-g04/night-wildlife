# NightWildlife quality expansion on DGX

Run from the existing Linux DGX checkout after active GPU work has finished. This runbook generates fresh publications. Existing feasibility runs, reviewed scene exports, and detector results remain available. Use validation to rank candidates. The commands below never launch held-out test inference.

Record each new run and retain completed and failed attempts using the [research artifact retention guide](RESEARCH_RETENTION.md).

The [automatically screened GAN V2 runbook](GAN_V2_AUTOMATED_SCREENING.md) covers the separate cohort, CPU inventory, targeted audit, throughput benchmark and unattended training. The steps below continue to use the strict human-verified reference.

## 1. Build review inventory while the GPU is occupied

The scalable shortlist uses the existing Serengeti pool, candidate CSVs, camera-layout overrides, and explicit layout crop and frame annotation decisions. The review budget is a target, never an eligibility claim. A layout decision applies to crop geometry only. Inspect the layout montage before approving the suggested crop or a zero crop. Split a mixed-framing layout using the existing `camera_layouts` CSV, then generate a fresh review version. The offline frame page shows box overlays and flags uncertain illumination, risky crops and small or edge-adjacent animals. Reviewers check every accepted frame and its boxes, including missing annotations the automatic checks cannot identify. No frame becomes approved by association with its camera.

```bash
cd /home/labuser-AI-2/parth/night-wildlife
source .venv/bin/activate
set -euo pipefail
SPRINT=results/gan_deadline/v1_epoch40_seed42
TAG="quality_$(date -u +%Y%m%dT%H%M%SZ)"
REVIEW="$SPRINT/v2/$TAG"
python scripts/gan_sprint.py --root "$SPRINT" --v2-run "$TAG" v2-review-bundle \
  --scalable --train-frames 2000 --validation-frames 448 --per-layout 2000
tar -czf "$REVIEW/review.tar.gz" -C "$REVIEW" review
```

Open `review/index.html` after extracting the complete archive. Filter by queue, inspect the source and projected boxes, enter a reviewer name, then record explicit `day`, `night_ir`, `night_color` or `exclude` decisions. Use the layout control to record crop evidence. Download both CSVs, or save a session JSON and reopen it in the same review bundle. For parallel reviewers, partition frame rows, reconcile any differing layout decisions explicitly, and combine each CSV with a single header and unique keys. Keep unresolved frames out of the combined file. The validation-night pool is shared between styles, so even fully reviewed data may support fewer than 200 references per style.

```bash
# Place the returned CSVs next to review/, then run ingestion.
python scripts/gan_sprint.py --root "$SPRINT" --v2-run "$TAG" v2-ingest --deduplicate \
  --frames "$REVIEW/frame-decisions.csv" --crops "$REVIEW/crop-decisions.csv"
APPROVALS="$REVIEW/approvals"
python -m json.tool "$APPROVALS/summary.json"
cat "$APPROVALS/rejections.csv"
for STYLE in color ir; do
  python scripts/gan_sprint.py --root "$SPRINT" --v2-run "${TAG}_${STYLE}" \
    --v2-approvals "$APPROVALS" --style "$STYLE" v2-prepare
  cat "$SPRINT/v2/${TAG}_${STYLE}/dataset/statistics.csv"
done
```

Run a style only when its summary shows enough verified train and validation pairs for the intended experiment. Ingestion rechecks source and label hashes and crop safety. Near-duplicate screening combines source-image difference hash and thumbnail RGB error. It compares training candidates against the full held-out inventory and validation candidates against the test inventory. Test images are used solely for duplicate screening. The summary reports approved pairs, camera counts, and exclusions. Prepared dataset statistics provide the post-preparation counts by style, class, and location. Full training samples equally from both domains with seeded camera and class balancing and records the exact resulting membership. The prepared native crops preserve aspect ratio and the pinned model still trains on a 256-pixel square input.

**Actual counts available here.** The operator reported 6 training images and 11 validation images per domain in the colour feasibility run. No new DGX inventory or approval artifact was available in the development checkout. The counts in `summary.json` and `statistics.csv` are the source of record for expanded eligibility. The configured legacy pool lists 448 total validation-night frames before illumination, crop and duplicate screening. It cannot supply 400 disjoint IR and 400 colour references from that pool alone.

## 2. Benchmark, train and compare CycleGAN checkpoints

Choose `STYLE=color` or `STYLE=ir`, `LIMIT` in the 1,000–2,000 target range when eligible, and `COUNT` no larger than the recorded validation pair count. Run one GPU command at a time. Use a representative two-epoch runtime benchmark of around 150–250 verified frames per domain from the same snapshot. This does not restrict the subsequent full run. The lightweight feasibility benchmark of 13.11 s for 12 nominal updates gives a crude linear projection of about 15.2–30.3 hours for 50 epochs at 1,000–2,000 pairs. It includes startup and checkpoint I/O and may substantially overstate the per-step time. Re-estimate from the representative run with `benchmark seconds × (50 × full steps per epoch) / (2 × benchmark steps per epoch)`, plus time for evaluations. These are planning estimates, not measured full-run durations.

```bash
STYLE=color
LIMIT=1600
# Set COUNT from the verified style summary, up to the requested 200–400 target.
COUNT=200
BENCH=(python scripts/gan_sprint.py --root "$SPRINT" --v2-run "${TAG}_${STYLE}_benchmark" --style "$STYLE" --v2-approvals "$APPROVALS")
FULL=(python scripts/gan_sprint.py --root "$SPRINT" --v2-run "${TAG}_${STYLE}" --style "$STYLE" --v2-approvals "$APPROVALS")
"${BENCH[@]}" v2-prepare
"${BENCH[@]}" v2-pilot --pilot-limit 200 --epochs 1 1
python -m json.tool "$SPRINT/v2/${TAG}_${STYLE}_benchmark/results/runs/v2_${STYLE}_pilot/benchmark.json"
"${FULL[@]}" v2-fit --train-limit "$LIMIT" --save-every 5
for epoch in $(seq 5 5 50); do
  "${FULL[@]}" v2-evaluate --mode full --epoch "$epoch" --count "$COUNT" --match-v1-inputs
done
```

Repeat for IR with its actual `COUNT`. If a domain only supports 160 references, use 160 consistently and report the shortfall. `--save-every 10` with `seq 10 10 50` is the other supported cadence. The full schedule uses 25 constant and 25 linear-decay epochs. Repeating the exact training command resumes at the newest complete checkpoint set. The native trainer restores network weights and scheduled epoch. It starts new optimizer and replay state. Training and evaluation share the DGX submission GPU lock and retain the CUDA admission checks.

Optional V1 initialization needs the intact G_A/G_B/D_A/D_B files for the chosen V1 epoch. The source files are hashed and copied into a new run. This branch starts a new 50-epoch schedule with fresh optimizer state. Compare it on the identical validation inventory against the fresh run before choosing deployment candidates. [Pinned trainer checkpoint loading](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/models/base_model.py)

```bash
WARM=(python scripts/gan_sprint.py --root "$SPRINT" --v2-run "${TAG}_${STYLE}_v1init40" --style "$STYLE" --v2-approvals "$APPROVALS")
"${WARM[@]}" v2-prepare
"${WARM[@]}" v2-fit --train-limit "$LIMIT" --save-every 5 --v1-init-epoch 40
for epoch in $(seq 5 5 50); do
  "${WARM[@]}" v2-evaluate --mode full --epoch "$epoch" --count "$COUNT" --match-v1-inputs
done
```

Matched V1 uses the same ordered source frames, crops, 256-pixel geometry and style-specific references as V2. V1’s previous historical mixed results remain separate. Read `paired_structure.csv`, the projected box overlays, low-structure examples and `matched_grids/`. Box-crop SSIM is an advisory appearance measurement, not detection AP or proof that the animal survived a translation. Have a reviewer record animal identity/count and box agreement in a copy of `visual_review.template.csv`. Prioritize failures and give each checkpoint the same audit sample when comparing pass rates. Select on preservation and visual night realism with FID/KID as supporting evidence. Do not use FID alone. Small-sample FID is sensitive to sample size. The feasibility FID/KID reported by the operator used only 11 frames per domain and should not be ranked with a full validation run.

```bash
EPOCH=50
VAL="$SPRINT/v2/${TAG}_${STYLE}/results/evaluation/v2_${STYLE}_full/${EPOCH}_n${COUNT}_paired"
cp -n "$VAL/visual_review.template.csv" "$REVIEW/${STYLE}_e${EPOCH}_preservation.csv"
# Enter yes/no for both checks and a reviewer for each inspected image. Leave pending rows blank.
"${FULL[@]}" v2-record-preservation --mode full --epoch "$EPOCH" --count "$COUNT" \
  --decisions "$REVIEW/${STYLE}_e${EPOCH}_preservation.csv"
```

## 3. Run matched RT-DETR F/G and a real-night baseline

Use the **exact YAML of the completed 30-epoch YOLO arms** as `BASE_CFG` and its registered run root as `AUG_ROOT`. The planner reconstructs canonical prepared views for the new root and verifies exact fingerprints against the existing prepared F/G receipts before training. It uses the corrected published D RT-DETR settings and the original pretrained weight hash. N is prepared directly from F’s real training rows and exact validation and test lists. It checks the original leakage receipts, preserves row provenance, and verifies the prepared image and label bytes against F. The same validation and test membership checks apply to expanded plans, and only the training cap changes. [Recover the failed N preparation](NIGHT_CONTROL_RECOVERY.md)

```bash
DETECTORS=results/detector_experiments
BASE_ROOT="$DETECTORS/v1"
RTDETR_ROOT="$DETECTORS/rtdetr30_D_seed42_20261212T084025Z"
# Set these to the published values, with F/G in AUG_ROOT.
: "${AUG_ROOT:?Set the existing F/G detector root}" "${BASE_CFG:?Set its exact YAML}" "${E_EXPORT:?Set its reviewed scene export}"
FG="$DETECTORS/quality_rtdetr_fg_$TAG"
python -m src.submission_detectors plan --config "$BASE_CFG" --config-out "$FG.yaml" --output "$FG" \
  --reference-root "$BASE_ROOT" --corrected-rtdetr-root "$RTDETR_ROOT" --match-prepared-root "$AUG_ROOT" \
  --scene-export "$E_EXPORT" --arms F G --models rtdetr_l
python -m src.submission_detectors run --config "$FG.yaml" prepare
python -m src.submission_detectors run --config "$FG.yaml" --device cuda:0 train

NIGHT="$DETECTORS/quality_night_control_$TAG"
python -m src.submission_detectors plan --config "$BASE_CFG" --config-out "$NIGHT.yaml" --output "$NIGHT" \
  --reference-root "$BASE_ROOT" --corrected-rtdetr-root "$RTDETR_ROOT" --match-prepared-root "$AUG_ROOT" \
  --arms N --models yolov8m rtdetr_l
python -m src.submission_detectors run --config "$NIGHT.yaml" prepare
python -m src.submission_detectors run --config "$NIGHT.yaml" --device cuda:0 train

LARGE="$DETECTORS/quality_expanded_$TAG"
python -m src.submission_detectors plan --config "$BASE_CFG" --config-out "$LARGE.yaml" --output "$LARGE" \
  --reference-root "$BASE_ROOT" --corrected-rtdetr-root "$RTDETR_ROOT" --real-train-cap 2000 \
  --scene-export "$E_EXPORT" --arms D F G --models yolov8m rtdetr_l
python -m src.submission_detectors run --config "$LARGE.yaml" prepare
python -m src.submission_detectors run --config "$LARGE.yaml" --device cuda:0 train
```

Use `--resume train` to resume an interrupted plan. Measure stage durations from `detector_runs.csv` and actual train counts from `dataset_distribution.csv`. The operator’s earlier corrected D timing of approximately three minutes is only a reference. An expanded plan with five times as many real images could take roughly five times as long at the same throughput; use the actual new prepared counts and model-specific prior time. Compare F against N on validation to isolate the addition of reviewed scenes. Compare F/G/D separately by architecture and condition. The expanded real split size may alter the synthetic fraction, which must be reported.

## 4. Expand approved scene diversity

The new quality config tightens mask topology, truncation, sharpness, contact support, ground boundaries, overlap, perspective jitter, upscaling and luminance limits. It constrains layouts to at most two animals and caps per-asset reuse at four. These are new trial settings; they need visual confirmation and may reduce yield. The five-class inventory report identifies unavailable IR cutouts. The initial mask library is reused with provenance checks. Prioritize new independent IR frames from train cameras for scarce classes. Inspect masks for complete legs and body, species identity and source contrast. Approve new segmentation sources, empty backgrounds and anatomy separately before rendering. Full reruns with more masks require a new V1 source library and matching config. [Reviewed source expansion workflow](SCENE_GENERATION_V2.md)

```bash
SCENE_CFG=configs/scene_generation_quality_expansion.yaml
SCENE_OUT="results/scene_generation/quality_$TAG"
python -m src.scene_generation.v2 --config "$SCENE_CFG" --output "$SCENE_OUT" \
  preflight reuse asset-quality review-assets
python -m src.scene_quality_inventory "$SCENE_OUT" --source-run results/scene_generation/pilot_cross_v1
# Review review-assets/index.html and save the new human asset-decisions.csv in SCENE_OUT.
python -m src.scene_generation.v2 --config "$SCENE_CFG" --output "$SCENE_OUT" usable-assets compatibility
python -m src.scene_quality_inventory "$SCENE_OUT"
python -m json.tool "$SCENE_OUT/compatibility/report.json"
python -m src.scene_generation.v2 --config "$SCENE_CFG" --output "$SCENE_OUT" \
  layouts compose screen validate review-scenes compare
# Review review-candidates/index.html. Submit confirmed scene decisions explicitly.
python -m src.scene_generation.v2 --config "$SCENE_CFG" --output "$SCENE_OUT" \
  --review "$SCENE_OUT/scene-decisions.csv" export
python -m src.submission_detectors inspect-scenes --export "$SCENE_OUT/export"
```

Read `compatibility/report.json` before composing. With a cap of four appearances per asset, a 100-positive target needs at least 25 distinct compatible assets even if all scenes have one animal, and more for multi-animal scenes. It also requires sufficient distinct backgrounds and human-approved results. The run reports shortfalls. Do not raise reuse limits merely to hit a quota. Hold scale up against native references at similar ground depth and review lighting direction, pose, contact shadows, false overlaps and mask edges at full resolution. For a measured time estimate, run a fresh smoke version with its own anatomy review and inspect stage `runtime.json` before scaling the proposal budget. This workspace has no measured DGX time for the new profile.

## 5. Application and evidence collection

Pin one verified release per style. The picker shows style, epoch, initialization and run ID, with V1 as the default. The native square output remains downloadable. The aspect-restored preview reverses square display scaling to the EXIF-oriented upload size; it cannot recover generator detail. Detection JSON exports the source dimensions, pixel boxes, threshold and checkpoint identity. Use independent qualitative review before configuring experimental GAN checkpoints for demonstrations.

```bash
# Set these to the actual published and reviewed release directories.
export NIGHTWILDLIFE_GAN_V2_COLOR="$SPRINT/v2/${TAG}_color/results/runs/v2_color_full/checkpoint-publications/50_n200"
export NIGHTWILDLIFE_GAN_V2_IR="$SPRINT/v2/${TAG}_ir/results/runs/v2_ir_full/checkpoint-publications/50_n200"
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
EVIDENCE="results/report_evidence/quality_$TAG"
python -m src.report_evidence --results results --output "$EVIDENCE" --validation-only --dpi 300
```
