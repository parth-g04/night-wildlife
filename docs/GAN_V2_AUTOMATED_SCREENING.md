# Automatically screened CycleGAN V2 on DGX

This opt-in workflow publishes an `automatically_screened` cohort under `results/gan_auto/<study-id>/`. The [strict human-verified workflow](QUALITY_EXPANSION.md) remains the reference. Follow [research artifact retention](RESEARCH_RETENTION.md) for all stages, including abstentions, rejected images, interrupted checkpoints and failed attempts. Wait for active detector GPU work to finish before deploying or running this checkout on DGX.

## What the screening establishes

- Reuse the published day/night candidate queues, the location-isolated pool manifest, central-frame OpenCV audit measurements, native YOLO class IDs, crop projection and source near-duplicate screening. The versioned policy in `src/gan_v2_screening.py` requires agreement with the existing candidate queue. Relative to that queue, it uses stricter brightness, saturation and dark-pixel bounds and abstains in the gaps. `night_ir` refers to IR-like appearance. True sensor modality requires camera metadata. Colour and IR are separate training runs.
- A crop requires a published layout approval with a matching source image and label witness from its original review bundle. The witness must match the candidate's camera, layout and native dimensions. A zero crop is allowed when explicitly approved for that geometry. Add reviewed layout decisions for uncovered camera families when coverage is low. Exact review approvals from several bundles can be supplied with repeated `--approvals`. Conflicting crops fail closed. A layout with both night styles in the original queue, fresh measurements or matching human decisions is withheld. Day and night at the same camera can still be eligible within its assigned split.
- Admit only images with existing positive, well-formed source annotations and full crop retention for every recorded box. Record native box-area distributions, flag small, edge and crowded targets for the targeted audit, and reject sub-two-pixel box sides. The screen cannot establish how many visible animals were missed by the original annotations. The dry run reports exact human decisions only where their image, label and crop evidence still match. Those observations are diagnostics for this fixed conservative policy. A future calibration requires disjoint camera groups for calibration and audit, a new policy version and a new dry run.
- The shared duplicate check indexes every test image and then every validation image before admitting training rows. It also excludes duplicates within the retained cohorts. Test pixels are read only for overlap screening. Content hashes freeze that inventory for later preparation and training. Similar captures outside the detector's perceptual thresholds can still evade duplicate detection. Retain source chronology and camera isolation in the interpretation.
- Prepared PNGs and projected labels preserve native crop aspect ratio. The existing 256-pixel CycleGAN tensor and matched metric protocol resize this crop to a square. This makes the V1/V2 comparison fair for geometry and leaves model-space distortion as a limitation. Paired SSIM and box SSIM flag examples for inspection. Human assessment of animal identity/count, alignment and nighttime appearance is needed to assess preservation.

## 1. CPU dry run and targeted audit

Run on DGX from the updated repository once deployment is authorized. This step requires the existing candidate CSVs and processed pool. A changed inventory that fails the configured split or candidate counts needs a documented config for its actual inventory. Inspect existing approval summaries and choose the exact published **approvals directory** with its sibling `review/`. Include any additional geometry-only approval publications from the verified layout workflow as extra `--approvals` arguments. Geometry-only approvals leave frame decisions blank.

For a completed screen with many missing crop rules, use the [camera-layout review](GAN_V2_LAYOUT_REVIEW.md). It ranks layouts, packages representative crops for a single decision per exact group, and publishes a new study using the original approvals and new geometry evidence.

If a completed targeted audit blocks training, follow the [audit remediation runbook](GAN_V2_AUDIT_REMEDIATION.md) to investigate and quarantine problem frames, optionally add crop approvals, and publish a fresh cohort for independent review.

```bash
cd /home/labuser-AI-2/parth/night-wildlife
source .venv/bin/activate
set -euo pipefail
find results/gan_deadline -type f -path '*/approvals/summary.json' -print
read -r -p 'Published approvals directory (without /summary.json): ' APPROVALS
test -f "$APPROVALS/_complete.json" && test -f "$(dirname "$APPROVALS")/review/_complete.json"
STUDY="screened_$(date -u +%Y%m%dT%H%M%SZ)"
WORK="results/gan_auto/$STUDY"
mkdir -p "$WORK"
python -u scripts/gan_screened.py --study-id "$STUDY" dry-run \
  --approvals "$APPROVALS" --audit-per-stratum 5 2>&1 | tee "$WORK/cpu-screen.log"
python -m json.tool "$WORK/cpu_screen/summary.json"
tar -czf "$WORK/targeted-audit.tar.gz" -C "$WORK/cpu_screen" targeted_audit
printf '%s\n' "$STUDY" > "$WORK/study-id.txt"
```

Open `targeted_audit/index.html` from the extracted archive. Use the stratum and illumination filters and record observations on the original, source boxes and projected crop. The bundle deliberately includes retained, rejected and borderline cases. Observe all sampled accepted day frames and accepted frames for the style you intend to train. Inspect borderline and rejected examples across layouts and reasons, including cases where eligibility is limited. Enter the real observer's name and return the downloaded JSON. A failed, unresolved or missing observation on a sampled accepted frame blocks training for that domain. This audit uses a purposive sample, so its observed error counts and denominators describe the inspected examples only. Missing and unrepresented strata remain visible in the reports. Investigate a failed audit, repair the underlying input or rules, and rerun under a new study ID. Source photos, annotation completeness and detector export decisions retain their separate meanings.

```bash
# Copy the actual downloaded observation file to this path first.
AUDIT=targeted_01
python scripts/gan_screened.py --study-id "$STUDY" record-audit \
  --observations "$WORK/screening-observations.json" --audit-id "$AUDIT"
python -m json.tool "$WORK/audits/$AUDIT/summary.json"
```

## 2. Prepare and benchmark a single style

Run `color` first if its screened and verified-reference counts support it. Use its own dataset, checkpoint and validation roots. Repeat with `STYLE=ir` and distinct training run IDs only if the audit and verified IR references support it. The CPU screen reports usable domain counts, camera coverage, class and box-area histograms, duplicate rejections, reviewed decision diagnostics and measured CPU time. The actual count is read from `screening.json` below. The preparation cap is configurable.

```bash
STYLE=color
DATASET=balanced_v1
BENCH="${STYLE}_fresh_bench"
RUN="${STYLE}_fresh_full"
python scripts/gan_screened.py --study-id "$STUDY" prepare --style "$STYLE" --dataset-id "$DATASET" --limit 2000
PREP="$WORK/datasets/$STYLE/$DATASET/screening.json"
PAIRS=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["actual_pairs"])' "$PREP")
COUNT=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["balanced_pairs"][sys.argv[2]]["human_verified_validation"])' "$WORK/cpu_screen/summary.json" "$STYLE")
BENCH_PAIRS=$(( PAIRS < 200 ? PAIRS : 200 ))
test "$BENCH_PAIRS" -ge 2
python -u scripts/gan_screened.py --study-id "$STUDY" benchmark --style "$STYLE" --dataset-id "$DATASET" \
  --audit-id "$AUDIT" --run-id "$BENCH" --limit "$BENCH_PAIRS" --target-limit "$PAIRS" --target-epochs 50
python -m json.tool "$WORK/training/$BENCH/benchmark/measurement.json"
# Optional matched quality check on the two-epoch checkpoint when COUNT is at least two.
if (( COUNT >= 2 )); then
  python scripts/gan_screened.py --study-id "$STUDY" evaluate --style "$STYLE" --run-id "$BENCH" --epoch 2 --count "$COUNT"
fi
```

The benchmark runs one constant-learning-rate epoch and one decay epoch on a camera/class-diverse subset of the prepared style. It logs selected counts, effective batch-one updates (`max(day, night)` per epoch), end-to-end training time, observed updates per second and a linear projection for the requested full schedule. It includes startup and checkpoint writes and excludes validation and admission waits. A very small eligible cohort gives a weak scale estimate. The published strict colour feasibility used **6 training images and 11 validation images per domain** and took **13.11 seconds**, as reported by the operator. That result demonstrates execution. A representative matched verified-versus-automatic data-quality experiment is infeasible at a 100–200-pair budget unless the new receipt shows enough approved, deduplicated verified data. To run an exploratory equal-size comparison at the smaller verified count, use the same resolution, seed, initialization, schedule, requested size and verified validation across both arms. Do not interpret a larger automatic run versus the six-pair reference as isolating screening quality. The development checkout has no DGX study inventory or new GPU timings to report.

## 3. Run the larger experiment unattended

Choose the schedule and image count after reading the measured projection and allowing time for held-out **validation**. The example uses the prepared balanced count with 25 constant and 25 decay epochs. A shorter run can use `CONSTANT=10` and `DECAY=10` under its own run ID while retaining a larger dataset. The sum must be divisible by five. The larger run requires a completed fresh benchmark with matching data, style and initialization and at least two human-verified validation pairs for that style. Without verified references, use the throughput result and review more reference frames before launching the larger matched experiment.

```bash
test "$COUNT" -ge 2
CONSTANT=25
DECAY=25
mkdir -p "$WORK/operator-logs"
LOG="$WORK/operator-logs/${RUN}_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash scripts/run_gan_screened.sh "$STUDY" "$STYLE" "$DATASET" "$AUDIT" "$BENCH" "$RUN" \
  "$PAIRS" "$COUNT" "$CONSTANT" "$DECAY" > "$LOG" 2>&1 < /dev/null &
printf '%s\n' "$!" > "${LOG%.log}.pid"
tail -f "$LOG"
```

For `tmux`, run the same Bash command in the foreground with the desired log redirection. Start one style at a time. The driver runs admission-guarded training first and then evaluates every saved five-epoch checkpoint in order using separate sequential GPU processes. Intermediate checkpoints can also be validated with the standalone `evaluate` command after an interruption has exited and the checkpoint receipt exists. This sequencing keeps uninterrupted training's optimizer state and prevents concurrent GPU jobs. The pinned trainer stores model networks at each checkpoint. Resume restores the newest complete numbered checkpoint and scheduled epoch with fresh optimizer and replay buffers. It is not a bitwise replay of an uninterrupted run. Partial checkpoint files and the prior `latest` aliases are retained separately during recovery. Prefer Ctrl-C in a foreground `tmux` session when intentionally stopping. Before resuming a detached run, verify that both its parent and GPU worker have exited. Repeat the exact larger command with the same IDs and a new operator log to resume pending training or validation. Changed inputs require a new version. The shared submission lock and GPU telemetry check protect each stage. Transient busy or incomplete telemetry is rechecked every 10 seconds for up to 120 seconds. Resource logs and training logs remain under the run. There is no busy-GPU override or held-out test command.

Optional initialization uses all four intact V1 epoch-40 networks. The receipt hashes them and the existing trainer copies and checks them in the new run. A matching warm benchmark and new run ID are required. V1 was trained on a mixed nighttime domain, so treat initialization as a separate experimental factor for both styles.

```bash
WARM_BENCH="${STYLE}_v1init40_bench"
WARM_RUN="${STYLE}_v1init40_full"
python -u scripts/gan_screened.py --study-id "$STUDY" benchmark --style "$STYLE" --dataset-id "$DATASET" \
  --audit-id "$AUDIT" --run-id "$WARM_BENCH" --limit "$BENCH_PAIRS" --target-limit "$PAIRS" \
  --target-epochs "$((CONSTANT+DECAY))" --v1-init
WARM_LOG="$WORK/operator-logs/${WARM_RUN}_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash scripts/run_gan_screened.sh "$STUDY" "$STYLE" "$DATASET" "$AUDIT" "$WARM_BENCH" "$WARM_RUN" \
  "$PAIRS" "$COUNT" "$CONSTANT" "$DECAY" --v1-init > "$WARM_LOG" 2>&1 < /dev/null &
```

## 4. Read the evidence and keep detector export gated

V1 epoch 40 and each V2 checkpoint use identical day frames, transforms and exact human-verified references for the selected style. The report saves FID, KID, paired/box SSIM, low-structure examples, identical-source visual grids and a human preservation template. At small sample sizes the FID estimate is especially sensitive to the sample. Record preservation and realism observations without choosing solely by FID. The report evidence exporter discovers `results/gan_auto` and labels the screened cohort and its verified reference separately. No automatic app release is created.

Optional training-day translations are staged as review material only, after a matched validation publication exists for the chosen checkpoint. The CPU audit cannot authorize detector export. Run the [post-training quality workflow](GAN_V2_SYNTHETIC_QC.md) and obtain a published quality receipt. Use a new output name and require a named human to record `decision=accept`, `animal_identity_verified=yes`, `animal_preserved=yes`, `boxes_align=yes` and `annotations_complete=yes` for each included image. The exporter checks the generated image hash, source/label hashes, original geometry and translation review token. Keep rejected rows and images as evidence. For a partial export, remove pending rows from the submitted CSV and preserve the original template. Any later detector arm must still pass its own dataset preparation and leakage screening.

```bash
EPOCH=5
TRANSLATE_N=20  # Choose a count no larger than the run's day selections.
python scripts/gan_screened.py --study-id "$STUDY" translate-review --style "$STYLE" --run-id "$RUN" \
  --epoch "$EPOCH" --limit "$TRANSLATE_N"
PACK="$WORK/training/$RUN/translation-review/${EPOCH}_n${TRANSLATE_N}"
cp -n "$PACK/preservation_review_template.csv" "$WORK/${RUN}_e${EPOCH}_detector_review.csv"
# Complete the actual per-image human review before running the export.
python src/make_synthetic_dataset.py configs/dgx.yaml --generator "gan_auto_${STUDY}_${RUN}_e${EPOCH}" \
  --translated-dir "$PACK/fake" --manifest "$PACK/manifest.json" \
  --review "$WORK/${RUN}_e${EPOCH}_detector_review.csv" --quality-receipt "$QC" --partial
```
