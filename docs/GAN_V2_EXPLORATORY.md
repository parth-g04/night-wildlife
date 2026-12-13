# Exploratory image-only CycleGAN V2 on DGX

Use this separate versioned pathway for unpaired GAN experiments on the existing remediated `balanced_v1` colour dataset. The strict human-audited pathway still requires `--audit-id` and all of its checks. This pathway uses `--exploratory-admission-id` and labels the training and evaluation receipts `automatically_screened_exploratory`. Existing audit observations and their publication directories stay intact.

The CPU admission reproduces the original illumination and mixed-style screen, approved crops, full recorded box retention, quarantine, training and held-out duplicate screening, and exact prepared crop pixels. It verifies source hashes, balanced prepared membership, and screening provenance. It does not require all 118 audit observations. A published adverse or uncertain finding on an accepted frame in this remediated study still requires remediation. An acknowledged semantic failure is never converted to approval. [Audit remediation runbook](GAN_V2_AUDIT_REMEDIATION.md)

CycleGAN consumes unpaired images. Recorded classes and boxes support sampling and crop safety and are not GAN training targets. The experimental receipt makes no claim about animal identity, annotation completeness or detector readiness. The screened translation-review command refuses exploratory checkpoints. Existing exploratory admission or validation receipts grant no detector export permission.

## Deploy and publish CPU admission

Run on DGX after active GPU work has finished. Select the already published remediated study. The command checks for exactly **126 images per domain** in its `balanced_v1` publication. A mismatch or failed integrity check stops the workflow. Preserve existing runs by using fresh IDs.

```bash
cd /home/labuser-AI-2/parth/night-wildlife
git switch main
git pull --ff-only origin main
source .venv/bin/activate
set -euo pipefail

find results/gan_auto -path '*/datasets/color/balanced_v1/screening.json' -print
read -r -p 'Remediated study ID with the 126-pair dataset: ' STUDY
WORK="results/gan_auto/$STUDY"
DATASET=balanced_v1
PAIRS=126
TAG="exploratory_$(date -u +%Y%m%dT%H%M%SZ)"
ADMISSION="${TAG}_v1"
BENCH="${TAG}_color_bench"
RUN="${TAG}_color_e50"
GAN=(python -u scripts/gan_screened.py --study-id "$STUDY")
"${GAN[@]}" admit-exploratory --style color --dataset-id "$DATASET" \
  --admission-id "$ADMISSION" --expect-pairs "$PAIRS"
python -m json.tool "$WORK/exploratory_admissions/$ADMISSION/admission.json"
```

## Two-epoch GPU benchmark and 50-epoch run

This benchmark runs on the same 126-image-per-domain cohort as full training. Use its measured throughput and projection before launching. The full run uses 25 constant and 25 decay epochs. It saves checkpoint sets every five epochs. The driver uses a single GPU stage at a time, then runs frozen matched V1/V2 evaluation at each published checkpoint. Verified validation samples remain mandatory. The commands have no test-evaluation stage.

```bash
"${GAN[@]}" benchmark --style color --dataset-id "$DATASET" --exploratory-admission-id "$ADMISSION" \
  --run-id "$BENCH" --limit "$PAIRS" --target-limit "$PAIRS" --target-epochs 50
python -m json.tool "$WORK/training/$BENCH/benchmark/measurement.json"

COUNT=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["balanced_pairs"]["color"]["human_verified_validation"])' \
  "$WORK/cpu_screen/summary.json")
test "$COUNT" -ge 2
mkdir -p "$WORK/operator-logs"
LOG="$WORK/operator-logs/${RUN}_$(date -u +%Y%m%dT%H%M%SZ).log"
nohup bash scripts/run_gan_exploratory.sh "$STUDY" color "$DATASET" "$ADMISSION" "$BENCH" "$RUN" \
  "$PAIRS" "$COUNT" 25 25 > "$LOG" 2>&1 < /dev/null &
printf '%s\n' "$!" > "${LOG%.log}.pid"
tail -f "$LOG"
```

Use the same arguments and recorded implementation for recovery, with a new operator log. The first full invocation binds the exact benchmark, admission receipt, dataset, validation count, code/config hashes and V1 generator hash. Keep the checkout stable for the active run. The numbered checkpoint and validation safeguards are shared with the strict workflow. [Checkpoint and evaluation details](GAN_V2_AUTOMATED_SCREENING.md)
