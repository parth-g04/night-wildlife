# Compare V1 warm-start and measure colour cohort expansion

## Decision for the submission run

Run the warm-start on the same 126-pair cohort first. The completed fresh V2 run is the comparison baseline. Its 100 generated validation examples show that its illumination transformation did not preserve animal structure adequately. The operator reported V2 epoch-50 FID 336.8258 versus V1's 338.6892, KID 0.146992 versus 0.078897, and grayscale SSIM 0.164899 versus 0.641347 on ten shared validation examples. The small FID difference does not offset the visual failures. Median mean brightness was 82.23 for real colour night, 118.31 for V1 and 44.90 for V2 epoch 50. Use the fresh baseline as evidence of a trade-off, and keep all its checkpoints and evaluations.

## Terminal 1 · preflight, benchmark and warm-start

Deploy from the DGX checkout after active training is finished. The CPU preflight verifies the completed fresh run, its exact admitted dataset and seed, all ten checkpoint and evaluation receipts, and all four V1 weight archives. It strictly loads the weights on matching CPU architectures and checks V1 `G_A` against the baseline's frozen evaluation generator. A missing archive or incompatible checkpoint blocks the warm-start. Use a fresh run name.

```bash
cd /home/labuser-AI-2/parth/night-wildlife
git fetch origin
git switch --detach origin/main
source .venv/bin/activate
set -euo pipefail
STUDY=screened_20261212T210446Z_audit_fix_20261213T075629Z
BASELINE=review_20261213T135538Z_50
WORK="results/gan_auto/$STUDY"
TAG="v1warm_$(date -u +%Y%m%dT%H%M%SZ)"
BENCH="${TAG}_bench"
WARM="${TAG}_50"
GAN=(python -u scripts/gan_screened.py --study-id "$STUDY")

python -u scripts/gan_v1_warmstart.py --study-id "$STUDY" --baseline-run "$BASELINE" \
  --dataset-id balanced_v1 --receipt-id "$TAG"
DESIGN="$WORK/warmstart_preflight/$TAG/design.json"
read -r ADMISSION PAIRS COUNT < <(python -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["admission_id"], d["pairs"], d["count"])' "$DESIGN")
test "$PAIRS" -eq 126
test "$COUNT" -eq 10
python -c 'import hashlib,json,sys; from pathlib import Path; d=json.load(open(sys.argv[1])); assert all(hashlib.file_digest(Path(r["path"]).open("rb"),"sha256").hexdigest()==r["sha256"] for r in d["v1_initialization"].values())' "$DESIGN"

"${GAN[@]}" benchmark --style color --dataset-id balanced_v1 --exploratory-admission-id "$ADMISSION" \
  --run-id "$BENCH" --limit "$PAIRS" --target-limit "$PAIRS" --target-epochs 50 --v1-init
python -m json.tool "$WORK/training/$BENCH/benchmark/measurement.json"
```

After checking throughput, start the warm run and its sequential checkpoint evaluations. Leave the checkout and data mounts in place during execution. The 25 constant and 25 decay epochs, data, seed, batch size, LR, LSGAN, identity and cycle weights match the fresh baseline. V1 epoch 40 initializes `G_A` (day to night), `G_B` (night to day), `D_A` (target night discriminator) and `D_B` (source day discriminator). Each network is copied into the new run and its SHA-256 checked. The warm run starts Adam and the linear schedule at epoch 1 with new replay buffers, counters and random state driven by the original V2 seed. It does not import V1 optimizer history or advance to epoch 41. Both full runs have 6,300 updates. The transferred networks reflect V1's prior mixed-night training, which is part of this initialization comparison. [Pinned weight loader](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/models/base_model.py#L78-L117)

```bash
mkdir -p "$WORK/operator-logs"
LOG="$WORK/operator-logs/${WARM}.log"
nohup bash scripts/run_gan_exploratory.sh "$STUDY" color balanced_v1 "$ADMISSION" "$BENCH" "$WARM" \
  "$PAIRS" "$COUNT" 25 25 --v1-init > "$LOG" 2>&1 < /dev/null &
printf '%s\n' "$!" > "${LOG%.log}.pid"
tail -f "$LOG"
```

Resume with the exact same IDs and flags and a fresh operator log if interrupted. The full recipe requires the warm benchmark's exact initialization hashes. The existing GPU lock and telemetry guard apply to training and every evaluation. The validation and test boundaries remain unchanged.

## Terminal 2 · CPU expansion inventory and preprocessing check

Run alongside training after the benchmark, or run separately to avoid CPU contention. The tool reads the original immutable screen and tallies first rejection reasons and exposed secondary photometry, mixed layout, or risky crop blockers. `exclusions.csv` groups by camera, layout, dimensions, capture session, observed threshold outcome and rejection reason. It includes the crop-only upper bound, machine proposals and actual counterfactual survivors for each group. `proposal-inventory.json` links potential additions to exact source hashes and geometry. `summary.json` records balanced counts after rerunning the original duplicate checks and accounting for displaced baseline examples.

```bash
cd /home/labuser-AI-2/parth/night-wildlife
source .venv/bin/activate
set -euo pipefail
STUDY=screened_20261212T210446Z_audit_fix_20261213T075629Z
BASELINE=review_20261213T135538Z_50
WORK="results/gan_auto/$STUDY"
INVENTORY="strip_probe_$(date -u +%Y%m%dT%H%M%SZ)"
nice -n 10 python -u scripts/gan_expansion_inventory.py --study-id "$STUDY" --baseline-run "$BASELINE" \
  --inventory-id "$INVENTORY"
python -m json.tool "$WORK/expansion_inventories/$INVENTORY/summary.json"
```

The strip probe requires a consistent native-resolution boundary and repeated bottom detail across at least four distinct recorded capture days. It takes at most one witness per capture day and per known sequence, selects them independently of strip appearance, and rejects nearly static witness scenes. Every proposed image must independently match the strip signature and retain every recorded box. Existing eligible source rows and proposed rows compete under the same duplicate screening with the quarantined sources and held-out inventory held fixed. The probe reports an exploratory counterfactual. It cannot identify timestamp text reliably, issue human approvals, add training rows, or confer detector-export permission. A matching boundary could be natural scene geometry, and variable or translucent overlays may be missed. Unknown-session groups remain outside the machine proposal. If the counterfactual does not support 500–1,000 balanced pairs, report the measured count and keep the same safeguards. Even if it does, publish a separately admitted exploratory study only after validating the machine crop policy. For this deadline, the 126-pair warm-start has priority over engineering that additional admission protocol.

The preprocessing report reads the **actual selected training rows** and the baseline's **frozen validation manifest**. It counts full frames and bottom crops, and measures strip-like signals before and after those recorded crops. The app's full-frame upload can retain strips removed by matched validation. Neither a preprocessing mismatch nor a remaining strip establishes causation for anatomy or texture artifacts. Investigate the published per-frame findings before changing preprocessing. Independent validation remains on the existing crop protocol for comparisons tonight.

## Review the matched results

Once the warm run completes and publishes matched validation, run these CPU diagnostics with `WARM` copied from Terminal 1. Supply `--detector-root` and `--detector-run` for a suitable independent, leakage-screened real-only detector. If none is available, report missing semantic agreement evidence and use the paired visuals for structural review. The exploratory GAN admission does not authorize detector export. [Detector QC requirements](GAN_V2_SYNTHETIC_QC.md)

```bash
read -r -p 'Warm run ID from Terminal 1: ' WARM
for RUN in "$BASELINE" "$WARM"; do
  python -u scripts/gan_illumination_diagnostic.py --study-id "$STUDY" --count 10 \
    --diagnostic-id "${RUN}_illumination_e50" --v2-run-id "$RUN" --v2-epoch 50
done
```

Compare day-to-night change, overlap with the real colour-night photometry distribution, preserved animals and scene structure, high-confidence detector agreement when available and severe artifacts. Check the same input pairs at earlier checkpoints if the final result deteriorates. Retain the ten-sample comparisons as descriptive evidence. No FID, KID or SSIM ranking by itself decides acceptance.

At the measured **9.68 updates/s**, 252 benchmark updates take about **26 seconds**, and 6,300 full-run updates take **10 minutes 51 seconds**. Those are training estimates before restarts, checkpoint I/O and ten validation runs. A 500-pair or 1,000-pair 50-epoch run would take about **43 minutes** or **86 minutes** respectively before overhead at unchanged throughput. New dataset sizes and speed are measured on DGX and can differ.
