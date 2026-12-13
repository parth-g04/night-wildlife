# Remediate a blocked CycleGAN V2 audit

A complete observation file can still block training. The original audit remains the record of every submitted choice and note. A new study must exclude adverse and unresolved accepted frames, retain enough eligible data, and pass its own targeted audit. The workflows below are CPU-only until the explicit benchmark command.

## 1. Publish and classify the findings

```bash
cd /home/labuser-AI-2/parth/night-wildlife
source .venv/bin/activate
set -euo pipefail
find results/gan_auto -path '*/audits/targeted_01/summary.json' -print
read -r -p 'Blocked study ID: ' STUDY
OLD_AUDIT=targeted_01
FIX="audit_fix_$(date -u +%Y%m%dT%H%M%SZ)"
BASE="results/gan_auto/$STUDY"
FIXDIR="$BASE/remediation/$FIX"
REMED=(python -u scripts/gan_audit_remediation.py --study-id "$STUDY" --audit-id "$OLD_AUDIT" --remediation-id "$FIX")
"${REMED[@]}" build
cp -n "$FIXDIR/triage.template.csv" "$BASE/${FIX}_triage.csv"
```

Read `findings.csv` and the matching cards in the original `cpu_screen/targeted_audit` bundle. The remediation publication contains a byte-for-byte copy of `original-observations.json`. For every finding, enter the actual `reviewer` and `investigation_notes` in the triage CSV. If `annotations` was anything other than `pass`, classify the issue as `confirmed_annotation_failure` for an established wrong class or box, `uncertain_species` when the species cannot be established, `incomplete_annotations` for confirmed missing targets, or `unresolved` when the evidence is insufficient. Leave `annotation_issue` blank if annotation review passed. The original illumination and crop choices remain separate. Crop `fail` identifies confirmed geometry failure. Crop `uncertain`, `not_observable`, or `missing` leaves geometry unresolved. Where multiple issues occur, record their details in `investigation_notes`. None of these decisions clears an adverse frame.

The rescreen quarantines the observed frame and same-camera recording sequence. It uses capture day as a conservative proxy if sequence metadata is missing and withholds unknown-session peers. If the adverse witness has no usable session metadata, or a previously sampled remediation peer shows another adverse or unresolved result, the entire camera is withheld. Geometry failures or uncertainties also withhold the exact camera/layout/size. Quarantined images can exclude their near duplicates. Existing location isolation, held-out precedence, illumination and box-retention checks still apply. Remaining affected-camera images from other sessions are included as mandatory accepted examples, up to two per retained camera/domain with distinct sessions where available. Record whether the same defect recurs. This is a targeted investigation and does not estimate the population error rate.

## 2. Optionally expand crop coverage and publish the new study

The layout review approves strip geometry for the exact camera/layout/size. A representative image whose box intersects the crop is valid evidence for the strip boundary. On the new screen, that image is excluded if any recorded box area is lost. Choose the shallowest displayed crop that removes the strip consistently. For the existing reviewed layout bundle, record the human decisions, then run the optional block. [Layout review CSV fields and contact sheets](GAN_V2_LAYOUT_REVIEW.md)

```bash
# Optional. Skip this block to remediate only the existing coverage.
read -r -p 'Existing layout review ID: ' REVIEW
LAYOUTDIR="$BASE/layout_review/$REVIEW"
cp -n "$LAYOUTDIR/bundle/layout-decisions.template.csv" "$LAYOUTDIR/layout-decisions.csv"
# Complete layout-decisions.csv with human decisions before ingestion.
APPROVAL="geometry_$(date -u +%Y%m%dT%H%M%SZ)"
python scripts/gan_layout_review.py --study-id "$STUDY" ingest --review-id "$REVIEW" \
  --approval-id "$APPROVAL" --decisions "$LAYOUTDIR/layout-decisions.csv"
```

```bash
# Complete the triage CSV from step 1 before rescreening.
LAYOUT_ARGS=()
if [[ -n ${REVIEW:-} && -n ${APPROVAL:-} ]]; then
  LAYOUT_ARGS=(--layout-review-id "$REVIEW" --layout-approval-id "$APPROVAL")
fi
NEW="${STUDY}_${FIX}"
NEXT="results/gan_auto/$NEW"
"${REMED[@]}" rescreen --triage "$BASE/${FIX}_triage.csv" --new-study-id "$NEW" \
  --audit-per-stratum 5 "${LAYOUT_ARGS[@]}"
python -m json.tool "$NEXT/cpu_screen/summary.json"
tar -czf "$NEXT/targeted-audit.tar.gz" -C "$NEXT/cpu_screen" targeted_audit
```

The old audit and screen remain published. The new screen stores the exact quarantine, original findings, triage and provenance. Open the new `targeted_audit/index.html` and make fresh observations, including the `remediation_same_camera_peer` cards. Older observation IDs cannot be submitted to the new study. A sampled accepted frame still needs a pass on every check. An unresolved identity or missing box still blocks admission. A further remediation begins from the new study and preserves the accumulated quarantine. For an existing interrupted run created with earlier code, use its original recorded checkout and exact command so the immutable training recipe still matches.

## 3. Record the fresh audit and benchmark colour training

```bash
# Place the new audit page's download in NEXT first.
GAN=(python -u scripts/gan_screened.py --study-id "$NEW")
AUDIT="targeted_$(date -u +%Y%m%dT%H%M%SZ)"
"${GAN[@]}" record-audit --audit-id "$AUDIT" --observations "$NEXT/screening-observations.json"
python -m json.tool "$NEXT/audits/$AUDIT/summary.json"
DATASET=balanced_v1
"${GAN[@]}" prepare --style color --dataset-id "$DATASET" --limit 2000
PAIRS=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["actual_pairs"])' \
  "$NEXT/datasets/color/$DATASET/screening.json")
BENCH_PAIRS=$(( PAIRS < 200 ? PAIRS : 200 ))
test "$BENCH_PAIRS" -ge 2
BENCH="color_remediated_bench"
"${GAN[@]}" benchmark --style color --dataset-id "$DATASET" --audit-id "$AUDIT" --run-id "$BENCH" \
  --limit "$BENCH_PAIRS" --target-limit "$PAIRS" --target-epochs 50
python -m json.tool "$NEXT/training/$BENCH/benchmark/measurement.json"
```

Run the GPU benchmark only when the new `cleared_domains` summary passes both `day` and `night_color`. Use the published pair count and measured throughput to plan a larger run. [Larger training and recovery commands](GAN_V2_AUTOMATED_SCREENING.md)

Unpaired CycleGAN training feeds images into the model. Class IDs support screening and sampling, and boxes support crop safety. Those images are not approved detector training labels. Each exported translation needs a named human to confirm the animal identity or species at the source label’s class granularity, animal preservation, complete annotations and box alignment against the actual output. Set `animal_identity_verified=yes`, `animal_preserved=yes`, `annotations_complete=yes`, and `boxes_align=yes` on the hash-bound translation review CSV for each accepted output. The original audit and remediation triage cannot authorize detector export.
