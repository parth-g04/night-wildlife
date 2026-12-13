# Expand GAN V2 crop coverage on DGX

The overnight study at `6b640896` contained 8,629 candidates. The operator reported 617 eligible day, 90 eligible colour-night and zero eligible IR-like training frames. Its verified validation inventory supported 10 colour and 6 IR pairs. The study had 14 approved camera/layout sizes and 4,760 first-pass rejections for missing crop evidence. A missing crop can mask mixed illumination, an unsafe recorded box, or a subsequent duplicate rejection. Treat the review ranking as potential coverage before duplicate checks, and use the new screen's published counts for actual coverage.

## 1. Build the prioritized review and trace IR exclusions

Run from the updated DGX checkout when deployment is authorized. The command reads the existing CPU publication and works without a GPU. Use the completed overnight study ID, or choose it by listing the available summaries.

```bash
cd /home/labuser-AI-2/parth/night-wildlife
source .venv/bin/activate
set -euo pipefail
find results/gan_auto -path '*/cpu_screen/summary.json' -print
read -r -p 'Completed overnight study ID: ' STUDY
REVIEW="crop_expansion_$(date -u +%Y%m%dT%H%M%SZ)"
WORK="results/gan_auto/$STUDY/layout_review/$REVIEW"
LAYOUT=(python -u scripts/gan_layout_review.py --study-id "$STUDY")
mkdir -p "$WORK"
"${LAYOUT[@]}" build --review-id "$REVIEW" --max-layouts 12 --per-layout 4 \
  2>&1 | tee "$WORK/build.log"
python -m json.tool "$WORK/bundle/ir_diagnosis.json"
tar -czf "$WORK/layout-review.tar.gz" -C "$WORK" bundle
```

If an earlier strict IR publication was outside the overnight study's approval inputs, add `--ir-approvals /path/to/prior/approvals` to `build`. The option is repeatable and adds those signed rows to the diagnosis only. Use a fresh review ID if the existing bundle has already been published.

Read `ranked_layouts.csv` for the potential day, colour-night and IR-like counts, marginal increase in balanced pairs, new camera coverage, and rows that would still fail another screening rule. The estimates assume zero crop to show the upper bound. `inventory.json` includes count estimates for each displayed nonzero crop in shortlisted groups. Ranking recomputes pair gains after each selected group, so extra daytime frames are prioritized when they help a night cohort add pairs. Duplicate screening and full box retention determine the actual result after review.

`ir_diagnosis.json` counts the actual first rejection recorded per IR queue and per hash-bound verified example. `ir_frames.csv` traces those frames by split, filename, camera/layout, queue, new classifier result, failed IR measurements, mixed night styles and duplicate reference. `ir_frames.json` also contains the measurements and original approval receipts. Validation IR pairs come from held-out validation locations. Their presence cannot increase IR training eligibility. The aggregate overnight figures alone do not identify the rejection reasons for the previously verified training frames. Use the per-frame evidence from the completed study for that conclusion. If the report shows zero IR candidates with crop evidence as their only remaining blocker before deduplication, approving layouts alone cannot unlock IR training under the current policy.

## 2. Review geometry and ingest decisions

Open the ranked CSV and the numbered witness index beside the contact sheets in `bundle/sheets/`. Each sheet shows originals, source boxes and 3%, 5%, 7% and 10% bottom crops. Use the original as the zero-crop view. The witness index labels known recording sequences and identifies capture dates used as proxies when sequence IDs are absent. Samples span sessions and illumination queues where the available metadata allows it.

The existing bundle is sufficient to approve a crop when the camera information strip has a consistent boundary. A witness whose box crosses that boundary can still establish the location of the strip. Ingestion verifies witness hashes and group membership. The new screen separately rejects frames that lose any recorded box area and reruns the other eligibility checks. Choose the shallowest displayed crop that removes the strip consistently across sessions. Reject or defer the layout if the framing or strip position varies and none of the displayed options is suitable.

For additional evidence, build a fresh review ID using `--focus-crop`. It keeps the per-layout review budget and shows separate `recoverable` and `crop_clips_box` sheets at the selected focus fraction. All four cuts are still visible for each witness. The recoverable examples passed the pre-crop gates and retain every recorded box under the focus crop. Final duplicate screening can still exclude them. The witness index records the category and the focus fraction, and `inventory.json` shows when a category had no examples. Use the focus fraction you need to inspect. The example below uses 5% without implying a recommendation for any layout.

```bash
REVIEW="crop_focus_$(date -u +%Y%m%dT%H%M%SZ)"
WORK="results/gan_auto/$STUDY/layout_review/$REVIEW"
"${LAYOUT[@]}" build --review-id "$REVIEW" --max-layouts 12 --per-layout 4 --focus-crop 0.05
tar -czf "$WORK/layout-review.tar.gz" -C "$WORK" bundle
```

Copy `layout-decisions.template.csv`. Enter `approve` with `bottom_fraction` of `0`, `0.03`, `0.05`, `0.07` or `0.10` and the actual reviewer name and evidence. Approve zero crop only when full-frame geometry and camera overlays are suitable across the examples. Enter `reject` with a blank crop fraction, reviewer and reason for unsuitable or inconsistent framing. Leave unresolved decisions blank. A reusable layout name can occur at different cameras or sizes, so use the exact group ID from the sheet and CSV. The review approves geometry only. It issues no per-image illumination or annotation completeness decisions.

```bash
cp -n "$WORK/bundle/layout-decisions.template.csv" "$WORK/layout-decisions.csv"
# Edit layout-decisions.csv with the actual human decisions before ingestion.
APPROVED="geometry_$(date -u +%Y%m%dT%H%M%SZ)"
"${LAYOUT[@]}" ingest --review-id "$REVIEW" --approval-id "$APPROVED" \
  --decisions "$WORK/layout-decisions.csv"
python -m json.tool "$WORK/decisions/$APPROVED/summary.json"
```

## 3. Publish and inspect the new CPU study

The new study reuses the original approval receipts and adds the reviewed geometry groups. It runs the same photometry, mixed-layout abstention, per-image box and crop checks, and duplicate screening over the original split inventories. The original study, crop approvals, and checkpoints remain in their versioned directories. Review the new study's targeted audit before using its frames for GAN training. [GAN V2 training and recovery](GAN_V2_AUTOMATED_SCREENING.md)

```bash
NEW_STUDY="${STUDY}_crop_$(date -u +%Y%m%dT%H%M%SZ)"
"${LAYOUT[@]}" rescreen --review-id "$REVIEW" --approval-id "$APPROVED" \
  --new-study-id "$NEW_STUDY" --audit-per-stratum 5 2>&1 | tee "$WORK/rescreen.log"
python -m json.tool "results/gan_auto/$NEW_STUDY/cpu_screen/summary.json"
```

Open the **new** study's offline targeted audit and record uncertainty as `uncertain`. Use `fail` when a missing or incorrect annotation is confirmed, and `not_observable` when the evidence cannot be inspected. The audit records those statuses separately and preserves the submitted observations and notes. Any of those statuses on a sampled accepted frame blocks that domain's training admission. Retain the original audit ID. If more evidence resolves an uncertainty, submit the follow-up observations under a new audit ID. Correct confirmed source issues and run a fresh screen before further review.

```bash
NEW_WORK="results/gan_auto/$NEW_STUDY"
tar -czf "$NEW_WORK/targeted-audit.tar.gz" -C "$NEW_WORK/cpu_screen" targeted_audit
# Save the audit page's downloaded observations in NEW_WORK first.
AUDIT="targeted_$(date -u +%Y%m%dT%H%M%SZ)"
python scripts/gan_screened.py --study-id "$NEW_STUDY" record-audit --audit-id "$AUDIT" \
  --observations "$NEW_WORK/screening-observations.json"
python -m json.tool "$NEW_WORK/audits/$AUDIT/summary.json"
```
