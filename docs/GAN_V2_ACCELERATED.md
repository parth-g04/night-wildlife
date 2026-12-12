# Accelerated CycleGAN V2 review on DGX

Run this CPU-only step while the detector jobs are being staged. It reads the existing audit candidate CSVs and pool. Camera/layout buckets default to location plus image dimensions. The shortlist ranks known reviewed frames, crop-safe positive-label counts, label coverage, illumination agreement, and crop safety. Heuristic IR and color labels are triage signals. Parseable positive boxes do not certify annotation completeness.

```bash
cd /home/labuser-AI-2/parth/night-wildlife
source .venv/bin/activate
SPRINT=results/gan_deadline/v1_epoch40_seed42
REVIEW=deadline_review_20261212
V2="$SPRINT/v2/$REVIEW"
python scripts/gan_sprint.py --root "$SPRINT" --v2-run "$REVIEW" v2-review-bundle \
  --train-frames 24 --validation-frames 24 --per-layout 8
tar -czf "$V2/review.tar.gz" -C "$V2" review
```

Open `review/groups.csv` for ranks, group sizes, label coverage, illumination agreement, safety and reasons. Validation-night agreement is blank until there are verified style labels. `sheet-index.csv` maps layouts to PNGs with originals, source boxes and proposed cropped boxes. Start with a few high-ranked groups for candidate IR and color. Use `frames.csv` to locate each reviewed image by exact split and filename. If a layout bucket mixes camera framing, leave it pending or update the existing `camera_layouts` assignments and publish a new bundle. Crop proposals use the existing audit fractions and retention threshold. An explicit zero crop is available for each listed layout.

Copy the blank templates outside `review/` as shown below. For a crop row, enter the proposed fraction or `0`, the reviewer, and the sheet ID or equivalent evidence. Leave unreviewed rows blank. In the frame file, record `day`, `night_ir`, `night_color`, or `exclude` and a reviewer for each decision. Every accepted frame requires `annotations_complete=yes` after checking visible target animals and the crop overlay. A group crop decision never approves individual frames. Any subset with verified train and validation pairs can proceed. Very small subsets establish feasibility only. `night_color` is the explicit RGB night domain.

```bash
cp -n "$V2/review/frame-decisions.template.csv" "$V2/frame-decisions.csv"
cp -n "$V2/review/crop-decisions.template.csv" "$V2/crop-decisions.csv"
# Edit both decision files and return them to these paths before ingestion.
python scripts/gan_sprint.py --root "$SPRINT" --v2-run "$REVIEW" v2-ingest \
  --frames "$V2/frame-decisions.csv" --crops "$V2/crop-decisions.csv"
python -m json.tool "$V2/approvals/summary.json"
```

Ingestion hashes the reviewed images and labels, recalculates crop retention, and preserves the reviewed decisions and their provenance. The recommended initial domain comes from actual verified balanced train pairs, then validation pairs and night camera coverage. IR breaks a tie. The summary reports the supporting counts for both domains. If it has no preferred domain, complete more explicit review before launch. Prepared PNGs keep native cropped geometry and labels are projected through the recorded crop. The pinned upstream checkpoint workflow still resizes to its square training input.

```bash
set -euo pipefail
APPROVALS="$V2/approvals"
read -r STYLE LIMIT COUNT < <(python - "$APPROVALS/summary.json" <<'PY'
import json
import sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text())
style = r['preferred_domain']
if not style:
    raise SystemExit('More verified pairs are needed')
d = r['domains'][style]
print(style, min(24, d['train_pairs']), min(16, d['validation_pairs']))
PY
)
FEAS="${REVIEW}_feasibility"
GAN=(python scripts/gan_sprint.py --root "$SPRINT" --v2-run "$FEAS" \
  --v2-approvals "$APPROVALS" --style "$STYLE")
"${GAN[@]}" v2-prepare
"${GAN[@]}" v2-pilot --pilot-limit "$LIMIT" --epochs 1 1
RUN="$SPRINT/v2/$FEAS/results/runs/v2_${STYLE}_pilot"
python -m json.tool "$RUN/benchmark.json"
for epoch in 1 2; do
  "${GAN[@]}" v2-evaluate --epoch "$epoch" --count "$COUNT"
done
```

The benchmark records actual elapsed time, selected images and steps for a fresh completed run. If the job resumed from an interruption, the benchmark may be absent. Use a fresh feasibility version for comparable timing. Review both native-output preservation sheets, the matched validation metrics and training losses before selecting a longer run. FID/KID on these small samples is exploratory. For verified IR only, add `--compare-v1` to `v2-evaluate` for the matched V1 epoch-40 baseline. The original V1 comparison remains separate. Both training and metric computation require the existing DGX GPU admission and metric prerequisites. [GAN metric prerequisites](DATASET_V2.md)

Consider a ten-epoch pilot only after a successful benchmark and acceptable qualitative preservation. Estimate at least five times the observed two-epoch training wall time at the same sample count, and allow time for evaluation and checkpoint I/O. Use a fresh run ID so the two-epoch pilot and V1 assets are retained. The longer run starts independently with the same approved inventory.

```bash
LONG="${REVIEW}_ten_epoch"
GAN_LONG=(python scripts/gan_sprint.py --root "$SPRINT" --v2-run "$LONG" \
  --v2-approvals "$APPROVALS" --style "$STYLE")
"${GAN_LONG[@]}" v2-prepare
"${GAN_LONG[@]}" v2-pilot --pilot-limit "$LIMIT" --epochs 5 5
for epoch in 2 5 10; do
  "${GAN_LONG[@]}" v2-evaluate --epoch "$epoch" --count "$COUNT"
done
```

Use the same arguments for an interrupted training restart. Publish a fresh review version if decisions, grouping or budgets change. Never infer dataset-wide approval from the compact review samples.
