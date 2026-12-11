# Controlled nighttime wildlife scene generation V2

V2 runs on CPU and consumes the existing reviewed V1 asset and background library. It checks the V1 audit, stage manifests, source image and label hashes, training locations, and approval CSVs. It writes only to its V2 output. SAM, GAN, detector training, and model downloads are outside this run.

## Run on DGX

```bash
cd /home/labuser-AI-2/parth/night-wildlife
git status --short --branch
git pull --ff-only origin main
source .venv/bin/activate

# Smoke requests 12 review candidates from at most 36 proposals.
python -m src.scene_generation.v2 --profile smoke pilot

# Full pilot requests 100 review candidates from at most 300 proposals.
python -m src.scene_generation.v2 pilot
```

Smoke writes to `results/scene_generation/pilot_cross_v2_smoke/`. The full pilot writes to `results/scene_generation/pilot_cross_v2/`. Both use seed 42. The full run targets 10 negative candidates and up to five animals per positive. Actual counts depend on available reviewed assets, feasible geometry, and screening. The jobs keep the quality thresholds fixed and report shortfalls.

Run any stage individually with the same configuration and output. The sequence is `preflight reuse asset-quality layouts compose screen validate review-scenes compare status`. The `pilot` alias runs that sequence. `export` is an explicit later stage. Repeat a command to resume after interruption. Published stages check their artifacts and producers. The compose stage also reuses verified per-scene results. Use a separate `--output PATH` when you change the configuration, code, or input approvals.

For an earlier pilot with the faulty mask-hole reports, preserve its directory and run the correction with `--output results/scene_generation/pilot_cross_v2_holes_fixed`. Use the same output for later review and export. Before rendering, `layouts` publishes `compatibility/report.json`, with eligible masks and backgrounds per style and counts of distinct compatible sources per background. If no positive pairing is possible, the run stops with both the asset-quality and compatibility reports available. If placement succeeds only at a lower count, requested and actual counts are both recorded. Screening records the positive and negative counts and any review shortfall.

## Review and export

```bash
OUT=results/scene_generation/pilot_cross_v2
python -m zipfile -c "$OUT/review-candidates.zip" "$OUT/review-candidates"
```

Download `$OUT/review-candidates.zip`, extract it locally, and open `review-candidates/index.html`. Click an image for the full-resolution composite or overlay. Use the species and issue filters to prioritize inspection. Bulk rejection applies only to currently visible pending scenes after explicit confirmation. For an acceptance, record the reviewer name and confirm the checks. Review habitat, animal count, anatomy, mask and box alignment, placement, and local appearance. Export the decisions CSV and upload it to `$OUT/scene-decisions.csv`.

```bash
python -m src.scene_generation.v2 export status
```

The exporter uses explicitly confirmed accepts and requires at least one positive scene for experiment E. Pending or omitted scenes stay pending in the report. V2 snapshots resolved decisions and the unchanged V1 mask and background approval records in the existing detector receipt format. Export publishes one immutable approved subset per output version.

| Path under `$OUT` | Contents |
| --- | --- |
| `asset-quality/items.json` | Eligibility, source approval, measured defects, and uncertain asset warnings |
| `asset-quality/report.json` | Eligible class counts and unavailable classes |
| `screen/report.json` | Per-candidate status, measurements, exclusions, budget and diversity counts |
| `compare/report.json` | V1/V2 counts, common measurements, and recorded stage runtimes |
| `compare/comparison_*.jpg` | V1 and V2 examples where saved V1 composites are available |
| `export/report.json` | Actual accepted, rejected and pending counts, negative fraction and quota shortfall |
| `export/comparison.json` | Comparison with approved counts when the comparison stage preceded export |
| `export/images/train`, `export/labels/train` | YOLO training images and labels, including empty negative labels |
| `export/instances_train.json`, `export/provenance.json` | COCO boxes and masks, source provenance, and scene approvals |

For Person 2, use `results/scene_generation/pilot_cross_v2/export/` and its generated `detector.yaml`. It selects the V2 scene source for experiment `E` and places results in a new detector directory. The registry still checks source identity, approval receipts, annotation geometry, and leakage against the established splits.

```bash
D=results/scene_generation/pilot_cross_v2/export
bash scripts/run_detector_experiments.sh --config "$D/detector.yaml" \
  --dataset serengeti --experiment E --detector yolov8m --seed 42 --profile full prepare
```

If fewer than 80 scenes are approved, use the reported `matched_count` in each compared experiment’s synthetic quota. The generated V2 override already uses that count and the actual negative fraction. Use independent result directories for comparison arms.

## Application backend

The backend can load as soon as `reuse` and `asset-quality` have completed. Cache the generator as a Streamlit resource. Populate selectors from its reviewed `backgrounds` and eligible `assets` mappings. Pass one category per requested animal, including repeats when distinct compatible assets exist.

```python
from src.scene_generation.v2 import load_generator

generator = load_generator()
# Choose IDs and a compatible category from the UI controls.
result = generator.generate(
    categories=[selected_category],
    background_id=selected_background_id,
    style=selected_style,                 # "ir" or "rgb"
    seed=42,
    placements=[(0.50, 0.76)],            # Optional normalized contact positions
)
image = result["image"]
annotated = result["annotated"]
yolo_rows, coco_boxes = result["yolo"], result["coco"]
```

The returned PIL images can be saved to PNG buffers, and the annotations can be serialized for download. An empty category list generates a reviewed-background candidate. App-generated images require separate scene review before detector training.

## Measurement limitations

The production V1 run remains the fallback scene library. Its completed layout, compose, validation and review stages are read-only inputs to V2 workflows. The 100 V1 layouts include 8 negatives and 92 positives. Use existing recorded V1 scene approvals for detector export, or complete the V1 scene review if approvals are still pending.

To compare the 30 approved masks with the failed V2 report on DGX, run:

```bash
OLD=results/scene_generation/pilot_cross_v2
python scripts/diagnose_scene_mask_holes.py --prior "$OLD/asset-quality/items.json" \
  > results/scene_generation/v2-mask-hole-diagnostics.json
```

The diagnostic verifies the V1 source library and writes JSON to stdout. It reports the exact legacy operation, a writable thumbnail control, an independent four-connected exterior traversal at both resolutions, and an eight-connected native sensitivity check. It records each asset's prior value and both implementations' current values. The four-connected native result is the production policy. The eight-connected result helps identify diagonal openings, and the resolution comparison helps identify narrow channels that a thumbnail can close. The diagnostic preserves the existing thresholds and files.

The asset filter measures cut edges, connected components, holes, sharpness, mask fill, and bottom support. Anatomical completeness and boundary contamination remain advisory, especially for elephants. Placement uses the approved ground rectangle, mask support and a local ground-edge check; this is approximate perspective and does not infer metric depth or detailed vegetation. IR-like output is a grayscale appearance simulation. V1 and V2 use the same stored-image ground, truncation, overlap and illumination measurements where applicable. These checks measure configured heuristics. Photorealism and detection accuracy require independent review and evaluation.
