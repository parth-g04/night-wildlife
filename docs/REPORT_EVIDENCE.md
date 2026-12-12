# Submission evidence and nighttime quality

Use the [research artifact retention guide](RESEARCH_RETENTION.md) to preserve the source records for future historical reporting.

## DGX report collection

Run from the DGX checkout once it contains this commit. This uses Matplotlib from the existing project environment and requires only CPU access. The collector reads completed artifacts, checks the source file hashes recorded in their completion markers, and publishes a new bundle atomically. GAN and C_V1 handoff receipts currently carry signatures without per-file hashes. Their exact input bytes are hashed in the evidence manifest and labeled accordingly.

```bash
cd /home/labuser-AI-2/parth/night-wildlife
source .venv/bin/activate
python -m pytest -q
OUT="results/report_evidence/submission_$(date -u +%Y%m%dT%H%M%SZ)"
python -m src.report_evidence --results results --output "$OUT" --dpi 300 --samples-per-stage 4
python - "$OUT/evidence_manifest.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
for kind, paths in report['roots'].items():
    print(kind, *paths, sep='\n  ')
for run in report['coverage']['detector_runs']:
    print(run['run'], run['evaluation'])
print('Empty tables', report['empty_tables'])
for issue in report['issues']:
    print(issue['path'], issue['detail'])
PY
tar -czf "$OUT.tar.gz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
```

Discovery includes `results/detector_experiments/` and its versioned roots, including the configured `results/detector_experiments/v1/`. It also includes `results/gan_deadline/*/handoffs/*/detector/` and its sibling `validation/report.json`. For the default C_V1 export, this is `results/gan_deadline/v1_epoch40_seed42/handoffs/first500/`. Discovery includes scene handoff detector roots, `results/gan_v2/`, nested GAN sprint results, and completed scene stage artifacts under `results/scene_generation/`. Use repeatable `--detector-root`, `--gan-root`, or `--scene-run` flags for relocated publications.

Figures are 300 DPI by default. `evidence_manifest.json` records the discovered roots, run coverage, source and output hashes, plot inputs, publication integrity and skipped artifacts. Empty CSVs retain their column headers. Blank values indicate unavailable measurements and numeric zero is preserved. Review `issues` and `empty_tables` before placing figures in the report.

Use `--validation-only` for selection evidence. It omits held-out detector test and diagnostic outputs. Matched standalone figures group by configured training duration and keep the locked matched-replacement runs separate from standard augmentation.

| Evidence | Use in the report |
| --- | --- |
| `gan_checkpoints.csv`, FID/KID figures | Compare within the same `comparison_group`, which binds the ordered validation sources and reference geometry, reference style, sample count, seed and feature protocol. The generated geometry hash shows when preprocessing differs between models. KID bars show the reported subset standard deviation. Small-sample FID is exploratory. |
| `detector_training.csv`, trainer figures and loss plots | Read actual epochs, metrics and available loss terms in `training/history.json`. The trainer evaluator is recorded per run. GAN loss logs are separate training snapshots, with restart segments retained. |
| `detector_epoch_endpoints.csv`, endpoint and trainer comparison figures | Compare exact epoch 1 with the final recorded epoch. A missing endpoint stays blank. The final trainer epoch may differ from the checkpoint selected by trainer fitness. Trainer arm plots use matching validation scope, evaluator, detector and epoch. |
| `detector_evaluation.csv`, subset, PR and per-class figures | Separate standalone validation, final test, stress and cross-dataset modes. `all` represents overall. COCO PR curves are the stored interpolated precision at IoU 0.50. Operating precision, recall and F1 use the validation-selected confidence threshold. Check inventory, protocol, seed, profile and isolation before comparing. |
| `detector_comparisons.csv`, standalone arm and architecture figures | Compare A, B, C_V1, D and E within one detector and a matching evaluation group. Compare YOLOv8m, Faster R-CNN and RT-DETR within the same arm and matching training and evaluation inventories. Figures require two measured variants, and the CSV records unmatched variants. A full C_V1 handoff evaluation can have different membership from a main pilot. E stays pending wherever the required approved export or evaluation is unpublished. |
| `detector_historical.csv` | Cite the tracked A/B/D Ultralytics baselines under their historical split labels and protocol. The historical test labels refer to that experiment, while final test in the new pipeline comes from `evaluate_test`. |
| `dataset_distribution.csv`, `handoff_validation.csv` | Report the published train, validation and test compositions, including species, period, illumination and real/synthetic kinds where present. The C_V1 handoff validation receipt covers dataset preparation and eligibility. Detector scores come from training and evaluation publications. |
| `scene_comparison.csv`, `scene_screening.csv` | Report the feasibility funnel, exclusion reasons and common geometry and luminance measurements. Use `measured_scenes` as the cohort denominator. Ground-contact totals count instance violations, while overlap and illumination totals count flagged scenes. The V1 distribution covers rendered scenes and the V2 distribution covers review candidates. Published export approval totals have their own rows. |
| `scene_assets.csv`, `scene_instances.csv`, `scene_pairs.csv` | Inspect reuse by asset and original source ID, rendered height by ground-contact position, pairwise height ratios at similar contact depths, and foreground/background luma offsets. These are diagnostic measurements. |
| `sam_quality.csv`, `sam_lineage.csv`, SAM figures | Show V1 candidate checks, V2 automatic screening and the published anatomy review summary. The lineage table joins the same cutouts to the V1 segment receipt referenced by V2. V2 reuses the SAM masks and applies extra cutout checks. The counts describe a screening funnel, with no new SAM model evaluation. |
| `sample_images.csv`, `images/`, annotated PNG plates | Use saved GAN checkpoint/preservation sheets, SAM review sheets, scene comparison sheets, scene image/overlay pairs and detector overlays. Copied files retain the original bytes and dimensions. PNG plates use the requested DPI. Detector overlays are the evaluator's saved examples, which prioritize count errors. They are illustrative examples with split and run labels. During model selection use validation examples. |
| `rtdetr_diagnostics.json`, RT-DETR learning-rate figures | Inspect the published pilot settings, backend version, per-epoch AP, loss and learning-rate columns. When retained, the native `args.yaml` and `results.csv` are snapshotted and the CSV is checked against the published history. [Follow-up procedure](RTDETR_FOLLOWUP.md) |
| `detector_runs.csv`, `gan_benchmarks.csv`, `gan_dataset_distribution.csv` | Review detector epochs and reported stage time, timed GAN feasibility jobs, and verified GAN preparation counts. The manifest binds frozen test records when published and identifies the CycleGAN checkpoint release linked to a validation run. |
| `scene_export_inventory.csv`, `prepared_synthetic.csv` | Read the actual export positives, negatives, class/species coverage and asset reuse, plus the synthetic scene composition and reuse retained by detector preparation. |

## CycleGAN V1 inference findings

The Streamlit upload decoder applies EXIF orientation and converts to RGB. `NightTranslator` applies a full-frame bicubic resize to 256 × 256, converts to a tensor and normalizes each channel to `[-1, 1]`. It loads the original A→B epoch-40 ResNet-9 generator with instance normalization in evaluation mode. The path rescales its output to 8-bit RGB and returns the native 256 × 256 image. Any UI layout scaling acts on that square preview. The V1 batch translation handoff maps labels through the square resize. [App backend](../src/demo_inference.py) · [CycleGAN inference](../src/gan_inference.py) · [V1 translation](../src/gan_v1_sprint.py)

V1 training used the same square resize with no random flip. It used unpaired Serengeti camera-trap frames and a mixed, unverified night target pool. External tiger photos probe a different subject and photographic domain. The mixed night target gives the model no explicit IR versus color conditioning. Camera overlays, color casts and incomplete translation are plausible consequences of the training data and objective. The pinned ResNet-9 includes transposed-convolution upsampling, which is a candidate source of the observed grid. The two uploads establish the observed failure modes and individual CPU timings. Their grid source and typical latency remain unverified. [V1 training command](../scripts/run_cyclegan_full.sh) · [Recorded training domains](RESEARCH_EXPERIMENTS.md) · [Pinned upstream transforms](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/data/base_dataset.py) · [Pinned upstream generator](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/models/networks.py)

A display-only preview can resample the same raw square output back to the oriented input dimensions. This compensates for the displayed aspect ratio and retains the effects of the square generator input. Any experimental grayscale or tone adjustment belongs on a separately labeled preview. Preserve the raw PNG and its receipt for evaluation and downstream training comparisons. Letterboxing, rectangular inputs, or new training resolutions change the generator input distribution and need an independently tracked experiment.

## Time-boxed nighttime work

1. **First 15 minutes.** Generate the report immediately. Save the two external originals and native outputs beside their app-smoke receipts. Inspect the raw PNG at 1:1 to determine whether the grid is present before browser scaling. Review exposure, color cast, grid, animal anatomy, and box alignment across the existing V1 checkpoint sheets on the same held-out source frames. Keep the external examples as a separate qualitative stress check.
2. **Next 20 minutes.** Prefer existing V1 FID/KID publications and preservation sheets. If missing and a GPU is available, the commands below generate one common V1 validation set and score the existing checkpoints against the same mixed-night sample. A different sample count requires a separate comparison group. Stop issuing further generations when this time box expires and report pending groups.
3. **Next 25 minutes.** Prefer existing V2 IR checkpoints. Use approved camera crop rules and reviewed IR references, then evaluate the latest complete IR pilot checkpoint with `--compare-v1`. Keep separate the comparison against V1 using the matched IR reference and the historical V1 mixed-reference results. If there is no checkpoint, run the two-epoch pilot only when approvals and DGX GPU admission are ready and the available time permits. Record any incomplete outcome. Prioritize IR today and retain the same procedure for a subsequent verified color-night run.

```bash
# Repeat once per external photo, setting PHOTO to its absolute DGX path.
python scripts/gan_sprint.py app-smoke --device cpu --image "$PHOTO" --fresh

# Conditional GPU work for missing V1 evidence. Use a common count across epochs.
python scripts/gan_v2.py compare
for epoch in 10 20 30 40 50; do
  python scripts/gan_v2.py evaluate --version v1 --style mixed --epoch "$epoch" --count 32 || break
done

# Existing V2 checkpoint. Set V2_EPOCH to the complete pilot checkpoint epoch.
python scripts/gan_sprint.py v2-evaluate --epoch "$V2_EPOCH" --count 32 --compare-v1

# Conditional V2 pilot, after reviewing and saving the crop and illumination approvals.
python scripts/gan_sprint.py v2-prepare
python scripts/gan_sprint.py v2-pilot --pilot-limit 150 --epochs 1 1
python scripts/gan_sprint.py v2-evaluate --epoch 2 --count 32 --compare-v1
```

Use a fresh sprint `--v2-run NAME` before the subcommand if any approved inputs or checkpoint evaluation settings need to change. Review the preserved outputs, retain the raw scores and rerun report collection with a new `OUT`. [Review and metric prerequisites](GAN_DEADLINE.md) · [V2 data and approval workflow](DATASET_V2.md)

## V2 controlled scenes

Anatomy approval and exact style compatibility can leave a small eligible inventory. The proposer balances use, but a positive retry still starts from the top compatible background and fixed chosen assets for that count. Screening sorts by flag count before diversity, and the configured per-asset reuse cap of 24 can allow one cutout to dominate a small positive shortlist. A reflected or rescaled lion still consumes the same cutout and can survive full-frame duplicate checks on a different background. Review `usable-assets/report.json` and `compatibility/report.json` alongside the report’s rendered and retained reuse counts. [Proposal and screening code](../src/scene_generation/v2/quality.py) · [Pilot settings](../configs/scene_generation_cross_dataset_v2.yaml)

The renderer scales crop height by the instance’s ground-contact Y coordinate, a shared perspective curve and a broad class multiplier. A single elephant multiplier and the same multiplier for antelope and big cat leave pose and species variation unmodeled. Each background uses an approved ground region, with no horizon calibration or scene depth map. Compare within-scene height ratios among near-depth pairs, then verify the originals for sitting, lying, truncation or foreshortening. The exported scale evidence is in image space.

The IR branch converts the harmonized foreground to grayscale. The RGB branch applies a bounded local chroma shift. Both use nearby background median and contrast, light edge blending, noise and a short contact shadow. That procedure ignores directional lighting and spatial changes in illumination, and the median can mix substrate, plants and highlights. Screened luma and edge differences summarize local pixel statistics. The reported zero ground-contact and overlap violations address those measurements. Repeated lions, implausible scale, obvious seams and uneven lighting remain manual review findings. [Renderer](../src/scene_generation/v2/render.py) · [Common checks](../src/scene_generation/v2/quality.py)

**Optional 20-minute scene smoke.** First check distinct compatible sources by style. Where the approved library is sparse, favor single-animal scenes and report any shortfall. For a small two-animal pilot, keep the existing scale and appearance settings for the first pass and tighten the reuse cap in a fresh output. Review near-depth pairs and visible seams. If there is time for a second pass, use one independently versioned change at a time. Try a scene-specific scale prior using reviewed real examples, or sample the nearby ground around the footprint for luminance and compare before rendering an entire pilot. A future proposer change can try the next ranked unused source/background pair before reducing count. Preserve the existing source, held-out overlap, mask, anatomy, rendering, screening and human export approvals throughout.

```bash
SCENE_BASE=results/scene_generation/pilot_cross_v2_anatomy_review
SCENE_OUT="results/scene_generation/submission_scene_smoke_$(date -u +%Y%m%dT%H%M%SZ)"
SCENE_CONFIG="${SCENE_OUT}.yaml"
python - "$SCENE_CONFIG" <<'PY'
import sys
from pathlib import Path
import yaml

config = yaml.safe_load(Path('configs/scene_generation_cross_dataset_v2.yaml').read_text())
config['max_animals'] = 2
config['screening']['max_asset_reuse'] = 3
with Path(sys.argv[1]).open('x') as stream:
    yaml.safe_dump(config, stream)
PY
python -m src.scene_generation.v2 --config "$SCENE_CONFIG" --profile smoke --output "$SCENE_OUT" \
  preflight reuse asset-quality review-assets
cp "$SCENE_BASE/asset-decisions.csv" "$SCENE_OUT/asset-decisions.csv"
python -m src.scene_generation.v2 --config "$SCENE_CONFIG" --profile smoke --output "$SCENE_OUT" \
  layouts compose screen validate review-scenes compare status
```

This smoke reuses an anatomy decision CSV only for matching cutouts. Open the fresh asset review when previously recorded checksums do not match. Inspect the new scene review separately. [V2 scene approval and export steps](SCENE_GENERATION_V2.md)
