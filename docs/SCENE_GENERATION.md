# Reviewed nighttime wildlife scene generation

The pilot generates detector training data with controlled mask-based Copy-Paste. SAM 2.1 proposes one mask per source box. Reviewers confirm each animal category, mask and illumination, then approve empty training backgrounds and the composed scenes. The renderer places and scales RGBA assets, composites them in depth order, and calculates visible masks by subtracting foreground silhouettes. YOLO boxes and COCO annotations use the same visible masks. The default pilot requests up to 50 candidate animals per class, 30 background candidates with a target of at least 20, and 100 scene candidates including eight negatives. Missing assets, placement failures, duplicate images and review rejections can reduce the final count. Every export is training-only.

## DGX setup

Use the existing virtual environment. The core software uses Python 3.12, NumPy, PyYAML and Pillow. SAM 2.1 inference also uses the existing PyTorch and torchvision installations. Run this setup explicitly from the DGX clone if the official SAM package or checkpoint is missing. The SAM CUDA extension is disabled. The commands leave installed PyTorch, torchvision, CUDA and NumPy versions in place.

```bash
cd ~/parth/night-wildlife
source .venv/bin/activate
python -c 'import numpy, PIL, yaml, torch, torchvision; print(torch.__version__, torchvision.__version__, numpy.__version__)'
mkdir -p external checkpoints
git clone https://github.com/facebookresearch/sam2.git external/scene-sam2
git -C external/scene-sam2 rev-parse HEAD
python -m pip install 'hydra-core==1.3.2' 'iopath==0.1.10' 'tqdm>=4.66.1'
SAM2_BUILD_CUDA=0 python -m pip install --no-deps --no-build-isolation ./external/scene-sam2
if [[ ! -e checkpoints/sam2.1_hiera_tiny.pt ]]; then
  SAM_DOWNLOAD=$(mktemp checkpoints/.sam2-tiny.XXXXXX)
  curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt -o "$SAM_DOWNLOAD" &&
    mv -n "$SAM_DOWNLOAD" checkpoints/sam2.1_hiera_tiny.pt
fi
sha256sum checkpoints/sam2.1_hiera_tiny.pt
python -c 'from sam2.build_sam import build_sam2; from sam2.sam2_image_predictor import SAM2ImagePredictor'
python -m pip check
```

Retain the SAM source commit and checkpoint SHA-256 with the pilot record. For a repeat run, check out the same SAM commit before installation and verify the checkpoint digest. Add missing Pillow or PyYAML individually if the initial import check identifies a gap. Use the official tiny model config `configs/sam2.1/sam2.1_hiera_t.yaml` and its matching checkpoint. [Official SAM 2 installation and checkpoints](https://github.com/facebookresearch/sam2), [official image predictor API](https://github.com/facebookresearch/sam2/blob/main/sam2/sam2_image_predictor.py).

## Prepare and inspect sources

The default configuration uses Snapshot Serengeti alone and stores its run at `results/scene_generation/pilot_v1`. Relative configuration paths resolve from the repository root. Copy the example YAML to a local file for changes, and choose a fresh versioned output for changes to an existing run. The existing subset CSV supplies camera locations and established splits. Prepared labels are YOLO class-agnostic boxes with image-level species associations. The adapter validates split membership, matching pool image and label stems, decoded dimensions, normalized boxes and candidate-file membership. Mask review must verify the category for each individual. A confirmed detector class is sufficient to keep a mask, and fine-grained species should be entered only when verified.

The original Serengeti subset builder excludes image-level empties. Supply confirmed-source empty nighttime candidates through `datasets.serengeti.manifest` if the standard pool has no suitable background candidates. The file should contain the normalized schema below. An explicit raw image-level empty annotation can supply source evidence. An empty YOLO file alone does not qualify. To evaluate object removal as a fallback, set `backgrounds.allow_inpaint: true` and verify that `import cv2` works in the existing environment. Telea inpainting uses padded source boxes and creates pending candidates with original-frame previews. Use the background review to reject remaining animals or obvious removal artifacts. Record inpainted backgrounds separately when analyzing outcomes.

iWildCam is optional. Inspect the actual metadata and establish the teammate project's true location split on DGX before preparing a normalized manifest. The read-only inspection reports column names, row counts and checksums without assuming the teammate CSV schemas. Verify the final subset and any teammate training artifacts you intend to use against their training configuration and class map. This pipeline consumes the dataset manifests and does not load teammate detector artifacts.

```bash
cd ~/parth/night-wildlife
source .venv/bin/activate
bash scripts/run_scene_generation.sh --dataset iwildcam --metadata-only inspect-datasets
```

Use the established subset with unique IDs and a single split per camera. Adjust `split_columns` to match the verified CSV. The default checks for 15,000 established subset records. Create the normalized manifest in this repository or its data directory, preserving source paths and original IDs. Include every established subset image, with held-out rows retained for the audit. Supplemental empty frames must use a known location from the established split. Candidates from val/test locations are inventoried for auditing and excluded from scene generation. Any iWildCam box candidates outside the established subset are rejected. Keep all paths read-only.

```csv
image_id,image,label,location,split,illumination,empty,width,height,annotation_provenance,megadetector_confidence,species_hint
```

- `image` and `label` can be absolute or relative to the dataset root. Use one YOLO label file per annotated image. For an explicitly empty image, the label path can be blank.
- Use exact source dimensions and `train`, `val` or `test` for the split. Use `ir`, `rgb`, `day` or `unknown` for illumination. `empty` supports `true`, `false` and `unknown`.
- Use the configured annotation provenance for animal boxes. Use the verified empty annotation source for empty rows. Preserve MegaDetector confidence and image-level species hints where available. Candidate illumination and species hints require review.
- Select exactly one animal dataset with `animal_dataset` and one background dataset with `background_dataset`. For Serengeti animals on iWildCam backgrounds, set `allow_cross_dataset_backgrounds: true` explicitly. Source category IDs remain dataset-specific. The export uses the selected animal dataset's native YOLO IDs and explicit one-based COCO IDs.
- To audit overlap with a configured secondary dataset, add `--dataset iwildcam` or `--dataset serengeti` to the full `inspect-datasets` stage. The audit checks decoded pixel hashes and perceptual difference hashes across dataset or split boundaries. Training frames matching inspected held-out frames are excluded. The audit covers the supplied inventory. Independent evaluation also requires checking shared camera deployments, source archives, video bursts, and overlap that the hashes miss.

## Run the pilot in batches

Run the commands in order. The first batch audits data and machine resources and produces review material. Preflight reports cgroup RAM, free storage, CUDA availability and NVIDIA compute jobs without launching inference. Inspect that report before running `segment`. A failed stage stops the batch and prints its error.

```bash
cd ~/parth/night-wildlife
source .venv/bin/activate
CFG=configs/scene_generation.yaml
OUT=results/scene_generation/pilot_v1

bash scripts/run_scene_generation.sh --config "$CFG" preflight inspect-datasets select-candidates
bash scripts/run_scene_generation.sh --config "$CFG" segment review-masks backgrounds review-backgrounds
```

After completing mask and background reviews, run:

```bash
bash scripts/run_scene_generation.sh --config "$CFG" assets layouts compose validate review-scenes
```

After completing scene review, run:

```bash
bash scripts/run_scene_generation.sh --config "$CFG" export status
```

Outputs below `$OUT` include:

| Path | Contents |
| --- | --- |
| `inspect-datasets/` | Source image inventory, split and overlap audit |
| `segment/`, `mask-work/` | Source-bound mask metadata, lossless masks, scores and overlays |
| `assets/ir/`, `assets/rgb/` | Approved RGBA cutouts and binary masks, plus library counts in `assets/report.json` |
| `backgrounds/` | Pending candidate images, quality flags, empty annotation evidence and ground regions |
| `layouts/` | JSON layouts, layout rejections and counts, including classes with no valid placement |
| `scene-work/` | Composited PNGs, visible and original masks, overlays, original layouts and provenance |
| `compose/`, `validate/` | Render and validation manifests and rejection reasons |
| `export/` | YOLO detection split, COCO instance JSON, class mapping and approvals |
| `logs/` | Per-invocation inputs, outputs, config and implementation checksums, timestamps and exit status |

`export/images/train` and `export/labels/train` use YOLO detection format with empty label files for negatives. `export/instances_train.json` uses uncompressed column-major COCO mask RLE, one-based category IDs, visible boxes and visible areas, with an additional original-area field. `export/train_fragment.yaml` gives the synthetic training path and names. Combine it with your actual held-out validation and test paths in the detector experiment configuration.

## Review over WinSCP

Download the full `review-masks/`, `review-backgrounds/` or `review-scenes/` directory to Windows. Open its `index.html` locally. Enter a reviewer name or ID and use the controls to mark each candidate. An accepted item requires the confirmation checkbox. Enter optional notes, a verified species on a mask, or a revised normalized `left,top,right,bottom` ground rectangle on a background. Reject any structurally flagged mask. For background quality flags, confirm the actual image and reject when the issue is visible. Review each scene's boxes, masks, animals, illumination and placement. Resolve every row before running the next gated stage. A saved decisions CSV can be reopened in the HTML to continue editing. For manual review, open the numbered contact sheets and fill `template.csv` with the same fields, using `yes` for confirmed acceptances.

Upload the resulting files to `$OUT/approvals/masks.csv`, `$OUT/approvals/backgrounds.csv` and `$OUT/approvals/scenes.csv`. Preserve the IDs and checksums. Bundles bind decisions to reviewed image/mask artifacts and metadata. The pipeline stops with code 3 for missing or pending decisions and rejects stale, duplicate or foreign decision rows. A changed decision file requires a fresh output version if a downstream stage has already published.

## Manual layout and failure recovery

Use `--manual-layouts FILE layouts` with a JSON list of scene specifications. Use IDs from approved assets and backgrounds, and give each object a unique integer depth, with greater depth values rendered in front. Position is the normalized midpoint of the bottom of the asset's rectangular crop. Copy a generated layout as a starting point for adding, removing, replacing, moving, scaling or reflecting objects. Update `expected_count` for additions and removals. Use an empty `objects` array and an expected count of zero for an approved background negative. Save a new JSON file and choose a new run version to publish alternative layouts.

```json
[
  {
    "id": "manual_001",
    "background_id": "serengeti_background_id",
    "seed": 42,
    "illumination": "ir",
    "expected_count": 1,
    "objects": [
      {"asset_id": "serengeti_asset_id", "category_id": 0, "position": [0.44, 0.76],
       "scale": 0.8, "reflect": false, "depth": 0}
    ]
  }
]
```

The layout engine uses a heuristic ground region and relative size priors. It rejects off-frame animals, incompatible styles, repeated assets, excessive overlap and insufficient visible pixels. Partial occlusion affects visible masks and boxes. Severe occlusion rejects the scene. Hash-based near-duplicate warnings are shown during review. Any label or geometry mismatch invalidates a scene.

Rerun the same stage and configuration after an interruption. Completed per-image segmentation and per-scene render work is reused after checksum verification. Aggregate stages publish atomically. A process killed before it can log its exit leaves a `started.json` without an `event.json`. Restore a changed artifact from a known copy or choose a fresh output version if checksums fail. When genuine backgrounds or compatible approved animals are insufficient, report the shortfall and curate more training candidates. Scene counts above 100 require a new explicit configuration with `allow_large_launch: true`, the desired count, and `--allow-large` on layouts, compose and export.

## Optional diffusion comparison

Diffusion is separate and requires a compatible local Diffusers, Transformers and Accelerate installation plus local Stable Diffusion inpainting weights. Install optional dependencies deliberately while preserving the core stack. The following model download is an explicit operator action. Select a pinned model revision from the repository and record it in the config or reference the resulting local snapshot.

```bash
python -m pip install diffusers transformers accelerate
hf download stable-diffusion-v1-5/stable-diffusion-inpainting --revision "$MODEL_REVISION" \
  --include 'model_index.json' 'feature_extractor/*' 'safety_checker/*.json' 'safety_checker/*.safetensors' \
  'scheduler/*' 'text_encoder/*.json' 'text_encoder/*.safetensors' 'tokenizer/*' \
  'unet/*.json' 'unet/*.safetensors' 'vae/*.json' 'vae/*.safetensors' \
  --local-dir checkpoints/scene_sd_inpaint
```

Set `diffusion.model` to the absolute local model directory before starting the pilot if you intend to use this branch. The example configuration uses the FP16 SafeTensors variant. Use the same YAML for all published stages. Refine up to four approved positive scenes and review the results independently:

```bash
bash scripts/run_scene_generation.sh --config "$CFG" --run-diffusion --diffusion-limit 4 diffusion
# Transfer $OUT/diffusion/review/ and return diffusion.csv to $OUT/approvals/.
bash scripts/run_scene_generation.sh --config "$CFG" --review-diffusion diffusion
```

Refinement edits a narrow seam outside all full masks, preserves pixels outside that seam and retains the original Copy-Paste image. The review checks for new object pixels and identity changes. Record rejected candidates and keep all refinements out of the training export. Any future refinement that can change animal geometry requires new masks and boxes before training. The current optional stage records model settings, seed and software versions. [Diffusers inpainting API](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/inpaint), [inpainting model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting).

## Research comparison and local verification

Compare real day only (A), day plus conventional simulated night (B), day plus real night (D), and day plus approved Copy-Paste. An optional image-translation arm can be run separately. Keep real held-out evaluation images, detector architecture, training schedule, resolution and augmentation budgets constant. Use matched synthetic counts and class distributions when comparing synthetic methods. Record the split hashes, number of locations, class counts, negatives, review acceptance and occlusion distributions. Report mAP50-95 and per-class results on real nighttime data, with IR/RGB breakdowns where reviewed illumination labels exist. A cross-source result should identify exactly which inventories passed overlap checks.

```powershell
python -m pytest -q
python -m compileall -q src tests
python -m src.scene_generation --help
git diff --check
```

The fixture backend produces deterministic rectangles and requires explicit fixture mode for downstream export. Use fixture results to check software behavior. DGX segmentation quality, background availability and pilot acceptance require actual data and human review.

## Cross-dataset pilot with verified-source iWildCam empties

The reported DGX first pass selected 250 Serengeti animals and zero empty backgrounds.
Use a fresh version for the cross-dataset condition. Geometric plausibility and camera
location do not establish natural species occurrence. Assess habitat compatibility during
scene review and report cross-dataset backgrounds as a separate augmentation condition.

With the existing DGX environment active and the official SAM checkpoint installed
as described above, inspect the teammate CSV schemas and materialize the normalized
inventory into this repository:

```bash
cd ~/parth/night-wildlife
source .venv/bin/activate
CFG=configs/scene_generation_cross_dataset.yaml
bash scripts/run_scene_generation.sh --config "$CFG" --dataset iwildcam --metadata-only inspect-datasets
python -m src.scene_generation.iwildcam
OUT=results/scene_generation/pilot_cross_v1
bash scripts/run_scene_generation.sh --config "$CFG" preflight inspect-datasets select-candidates
```

The converter checks the complete 10,500/2,250/2,250 split, available sequence IDs,
established YOLO images and positive labels, supplemental empty evidence, and readable
images. It writes `data/scene_generation/iwildcam_v1/{normalized.csv,established.csv,report.json}`.
Compare the report's recalculated background totals with the prior terminal inspection
of 2,250 records at 138 sites. Counts may differ once duplicates and conflicts are
removed. The report names excluded records. If the converter reports ambiguous joins,
inspect the actual columns and supply `--id-column`, `--sequence-column`,
`--yolo-stem-column` or `--confidence-column` as applicable. The current locator
supports `images/<split>/` and `<split>/images/` with corresponding YOLO label trees.
Use explicit established split information and preserve all teammate files.

For a real one-image SAM test, choose a local animal photograph and its pixel
box. Replace the example path and box with the actual coordinates:

```bash
bash scripts/run_scene_generation.sh --config "$CFG" --sam-image /path/to/image.jpg \
  --sam-box 25 40 220 180 sam-smoke
# Optional authorized GPU inference
bash scripts/run_scene_generation.sh --config "$CFG" --sam-image /path/to/image.jpg \
  --sam-box 25 40 220 180 --sam-device cuda --allow-busy-gpu sam-smoke
```

Use utilization, occupied VRAM and the compute-process list together. Preflight
reports effective cgroup RAM/CPU, current memory use and GPU occupancy. A busy
or unobservable GPU requires an explicit `--allow-busy-gpu` decision. Launch
one GPU operation at a time.

```bash
bash scripts/run_scene_generation.sh --config "$CFG" backgrounds review-backgrounds
bash scripts/run_scene_generation.sh --config "$CFG" segment review-masks
# After both offline approvals are uploaded
bash scripts/run_scene_generation.sh --config "$CFG" assets layouts compose validate review-scenes
# After scene approval is uploaded
bash scripts/run_scene_generation.sh --config "$CFG" export status
```

Add `--allow-busy-gpu` to the segmentation command only after the operator
authorizes use of an occupied GPU. The offline bundles and approval CSVs use
the same paths described above, under `$OUT`. The versioned original pilot
remains available for audit. Current implementation hashes require a fresh
run version for stages created by earlier implementations.
