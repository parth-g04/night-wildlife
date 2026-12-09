# Serengeti dataset V2

The workflow uses the processed Serengeti pools, the matching location-disjoint subset CSV, and the five existing illumination candidate CSVs. The candidates are heuristic suggestions. The alphabetical mapping in [classes.yaml](../configs/classes.yaml) is 0 antelope, 1 big_cat, 2 elephant, 3 hyena, and 4 jackal.

Set paths and thresholds in [gan_v2.yaml](../configs/gan_v2.yaml). Paths are relative to the repository unless absolute, and support home-directory and environment-variable expansion. The defaults place the V2 dataset at $HOME/shared_data/gan_datasets/serengeti_v2 and research artifacts under results/gan_v2. Point both outputs at your DGX persistent storage if those defaults are outside it. Use distinct new output paths for changes to a completed dataset or run.

## DGX sequence

Run the following blocks from the existing repository. The V1 checkout and checkpoint paths are checked by preflight. The optional dependency install uses the existing environment and disables dependency resolution so the CUDA stack is preserved.

~~~bash
cd ~/parth/night-wildlife
source .venv/bin/activate
export PIP_USER=0
# Provision optional GAN/metrics dependencies if they are missing or differ from the pins.
python -m pip install --no-deps -r requirements-gan-v2.txt
python -m pip check
python -m unittest discover -s tests -v
CFG=configs/gan_v2.yaml
bash scripts/run_gan_v2.sh "$CFG" preflight
bash scripts/run_gan_v2.sh "$CFG" audit
~~~

Review the audit, then save the camera rules and image decisions described below. Complete this review before preparing or training.

~~~bash
bash scripts/run_gan_v2.sh "$CFG" prepare
bash scripts/run_gan_v2.sh "$CFG" compare
bash scripts/run_gan_v2.sh "$CFG" pilot --style ir
bash scripts/run_gan_v2.sh "$CFG" validate --style ir --epoch 10
bash scripts/run_gan_v2.sh "$CFG" evaluate --style ir --epoch 10 --paired-structure
~~~

The example epoch matches the default five constant and five decay epochs. A V1 metric comparison is optional. Its default balanced count is the same across V1 epochs because each uses the same generated source list and night reference pool.

~~~bash
for epoch in 10 20 30 40 50; do
  bash scripts/run_gan_v2.sh "$CFG" evaluate --version v1 --style mixed --epoch "$epoch"
done
~~~

After reviewing the IR pilot, explicitly launch a separate color pilot when ready. Use a shared explicit --count when comparing metrics across styles or runs whose available validation counts differ. The count must be at least two and at most the verified reference and generated counts of every run being compared.

~~~bash
bash scripts/run_gan_v2.sh "$CFG" pilot --style color
bash scripts/run_gan_v2.sh "$CFG" validate --style color --epoch 10
bash scripts/run_gan_v2.sh "$CFG" evaluate --style color --epoch 10 --paired-structure
~~~

Full training requires an explicit decision after reviewing the pilots. The following starts a separate full IR run, then evaluates its default final checkpoint. Swap ir for color for the independently approved color experiment.

~~~bash
bash scripts/run_gan_v2.sh "$CFG" full --style ir
bash scripts/run_gan_v2.sh "$CFG" validate --style ir --mode full --epoch 50
bash scripts/run_gan_v2.sh "$CFG" evaluate --style ir --mode full --epoch 50 --paired-structure
~~~

## Audit and approval files

The audit logs its output path under results/gan_v2/audit. In camera_inventory.csv, a layout initially defaults to location plus image dimensions. This is a grouping proxy for the first audit. Inspect the overlay sheets, which include the source image, its boxes, the candidate crop boundaries and a close-up of the bottom strip. When a group mixes layouts or multiple groups share a verified layout, use the optional configs/gan_v2_layouts.local.csv with columns split,filename,layout. The rows identify individual pool frames with exact filenames. Run audit again after editing this file to get sheets and statistics for the updated groups.

Use crop_impact.csv and the crop sheets to compare 3%, 5%, 7%, and 10% bottom removal. Class-specific image counts refer to images containing that class. Retained area is reported in source pixels and as an area-weighted fraction. All decisions are manual, based on the images and box impact. A zero-crop rule is an explicit approval when a layout should be kept intact. Save decisions to configs/gan_v2_crops.local.yaml with this structure. The following values show the format only.

~~~yaml
layouts:
  "verified-layout-id":
    bottom_fraction: 0.05
    reviewer: "reviewer name"
    evidence: "audit run and sheet IDs or an equivalent review record"
~~~

Cover the layouts of approved training images and the intended V2 validation inputs and references. If an additional crop fraction is approved, record evidence for it.

Copy the illumination review template to configs/gan_v2_illumination.local.csv. Keep only rows you reviewed. Use the actual source image and its YOLO labels for each approval. A sample sheet alone covers only its listed images. Train-day decisions are day or exclude. Train-night and val-night decisions are night_ir, night_color, or exclude. Confirm the illumination against the image, and set annotations_complete to yes for every approved training frame after checking all visible target animals have annotations. Unlisted training images are omitted and unlisted validation night images are ineligible for style-specific metrics. Include a reviewer for each decision.

~~~csv
split,filename,domain,reviewer,annotations_complete
train_day,example-day.jpg,day,reviewer name,yes
train_night,example-night.jpg,night_ir,reviewer name,yes
val_night,example-validation-night.jpg,night_ir,reviewer name,
~~~

A missing crop rules file makes prepare finish in audit-only mode. With approvals present, it writes three training domains of PNGs and paired YOLO labels. The manifest records the actual source and output dimensions, crop coordinates, class IDs, retention ratios, location and source paths. The builder rejects the entire image if any box would be removed or fall below the configured retention threshold, or if the label is empty. See rejected.csv and statistics.csv. Prepared domains contain training frames only. V2 training uses approved cropped input with the upstream square resize. Validation frames retain their original split.

## Import verified translations into a new detector pool

Generate translations from approved training daytime inputs only after choosing the GAN checkpoint on validation.

~~~bash
bash scripts/run_gan_v2.sh "$CFG" translate-train --style ir --epoch 10
TRANSLATION=results/gan_v2/train_translations/v2_ir_pilot/10
cp "$TRANSLATION/preservation_review_template.csv" "$TRANSLATION/preservation_review.csv"
~~~

Review every generated image against the paired real input and expected box geometry. Use the contact sheets and the separated real, fake, and labels directories. Accept a translation only if target animals, their counts, visibility and box alignment are preserved and new target animals have not appeared. Enter accept or reject and a reviewer in the copied CSV. The recorded checksum binds each decision to the actual generated PNG.

~~~bash
python src/make_synthetic_dataset.py configs/dgx.yaml \
  --generator cyclegan_v2_ir_pilot10 \
  --translated-dir "$TRANSLATION/fake" \
  --manifest "$TRANSLATION/manifest.json" \
  --review "$TRANSLATION/preservation_review.csv"
~~~

The synthetic pool receives the transformed labels corresponding to the reviewed image filenames. Validation manifests and mixed real/generated directories are rejected. The generic export command produces a letterboxed input manifest with the same contract. For external generators, the manifest must state the exact output filenames and geometry, and the geometry must match the actual translation inputs and outputs.

## Restart and local checks

Run each stage independently after supplying its inputs. Audit and preparation publish completed directories atomically. Inference resumes at the next incomplete checkpoint, and metrics are published only after a complete computation. The trainer stages a deterministic selection, saves at the configured epoch interval, and resumes from the newest intact numbered checkpoint set. Upstream resumes weights and the scheduled learning rate, and initializes optimizer, replay buffer and random state again. If inputs change after a stage completes, give the changed experiment a fresh destination.

Use python -m unittest discover -s tests -v for fixture checks. Local preflight is available through python scripts/gan_v2.py --config PATH preflight --local with a fixture config. For reviews, scripts/audit_camera_overlays.py and scripts/audit_crop_impact.py accept a config path directly.
