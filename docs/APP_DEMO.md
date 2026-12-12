# NightWildlife research demo

The Streamlit app is a CPU-first interface to the existing CycleGAN, controlled scene and wildlife detector backends. It reads approved assets and published results and keeps uploaded images and generated previews in the current session. Scene previews undergo V2 screening. Exporting a detector training dataset still requires separate scene approval through the V2 CLI.

## Launch on DGX

Use the existing project environment with Streamlit, Torch, Torchvision, Ultralytics, Pillow, NumPy and PyYAML. Launching the app requires no environment changes, model downloads or GPU allocation.

```bash
cd ~/parth/night-wildlife
source .venv/bin/activate
export NIGHTWILDLIFE_SCENE_RUN=results/scene_generation/pilot_cross_v2_anatomy_review
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

From your workstation, forward a local port over SSH. Replace the host alias with the existing DGX SSH destination and open `http://127.0.0.1:8501` in your browser.

```bash
ssh -N -L 8501:127.0.0.1:8501 labuser-AI-2@DGX_HOST
```

Operator overrides accept repository-relative or absolute trusted paths. Set `NIGHTWILDLIFE_RESULTS` for an alternate results directory. `NIGHTWILDLIFE_DETECTOR_ROOTS` accepts a colon-separated list of additional detector result roots on Linux, each with a `_detector_run.json` marker. Scene overrides are `NIGHTWILDLIFE_SCENE_CONFIG`, `NIGHTWILDLIFE_SCENE_RUN` and `NIGHTWILDLIFE_SCENE_PROFILE`. GAN overrides are `NIGHTWILDLIFE_GAN_CHECKPOINT` for the local `40_net_G_A.pth` file and `NIGHTWILDLIFE_CYCLEGAN` for the pinned upstream checkout. The app shows checkpoint basenames and checksums and presents no checkpoint upload or path entry controls.

The detector list uses canonical `training/best.pt` checkpoints linked to their prepared datasets. The initial selection prefers the earlier published YOLOv8m pilot for experiment D with seed 42 when available. Other runs and architectures remain selectable. Smoke and historical runs require an explicit selection. The checkpoint checksum and native class map are verified before inference. Research comparisons require the same dataset, profile, seed, split, evaluation inventory and metric definition. The preliminary training-time AP table reads the last reported validation epoch from published pilot and full `training/history.json` files and identifies the trainer evaluator and split fingerprints. Standalone metrics and the legacy baseline have separate sections.

The checkpoint picker includes versioned detector roots, the separate GAN C_V1 handoff and scene detector roots. It shows configured epochs, the elapsed successful training stage when recorded, the evaluation type and checkpoint provenance. The app caches one detector and one CycleGAN model. Keep manual tests paused until development is complete.

V1 epoch 40 remains the initial translation choice. To offer a V2 choice after publishing and reviewing a validation receipt, set `NIGHTWILDLIFE_GAN_V2_RELEASE` to the `checkpoint-publications/EPOCH_nCOUNT` directory printed by `gan_sprint.py v2-evaluate`. The app checks the pinned checkout and hashes before loading. The V2 upload uses the full-frame transform because a generic photo has no verified camera layout. [DGX submission commands](SUBMISSION_DGX.md)

## Consume the existing anatomy decisions

Use the review CSV containing the 18 decisions already made for this exact run. Replace `/path/to/downloaded/masks.csv` with the existing reviewed file. If it has already been uploaded to the expected location, leave it in place.

```bash
SCENE=results/scene_generation/pilot_cross_v2_anatomy_review
if [ ! -f "$SCENE/asset-decisions.csv" ]; then
  cp -n /path/to/downloaded/masks.csv "$SCENE/asset-decisions.csv"
fi
python -m src.scene_generation.v2 --output "$SCENE" usable-assets compatibility
python -m json.tool "$SCENE/usable-assets/report.json"
python -m json.tool "$SCENE/compatibility/report.json"
python -m src.scene_generation.v2 --output "$SCENE" pilot
python -m zipfile -c "$SCENE/review-candidates.zip" "$SCENE/review-candidates"
```

The supplied review reports 10 accepts and eight rejects. Confirm the CLI report and compatible style counts before generating. Review the resulting scene bundle independently. Return the scene decisions to `$SCENE/scene-decisions.csv`, then run:

```bash
python -m src.scene_generation.v2 --output "$SCENE" export status
D="$SCENE/export"
bash scripts/run_detector_experiments.sh --config "$D/detector.yaml" \
  --dataset serengeti --experiment E --detector yolov8m --seed 42 --profile pilot prepare
```

The anatomy stage checks the existing review checksums. Keep the same source run, profile, and output. If the reviewed artifact has a stale fingerprint, restore the matching trusted artifact or build a fresh output and reuse the decision CSV only if its checksums still match. Serve the actual published library path to the app.

## Fresh-image smoke test

1. Open **Day-to-night translation**, upload a JPEG or PNG absent from earlier smokes, and click **Translate to nighttime**. Check the new PNG, epoch 40, CPU device, checkpoint digest and measured latency. Repeat with a second upload and verify both previews update.
2. Open **Controlled scenes** after the anatomy library is published. Select an available background and animal count, generate, and download the scene and both annotation files. Confirm the dimensions and that the generated boxes match the visible masks.
3. Open **Wildlife detection**, choose an explicitly identified pilot or full wildlife checkpoint, and run it on a fresh upload. Repeat using the GAN output and a controlled scene from the session. A true empty result should show zero detections. Repeat for each architecture whose trained artifact is published.
4. Open **Research results** and compare a displayed metric with its published evaluation record. Check the split, seed, profile and inventory. Unpublished results should appear as pending.

```bash
python -m pytest tests/test_demo_app.py -q -rs
python -m pytest tests/ -q -rs
```
