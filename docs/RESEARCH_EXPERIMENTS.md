# Night wildlife experiments

## Completed detector baselines

These records describe the completed detector runs. V2 stores its own data, checkpoints and evaluation outputs.

| Experiment | Detector training images | Night test mAP50 |
| --- | --- | ---: |
| A | Real day | 0.4857025914 |
| B | Real day and conventional simulated night | 0.5162562292 |
| D | Real day and real night | 0.8951420720 |

## CycleGAN V1 checkpoint comparison

V1 trained on 4,881 day and 3,748 night images at 256 pixels for 50 epochs. Its outcomes include visible checkerboard artifacts, incomplete nighttime translation and learned camera text. The comparison uses epochs 10, 20, 30, 40, and 50 with G_A. Every checkpoint sees the same seeded list of held-out val_day images. The pinned upstream code performs square bicubic resizing to 256, RGB tensor conversion and normalization with no flip, matching the recorded training command. Inference uses a privately staged checkpoint link so that the upstream options file goes to the new run directory. [Original training command](../scripts/run_cyclegan_full.sh) · [Pinned inference entry point](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/test.py)

The real and generated PNGs are upstream exports at their native output size. Comparisons and retention-box overlays are separate sheets. Photometry uses mean PIL grayscale intensity, mean HSV saturation and the standard deviation of grayscale intensity, each on the 8-bit scale. Use visual review for animal preservation, geometry, camera text and translation artifacts alongside metrics. Darkness alone is insufficient for choosing a checkpoint.

## CycleGAN V2

The controlled first run is the IR pilot. It uses up to 1,000 approved day frames and 1,000 approved IR frames matched to the unpaired generator setup. Seeded sampling cycles through classes and camera locations. The color pilot uses the same procedure with verified color-night candidates. Both retain the upstream ResNet-9 generator, basic PatchGAN discriminator, instance normalization and least-squares GAN objective. Run parameters, selected frames, loss log and checkpoint files are retained per experiment. Full runs use explicit separate commands and destinations. [Workflow and DGX commands](DATASET_V2.md)

## Quality protocol

Evaluate generated validation outputs against real val_night images. The V1 comparison uses the mixed nighttime pool as reference. For V2 use the corresponding manually verified IR or color reference subset and its approved crop rules. Keep sample counts, seed, preprocessing and style scope fixed when comparing checkpoint scores. Each metrics artifact records the sampled frame paths, versions, feature extractor and weights checksum. FID and KID use 2048-dimensional Inception v3 compatibility features from torch-fidelity with pinned TorchMetrics. KID reports the mean and standard deviation over 50 subsets of up to 100 images per domain. FID on a small set of validation images is sample-sensitive, and the result records when the sample count is at most the feature dimension. First use may download the official Inception weights into the PyTorch hub cache. [FID implementation and interpretation](https://lightning.ai/docs/torchmetrics/stable/image/frechet_inception_distance) · [KID implementation and interpretation](https://lightning.ai/docs/torchmetrics/stable/image/kernel_inception_distance)

Optional grayscale SSIM is computed only on geometrically paired generator inputs and outputs. Lighting changes affect SSIM, so use the paired images and box overlays to assess animal preservation. Compare GAN variants on validation and document the chosen checkpoint and style before any detector test comparison. Reserve held-out test results for the final detector evaluation.

## Controlled mask-based composition

The next comparison arm adds reviewed Copy-Paste scenes to the real daytime
training split. Use matched augmentation budgets when comparing with simulated
night or image translation and evaluate on the same held-out real nighttime data.
Record acceptance, source location and class coverage, and occlusion by scene.
See the [scene generation runbook](SCENE_GENERATION.md) for inputs and commands.

## Multi-model protocol

Use matched real and synthetic budgets across YOLOv8m, Faster R-CNN and RT-DETR-L
arms. Use validation-only operating thresholds and identical held-out inventory
digests when comparing the new metrics. Record cross-dataset background use as a
distinct augmentation condition. The tracked A/B/D test-night mAP50 values are
0.4857025914, 0.5162562292, and 0.8951420720 under the historical protocol.
See [detector experiments](DETECTOR_EXPERIMENTS.md).
