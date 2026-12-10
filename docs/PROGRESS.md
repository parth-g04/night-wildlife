# Research Progress

## Project
Synthetic Image Generation for Night-Time Wildlife
Detection Using Deep Learning

## Primary Dataset
Snapshot Serengeti

### Detection Classes
- Antelope
- Big Cat
- Elephant
- Hyena
- Jackal

### Dataset Statistics
- Original prepared images: 11,363
- Original bounding boxes: 17,273
- Simulated night images: 4,881
- Invalid bounding box coordinates: 0
- Missing labels: 0

## Detector
YOLOv8m, 640x640, 50 epochs, batch size 32.

## Baseline Experiments
A: Real daytime images
B: Real daytime + conventional simulated night
D: Real daytime + real nighttime images

## Baseline Results (mAP@50 %)

| Split | A | B | D |
|---|---:|---:|---:|
| Validation Day | 81.59 | 80.06 | 83.81 |
| Validation Night | 52.07 | 42.19 | 90.38 |
| Test Day | 79.39 | 77.12 | 78.74 |
| Test Dusk | 53.67 | 53.23 | 59.07 |
| Test Night | 48.57 | 51.63 | 89.51 |

## Observations
Conventional augmentation improved nighttime test mAP
by 3.06 percentage points over day-only training, but
reduced nighttime validation performance.

Real nighttime training substantially improved detection.

## CycleGAN
- Official implementation configured.
- ResNet-9 block generators.
- PatchGAN discriminators.
- Day training domain: 4,881 images.
- Night training domain: 3,748 images.
- Two-epoch smoke test completed successfully.
- 200 training iterations completed.
- Checkpoints and generated samples saved.
- Initial outputs contain visible artifacts.

## Limitations
- Baseline training dataset sizes differ.
- Experiments are preliminary single-seed comparisons.
- Dusk test set contains only 32 images and two classes.
- Smoke-test GAN images are not final research outputs.
- GAN output annotation alignment requires validation.
- Legacy GAN export script has a padding-label issue.
- External dataset independence requires verification.

## Pending
- Full CycleGAN training.
- CUT, MUNIT and UNIT implementation.
- Generated image quality assessment.
- GAN-enhanced YOLO experiments.
- iWildCam 2022 cross-dataset evaluation.
- Final comparative analysis.

## Controlled scene generation pilot

The repository includes a training-only Copy-Paste pipeline with separate mask,
background, and scene reviews. Local CPU fixtures exercise composition and YOLO
and COCO export. Real background availability, SAM masks and the 100-candidate
pilot require DGX execution and reviewer decisions. See the
[scene generation runbook](SCENE_GENERATION.md).

## Cross-dataset pilot and detector tooling

DGX completed preflight, inspection and candidate selection for the original
pilot at commit 90b6704. It found 250 animal candidates and zero background
candidates. The prior teammate audit reported 2,250 candidate iWildCam nighttime
empties from 138 training locations. The converter recalculates those counts.
The cross-dataset pilot, real SAM inference, detector training and final test
evaluation are pending DGX execution. See [scene generation](SCENE_GENERATION.md)
and [detector experiments](DETECTOR_EXPERIMENTS.md).
