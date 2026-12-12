# Night Wildlife

Synthetic image generation for nighttime wildlife detection using Snapshot Serengeti.

Raw data and processed data are never downloaded or committed by this repository.
The server pipeline assumes Linux, Python 3.12, a venv, one NVIDIA GPU, and
PyTorch/Ultralytics already installed.

## Server run order

From the repository root, with a shared raw root containing the seven JSON files
and `<raw root>/images/<file_name>.JPG`:

1. `bash scripts/server_check.sh`
2. `bash scripts/run_manifest.sh configs/dgx.yaml`
3. `bash scripts/run_prepare.sh configs/dgx.yaml`
4. Optional GAN experiments follow the [Serengeti V2 workflow](docs/DATASET_V2.md),
   including dataset review, CycleGAN training, and manifest-based translation import.
5. `bash scripts/run_baselines.sh configs/dgx.yaml`
6. `python src/evaluate.py configs/dgx.yaml --model A=<results/models/A/weights/best.pt> --model B=<results/models/B/weights/best.pt> --model D=<results/models/D/weights/best.pt>`

For tmux/nohup launch examples, use the comments at the top of each script.
Set `PIP_USER=0` when creating or updating the venv; do not install packages
as part of these pipeline stages.

## Configuration

Edit `configs/classes.yaml` to change detector class/species mappings.
Edit `configs/dgx.yaml` for subset limits, workers, storage size, and training
parameters. `configs/pc.yaml` is only a small syntax-test configuration.

All scripts require a config path. The default raw root is
`~/shared_data/raw/serengeti`; `~` is expanded at runtime.

See [research experiments](docs/RESEARCH_EXPERIMENTS.md) for the completed
baselines and the GAN validation protocol.

## Controlled nighttime scenes

The [scene generation runbook](docs/SCENE_GENERATION.md) covers the 100-candidate
Copy-Paste pilot, source restrictions, portable human review and YOLO/COCO export.
Use the existing DGX virtual environment and run this pipeline independently of GAN training.

## Multi-model detection experiments

The [detector experiment runbook](docs/DETECTOR_EXPERIMENTS.md) covers native
Serengeti and iWildCam registries, matched data sampling, model-specific
training, the shared COCO evaluator, and exact DGX commands.

Use the [report evidence runbook](docs/REPORT_EVIDENCE.md) to collect submission
figures and tables from published DGX runs and review nighttime quality findings.

The [submission runbook](docs/SUBMISSION_DGX.md) covers matched 30-epoch detector
runs, approved augmentation, and the validation-based freeze before final testing.

The [quality expansion runbook](docs/QUALITY_EXPANSION.md) covers scalable offline
review, larger CycleGAN training, matched detector follow-ups and scene quality.
