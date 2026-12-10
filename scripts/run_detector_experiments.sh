#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
exec "${PYTHON:-python}" -m src.detector_experiments "$@"
