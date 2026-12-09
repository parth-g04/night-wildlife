#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
config="${1:?Usage: bash scripts/run_gan_v2.sh CONFIG STAGE [OPTIONS]}"
shift
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export WANDB_MODE=disabled
python scripts/gan_v2.py --config "$config" "$@"
