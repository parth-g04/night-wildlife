#!/usr/bin/env bash
# Example tmux: tmux new -s manifest 'bash scripts/run_manifest.sh configs/dgx.yaml'
# Example nohup: nohup bash scripts/run_manifest.sh configs/dgx.yaml > results/logs/manifest.out 2>&1 &
set -euo pipefail
export PIP_USER=0
CONFIG="${1:-configs/dgx.yaml}"
python src/build_manifest.py "$CONFIG"
python src/select_subset.py "$CONFIG"
