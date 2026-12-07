#!/usr/bin/env bash
# Example tmux: tmux new -s baselines 'bash scripts/run_baselines.sh configs/dgx.yaml'
# Example nohup: nohup bash scripts/run_baselines.sh configs/dgx.yaml > results/logs/baselines.out 2>&1 &
set -euo pipefail
export PIP_USER=0
CONFIG="${1:-configs/dgx.yaml}"
for EXPERIMENT in A B D; do
  python src/run_experiment.py "$CONFIG" --experiment "$EXPERIMENT"
done
