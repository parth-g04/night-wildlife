#!/usr/bin/env bash
# Example tmux: tmux new -s prepare 'bash scripts/run_prepare.sh configs/dgx.yaml'
# Example nohup: nohup bash scripts/run_prepare.sh configs/dgx.yaml > results/logs/prepare.out 2>&1 &
set -euo pipefail
export PIP_USER=0
CONFIG="${1:-configs/dgx.yaml}"
python src/prepare_yolo.py "$CONFIG"
python src/augment_night.py "$CONFIG"
python src/export_gan_data.py "$CONFIG" --name serengeti --size 256
