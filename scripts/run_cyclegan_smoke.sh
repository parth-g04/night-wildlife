#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

source .venv/bin/activate
export PIP_USER=0
export CUDA_VISIBLE_DEVICES=0

cd external/cyclegan

python -u train.py \
  --dataroot "$HOME/shared_data/gan_datasets/serengeti_v1" \
  --name serengeti_cyclegan_smoke \
  --model cycle_gan \
  --dataset_mode unaligned \
  --direction AtoB \
  --netG resnet_9blocks \
  --netD basic \
  --preprocess resize \
  --load_size 256 \
  --crop_size 256 \
  --no_flip \
  --batch_size 1 \
  --num_threads 0 \
  --max_dataset_size 100 \
  --n_epochs 2 \
  --n_epochs_decay 0 \
  --save_epoch_freq 1 \
  --display_freq 20 \
  --update_html_freq 20 \
  --print_freq 10 \
  --checkpoints_dir ../../results/gan_checkpoints
