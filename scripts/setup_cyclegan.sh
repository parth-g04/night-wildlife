#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

source .venv/bin/activate
export PIP_USER=0

mkdir -p external

if [ ! -d external/cyclegan/.git ]; then
    git clone https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix.git external/cyclegan
fi

git -C external/cyclegan checkout 2a7afba2895d52556dd5dfe07e8555ef657ced6f

python -m pip install dominate wandb scikit-image

python -c "import torch, torchvision, dominate, wandb, skimage; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"

echo "CycleGAN setup complete."
