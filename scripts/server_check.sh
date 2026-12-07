#!/usr/bin/env bash
# Launch with: nohup bash scripts/server_check.sh > server_check.out 2>&1 &
set -euo pipefail
export PIP_USER=0

echo "== NVIDIA =="; nvidia-smi || true
echo "== Python =="; python --version
echo "== CPU =="; nproc
echo "== Memory =="; free -h
echo "== Disk =="; df -h .

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    print("cuda_matmul:", (a @ b).shape)
PY
