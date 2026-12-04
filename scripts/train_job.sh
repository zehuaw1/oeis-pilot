#!/bin/bash
#SBATCH -p gpu_5090
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 01:30:00
#SBATCH --exclude=bos14-node-[086,101,102,103,105,110,121,122]
#SBATCH -o /home/zehua/oeis-pilot/logs/%x_%j.out
# usage: sbatch -J NAME scripts/train_job.sh <step4_train.py args>
set -euo pipefail
echo "host=$(hostname -s) args=$*"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export PYTHONNOUSERSITE=1
cd /home/zehua/oeis-pilot
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'"
.venv/bin/python scripts/step4_train.py "$@"
