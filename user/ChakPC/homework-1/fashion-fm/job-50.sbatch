#!/usr/bin/env bash
#SBATCH --job-name=dsgt-fashion-fm-50
#SBATCH --account=coc
#SBATCH --partition=coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-a100|gpu-a40|gpu-l40s
#SBATCH --time=00:45:00
#SBATCH --output=logs/train-dsgt-fashion-fm-50-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
draft=../../user/ChakPC/homework-1/fashion-fm
export XDG_CACHE_HOME="$HOME/scratch/cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export UV_CACHE_DIR="$HOME/scratch/cache/uv"
export UV_PROJECT_ENVIRONMENT="$HOME/scratch/venvs/fall-2026-interest-group-projects"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
exec "$UV_PROJECT_ENVIRONMENT/bin/python" "$draft/continue_training.py" "$draft/train-50.yml" \
    outputs/fashion-fm-10/epoch-0010.pt "$HOME/scratch/fashion-fm/eval-7548157/fashion-classifier.pt"
