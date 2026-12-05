#!/bin/bash
#SBATCH --job-name=dsgt-fashion-fm-10
#SBATCH --account=coc
#SBATCH --partition=coc-gpu
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/train-dsgt-fashion-fm-10-%j.out

set -euo pipefail

export XDG_CACHE_HOME="$HOME/scratch/cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export UV_PROJECT_ENVIRONMENT="$HOME/scratch/venvs/fall-2026-interest-group-projects"

cd "${SLURM_SUBMIT_DIR:-$PWD}"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
uv sync --locked
exec uv run --no-sync fashion-fm train --config configs/train-10.yml
