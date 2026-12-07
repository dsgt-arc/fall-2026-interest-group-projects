#!/bin/bash
#SBATCH -J fashion-fm-35epochs                   # Job name
#SBATCH -N 1                                 # Number of nodes
#SBATCH -n 1                                 # Number of tasks
#SBATCH -c 4                                 # Number of CPU cores per task
#SBATCH --gres=gpu:1                         # Number of GPUs
#SBATCH -C nvidia-gpu                           # GPU constraint
#SBATCH -t 05:00:00                          # Time limit
#SBATCH -o logs/train-fashion-fm-35epochs-%j.out # Standard output log file
#SBATCH --mail-type=END,FAIL                 # Mail events (NONE, BEGIN, END, FAIL, ALL)

set -euo pipefail # bash strict mode

# consider putting these in you ~/.bashrc or ~/.zshrc
# if you plan on running the code interactively
export XDG_CACHE_HOME="$HOME/scratch/cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export PATH="$HOME/.local/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export UV_PROJECT_ENVIRONMENT="$HOME/scratch/venvs/fall-2026-interest-group-projects"

cd "${SLURM_SUBMIT_DIR:-$PWD}"

nvidia-smi
uv sync --locked

# Make sure to use exec for the job to automatically stop!
exec uv run fashion-fm train --config configs/train-35epochs.yml

# to run with profiling, using the following below

# srun nsys profile \
#     --trace=cuda,cudnn,cublas,osrt \
#     --sample=cpu \
#     --output=logs/profile-dsgt-fashion-fm-%j \
#     --stats=true \
#     uv run fashion-fm train --config configs/train-35epochs.yml

exit 0 # you MUST have an exit signal for the job to automatically stop!