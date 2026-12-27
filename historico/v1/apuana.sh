#!/bin/bash
#SBATCH --job-name=eurosat
#SBATCH --partition=short-simple
#SBATCH --qos=simple
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --array=0-5%2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
py="${EURO_PYTHON:-.venv/bin/python}"
runs=(resnet_fine_s42 resnet_aux_s42 resnet_attention_fine_s42 resnet_attention_aux_s42 resnet_hrm_fine_s42 resnet_hrm_aux_s42)
export OMP_NUM_THREADS=2
"$py" -c 'import torch; assert torch.cuda.is_available()'
"$py" -u run.py "${EURO_DATA:-rgbdata}" "${runs[$SLURM_ARRAY_TASK_ID]}" "$@"
