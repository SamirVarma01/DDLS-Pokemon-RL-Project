#!/bin/bash
#SBATCH -J ab1
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
source "$SLURM_SUBMIT_DIR/common.sh"; source "$SLURM_SUBMIT_DIR/final_lib.sh"
# 1-GPU ablations at batch 64: TF32, and loader workers 4 / 16 (is the stall data loading?). ~0.8 GPU-h. Owner: Samir.
run_scale 1 tf32 64 --tf32
run_scale 1 w4 64 --dloader_workers 4
run_scale 1 w16 64 --dloader_workers 16
