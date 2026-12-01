#!/bin/bash
#SBATCH -J s2
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
#SBATCH -n 1
#SBATCH -c 64
#SBATCH --gpus-per-task=2
source "$SLURM_SUBMIT_DIR/common.sh"; source "$SLURM_SUBMIT_DIR/final_lib.sh"
# Scaling sweep, 2 GPUs (1 node, shared): 32/GPU is BOTH the strong (global 64) and weak (32/GPU) point. ~0.6 GPU-h. Owner: Samir.
run_scale 2 base 32
