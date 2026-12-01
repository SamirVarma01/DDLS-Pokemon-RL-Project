#!/bin/bash
#SBATCH -J s1
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -t 00:40:00
#SBATCH -o logs/%x-%j.out
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
source "$SLURM_SUBMIT_DIR/common.sh"; source "$SLURM_SUBMIT_DIR/final_lib.sh"
# Scaling sweep, 1 GPU: strong baseline (64) + weak baseline (32). ~0.5 GPU-h. Owner: Samir. Submit with REP=1,2,3.
run_scale 1 base 64
run_scale 1 base 32
