#!/bin/bash
#SBATCH -J s4
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 128
#SBATCH --gpus-per-node=4
source "$SLURM_SUBMIT_DIR/common.sh"; source "$SLURM_SUBMIT_DIR/final_lib.sh"
# Scaling sweep, 4 GPUs (1 node): strong 16/GPU + weak 32/GPU. ~1.3 GPU-h (debug bills the whole node). Owner: Samir.
run_scale 4 base 16
run_scale 4 base 32
