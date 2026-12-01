#!/bin/bash
#SBATCH -J ab4
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 128
#SBATCH --gpus-per-node=4
source "$SLURM_SUBMIT_DIR/common.sh"; source "$SLURM_SUBMIT_DIR/final_lib.sh"
# 4-GPU ablations on the strong config (16/GPU, global 64). ~1.5 GPU-h. Owner: Samir.
# noUnused needs the --find_unused patch (README). If DDP errors on unused params, that IS the answer: record it.
run_scale 4 noUnused 16 --find_unused false
run_scale 4 tf32 16 --tf32
run_scale 4 w16 16 --dloader_workers 16
