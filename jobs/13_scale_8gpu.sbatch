#!/bin/bash
#SBATCH -J s8
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH -c 128
#SBATCH --gpus-per-node=4
source "$SLURM_SUBMIT_DIR/common.sh"; source "$SLURM_SUBMIT_DIR/final_lib.sh"
# Scaling sweep, 8 GPUs (2 nodes, Slingshot): strong 8/GPU + weak 32/GPU. ~3 GPU-h. Owner: Samir.
export NCCL_DEBUG=INFO   # rep 1 only matters: log must show NET/OFI (libfabric/cxi), not NET/Socket
run_scale 8 base 8
run_scale 8 base 32
grep -m3 -E "NET/(OFI|Socket|IB)" logs/s8-$SLURM_JOB_ID.out || true
