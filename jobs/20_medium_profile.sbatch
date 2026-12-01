#!/bin/bash
#SBATCH -J medp
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 128
#SBATCH --gpus-per-node=4
source "$SLURM_SUBMIT_DIR/common.sh"; source "$SLURM_SUBMIT_DIR/final_lib.sh"
# Medium (50M) profile: memory + throughput on 1 GPU (b64, falls back to b32) and 4 GPUs (16/GPU). ~1.5 GPU-h (GPUs 1-3 idle during the 1-GPU part; cheaper than a second queue wait). Owner: Benjamin.
# Also gives the "does scaling efficiency depend on model size" point.
M="--model_gin_config medium_agent.gin --max_steps 650"   # 6 timed windows; Medium is slower
CUDA_VISIBLE_DEVICES=0 run_scale 1 medium 64 $M || true
[ -s $RESULTS_DIR/throughput_scale_medium_g1_b64_r${REP}_${SLURM_JOB_ID}.csv ] || CUDA_VISIBLE_DEVICES=0 run_scale 1 medium 32 $M
run_scale 4 medium 16 $M
