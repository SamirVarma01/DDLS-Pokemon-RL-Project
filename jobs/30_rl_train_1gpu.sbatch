#!/bin/bash
#SBATCH -J rl1
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -t 10:30:00
#SBATCH -o logs/%x-%j.out
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
source "$SLURM_SUBMIT_DIR/common.sh"; source "$SLURM_SUBMIT_DIR/final_lib.sh"
# Offline RL (paper's SmallRL recipe, exp_rl.gin) with EXACTLY bc1's setup: Small, 1 GPU, batch 64, 5k steps/epoch, 10 h.
# Only the objective differs, so bc1 vs rl1 is the BC-vs-RL comparison at equal steps and equal GPU-hours.
# Resubmit to resume. Owner: Vicky.
RUN=rl1_gen1ou; LAST=$(ls $CKPT_DIR/$RUN/ckpts/policy_weights 2>/dev/null | sed -E 's/policy_epoch_([0-9]+)\.pt/\1/' | sort -n | tail -1)
smi_start $RUN
python train_scaling.py --run_name $RUN $COMMON_ARGS --train_gin_config exp_rl.gin --attn $ATTN --log \
  --batch_size_per_gpu 64 --dloader_workers 8 --steps_per_epoch 5000 --epochs 200 --ckpt_interval 1 \
  ${LAST:+--ckpt $LAST}
smi_stop
