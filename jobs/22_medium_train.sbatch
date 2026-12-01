#!/bin/bash
#SBATCH -J med4
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 128
#SBATCH --gpus-per-node=4
source "$SLURM_SUBMIT_DIR/common.sh"; source "$SLURM_SUBMIT_DIR/final_lib.sh"
# Medium BC, same recipe as bc4 (global 64 = 4 x 16), checkpoint every 5k steps. -t is the budget: 4 h x 4 = 16 GPU-h; ~45k steps, compare to bc1/bc4 at equal steps.
# Resubmit to resume. Owner: Benjamin.
RUN=med4_gen1ou; LAST=$(ls $CKPT_DIR/$RUN/ckpts/policy_weights 2>/dev/null | sed -E 's/policy_epoch_([0-9]+)\.pt/\1/' | sort -n | tail -1)
smi_start $RUN
python -m torch.distributed.run --standalone --nproc_per_node=4 train_scaling.py --run_name $RUN \
  $COMMON_ARGS --model_gin_config medium_agent.gin --attn $ATTN --log \
  --batch_size_per_gpu 16 --dloader_workers 8 --steps_per_epoch 5000 --epochs 200 --ckpt_interval 1 \
  ${LAST:+--ckpt $LAST}
smi_stop
