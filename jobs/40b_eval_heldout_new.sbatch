#!/bin/bash
#SBATCH -J heldoutb
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
source "$SLURM_SUBMIT_DIR/common.sh"; source "$SLURM_SUBMIT_DIR/final_lib.sh"
# Held-out eval for the two NEW runs only (rl1, med4), every 2nd checkpoint + post-cutoff on the newest. ~0.7 GPU-h. Owner: Samir.
# Submit Wed morning, even if 22/30 are still running: it scores whatever checkpoints exist.
E="python heldout_eval_v2.py --clean --attn $ATTN"
every2() { all_epochs $1 | tr ' ' '\n' | awk 'NF && $1%2==0' | tr '\n' ' '; }
for spec in "rl1_gen1ou --train_gin exp_rl.gin" "med4_gen1ou --model_gin medium_agent.gin"; do
  set -- $spec; RUN=$1; shift
  EPS="$(every2 $RUN) $(last_epoch $RUN)"; EPS=$(echo $EPS | tr ' ' '\n' | sort -nu | tr '\n' ' ')
  [ -n "$(last_epoch $RUN)" ] || { echo "no checkpoints for $RUN"; continue; }
  $E --run_name $RUN "$@" --epochs $EPS
  $E --run_name $RUN "$@" --epochs $(last_epoch $RUN) --min_date 2024-10-01
done
