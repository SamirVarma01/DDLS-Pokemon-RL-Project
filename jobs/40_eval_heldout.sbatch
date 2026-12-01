#!/bin/bash
#SBATCH -J heldout
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
source "$SLURM_SUBMIT_DIR/common.sh"; source "$SLURM_SUBMIT_DIR/final_lib.sh"
# Held-out metrics on the CLEAN test split for every model, plus released references and the context probe.
# ~1.5-2 GPU-h. Owner: Samir. Safe to run NOW: skips runs with no checkpoints yet. Re-run 40b once rl1/med4 have checkpoints.
E="python heldout_eval_v2.py --clean --attn $ATTN"
# released references (also post-Oct-2024 only, since they may have trained on older test battles)
for P in SmallIL SmallRL MediumIL MediumRL; do
  $E --pretrained $P --epochs 40
  $E --pretrained $P --epochs 40 --min_date 2024-10-01
done
# our runs: every checkpoint
[ -n "$(all_epochs bc1_gen1ou)" ] && $E --run_name bc1_gen1ou --epochs $(all_epochs bc1_gen1ou)
[ -n "$(all_epochs bc4_gen1ou)" ] && $E --run_name bc4_gen1ou --epochs $(all_epochs bc4_gen1ou)
[ -n "$(all_epochs rl1_gen1ou)" ] && $E --run_name rl1_gen1ou --train_gin exp_rl.gin --epochs $(all_epochs rl1_gen1ou)
[ -n "$(all_epochs med4_gen1ou)" ] && $E --run_name med4_gen1ou --model_gin medium_agent.gin --epochs $(all_epochs med4_gen1ou)
# post-cutoff numbers for our final checkpoints (apples-to-apples with the released models)
[ -n "$(last_epoch bc1_gen1ou)" ] && $E --run_name bc1_gen1ou --epochs $(last_epoch bc1_gen1ou) --min_date 2024-10-01
[ -n "$(last_epoch rl1_gen1ou)" ] && $E --run_name rl1_gen1ou --train_gin exp_rl.gin --epochs $(last_epoch rl1_gen1ou) --min_date 2024-10-01
[ -n "$(last_epoch med4_gen1ou)" ] && $E --run_name med4_gen1ou --model_gin medium_agent.gin --epochs $(last_epoch med4_gen1ou) --min_date 2024-10-01
# context probe: how much history does the policy use?
[ -n "$(last_epoch bc1_gen1ou)" ] && $E --run_name bc1_gen1ou --epochs $(last_epoch bc1_gen1ou) --max_seq_len 10 25 50 100
$E --pretrained SmallIL --epochs 40 --max_seq_len 10 25 50 100
