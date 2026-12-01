#!/bin/bash
#SBATCH -J heur
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -t 01:15:00
#SBATCH -o logs/%x-%j.out
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus-per-task=1
source "$SLURM_SUBMIT_DIR/common.sh"; source "$SLURM_SUBMIT_DIR/final_lib.sh"
# Win rate vs the 6 paper heuristics for ONE model per job. Mostly CPU-bound. ~1 GPU-h each. Owner: Vicky.
#   sbatch --export=ALL,WHO="--run_name bc1_gen1ou --epoch 14" jobs/41_eval_heuristic.sbatch
#   sbatch --export=ALL,WHO="--run_name rl1_gen1ou --train_gin exp_rl.gin --epoch 14" ...
#   sbatch --export=ALL,WHO="--run_name med4_gen1ou --model_gin medium_agent.gin --epoch <N>" ...
#   sbatch --export=ALL,WHO="--pretrained SmallIL --epoch 40" ...   (and SmallRL)
# One-time Node.js setup (login node):
#   module load conda && conda create -y -p $HOME/envs/node -c conda-forge nodejs=20
#   export PATH=$HOME/envs/node/bin:$PATH && cd $METAMON_REPO/server/pokemon-showdown && npm install
: ${WHO:?set WHO, see header}
export PATH=$HOME/envs/node/bin:$PATH
(cd $METAMON_REPO/server/pokemon-showdown && node pokemon-showdown start --no-security > $SCRATCH/showdown_$SLURM_JOB_ID.log 2>&1 &)
sleep 30
python heuristic_eval_v2.py $WHO --attn $ATTN --battles 300
