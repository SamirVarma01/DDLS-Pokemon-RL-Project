# Metamon x Perlmutter

Small-scale reproduction of Metamon (Grigsby et al. 2025): behavior cloning and offline RL on Gen 1 OU human
replays, plus multi-GPU (1 → 8 A100) DDP scaling on NERSC Perlmutter. Nothing here edits metamon/amago;
`train_scaling.py` wraps `metamon.rl.train`.

**Final report due Thu Dec 3.** Everyone: `git pull` on Perlmutter before submitting anything.

| File | What it's for |
|---|---|
| `train_scaling.py` | training wrapper: train/test split, throughput CSV, `--attn`, `--tf32`, `--find_unused false` |
| `final_lib.sh` | job helpers: `run_scale`, nvidia-smi logging, checkpoint lookup (own `$CKPT_DIR`, else shared folder) |
| `heldout_eval_v2.py` | held-out top-1/top-2/NLL: `--clean` (no battle in both splits), Medium/RL configs, context probe |
| `heuristic_eval_v2.py` | win rate vs the 6 paper heuristics for our runs or released models |
| `summarize.py` | results CSVs → report tables + figures (pandas + matplotlib; laptop is fine) |
| `share_results.sh` | copy your checkpoints + results to the team's shared folder |
| `jobs/00–06` | midterm (done) · `jobs/10–41` final experiments (20 is optional now) |

Medium (`--model_gin_config medium_agent.gin`) and offline RL (`--train_gin_config exp_rl.gin`) are config-only.
**After every job you run: `bash share_results.sh`**, so eval jobs and `summarize.py` see everyone's runs.

## 1. Schedule
**Mon night: submit everything. Nothing below depends on anything else except 40b and two of the 41s.**
```bash
cd $HOME/metamon-perlmutter && source common.sh && S="sbatch -A $NERSC_PROJ"
# Vicky
$S jobs/30_rl_train_1gpu.sbatch                                   # 10.5 h, done by Tue morning
$S --export=ALL,WHO="--pretrained SmallIL --epoch 40" jobs/41_eval_heuristic.sbatch
$S --export=ALL,WHO="--run_name bc1_gen1ou --epoch 14" jobs/41_eval_heuristic.sbatch
# Benjamin (no profile step: 16/GPU fits easily; the run logs its own throughput CSV)
$S jobs/22_medium_train.sbatch                                    # 4 h on 4 GPUs
# Samir
for R in 1 2 3; do for J in 10_scale_1gpu 11_scale_2gpu 12_scale_4gpu 13_scale_8gpu; do
  $S --export=ALL,REP=$R jobs/$J.sbatch; done; done
$S jobs/14_ablate_4gpu.sbatch; $S jobs/15_ablate_1gpu.sbatch
$S jobs/40_eval_heldout.sbatch                                    # refs + bc1/bc4 + context probe
```
**Tue:** check `sqs` and logs each morning and evening. Resubmit anything that failed. Run `summarize.py` on the scaling CSVs and start writing setup + scaling.
If 22 hasn't started by Tue noon, `scancel` it and drop Medium. It was a stretch goal in the proposal.

**Wed by noon:** freeze experiments.
```bash
$S jobs/40b_eval_heldout_new.sbatch                               # rl1 + med4, whatever checkpoints exist
$S --export=ALL,WHO="--run_name rl1_gen1ou --train_gin exp_rl.gin --epoch <last>" jobs/41_eval_heuristic.sbatch
```
**Wed–Thu:** everyone runs `bash share_results.sh` one last time, then one person runs:
```bash
source common.sh && python summarize.py --results $SHARED_DIR/results --out report_figs
```
(`SHARED_DIR` defaults to `/global/cfs/cdirs/m4431/metamon-perlmutter`.) Write, submit.

## 2. Budget (A100-hours; shared QOS bills only the GPUs you take, debug/regular bill the whole node = 4 GPUs)
| Job | What | Owner | GPU-h |
|---|---|---|---|
| 10–13 ×3 | scaling 1/2/4/8 GPU, strong + weak | Samir | 12.1 |
| 14, 15 | ablations: find_unused off, TF32, loader workers | Samir | 2.2 |
| 40, 40b | held-out eval (clean split), refs, context probe | Samir | 2.7 |
| 22 | Medium BC, 4 GPUs × 4 h | Benjamin | 16.0 |
| 30 | Small offline RL, 1 GPU × 10.5 h | Vicky | 10.5 |
| 41 ×3 | heuristic win rate: SmallIL, bc1, rl1 | Vicky | 3.0 |
| **Total** | +40% retry buffer ≈ 65 | | **~47** |

Midterm used ~16.5. Job 20 (Medium profile) is skipped; Medium's 4-GPU throughput comes from job 22's own CSV.
Check spend: `sacct -X -u $USER -S 2026-10-01 -o JobID,JobName,QOS,NNodes,AllocTRES%40,Elapsed` or Iris.

## 3. Decision rules
- **8-GPU log shows `NET/Socket`:** inter-node traffic is going over TCP. Don't submit reps 2–3 until the `NET/OFI` (libfabric/cxi) plugin loads. Usually that means `module load pytorch` wasn't the torch in the venv.
- **`noUnused` crashes** with "parameters that were not used in producing loss": that's the finding (amago needs the flag). Report it and keep the default.
- **`w16` ≥ 10% faster than base on 1 GPU:** training is data-loader bound. Say so in the report; the stall windows from the midterm were the loader.
- **RL held-out top-1 below BC:** expected, since RL is trained to deviate from human actions. Judge it by heuristic win rate (job 41).
- If 22 or 30 hits its time limit early, resubmit the same script and it resumes. Don't raise `-t` without updating the budget.

## 4. Outputs
- `results/throughput_<run>.csv`: steps/s, seqs/s, peak memory per 100 steps (rank 0); `results/smi_<run>.csv`: GPU utilization
- `results/heldout_eval_v2.csv`: top-1 / top-2 / NLL on the gen1ou test split (10%, seed 42)
- `results/heuristic_<model>_ep<N>_gen1ou.json`: win rates vs the 6 heuristics
- wandb (`--log` runs): train loss vs step for 02, 03, 22, 30
- `$CKPT_DIR/<run>/ckpts/policy_weights/policy_epoch_N.pt` (1 epoch = 5k steps)

## 5. Gotchas
- `--eval_gens` with no values (in `COMMON_ARGS`) disables in-training Showdown evals. Without it, training tries to battle on a server that isn't running.
- Keep `ATTN` (flash vs vanilla), dataloader workers, and global batch fixed across all scaling comparisons.
- Don't add `--grad_accum` to any throughput run. The CSV counts micro-batches, so seq/s would be inflated by the accum factor.
- `summarize.py` takes the **median** window per run, which is robust to stalls, and reports stall windows separately.
- nvidia-smi logs only the first node of multi-node jobs. Say so in the report.
- `$SCRATCH` purges files untouched for 8 weeks. Copy `results/` and final checkpoints you care about to `$CFS` or `$HOME`.

## Appendix A: one-time setup (login node, no GPU charge)
```bash
git clone https://github.com/SamirVarma01/DDLS-Pokemon-RL-Project.git $HOME/metamon-perlmutter && cd $HOME/metamon-perlmutter
vim common.sh                      # set NERSC_PROJ (GPU account from Iris, e.g. m4431_g) and paths
bash setup_login_node.sh           # venv on top of NERSC torch, metamon install, gen1ou data
wandb login                        # training jobs run with --log
```
Heuristic evals (06, 41) also need Node.js + Showdown once; the commands are in the header of `jobs/41_eval_heuristic.sbatch`.
If `sbatch` rejects the account, use the GPU account name Iris shows.

## Appendix B: midterm jobs (done)
| Job | What | Owner | Result |
|---|---|---|---|
| 00 | 1-GPU profile + SmallIL reference | Samir | batch 64 fits (27/40 GB); SmallIL 61.2% top-1 |
| 01 | 4-GPU DDP profile | Samir | 3.2× strong, 3.5× weak |
| 02 | 1-GPU BC baseline, 10 h (`bc1_gen1ou`) | Vicky | 14 epochs / 70k steps; 60.6% top-1 |
| 03 | 4-GPU BC, 75 min (`bc4_gen1ou`) | Benjamin | 60.9% top-1 |
| 05 | held-out eval (v1, leaky split) | Benjamin | superseded by job 40 |
| 04, 06 | 8-GPU smoke, heuristic eval | — | not run; replaced by 13 and 41 |

Team charts from midterm results: `RESULTS_DIR=$SHARED_DIR/results python plot_results.py`.
