# Final phase (report due Thu Dec 3)

Adds the rest of the proposal's experiment list (scaling sweep 1/2/4/8 GPUs + ablations, Medium, offline RL,
clean held-out eval, heuristic win rate) on top of the midterm setup. Everyone: `git pull` on Perlmutter first.

| File | What it's for |
|---|---|
| `final_lib.sh` | job helpers: `run_scale`, nvidia-smi logging, checkpoint lookup (own `$CKPT_DIR`, else shared folder) |
| `heldout_eval_v2.py` | `--clean` (no battle in both splits), Medium/RL configs, context probe |
| `heuristic_eval_v2.py` | win rate vs the 6 paper heuristics for our runs or released models |
| `summarize.py` | results CSVs → report tables + figures (pandas + matplotlib; laptop is fine) |
| `jobs/10–41` | the final experiments (20 is optional now) |
| `train_scaling.py` | + `--find_unused false` for the DDP ablation (job 14) |
| `share_results.sh` | + rl1/med4 checkpoints, nvidia-smi logs, heuristic JSONs, `heldout_eval_v2_$USER.csv` |

Medium (`--model_gin_config medium_agent.gin`) and offline RL (`--train_gin_config exp_rl.gin`) are config-only.
**After every job you run: `bash share_results.sh`**, so eval jobs and `summarize.py` see everyone's runs.

## 2. Schedule (report due Thu Dec 3)
**Mon night: submit everything. Nothing below depends on anything else except 40b and two of the 41s.**
```bash
cd $HOME/metamon-perlmutter && source common.sh && S="sbatch -A $NERSC_PROJ"
# Vicky
$S jobs/30_rl_train_1gpu.sbatch                                   # 10.5 h, done by Tue morning
$S --export=ALL,WHO="--pretrained SmallIL --epoch 40" jobs/41_eval_heuristic.sbatch
$S --export=ALL,WHO="--run_name bc1_gen1ou --epoch 14" jobs/41_eval_heuristic.sbatch
# Benjamin (no profile step: 16/GPU fits easily; the run logs its own throughput CSV)
$S jobs/22_medium_train.sbatch                                    # 4 h on 4 GPUs
# Samir: apply the train_scaling.py patch first, then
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

## 3. Budget (A100-hours)
| Job | What | Owner | GPU-h |
|---|---|---|---|
| 10–13 ×3 | scaling 1/2/4/8 GPU, strong + weak | Samir | 12.1 |
| 14, 15 | ablations: find_unused off, TF32, loader workers | Samir | 2.2 |
| 40, 40b | held-out eval (clean split), refs, context probe | Samir | 2.7 |
| 22 | Medium BC, 4 GPUs × 4 h | Benjamin | 16.0 |
| 30 | Small offline RL, 1 GPU × 10.5 h | Vicky | 10.5 |
| 41 ×3 | heuristic win rate: SmallIL, bc1, rl1 | Vicky | 3.0 |
| **Total** | +40% retry buffer ≈ 65 | | **~47** |

Job 20 (Medium profile) is skipped. Medium's 4-GPU throughput comes from job 22's own CSV.

## 4. Decision rules
- **8-GPU log shows `NET/Socket`:** inter-node traffic is going over TCP. Don't submit reps 2–3 until the `NET/OFI` (libfabric/cxi) plugin loads. Usually that means `module load pytorch` wasn't the torch in the venv.
- **`noUnused` crashes** with "parameters that were not used in producing loss": that's the finding (amago needs the flag). Report it and keep the default.
- **`w16` ≥ 10% faster than base on 1 GPU:** training is data-loader bound. Say so in the report; the stall windows from the midterm were the loader.
- **RL held-out top-1 below BC:** expected, since RL is trained to deviate from human actions. Judge it by heuristic win rate (job 41).
- If 22 or 30 hits its time limit early, resubmit the same script and it resumes. Don't raise `-t` without updating the budget.

## 5. Gotchas
- Don't add `--grad_accum` to any throughput run. The CSV counts micro-batches, so seq/s would be inflated by the accum factor.
- `summarize.py` takes the **median** window per run, which is robust to stalls, and reports stall windows separately.
- nvidia-smi logs only the first node of multi-node jobs. Say so in the report.
- Copy `results/` and final checkpoints off `$SCRATCH` before the semester ends.
