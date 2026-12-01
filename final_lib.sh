# Source AFTER common.sh in every final-phase job.
# Run names encode the config so summarize.py can parse them:
#   scale_<variant>_g<NGPUS>_b<PER_GPU_BATCH>_r<REP>_<JOBID>
export REP=${REP:-1}
export SCALE_ARGS="$COMMON_ARGS --attn $ATTN --dloader_workers 8 --epochs 1 --max_steps 1550 --tput_warmup 50 --tput_window 100"
# 1550 steps = 50 warmup + 15 timed windows of 100 steps. Don't use --grad_accum here:
# the throughput CSV counts micro-batches, so seq/s would be overstated by the accum factor.

smi_start() {  # $1 = run name; samples every 2 s on THIS node
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used \
    --format=csv,noheader,nounits -l 2 > "$RESULTS_DIR/smi_$1.csv" &
  SMI_PID=$!
}
smi_stop() { kill $SMI_PID 2>/dev/null; wait $SMI_PID 2>/dev/null; }

# run_scale NGPUS VARIANT PER_GPU_BATCH [extra train_scaling.py args...]
run_scale() {
  local n=$1 variant=$2 b=$3; shift 3
  local name="scale_${variant}_g${n}_b${b}_r${REP}_${SLURM_JOB_ID}"
  smi_start "$name"
  if [ "$n" -eq 1 ]; then
    python train_scaling.py --run_name "$name" $SCALE_ARGS --batch_size_per_gpu $b "$@"
  elif [ "$n" -le 4 ]; then
    python -m torch.distributed.run --standalone --nproc_per_node=$n \
      train_scaling.py --run_name "$name" $SCALE_ARGS --batch_size_per_gpu $b "$@"
  else
    local master=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n1)
    srun -N $SLURM_NNODES --ntasks-per-node=1 python -m torch.distributed.run \
      --nnodes=$SLURM_NNODES --nproc_per_node=4 --rdzv_backend=c10d \
      --rdzv_endpoint=$master:29500 --rdzv_id=$SLURM_JOB_ID \
      train_scaling.py --run_name "$name" $SCALE_ARGS --batch_size_per_gpu $b "$@"
  fi
  local rc=$?
  smi_stop
  [ $rc -ne 0 ] && echo "!! $name exited $rc"
  return 0
}

export SHARED_DIR=${SHARED_DIR:-/global/cfs/cdirs/${NERSC_PROJ%_g}/metamon-perlmutter}
ckpt_root() {  # $1 = run name -> own $CKPT_DIR if it has the run, else the shared folder (share_results.sh)
  if [ -d $CKPT_DIR/$1/ckpts/policy_weights ]; then echo $CKPT_DIR; else echo $SHARED_DIR/ckpts; fi
}
last_epoch() {  # $1 = run name -> newest saved epoch, or empty
  ls $(ckpt_root $1)/$1/ckpts/policy_weights 2>/dev/null | sed -E 's/policy_epoch_([0-9]+)\.pt/\1/' | sort -n | tail -1
}
all_epochs() {
  ls $(ckpt_root $1)/$1/ckpts/policy_weights 2>/dev/null | sed -E 's/policy_epoch_([0-9]+)\.pt/\1/' | sort -n | tr '\n' ' '
}
