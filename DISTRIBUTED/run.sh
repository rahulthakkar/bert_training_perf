#!/bin/bash
# Adapted from: https://github.com/diegoandradecanosa/CFR24/blob/main/pytorch_dist/DDP/001/mnist_classify_ddp.sh
set -euo pipefail
distributed_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$STORE/envs/hpcToolsAI/bin/activate"
artifacts="$LUSTRE/bert_artifacts"
run_id="${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"

if [[ -n "${SLURM_PROCID:-}" ]]; then
    export RANK="$SLURM_PROCID"
    export WORLD_SIZE="$SLURM_NTASKS"
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]] && \
       [[ "$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")" -eq 1 ]]; then
        export LOCAL_RANK=0
    else
        export LOCAL_RANK="$SLURM_LOCALID"
    fi
fi

: "${RANK:=0}"
: "${LOCAL_RANK:=0}"
: "${WORLD_SIZE:=1}"
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK}}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${SLURM_CPUS_PER_TASK}}"
fi
export TOKENIZERS_PARALLELISM=false

strategy="${STRATEGY:-ddp}"
fsdp_wrap="${FSDP_WRAP:-layers}"
batch_size="${BATCH_SIZE:-256}"
variant="$strategy"
if [[ "$strategy" == "fsdp" ]]; then
    variant="${strategy}-${fsdp_wrap}"
fi

exec python -u "$distributed_dir/bert_train.py" \
    --data "$artifacts/data/train-v1.1.json" \
    --model "$artifacts/model" \
    --output-dir "$artifacts/logs/${variant}-b${batch_size}-run-${run_id}" \
    --strategy "$strategy" \
    --fsdp-wrap "$fsdp_wrap" \
    --batch-size "$batch_size" \
    --expected-world-size 4 \
    --bf16 \
    --compile \
    "$@"
