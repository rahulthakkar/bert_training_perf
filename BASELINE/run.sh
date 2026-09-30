#!/bin/bash
# Adapted from: https://github.com/diegoandradecanosa/CFR24/blob/main/pytorch_dist/DDP/001/mnist_classify_ddp.sh
set -euo pipefail
baseline_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$STORE/envs/hpcToolsAI/bin/activate"
artifacts="$LUSTRE/bert_artifacts"
run_id="${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK}}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${SLURM_CPUS_PER_TASK}}"
fi
exec python -u "$baseline_dir/bert_train.py" \
    --data "$artifacts/data/train-v1.1.json" \
    --model "$artifacts/model" \
    --output-dir "$artifacts/logs/run-$run_id" "$@"
