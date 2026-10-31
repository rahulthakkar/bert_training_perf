#!/bin/bash
# Adapted from: https://github.com/diegoandradecanosa/CFR24/blob/main/pytorch_dist/DDP/001/ddpsrunSBATCH.sh
# GPU resources: https://cesga-docs.gitlab.io/ft3-user-guide/gpu_nodes.html
#SBATCH --job-name=bert-distributed
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:2
#SBATCH --time=00:10:00
#SBATCH --output=/mnt/lustre/scratch/nlsas/home/ulc/cursos/curso345/bert_artifacts/logs/slurm-%j.out

set -euo pipefail
# Submit from the repository root.
cd "$SLURM_SUBMIT_DIR"
mapfile -t allocated_nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR="${MASTER_ADDR:-${allocated_nodes[0]}}"
export MASTER_PORT="${MASTER_PORT:-$((10000 + SLURM_JOB_ID % 50000))}"
export WORLD_SIZE="$SLURM_NTASKS"
export NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

srun --kill-on-bad-exit=1 --cpu-bind=cores bash DISTRIBUTED/run.sh "$@"
