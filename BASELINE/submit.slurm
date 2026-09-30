#!/bin/bash
# Adapted from: https://github.com/diegoandradecanosa/CFR24/blob/main/pytorch_dist/DDP/001/ddpsrunSBATCH.sh
# GPU resources: https://cesga-docs.gitlab.io/ft3-user-guide/gpu_nodes.html
#SBATCH --job-name=bert-baseline
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/lustre/scratch/nlsas/home/ulc/cursos/curso345/bert_artifacts/logs/slurm-%j.out

set -euo pipefail
# Submit from the repository root: sbatch BASELINE/submit.slurm
cd "$SLURM_SUBMIT_DIR"
srun bash BASELINE/run.sh "$@"
