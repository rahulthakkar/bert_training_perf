# DISTRIBUTED: multi-GPU BERT training

This deliverable trains [BERT-Base uncased](https://huggingface.co/google-bert/bert-base-uncased) on [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) using four NVIDIA A100-PCIE-40GB GPUs on CESGA FinisTerrae III. The SLURM job uses two nodes, two GPUs per node, and one training process per GPU.

The training loop is based on the BASELINE implementation in this repository. It adds PyTorch distributed initialization, a distributed sampler, global metric reduction, and DDP and FSDP model setup. The measured runs use BF16 mixed precision and `torch.compile`.

| File | Role |
| --- | --- |
| `prepare.py` | Downloads SQuAD 1.1 and saves the BERT backbone and tokenizer under `$LUSTRE/bert_artifacts`. The QA head is initialized at training time. |
| `squad_data.py` | Loads the questions, indexes overlapping context windows, and tokenizes windows when the DataLoader requests them. |
| `bert_train.py` | Trains with DDP or FSDP, aggregates timing and memory measurements, writes checkpoints, and optionally collects a PyTorch profile. |
| `run.sh` | Activates `$STORE/envs/hpcToolsAI`, sets the distributed rank variables, and supplies the shared artifact paths. |
| `submit.slurm` | Requests two nodes with two A100 GPUs each and launches four training processes with `srun`. |

The standard runs use two epochs, batch size 256 per GPU, sequence length 384, context stride 128, BF16, and the default `torch.compile` mode. The global batch size is 1024. The learning rate follows strict linear scaling from the single-GPU batch-256 value of `2e-4`, giving `8e-4` for four GPUs.

The DataLoader uses 16 workers per rank, prefetch factor 2, persistent workers, pinned memory, and nonblocking transfers. `DistributedSampler` gives each rank a different part of the dataset. Compiled runs drop incomplete per-rank batches to keep tensor shapes fixed. Batch sizes and throughput count tokenized windows rather than original questions.

Only rank 0 writes W&B metrics, result files, profiles, and checkpoints. Training metrics are reduced across all four ranks. The memory result is the largest value reported by any rank.

## Run on FT3

Prepare the shared data and model once from the repository root:

```bash
source "$STORE/envs/hpcToolsAI/bin/activate"
mkdir -p "$LUSTRE/bert_artifacts/logs"
python DISTRIBUTED/prepare.py \
  --data-dir "$LUSTRE/bert_artifacts/data" \
  --model-dir "$LUSTRE/bert_artifacts/model"
```

Submit the three batch-256 runs with:

```bash
STRATEGY=ddp BATCH_SIZE=256 \
  sbatch --time=00:10:00 DISTRIBUTED/submit.slurm

STRATEGY=fsdp FSDP_WRAP=model BATCH_SIZE=256 \
  sbatch --time=00:10:00 DISTRIBUTED/submit.slurm

STRATEGY=fsdp FSDP_WRAP=layers BATCH_SIZE=256 \
  sbatch --time=00:10:00 DISTRIBUTED/submit.slurm
```

All measured runs finished in less than 10 minutes, so `submit.slurm` requests `00:10:00` by default. The explicit option in these examples documents the intended limit and overrides the same value from the script. Output directories include the strategy, wrapping choice, per-GPU batch size, and SLURM job ID. W&B logging is enabled by default. Use `--no-wandb` after the SLURM script name when W&B is not configured:

```bash
STRATEGY=ddp BATCH_SIZE=256 \
  sbatch --time=00:10:00 DISTRIBUTED/submit.slurm --no-wandb
```

The learning rate is calculated as:

```text
learning_rate = 2e-4 * (4 * per_gpu_batch_size) / 256
```

Passing `--lr` overrides the calculated value.

## Profile on the A100s

Profiling is kept separate from the full training-time measurement:

```bash
STRATEGY=ddp BATCH_SIZE=256 \
  sbatch --time=00:10:00 DISTRIBUTED/submit.slurm --profile --no-wandb

STRATEGY=fsdp FSDP_WRAP=model BATCH_SIZE=256 \
  sbatch --time=00:10:00 DISTRIBUTED/submit.slurm --profile --no-wandb

STRATEGY=fsdp FSDP_WRAP=layers BATCH_SIZE=256 \
  sbatch --time=00:10:00 DISTRIBUTED/submit.slurm --profile --no-wandb
```

The default profile skips 2 optimizer steps, warms up for 2, records 5, and then stops every rank. Rank 0 writes `profile/trace.json` and `profile/operators.txt`. The trace contains rank 0 activity, while `summary.json` reports global throughput and the largest memory allocation across the ranks.

## Checkpoints

A checkpoint is saved after every epoch. DDP saves the unwrapped model state. FSDP gathers the full model and optimizer state on rank 0 and offloads it to CPU before writing. The checkpoint also contains scheduler state, epoch measurements, and the random-number-generator state for every rank.

Resume into a new output directory with:

```bash
STRATEGY=fsdp FSDP_WRAP=layers BATCH_SIZE=256 \
  sbatch --time=00:10:00 DISTRIBUTED/submit.slurm \
  --epochs 3 \
  --resume "$LUSTRE/bert_artifacts/logs/fsdp-layers-b256-run-JOBID/checkpoints/epoch-0002.pt"
```

The strategy, wrapping choice, process count, batch size, learning rate, precision, and compilation setting must match the checkpoint.

## A100 results

Training time includes batch loading, tokenization, forward and backward execution, gradient synchronization, and optimizer updates. It excludes model loading, dataset indexing, the initial loss check, and checkpoint writing.

### Baseline used for comparison

The single-GPU reference is `bf16-compile-b256-20260930-231310` from the BASELINE deliverable. This was the best completed baseline run with batch size 256. It used one A100, learning rate `2e-4`, BF16, and `torch.compile`.

The distributed tests keep the per-GPU batch at 256 and increase the global batch from 256 to 1024. They measure scaled-batch system throughput rather than strong scaling at a fixed global batch size. The baseline processed 172,032 windows, while each distributed run processed 176,128 because the distributed sampler and `drop_last` retained a different number of complete batches. Speedups are therefore calculated from window throughput rather than total time alone.

### Batch-256 comparison

| Run | GPUs | Per-GPU batch | Global batch | Learning rate | Epoch 1 | Epoch 2 | Total time | Global windows/s | Speedup | Peak allocation per GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BASELINE `bf16-compile-b256-20260930-231310` | 1 | 256 | 256 | `2e-4` | 181.37 s | 172.07 s | 353.44 s | 486.74 | 1.00x | 34.74 GiB |
| DDP `ddp-b256-run-11158182` | 4 | 256 | 1024 | `8e-4` | 89.17 s | 47.46 s | 136.63 s | 1,289.07 | 2.65x | 35.72 GiB |
| FSDP whole model `fsdp-model-b256-run-11159033` | 4 | 256 | 1024 | `8e-4` | 72.18 s | 46.59 s | 118.77 s | 1,482.99 | 3.05x | 33.71 GiB |
| FSDP BERT layers `fsdp-layers-b256-run-11159142` | 4 | 256 | 1024 | `8e-4` | 50.85 s | 47.56 s | 98.41 s | 1,789.79 | 3.68x | 34.83 GiB |

FSDP with layer wrapping had the shortest measured time and the highest overall throughput. It was 3.68 times faster than the single-GPU batch-256 baseline and 1.39 times faster than DDP by total window throughput.

The first epoch includes lazy compilation on the first training step. Steady-state performance was much closer across the distributed methods:

| Run | Epoch 2 time | Epoch 2 windows/s | First step in epoch 2 |
| --- | ---: | ---: | ---: |
| BASELINE | 172.07 s | 499.89 | 0.81 s |
| DDP | 47.46 s | 1,855.37 | 0.84 s |
| FSDP whole model | 46.59 s | 1,890.36 | 0.85 s |
| FSDP BERT layers | 47.56 s | 1,851.66 | 0.84 s |

The similar second-epoch results show that much of the total-time advantage for layer wrapping came from its shorter compilation startup.

### Batch-288 attempts

Batch size 288 was not kept for the final comparison because the unsuccessful attempts ended with CUDA out-of-memory errors. Batch size of 256 was therefore the best measured setting for all three distributed methods.
