# BASELINE: single-GPU BERT training

This deliverable trains [BERT-Base uncased](https://huggingface.co/google-bert/bert-base-uncased) on [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) using one A100 40 GB GPU on CESGA FinisTerrae III. It measures training performance over a few epochs.

The loop adapts the course's [CFR24 MNIST DDP training script](https://github.com/diegoandradecanosa/CFR24/blob/main/pytorch_dist/DDP/001/mnist_classify_ddp.py). It keeps the PyTorch forward, loss, backward, optimizer, and epoch scheduler steps, and removes DDP setup and MNIST-specific code. Hugging Face supplies the PyTorch BERT model and tokenizer; the training loop uses plain PyTorch. The optimizer is AdamW.

| File | Role |
| --- | --- |
| `prepare.py` | Downloads SQuAD 1.1 and saves the BERT backbone and tokenizer under `$LUSTRE/bert_artifacts`. The QA head is initialized at training time. |
| `squad_data.py` | Loads raw questions into memory, tokenizes on demand, creates overlapping context windows, and maps answers to token positions. |
| `bert_train.py` | Trains on one GPU, measures time and memory, logs loss and throughput, saves resumable checkpoints, and optionally profiles a short run. |
| `run.sh` | Activates the environment at `$STORE/envs/hpcToolsAI` and passes artifact paths to the trainer. Adapted based on the course repo [launcher](https://github.com/diegoandradecanosa/CFR24/blob/main/pytorch_dist/DDP/001/mnist_classify_ddp.sh). |
| `submit.slurm` | Requests one A100 and launches the job. Again adapted based on the course repo [SLURM script](https://github.com/diegoandradecanosa/CFR24/blob/main/pytorch_dist/DDP/001/ddpsrunSBATCH.sh). |

Defaults: two epochs, batch size 128, sequence length 384, context stride 128, float32, eager execution, and fixed padding. The data loader uses 16 workers, prefetch factor 2, persistent workers, pinned memory, and nonblocking GPU transfers. Use `--num-workers 0 --no-pin-memory --no-non-blocking` to restore the simplest loader settings. The combined `--bf16 --compile` variant uses BF16 autocast and PyTorch's default compile mode. Compilation sets `drop_last=True` to keep batch shapes fixed; otherwise the last partial batches are kept. Batch size and throughput count tokenized **windows**, not questions. Some SQuAD contexts are too long for the 384-token input. The code splits them into overlapping windows, and each window becomes a training example. One question can therefore produce several windows. Tokenization repeats each epoch.

## Run on FT3

From the repository root, with a CUDA-enabled PyTorch installation in the course virtual environment:

```bash
source "$STORE/envs/hpcToolsAI/bin/activate"
mkdir -p "$LUSTRE/bert_artifacts/logs"

# One-time download of data and model
python BASELINE/prepare.py \
  --data-dir "$LUSTRE/bert_artifacts/data" \
  --model-dir "$LUSTRE/bert_artifacts/model"

run_dir="$LUSTRE/bert_artifacts/logs/bf16-compile-$(date +%Y%m%d-%H%M%S)"
sbatch --time=01:30:00 BASELINE/submit.slurm --bf16 --compile --output-dir "$run_dir"
```

W&B is on by default. Log in with `wandb login`, set `WANDB_MODE=offline`, or pass `--no-wandb`. A checkpoint is saved after each epoch by default; `--checkpoint-every 0` disables this. Resume with a new output directory and `--resume path/to/epoch-0001.pt --epochs 2`, where `--epochs` is the total target. 

## Profile on the A100

Run profiling separately from the training-time measurement:

```bash
profile_dir="$LUSTRE/bert_artifacts/logs/bf16-compile-profile-$(date +%Y%m%d-%H%M%S)"
sbatch BASELINE/submit.slurm --bf16 --compile --profile --output-dir "$profile_dir"
```

The profiler skips 2 updates, warms up for 2, records 5, then stops. Override these with `--profile-skip`, `--profile-warmup`, and `--profile-steps`. The profile run writes `summary.json`, `profile/trace.json`, and `profile/operators.txt` under the output directory. With W&B enabled, its PyTorch profiler handler saves a second trace in the run files. If running offline, sync the run before viewing it on W&B. If W&B's TensorBoard tab is unavailable, download `profile/trace.json` and open it in Chrome at `chrome://tracing`. `--no-wandb` keeps only the local files. The profile run does not finish an epoch or save a checkpoint.

## A100 results

### Simplest baseline

The completed run `simplest-baseline-20260930-190945` used one NVIDIA A100-PCIE-40GB, batch size 128, float32, fixed length 384, and `num_workers=0`. Training time includes batch loading and tokenization, but excludes setup, the initial loss check, and checkpoint saving.

| Run | Training time | Windows | Window throughput | Optimizer steps |
| --- | ---: | ---: | ---: | ---: |
| Epoch 1 | 1,222.35 s | 88,524 | 72.42 windows/s | 692 |
| Epoch 2 | 1,223.14 s | 88,524 | 72.37 windows/s | 692 |
| Total | 2,445.48 s (40 min 45 s) | 177,048 | 72.40 windows/s | 1,384 |

The separate run `simplest-baseline-profile-20260930-205021` skipped 2 steps, warmed up for 2, and profiled 5 steps (640 windows).

| Metric | Value |
| --- | ---: |
| Peak GPU memory allocated | 30.15 GiB |
| Peak GPU memory reserved | 30.30 GiB |
| Peak process RSS (profile run) | 1.75 GiB |
| Profiled active time | 8.75 s |
| Estimated supported FLOPs* | 125.25 trillion |
| Estimated average FLOP rate* | 14.32 TFLOP/s |
| Batch fetching, 5 profiled steps | 0.56 s |
| `batch_to_device` host time, 5 profiled steps | 6.27 s |
| GPU host-to-device copy time, 5 profiled steps | 0.28 ms |

\* PyTorch estimates FLOPs for supported operators, mainly matrix multiplication here. The rate uses profiled wall time, so it is not peak hardware performance.

### Data-loading variant

The completed run `updated-data-loading-20260930-213115` used 16 persistent workers, prefetch factor 2, pinned memory, and nonblocking transfers. Batch size, precision, sequence length, and model were unchanged; `drop_last=False` kept all windows.

| Run | Training time | Windows | Window throughput | Optimizer steps |
| --- | ---: | ---: | ---: | ---: |
| Epoch 1 | 1,233.69 s | 88,524 | 71.76 windows/s | 704 |
| Epoch 2 | 1,234.09 s | 88,524 | 71.73 windows/s | 704 |
| Total | 2,467.78 s (41 min 8 s) | 177,048 | 71.74 windows/s | 1,408 |

The separate run `updated-data-loading-profile-20260930-214603` skipped 2 steps, warmed up for 2, and profiled 5 steps (640 windows).

| Metric | Value |
| --- | ---: |
| Peak GPU memory allocated | 30.15 GiB |
| Peak GPU memory reserved | 30.30 GiB |
| Peak trainer process RSS (profile run) | 1.71 GiB |
| Profiled active time | 8.63 s |
| Estimated supported FLOPs* | 125.25 trillion |
| Estimated average FLOP rate* | 14.51 TFLOP/s |
| Batch fetching, 5 profiled steps | 0.38 ms |
| `batch_to_device` host time, 5 profiled steps | 1.02 ms |
| GPU host-to-device copy time, 5 profiled steps | 0.29 ms |

\* PyTorch estimates FLOPs for supported operators, mainly matrix multiplication here. The rate uses profiled wall time, so it is not peak hardware performance. Process RSS excludes DataLoader workers.

The full run was 0.9% slower than the simplest baseline despite the shorter host transfer call. Worker sharding produced more partial batches (704 rather than 692 updates per epoch) for the same 88,524 windows, so both windows and steps matter when comparing these runs.

### BF16 and compilation

The next run combines BF16 autocast and `torch.compile` in its default mode. We avoided `max-autotune` to limit compilation startup time. The first compiled step and the rest of each epoch are timed separately, while the full epoch time still includes compilation. Results will be added after the A100 run.

## Current bottleneck and possible solution

| Trace finding | Possible change | Check |
| --- | --- | --- |
| Matrix multiplications (`aten::mm` and `aten::addmm`) account for about 84% of recorded GPU time in the updated loader profile. | Try BF16 autocast and default `torch.compile` together. | Compare full-run window throughput, first-step cost, and peak GPU memory. |
| Pinned, nonblocking transfers reduced measured `batch_to_device` host time from 6.27 s to 1.02 ms over five profiled steps; full-run throughput fell by 0.9%. | Keep the loader settings for the next run, but do not assume transfer time limits throughput. | Recheck the trace after BF16 and compilation change GPU work. |
