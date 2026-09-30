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

Defaults: two epochs, batch size 128, sequence length 384, context stride 128, float32 without AMP, and fixed padding. The current data loader uses 16 workers, prefetch factor 2, persistent workers, pinned memory, nonblocking GPU transfers, and `drop_last=False`. Use `--num-workers 0 --no-pin-memory --no-non-blocking` to restore the earlier loader settings. Batch size and throughput count tokenized **windows**, not questions. Some SQuAD contexts are too long for the 384-token input. The code splits them into overlapping windows, and each window becomes a training example. One question can therefore produce several windows. Tokenization repeats each epoch.

## Run on FT3

From the repository root, with a CUDA-enabled PyTorch installation in the course virtual environment:

```bash
source "$STORE/envs/hpcToolsAI/bin/activate"
mkdir -p "$LUSTRE/bert_artifacts/logs"

# One-time download of data and model
python BASELINE/prepare.py \
  --data-dir "$LUSTRE/bert_artifacts/data" \
  --model-dir "$LUSTRE/bert_artifacts/model"

run_dir="$LUSTRE/bert_artifacts/logs/data-loading-$(date +%Y%m%d-%H%M%S)"
sbatch --time=01:30:00 BASELINE/submit.slurm --output-dir "$run_dir"
```

W&B is on by default. Log in with `wandb login`, set `WANDB_MODE=offline`, or pass `--no-wandb`. A checkpoint is saved after each epoch by default; `--checkpoint-every 0` disables this. Resume with a new output directory and `--resume path/to/epoch-0001.pt --epochs 2`, where `--epochs` is the total target. 

## Profile on the A100

Run profiling separately from the training-time measurement:

```bash
profile_dir="$LUSTRE/bert_artifacts/logs/data-loading-profile-$(date +%Y%m%d-%H%M%S)"
sbatch BASELINE/submit.slurm --profile --output-dir "$profile_dir"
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

The next A100 run combines the loader settings listed above. Its timing and memory results will be added here after measurement. The dataset shards questions across workers; progress counts questions in batches received by the training loop. The last partial batch from each worker is kept. The profile's process RSS measures the trainer only, not its workers.

## Current bottleneck and possible solution

| Trace finding | Possible change | Check |
| --- | --- | --- |
| Matrix multiplications (`aten::mm` and `aten::addmm`) account for about 84% of recorded GPU time. | Test BF16 mixed precision later. | Compare unprofiled window throughput and peak GPU memory at batch size 128. |
| Most `batch_to_device` host time is `cudaStreamSynchronize`, waiting for GPU work; actual copies are short. | The data-loading variant uses pinned batches and nonblocking transfers. | Compare window throughput and a short trace; a shorter host call alone does not prove faster training. |
| Batch fetching took 0.56 s of the 8.75 s active profile. | The data-loading variant uses 16 persistent workers, with 2 prefetched batches per worker. | Compare full-run window throughput and W&B host-memory readings. |
