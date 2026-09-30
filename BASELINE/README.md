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

Defaults: two epochs, batch size 128, sequence length 384, context stride 128, float32 without AMP, `num_workers=0`, and fixed padding. Batch size and throughput count tokenized **windows**, not questions. Some SQuAD contexts are too long for the 384-token input. The code splits them into overlapping windows, and each window becomes a training example. One question can therefore produce several windows. Tokenization repeats each epoch.

## Run on FT3

From the repository root, with a CUDA-enabled PyTorch installation in the course virtual environment:

```bash
source "$STORE/envs/hpcToolsAI/bin/activate"
mkdir -p "$LUSTRE/bert_artifacts/logs"

# One-time download of data and model
python BASELINE/prepare.py \
  --data-dir "$LUSTRE/bert_artifacts/data" \
  --model-dir "$LUSTRE/bert_artifacts/model"

run_dir="$LUSTRE/bert_artifacts/logs/a100-baseline-$(date +%Y%m%d-%H%M%S)"
sbatch BASELINE/submit.slurm --output-dir "$run_dir"
```

W&B is on by default. Log in with `wandb login`, set `WANDB_MODE=offline`, or pass `--no-wandb`. A checkpoint is saved after each epoch by default; `--checkpoint-every 0` disables this. Resume with a new output directory and `--resume path/to/epoch-0001.pt --epochs 2`, where `--epochs` is the total target. 

## Profile on the A100

Run profiling separately from the training-time measurement:

```bash
profile_dir="$LUSTRE/bert_artifacts/logs/a100-profile-$(date +%Y%m%d-%H%M%S)"
sbatch BASELINE/submit.slurm --profile --output-dir "$profile_dir"
```

The profiler skips 2 updates, warms up for 2, records 5, then stops. Override these with `--profile-skip`, `--profile-warmup`, and `--profile-steps`. The profile run writes `summary.json`, `profile/trace.json`, and `profile/operators.txt` under the output directory. With W&B enabled, its PyTorch profiler handler saves a second trace in the run files. If running offline, sync the run before viewing it on W&B. If W&B's TensorBoard tab is unavailable, download `profile/trace.json` and open it in Chrome at `chrome://tracing`. `--no-wandb` keeps only the local files. The profile run does not finish an epoch or save a checkpoint.

`summary.json` reports PyTorch's partial FLOP estimate (matrix multiplication and 2D convolution), the estimate divided by profiled active-step wall time, GPU allocator peak allocated/reserved bytes, and peak process RSS since startup. `h2d_bytes` counts active-step batch tensor bytes; `h2d_host_seconds` times the host calls that move those tensors to the GPU. The trace records CUDA copy events. The FLOP rate includes profiler overhead and is not a hardware peak or a substitute for the unprofiled training time.

## A100 results

Training time: _to be measured_. Profiler trace and memory/FLOP findings: _to be added_.
