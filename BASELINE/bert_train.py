"""Single-GPU adaptation of the course MNIST loop for BERT question answering.

Source: https://github.com/diegoandradecanosa/CFR24/blob/main/pytorch_dist/DDP/001/mnist_classify_ddp.py
"""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import resource
import shutil
import time

import torch
import torch.optim as optim
from torch.profiler import ProfilerActivity, profile, record_function, schedule
from torch.optim.lr_scheduler import StepLR
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from squad_data import SquadWindows, read_squad


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def checkpoint_config(args, device):
    return {
        "model": args.model,
        "data": str(args.data.resolve()),
        "batch_size": args.batch_size,
        "lr": args.lr,
        "gamma": args.gamma,
        "max_length": args.max_length,
        "stride": args.stride,
        "seed": args.seed,
        "max_examples": args.max_examples,
        "max_steps": args.max_steps,
        "dry_run": args.dry_run,
        "device_type": device.type,
    }


def save_checkpoint(path, args, device, model, optimizer, scheduler, epoch, global_step, epochs):
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "version": 1,
        "config": checkpoint_config(args, device),
        "epoch": epoch,
        "global_step": global_step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "epochs": epochs,
    }
    temporary_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)
    print("Checkpoint saved in " + str(path), flush=True)


def load_checkpoint(path, args, device, model, optimizer, scheduler):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != 1:
        raise ValueError("Unsupported checkpoint version")
    current_config = checkpoint_config(args, device)
    for name, value in current_config.items():
        if checkpoint["config"].get(name) != value:
            raise ValueError("Checkpoint setting differs: " + name)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    epoch = checkpoint["epoch"]
    epochs = checkpoint["epochs"]
    if len(epochs) != epoch or sum(row["optimizer_steps"] for row in epochs) != checkpoint["global_step"]:
        raise ValueError("Checkpoint epoch history is inconsistent")
    print("Resumed after epoch {} from {}".format(epoch, path), flush=True)
    return epoch + 1, checkpoint["global_step"], epochs, checkpoint["cpu_rng_state"], checkpoint["cuda_rng_state"]


def log_initial_loss(model, device, train_loader, epoch, global_step, wandb_run=None,
                     non_blocking=False, bf16=False):
    model.train()
    train_loader.dataset.epoch = epoch
    synchronize(device)
    start = time.perf_counter()
    cuda_devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        batch = next(iter(train_loader), None)
        if batch is None:
            raise RuntimeError("No training windows were available for the initial loss")
        batch.pop("_question_start")
        batch = {name: value.to(device, non_blocking=non_blocking)
                 for name, value in batch.items()}
        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = model(**batch).loss.item()
    seconds = time.perf_counter() - start
    if not math.isfinite(loss):
        raise RuntimeError("Non-finite initial loss")
    windows = batch["input_ids"].shape[0]
    print("Initial loss before epoch {} [step {}, {} windows]: {:.6f} ({:.2f}s)".format(
        epoch, global_step, windows, loss, seconds), flush=True)
    if wandb_run is not None:
        wandb_run.log({
            "global_step": global_step,
            "train/epoch": epoch,
            "train/loss": loss,
            "train/initial_loss": loss,
            "train/initial_loss_seconds": seconds,
            "train/initial_batch_windows": windows,
            "train/windows_processed": 0,
        })
    return {"initial_loss": loss, "initial_loss_seconds": seconds,
            "initial_loss_epoch": epoch, "initial_loss_global_step": global_step,
            "initial_loss_batch_windows": windows}


def train(args, model, device, train_loader, optimizer, epoch, wandb_run=None, global_step=0,
          profiler=None, profile_stats=None):
    model.train()
    train_loader.dataset.epoch = epoch
    processed = 0
    questions_seen = 0
    steps = 0
    first_step_seconds = None
    first_step_windows = None
    total_loss = torch.zeros((), device=device)
    interval_loss = torch.zeros((), device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print("Train Epoch: {} [step 0; 0.0% complete]".format(epoch), flush=True)
    synchronize(device)
    start = time.perf_counter()
    last_print_time = start
    last_log_time = start
    last_log_windows = 0
    last_log_step = 0
    last_print_step = 0
    active_start_step = args.profile_skip + args.profile_warmup if profiler is not None else None
    profile_total_steps = active_start_step + args.profile_steps if profiler is not None else None
    non_blocking = args.non_blocking and device.type == "cuda"

    def log_interval():
        nonlocal last_log_time, last_log_windows, last_log_step
        synchronize(device)
        now = time.perf_counter()
        interval_seconds = now - last_log_time
        interval_windows = processed - last_log_windows
        interval_mean_loss = interval_loss.item() / interval_windows
        if not math.isfinite(interval_mean_loss):
            raise RuntimeError("Non-finite interval loss")
        metrics = {
            "global_step": global_step + steps,
            "train/epoch": epoch,
            "train/loss": interval_mean_loss,
            "train/windows_processed": processed,
            "train/interval_windows": interval_windows,
            "train/interval_seconds": interval_seconds,
            "train/interval_windows_per_second": interval_windows / interval_seconds,
            "train/learning_rate": optimizer.param_groups[0]["lr"],
        }
        print("Train Epoch: {} [step {}] Loss: {:.6f}; {} windows in {:.2f}s ({:.1f} windows/s); LR: {:.2e}".format(
            epoch, steps, interval_mean_loss, interval_windows, interval_seconds,
            interval_windows / interval_seconds, optimizer.param_groups[0]["lr"]), flush=True)
        if wandb_run is not None:
            wandb_run.log(metrics)
        interval_loss.zero_()
        last_log_time = time.perf_counter()
        last_log_windows = processed
        last_log_step = steps

    # Fetching batches, tokenization, transfers, and progress updates are timed.
    for batch_idx, batch in enumerate(train_loader):
        questions_seen += int(batch.pop("_question_start").sum().item())
        active_step = profiler is not None and steps >= active_start_step
        if profiler is not None:
            if active_step and device.type == "cuda":
                profile_stats["h2d_bytes"] += sum(value.numel() * value.element_size()
                                                   for value in batch.values())
                transfer_start = time.perf_counter()
            with record_function("batch_to_device"):
                batch = {name: value.to(device, non_blocking=non_blocking)
                         for name, value in batch.items()}
            if active_step and device.type == "cuda":
                profile_stats["h2d_host_seconds"] += time.perf_counter() - transfer_start
        else:
            batch = {name: value.to(device, non_blocking=non_blocking)
                     for name, value in batch.items()}
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.bf16):
            output = model(**batch)
            loss = output.loss
        loss.backward()
        optimizer.step()
        count = batch["input_ids"].shape[0]
        processed += count
        steps += 1
        weighted_loss = loss.detach() * count
        total_loss += weighted_loss
        interval_loss += weighted_loss
        if args.compile and steps == 1:
            synchronize(device)
            first_step_seconds = time.perf_counter() - start
            first_step_windows = processed
        profile_milestone = profiler is not None and steps in (
            args.profile_skip, active_start_step, profile_total_steps)
        if steps % args.progress_interval == 0 or profile_milestone:
            now = time.perf_counter()
            if profiler is not None:
                target_steps = profile_total_steps
                approximate = False
            elif args.dry_run:
                target_steps = 1
                approximate = False
            elif args.max_steps is not None:
                target_steps = args.max_steps
                approximate = False
            else:
                target_steps = max(steps, round(len(train_loader.dataset.examples) * steps
                                                / max(1, questions_seen)))
                approximate = True
            marker = "~" if approximate else ""
            print("Train Epoch: {} [step {}/{}{} ({:.1f}% complete); {}{} remaining; {}/{} questions; {:.1f}s since last print]".format(
                epoch, steps, marker, target_steps, 100 * steps / target_steps,
                marker, max(0, target_steps - steps),
                questions_seen, len(train_loader.dataset.examples),
                now - last_print_time), flush=True)
            last_print_time = time.perf_counter()
            last_print_step = steps
        if steps % args.log_interval == 0:
            log_interval()
        if profiler is not None:
            if active_step:
                profile_stats["active_windows"] += count
            if steps == active_start_step:
                synchronize(device)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                profiler.step()
                profile_stats["active_start"] = time.perf_counter()
            elif steps == profile_total_steps:
                synchronize(device)
                profile_stats["active_seconds"] = time.perf_counter() - profile_stats["active_start"]
                if device.type == "cuda":
                    profile_stats["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                    profile_stats["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                profiler.step()
                break
            else:
                profiler.step()
        if args.dry_run or (args.max_steps is not None and steps >= args.max_steps):
            break
    if profiler is not None and steps < profile_total_steps:
        raise RuntimeError("Dataset ended before all profiling steps completed")
    if processed == 0:
        raise RuntimeError("No training windows were processed")
    if steps != last_log_step:
        log_interval()
    synchronize(device)
    seconds = time.perf_counter() - start
    mean_loss = total_loss.item() / processed
    if not math.isfinite(mean_loss):
        raise RuntimeError("Non-finite epoch loss")
    if steps != last_print_step:
        print("Train Epoch: {} [step {} (100.0% complete); 0 remaining]".format(
            epoch, steps), flush=True)
    result = {
        "epoch": epoch, "training_seconds": seconds, "windows_processed": processed,
        "windows_per_second": processed / seconds, "optimizer_steps": steps,
        "questions_tokenized": questions_seen,
        "mean_loss": mean_loss,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
    }
    if args.compile:
        remaining_seconds = seconds - first_step_seconds
        remaining_windows = processed - first_step_windows
        result["first_step_seconds"] = first_step_seconds
        result["remaining_windows_per_second"] = (remaining_windows / remaining_seconds
                                                   if remaining_windows and remaining_seconds > 0 else None)
    if profiler is not None:
        result["profile_only"] = True
    if wandb_run is not None and profiler is None:
        epoch_metrics = {
            "global_step": global_step + steps,
            "train/epoch": epoch,
            "train/epoch_mean_loss": mean_loss,
            "train/epoch_seconds": seconds,
            "train/epoch_windows_per_second": processed / seconds,
            "train/epoch_windows": processed,
        }
        if device.type == "cuda":
            epoch_metrics["train/peak_gpu_allocated_gib"] = result["peak_gpu_allocated_bytes"] / 2**30
        if args.compile:
            epoch_metrics["train/first_step_seconds"] = first_step_seconds
            if result["remaining_windows_per_second"] is not None:
                epoch_metrics["train/remaining_windows_per_second"] = result["remaining_windows_per_second"]
        wandb_run.log(epoch_metrics)
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


def run_profile(args, model, device, train_loader, optimizer, epoch, wandb_run, global_step):
    profile_dir = args.output_dir / "profile"
    profile_dir.mkdir()
    trace_path = profile_dir / "trace.json"
    table_path = profile_dir / "operators.txt"
    stats = {"active_windows": 0, "h2d_bytes": 0, "h2d_host_seconds": 0.0,
             "peak_gpu_allocated_bytes": None, "peak_gpu_reserved_bytes": None}
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    if wandb_run is not None:
        import wandb
        wandb_trace_handler = wandb.profiler.torch_trace_handler()
        wandb_trace_dir = Path(wandb_run.dir) / "pytorch_traces"
    else:
        wandb_trace_handler = None

    def save_trace(prof):
        if wandb_trace_handler is None:
            prof.export_chrome_trace(str(trace_path))
        else:
            wandb_trace_handler(prof)
            # Kineto has finished writing when the handler returns. On some
            # paths its final rename fails, leaving the complete .tmp trace.
            if not list(wandb_trace_dir.glob("*.pt.trace.json")):
                temporary_traces = list(wandb_trace_dir.glob("*.pt.trace.json.tmp"))
                if len(temporary_traces) == 1:
                    temporary_traces[0].rename(temporary_traces[0].with_suffix(""))

    with profile(activities=activities,
                 schedule=schedule(skip_first=args.profile_skip, wait=0,
                                   warmup=args.profile_warmup, active=args.profile_steps, repeat=1),
                 on_trace_ready=save_trace, with_flops=True,
                 record_shapes=False, profile_memory=False) as profiler:
        result = train(args, model, device, train_loader, optimizer, epoch,
                       wandb_run=wandb_run, global_step=global_step,
                       profiler=profiler, profile_stats=stats)
    if wandb_trace_handler is not None:
        wandb_traces = list(wandb_trace_dir.glob("*.pt.trace.json"))
        if len(wandb_traces) != 1:
            raise RuntimeError("Expected one finalized W&B profiler trace, found "
                               + str(len(wandb_traces)))
        shutil.copyfile(wandb_traces[0], trace_path)
    if not trace_path.exists():
        raise RuntimeError("Profiler did not export a trace")
    averages = profiler.key_averages()
    estimated_flops = sum(event.flops or 0 for event in averages)
    table = averages.table(sort_by="self_device_time_total" if device.type == "cuda"
                           else "self_cpu_time_total", row_limit=20)
    table_path.write_text(table + "\n", encoding="utf-8")
    summary = {
        "mode": "profile_only", "device": str(device),
        "skip_steps": args.profile_skip, "warmup_steps": args.profile_warmup,
        "active_steps": args.profile_steps, "active_windows": stats["active_windows"],
        "active_seconds_with_profiler": stats["active_seconds"],
        "estimated_supported_flops": estimated_flops,
        "estimated_supported_flops_per_second": estimated_flops / stats["active_seconds"],
        "h2d_bytes": stats["h2d_bytes"],
        "h2d_host_seconds": stats["h2d_host_seconds"],
        "peak_gpu_allocated_bytes": stats["peak_gpu_allocated_bytes"],
        "peak_gpu_reserved_bytes": stats["peak_gpu_reserved_bytes"],
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "trace": str(trace_path), "operator_table": str(table_path),
        "total_optimizer_steps": result["optimizer_steps"],
    }
    if wandb_run is not None:
        wandb_run.log({"global_step": global_step + result["optimizer_steps"],
                       **{"profile/" + key: value for key, value in summary.items()
                          if isinstance(value, (int, float)) and value is not None}})
    print(json.dumps(summary, sort_keys=True), flush=True)
    return summary, result


def parse_args():
    parser = argparse.ArgumentParser(description="PyTorch single-GPU BERT / SQuAD 1.1 baseline")
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data/train-v1.1.json")
    parser.add_argument("--model", default="google-bert/bert-base-uncased")
    parser.add_argument("--revision", default="main", help="HF model revision; ignored for a local directory")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.7)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--no-persistent-workers", action="store_true")
    parser.add_argument("--no-non-blocking", action="store_true")
    parser.add_argument("--bf16", action="store_true", help="Use BF16 autocast for forward pass and loss")
    parser.add_argument("--compile", action="store_true", help="Compile the model with PyTorch's default mode")
    parser.add_argument("--progress-interval", type=int, default=50,
                        help="Print steps completed and remaining every N optimizer updates")
    parser.add_argument("--log-interval", type=int, default=300,
                        help="Print and log loss and training metrics every N optimizer updates")
    parser.add_argument("--wandb-project", default="bert-training-perf")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging")
    parser.add_argument("--dry-run", action="store_true", help="Train one batch per epoch")
    parser.add_argument("--max-steps", type=int, help="Limit optimizer steps per epoch")
    parser.add_argument("--max-examples", type=int, help="Limit raw questions")
    parser.add_argument("--no-cuda", action="store_true", help="Disable CUDA training")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Run a short profiler-only training segment")
    parser.add_argument("--profile-skip", type=int, default=2)
    parser.add_argument("--profile-warmup", type=int, default=2)
    parser.add_argument("--profile-steps", type=int, default=5)
    parser.add_argument("--checkpoint-every", type=int, default=1,
                        help="Save a resumable checkpoint every N epochs and at the final epoch; 0 disables")
    parser.add_argument("--resume", type=Path, help="Resume from an epoch checkpoint")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "results/run")
    args = parser.parse_args()
    output_dir = str(args.output_dir).rstrip("\r\n")
    if not output_dir or "\r" in output_dir or "\n" in output_dir:
        parser.error("--output-dir cannot contain a newline")
    if output_dir != str(args.output_dir):
        print("Removed trailing newline from --output-dir", flush=True)
        args.output_dir = Path(output_dir)
    for name in ("batch_size", "epochs", "progress_interval", "log_interval", "profile_warmup",
                 "profile_steps", "prefetch_factor",
                 "max_length", "max_steps", "max_examples"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error("--" + name.replace("_", "-") + " must be positive")
    if args.stride < 0 or args.stride >= args.max_length - 3:
        parser.error("stride must be nonnegative and smaller than the available context length")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every must be nonnegative")
    if args.profile_skip < 0:
        parser.error("--profile-skip must be nonnegative")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.profile and (args.dry_run or args.max_steps is not None or args.save_model):
        parser.error("--profile cannot be combined with --dry-run, --max-steps, or --save-model")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.gamma) or args.gamma <= 0:
        parser.error("lr and gamma must be finite and positive")
    return args


def main():
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Choose a new output directory: " + str(args.output_dir))
    torch.manual_seed(args.seed)
    if args.no_cuda:
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check the venv PyTorch build and NVIDIA driver, or use --no-cuda to train on CPU.")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    if args.bf16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support BF16; run on an A100 or omit --bf16")
    examples = read_squad(args.data, args.max_examples)
    load_kwargs = {"local_files_only": args.local_files_only}
    if not Path(args.model).is_dir():
        load_kwargs["revision"] = args.revision
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, **load_kwargs)
    if not tokenizer.is_fast or tokenizer.cls_token_id is None:
        raise ValueError("A fast BERT tokenizer with offset mapping and CLS is required")
    for example in examples:
        if not example["question"].strip():
            raise ValueError("Empty question for " + example["id"])
    dataset = SquadWindows(examples, tokenizer, args.max_length, args.stride, args.seed)
    args.non_blocking = device.type == "cuda" and not args.no_non_blocking
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda" and not args.no_pin_memory,
        "drop_last": args.compile,
    }
    if args.num_workers > 0:
        loader_options["prefetch_factor"] = args.prefetch_factor
        loader_options["persistent_workers"] = not args.no_persistent_workers
    train_loader = torch.utils.data.DataLoader(dataset, **loader_options)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model, **load_kwargs).to(device)
    if args.max_length > model.config.max_position_embeddings:
        raise ValueError("max-length exceeds the model positional embedding limit")
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)
    if args.resume is None:
        start_epoch, global_step, epochs = 1, 0, []
        cpu_rng_state = cuda_rng_state = None
    else:
        start_epoch, global_step, epochs, cpu_rng_state, cuda_rng_state = load_checkpoint(
            args.resume, args, device, model, optimizer, scheduler)
        if start_epoch > args.epochs:
            raise ValueError("--epochs must exceed the completed epoch in the checkpoint")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.no_wandb:
        run_context = nullcontext(None)
    else:
        try:
            import wandb
        except ImportError as error:
            raise RuntimeError("Install wandb or pass --no-wandb") from error
        run_context = wandb.init(
            project=args.wandb_project, name=args.output_dir.name,
            dir=str(args.output_dir),
            config={
                "mode": "profile_only" if args.profile else "train",
                "model": args.model, "data": str(args.data),
                "batch_size": args.batch_size, "epochs": args.epochs,
                "learning_rate": args.lr, "max_length": args.max_length,
                "stride": args.stride, "seed": args.seed,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                "precision": "bf16 autocast" if args.bf16 else "float32",
                "model_weight_dtype": str(model.dtype).replace("torch.", ""),
                "compiled": args.compile,
                "compile_mode": "default" if args.compile else None,
                "attention": getattr(model.config, "_attn_implementation", None),
                "num_workers": train_loader.num_workers,
                "prefetch_factor": train_loader.prefetch_factor,
                "persistent_workers": train_loader.persistent_workers,
                "pin_memory": train_loader.pin_memory,
                "non_blocking": args.non_blocking,
                "drop_last": train_loader.drop_last,
            },
        )
        run_context.define_metric("train/*", step_metric="global_step")
    with run_context as wandb_run:
        if args.resume is not None:
            torch.set_rng_state(cpu_rng_state)
            if device.type == "cuda":
                torch.cuda.set_rng_state(cuda_rng_state, device)
        initial_result = log_initial_loss(model, device, train_loader, start_epoch, global_step,
                                          wandb_run, args.non_blocking, args.bf16)
        training_model = torch.compile(model) if args.compile else model
        if args.profile:
            profile_summary, partial_result = run_profile(
                args, training_model, device, train_loader, optimizer, start_epoch, wandb_run, global_step)
            summary = {"mode": "profile_only", **initial_result,
                       "profile": profile_summary, "partial_training": partial_result}
            (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                          encoding="utf-8")
            print("Results saved in " + str(args.output_dir), flush=True)
            return
        with (args.output_dir / "epochs.jsonl").open("w", encoding="utf-8") as handle:
            for old_result in epochs:
                handle.write(json.dumps(old_result) + "\n")
            for epoch in range(start_epoch, args.epochs + 1):
                result = train(args, training_model, device, train_loader, optimizer, epoch,
                               wandb_run=wandb_run, global_step=global_step)
                epochs.append(result)
                global_step += result["optimizer_steps"]
                handle.write(json.dumps(result) + "\n")
                handle.flush()
                scheduler.step()
                if args.checkpoint_every and (epoch % args.checkpoint_every == 0 or epoch == args.epochs):
                    save_checkpoint(args.output_dir / "checkpoints" / "epoch-{:04d}.pt".format(epoch),
                                    args, device, model, optimizer, scheduler, epoch, global_step, epochs)
        total_seconds = sum(row["training_seconds"] for row in epochs)
        total_windows = sum(row["windows_processed"] for row in epochs)
        if wandb_run is not None:
            wandb_run.summary["train/total_seconds"] = total_seconds
            wandb_run.summary["train/total_windows"] = total_windows
            wandb_run.summary["train/total_windows_per_second"] = total_windows / total_seconds
    summary = {"training_seconds": total_seconds, "windows_processed": total_windows,
               "windows_per_second": total_windows / total_seconds, "epochs": epochs,
               **initial_result}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.save_model:
        model.save_pretrained(args.output_dir / "checkpoint")
        tokenizer.save_pretrained(args.output_dir / "checkpoint")
    print("Results saved in " + str(args.output_dir), flush=True)


if __name__ == "__main__":
    main()
