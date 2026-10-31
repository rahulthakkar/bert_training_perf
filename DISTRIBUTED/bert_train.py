"""Train BERT on SQuAD with PyTorch DDP or FSDP."""

import argparse
from dataclasses import dataclass
from functools import partial
import json
import math
import os
from pathlib import Path
import resource
import shutil
import socket
import time

import torch
import torch.distributed as dist
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import ProfilerActivity, profile, record_function, schedule
from torch.optim.lr_scheduler import StepLR
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
from transformers.models.bert.modeling_bert import BertLayer

from squad_data import SquadWindowDataset, count_windows, read_squad


@dataclass(frozen=True)
class Runtime:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    distributed: bool

    @property
    def is_main(self):
        return self.rank == 0


def initialize_runtime(args):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size <= 0 or rank < 0 or rank >= world_size or local_rank < 0:
        raise ValueError("Invalid distributed rank environment")
    if args.expected_world_size is not None and world_size != args.expected_world_size:
        raise RuntimeError("Expected {} processes, found {}".format(
            args.expected_world_size, world_size))

    if args.no_cuda:
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Check the venv PyTorch build and NVIDIA driver, "
                "or use --no-cuda for a local test."
            )
        visible_devices = torch.cuda.device_count()
        if visible_devices == 1:
            device_index = 0
        elif local_rank < visible_devices:
            device_index = local_rank
        else:
            raise RuntimeError("LOCAL_RANK does not identify a visible CUDA device")
        device = torch.device("cuda", device_index)
        torch.cuda.set_device(device)

    distributed = world_size > 1
    if distributed:
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend, init_method="env://",
                                rank=rank, world_size=world_size)
    if args.strategy == "fsdp" and (not distributed or device.type != "cuda"):
        raise RuntimeError("FSDP requires a distributed CUDA launch")
    return Runtime(rank, local_rank, world_size, device, distributed)


def barrier(runtime):
    if runtime.distributed:
        dist.barrier()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def print_main(runtime, message):
    if runtime.is_main:
        print(message, flush=True)


def broadcast_object(runtime, value):
    if not runtime.distributed:
        return value
    values = [value if runtime.is_main else None]
    dist.broadcast_object_list(values, src=0, device=runtime.device)
    return values[0]


def all_gather_objects(runtime, value):
    if not runtime.distributed:
        return [value]
    values = [None] * runtime.world_size
    dist.all_gather_object(values, value)
    return values


def reduce_sum(runtime, value):
    result = value.detach().clone()
    if runtime.distributed:
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result


def reduce_max(runtime, value):
    result = value.detach().clone()
    if runtime.distributed:
        dist.all_reduce(result, op=dist.ReduceOp.MAX)
    return result


def scalar_tensor(value, runtime, dtype=torch.float64):
    return torch.tensor(value, dtype=dtype, device=runtime.device)


def distributed_node_count(runtime):
    hosts = all_gather_objects(runtime, socket.gethostname())
    return len(set(hosts))


def create_output_directory(path, runtime):
    error = None
    if runtime.is_main:
        try:
            if path.exists():
                raise FileExistsError("Choose a new output directory: " + str(path))
            path.mkdir(parents=True, exist_ok=False)
        except Exception as exception:
            error = "{}: {}".format(type(exception).__name__, exception)
    error = broadcast_object(runtime, error)
    if error is not None:
        raise RuntimeError(error)
    barrier(runtime)


def resolved_model_name(model):
    path = Path(model)
    return str(path.resolve()) if path.is_dir() else model


def checkpoint_config(args, runtime):
    return {
        "model": resolved_model_name(args.model),
        "data": str(args.data.resolve()),
        "strategy": args.strategy,
        "fsdp_wrap": args.fsdp_wrap if args.strategy == "fsdp" else None,
        "world_size": runtime.world_size,
        "per_gpu_batch_size": args.batch_size,
        "global_batch_size": args.global_batch_size,
        "lr": args.lr,
        "gamma": args.gamma,
        "max_length": args.max_length,
        "stride": args.stride,
        "seed": args.seed,
        "max_examples": args.max_examples,
        "max_steps": args.max_steps,
        "dry_run": args.dry_run,
        "bf16": args.bf16,
        "compiled": args.compile,
        "device_type": runtime.device.type,
    }


def validate_checkpoint(checkpoint, args, runtime):
    if checkpoint.get("version") != 2:
        raise ValueError("Unsupported distributed checkpoint version")
    current_config = checkpoint_config(args, runtime)
    for name, value in current_config.items():
        if checkpoint["config"].get(name) != value:
            raise ValueError("Checkpoint setting differs: " + name)


def full_state_dict_context(model):
    from torch.distributed.fsdp import (
        FullOptimStateDictConfig,
        FullStateDictConfig,
        FullyShardedDataParallel as FSDP,
        StateDictType,
    )

    return FSDP.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
        FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True),
    )


def collect_rng_state(runtime):
    state = {
        "cpu": torch.get_rng_state(),
        "cuda": (torch.cuda.get_rng_state(runtime.device)
                 if runtime.device.type == "cuda" else None),
    }
    return all_gather_objects(runtime, state)


def restore_rng_state(states, runtime):
    if states is None or len(states) != runtime.world_size:
        raise ValueError("Checkpoint RNG state does not match the process count")
    state = states[runtime.rank]
    torch.set_rng_state(state["cpu"])
    if runtime.device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], runtime.device)


def save_checkpoint(path, args, runtime, model, optimizer, scheduler,
                    epoch, global_step, epochs):
    rng_states = collect_rng_state(runtime)
    if args.strategy == "fsdp":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        with full_state_dict_context(model):
            model_state = model.state_dict()
            optimizer_state = FSDP.optim_state_dict(model, optimizer)
    elif runtime.is_main:
        unwrapped = model.module if isinstance(model, DDP) else model
        model_state = {name: value.detach().cpu()
                       for name, value in unwrapped.state_dict().items()}
        optimizer_state = optimizer.state_dict()
    else:
        model_state = optimizer_state = None

    if runtime.is_main:
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "version": 2,
            "config": checkpoint_config(args, runtime),
            "epoch": epoch,
            "global_step": global_step,
            "model": model_state,
            "optimizer": optimizer_state,
            "scheduler": scheduler.state_dict(),
            "rng_states": rng_states,
            "epochs": epochs,
        }
        temporary_path = path.with_suffix(".tmp")
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(path)
        print("Checkpoint saved in " + str(path), flush=True)
    barrier(runtime)


def load_checkpoint_before_wrap(path, args, runtime, base_model):
    checkpoint = None
    if args.strategy == "ddp" or runtime.is_main:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        validate_checkpoint(checkpoint, args, runtime)
        base_model.load_state_dict(checkpoint["model"])
    metadata = None
    if runtime.is_main:
        metadata = {name: value for name, value in checkpoint.items()
                    if name not in ("model", "optimizer")}
    metadata = broadcast_object(runtime, metadata)
    validate_checkpoint(metadata, args, runtime)
    return checkpoint, metadata


def load_optimizer_state(args, runtime, model, optimizer, checkpoint):
    if args.strategy == "fsdp":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        full_optimizer_state = checkpoint["optimizer"] if runtime.is_main else {}
        with full_state_dict_context(model):
            sharded_state = FSDP.optim_state_dict_to_load(
                model, optimizer, full_optimizer_state)
        optimizer.load_state_dict(sharded_state)
    else:
        optimizer.load_state_dict(checkpoint["optimizer"])


def compile_fsdp_inner_modules(args, base_model):
    if not args.compile:
        return
    if args.fsdp_wrap == "model":
        base_model.compile()
        return
    layers = [module for module in base_model.modules()
              if isinstance(module, BertLayer)]
    if not layers:
        raise RuntimeError("FSDP layer wrapping found no BERT layers to compile")
    for layer in layers:
        layer.compile()


def build_model(args, runtime, base_model):
    if not runtime.distributed:
        return base_model.to(runtime.device)
    if args.strategy == "ddp":
        base_model.to(runtime.device)
        return DDP(
            base_model,
            device_ids=[runtime.device.index] if runtime.device.type == "cuda" else None,
            output_device=runtime.device.index if runtime.device.type == "cuda" else None,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
            static_graph=True,
        )

    from torch.distributed.fsdp import (
        BackwardPrefetch,
        FullyShardedDataParallel as FSDP,
        MixedPrecision,
        ShardingStrategy,
    )
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    auto_wrap_policy = None
    if args.fsdp_wrap == "layers":
        auto_wrap_policy = partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={BertLayer},
        )
    mixed_precision = None
    if args.bf16:
        mixed_precision = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
    # Compile modules inside their FSDP boundary. Layer wrapping must compile
    # each BertLayer separately so Dynamo does not trace across nested FSDP
    # wrappers. Moving the model first also places BERT buffers on this rank's
    # CUDA device before Dynamo traces embedding operations.
    base_model.to(runtime.device)
    compile_fsdp_inner_modules(args, base_model)
    return FSDP(
        base_model,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=mixed_precision,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        device_id=runtime.device,
        sync_module_states=True,
        limit_all_gathers=True,
        use_orig_params=True,
    )


def compile_wrapped_model(args, model):
    if not args.compile or args.strategy == "fsdp":
        return model
    return torch.compile(model)


def set_sampler_epoch(train_loader, epoch):
    if hasattr(train_loader.sampler, "set_epoch"):
        train_loader.sampler.set_epoch(epoch)


def log_initial_loss(args, runtime, model, train_loader, epoch, global_step,
                     wandb_run=None):
    model.train()
    set_sampler_epoch(train_loader, epoch)
    barrier(runtime)
    synchronize(runtime.device)
    start = time.perf_counter()
    cuda_devices = [runtime.device.index] if runtime.device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        batch = next(iter(train_loader), None)
        if batch is None:
            raise RuntimeError("No training windows were available for the initial loss")
        batch.pop("_question_start")
        batch = {name: value.to(runtime.device, non_blocking=args.non_blocking)
                 for name, value in batch.items()}
        with torch.no_grad():
            with torch.autocast(device_type=runtime.device.type, dtype=torch.bfloat16,
                                enabled=args.bf16):
                loss = model(**batch).loss.detach()
    synchronize(runtime.device)
    local_seconds = time.perf_counter() - start
    local_windows = batch["input_ids"].shape[0]
    global_windows_tensor = reduce_sum(runtime, scalar_tensor(local_windows, runtime))
    weighted_loss = reduce_sum(runtime, loss.to(torch.float64) * local_windows)
    seconds_tensor = reduce_max(runtime, scalar_tensor(local_seconds, runtime))
    global_windows = int(global_windows_tensor.item())
    global_loss = (weighted_loss / global_windows_tensor).item()
    seconds = seconds_tensor.item()
    if not math.isfinite(global_loss):
        raise RuntimeError("Non-finite initial loss")
    print_main(runtime, "Initial loss before epoch {} [step {}, {} global windows]: {:.6f} ({:.2f}s)".format(
        epoch, global_step, global_windows, global_loss, seconds))
    if wandb_run is not None:
        wandb_run.log({
            "global_step": global_step,
            "train/epoch": epoch,
            "train/loss": global_loss,
            "train/initial_loss": global_loss,
            "train/initial_loss_seconds": seconds,
            "train/initial_batch_windows": global_windows,
            "train/windows_processed": 0,
        })
    return {
        "initial_loss": global_loss,
        "initial_loss_seconds": seconds,
        "initial_loss_epoch": epoch,
        "initial_loss_global_step": global_step,
        "initial_loss_batch_windows": global_windows,
    }


def train(args, runtime, model, train_loader, optimizer, epoch, wandb_run=None,
          global_step=0, profiler=None, profile_stats=None):
    model.train()
    set_sampler_epoch(train_loader, epoch)
    local_processed = 0
    local_questions = 0
    steps = 0
    first_step_seconds = None
    first_step_windows = None
    total_loss = torch.zeros((), dtype=torch.float64, device=runtime.device)
    interval_loss = torch.zeros((), dtype=torch.float64, device=runtime.device)
    if runtime.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(runtime.device)
    print_main(runtime, "Train Epoch: {} [step 0; 0.0% complete]".format(epoch))
    barrier(runtime)
    synchronize(runtime.device)
    start = time.perf_counter()
    last_print_time = start
    last_log_time = start
    last_log_windows = 0
    last_log_step = 0
    last_print_step = 0
    active_start_step = args.profile_skip + args.profile_warmup if args.profile else None
    profile_total_steps = active_start_step + args.profile_steps if args.profile else None

    if args.profile:
        target_steps = profile_total_steps
    elif args.dry_run:
        target_steps = 1
    elif args.max_steps is not None:
        target_steps = min(args.max_steps, len(train_loader))
    else:
        target_steps = len(train_loader)

    def log_interval():
        nonlocal last_log_time, last_log_windows, last_log_step
        synchronize(runtime.device)
        now = time.perf_counter()
        local_seconds = now - last_log_time
        local_windows = local_processed - last_log_windows
        global_windows_tensor = reduce_sum(runtime, scalar_tensor(local_windows, runtime))
        global_loss_tensor = reduce_sum(runtime, interval_loss)
        seconds_tensor = reduce_max(runtime, scalar_tensor(local_seconds, runtime))
        global_windows = int(global_windows_tensor.item())
        interval_seconds = seconds_tensor.item()
        mean_loss = (global_loss_tensor / global_windows_tensor).item()
        if not math.isfinite(mean_loss):
            raise RuntimeError("Non-finite interval loss")
        metrics = {
            "global_step": global_step + steps,
            "train/epoch": epoch,
            "train/loss": mean_loss,
            "train/windows_processed": local_processed * runtime.world_size,
            "train/interval_windows": global_windows,
            "train/interval_seconds": interval_seconds,
            "train/interval_windows_per_second": global_windows / interval_seconds,
            "train/learning_rate": optimizer.param_groups[0]["lr"],
        }
        print_main(runtime, "Train Epoch: {} [step {}] Loss: {:.6f}; {} global windows in {:.2f}s ({:.1f} windows/s); LR: {:.2e}".format(
            epoch, steps, mean_loss, global_windows, interval_seconds,
            global_windows / interval_seconds, optimizer.param_groups[0]["lr"]))
        if wandb_run is not None:
            wandb_run.log(metrics)
        interval_loss.zero_()
        last_log_time = time.perf_counter()
        last_log_windows = local_processed
        last_log_step = steps

    for batch in train_loader:
        local_questions += int(batch.pop("_question_start").sum().item())
        active_step = args.profile and steps >= active_start_step
        if profiler is not None:
            if active_step and runtime.device.type == "cuda":
                profile_stats["h2d_bytes"] += sum(value.numel() * value.element_size()
                                                    for value in batch.values())
                transfer_start = time.perf_counter()
            with record_function("batch_to_device"):
                batch = {name: value.to(runtime.device, non_blocking=args.non_blocking)
                         for name, value in batch.items()}
            if active_step and runtime.device.type == "cuda":
                profile_stats["h2d_host_seconds"] += time.perf_counter() - transfer_start
        else:
            batch = {name: value.to(runtime.device, non_blocking=args.non_blocking)
                     for name, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=runtime.device.type, dtype=torch.bfloat16,
                            enabled=args.bf16):
            output = model(**batch)
            loss = output.loss
        loss.backward()
        optimizer.step()
        count = batch["input_ids"].shape[0]
        local_processed += count
        steps += 1
        weighted_loss = loss.detach().to(torch.float64) * count
        total_loss += weighted_loss
        interval_loss += weighted_loss

        if args.compile and steps == 1:
            synchronize(runtime.device)
            first_step_seconds = time.perf_counter() - start
            first_step_windows = local_processed

        profile_milestone = args.profile and steps in (
            args.profile_skip, active_start_step, profile_total_steps)
        if steps % args.progress_interval == 0 or profile_milestone:
            now = time.perf_counter()
            print_main(runtime, "Train Epoch: {} [step {}/{} ({:.1f}% complete); {} remaining; {:.1f}s since last print]".format(
                epoch, steps, target_steps, 100 * steps / target_steps,
                max(0, target_steps - steps), now - last_print_time))
            last_print_time = time.perf_counter()
            last_print_step = steps

        if steps % args.log_interval == 0:
            log_interval()

        if args.profile:
            if active_step and profile_stats is not None:
                profile_stats["active_windows"] += count
            if steps == active_start_step:
                synchronize(runtime.device)
                if runtime.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(runtime.device)
                if profiler is not None:
                    profiler.step()
                if profile_stats is not None:
                    profile_stats["active_start"] = time.perf_counter()
            elif steps == profile_total_steps:
                synchronize(runtime.device)
                if profile_stats is not None:
                    profile_stats["active_seconds"] = (
                        time.perf_counter() - profile_stats["active_start"])
                    if runtime.device.type == "cuda":
                        profile_stats["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(runtime.device)
                        profile_stats["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved(runtime.device)
                if profiler is not None:
                    profiler.step()
                break
            elif profiler is not None:
                profiler.step()

        if args.dry_run or (args.max_steps is not None and steps >= args.max_steps):
            break

    if args.profile and steps < profile_total_steps:
        raise RuntimeError("Dataset ended before all profiling steps completed")
    if local_processed == 0:
        raise RuntimeError("No training windows were processed")
    if steps != last_log_step:
        log_interval()
    synchronize(runtime.device)
    local_seconds = time.perf_counter() - start

    global_loss_tensor = reduce_sum(runtime, total_loss)
    global_windows_tensor = reduce_sum(runtime, scalar_tensor(local_processed, runtime))
    global_questions_tensor = reduce_sum(runtime, scalar_tensor(local_questions, runtime))
    seconds_tensor = reduce_max(runtime, scalar_tensor(local_seconds, runtime))
    peak_allocated = (torch.cuda.max_memory_allocated(runtime.device)
                      if runtime.device.type == "cuda" else 0)
    peak_reserved = (torch.cuda.max_memory_reserved(runtime.device)
                     if runtime.device.type == "cuda" else 0)
    peak_allocated_tensor = reduce_max(runtime, scalar_tensor(peak_allocated, runtime))
    peak_reserved_tensor = reduce_max(runtime, scalar_tensor(peak_reserved, runtime))

    seconds = seconds_tensor.item()
    global_windows = int(global_windows_tensor.item())
    mean_loss = (global_loss_tensor / global_windows_tensor).item()
    if not math.isfinite(mean_loss):
        raise RuntimeError("Non-finite epoch loss")
    if steps != last_print_step:
        print_main(runtime, "Train Epoch: {} [step {} (100.0% complete); 0 remaining]".format(
            epoch, steps))
    result = {
        "epoch": epoch,
        "training_seconds": seconds,
        "windows_processed": global_windows,
        "windows_per_second": global_windows / seconds,
        "optimizer_steps": steps,
        "questions_tokenized": int(global_questions_tensor.item()),
        "mean_loss": mean_loss,
        "peak_gpu_allocated_bytes": (int(peak_allocated_tensor.item())
                                     if runtime.device.type == "cuda" else None),
        "peak_gpu_reserved_bytes": (int(peak_reserved_tensor.item())
                                    if runtime.device.type == "cuda" else None),
    }
    if args.compile:
        first_seconds_tensor = reduce_max(runtime, scalar_tensor(first_step_seconds, runtime))
        first_windows_tensor = reduce_sum(runtime, scalar_tensor(first_step_windows, runtime))
        first_seconds = first_seconds_tensor.item()
        remaining_seconds = seconds - first_seconds
        remaining_windows = global_windows - int(first_windows_tensor.item())
        result["first_step_seconds"] = first_seconds
        result["remaining_windows_per_second"] = (
            remaining_windows / remaining_seconds
            if remaining_windows and remaining_seconds > 0 else None)
    if args.profile:
        result["profile_only"] = True
    if wandb_run is not None and not args.profile:
        epoch_metrics = {
            "global_step": global_step + steps,
            "train/epoch": epoch,
            "train/epoch_mean_loss": mean_loss,
            "train/epoch_seconds": seconds,
            "train/epoch_windows_per_second": global_windows / seconds,
            "train/epoch_windows": global_windows,
        }
        if runtime.device.type == "cuda":
            epoch_metrics["train/peak_gpu_allocated_gib"] = result["peak_gpu_allocated_bytes"] / 2**30
        if args.compile:
            epoch_metrics["train/first_step_seconds"] = result["first_step_seconds"]
            if result["remaining_windows_per_second"] is not None:
                epoch_metrics["train/remaining_windows_per_second"] = result["remaining_windows_per_second"]
        wandb_run.log(epoch_metrics)
    print_main(runtime, json.dumps(result, sort_keys=True))
    return result


def run_profile(args, runtime, model, train_loader, optimizer, epoch,
                wandb_run, global_step):
    profile_dir = args.output_dir / "profile"
    if runtime.is_main:
        profile_dir.mkdir()
    barrier(runtime)
    trace_path = profile_dir / "trace.json"
    table_path = profile_dir / "operators.txt"
    stats = None
    if runtime.is_main:
        stats = {
            "active_windows": 0,
            "h2d_bytes": 0,
            "h2d_host_seconds": 0.0,
            "peak_gpu_allocated_bytes": None,
            "peak_gpu_reserved_bytes": None,
        }
        activities = [ProfilerActivity.CPU]
        if runtime.device.type == "cuda":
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
                if not list(wandb_trace_dir.glob("*.pt.trace.json")):
                    temporary_traces = list(wandb_trace_dir.glob("*.pt.trace.json.tmp"))
                    if len(temporary_traces) == 1:
                        temporary_traces[0].rename(temporary_traces[0].with_suffix(""))

        with profile(
                activities=activities,
                schedule=schedule(skip_first=args.profile_skip, wait=0,
                                  warmup=args.profile_warmup,
                                  active=args.profile_steps, repeat=1),
                on_trace_ready=save_trace,
                with_flops=True,
                record_shapes=False,
                profile_memory=False) as profiler:
            result = train(args, runtime, model, train_loader, optimizer, epoch,
                           wandb_run=wandb_run, global_step=global_step,
                           profiler=profiler, profile_stats=stats)
    else:
        result = train(args, runtime, model, train_loader, optimizer, epoch,
                       wandb_run=None, global_step=global_step)

    summary = None
    if runtime.is_main:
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
        table = averages.table(
            sort_by="self_device_time_total" if runtime.device.type == "cuda"
            else "self_cpu_time_total",
            row_limit=20,
        )
        table_path.write_text(table + "\n", encoding="utf-8")
        summary = {
            "mode": "profile_only",
            "profiled_rank": 0,
            "device": str(runtime.device),
            "skip_steps": args.profile_skip,
            "warmup_steps": args.profile_warmup,
            "active_steps": args.profile_steps,
            "active_windows_on_profiled_rank": stats["active_windows"],
            "active_global_windows": stats["active_windows"] * runtime.world_size,
            "active_seconds_with_profiler": stats["active_seconds"],
            "estimated_supported_flops_on_profiled_rank": estimated_flops,
            "estimated_supported_flops_per_second_on_profiled_rank": (
                estimated_flops / stats["active_seconds"]),
            "h2d_bytes_on_profiled_rank": stats["h2d_bytes"],
            "h2d_host_seconds_on_profiled_rank": stats["h2d_host_seconds"],
            "peak_gpu_allocated_bytes_on_profiled_rank": stats["peak_gpu_allocated_bytes"],
            "peak_gpu_reserved_bytes_on_profiled_rank": stats["peak_gpu_reserved_bytes"],
            "peak_process_rss_bytes_on_profiled_rank": (
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
            "trace": str(trace_path),
            "operator_table": str(table_path),
            "total_optimizer_steps": result["optimizer_steps"],
            "global_windows_processed": result["windows_processed"],
            "global_windows_per_second": result["windows_per_second"],
        }
        if wandb_run is not None:
            wandb_run.log({
                "global_step": global_step + result["optimizer_steps"],
                **{"profile/" + key: value for key, value in summary.items()
                   if isinstance(value, (int, float)) and value is not None},
            })
        print(json.dumps(summary, sort_keys=True), flush=True)
    barrier(runtime)
    return summary, result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=("ddp", "fsdp"), default="ddp")
    parser.add_argument("--fsdp-wrap", choices=("model", "layers"), default="layers")
    parser.add_argument("--expected-world-size", type=int)
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).parent / "data/train-v1.1.json")
    parser.add_argument("--model", default="google-bert/bert-base-uncased")
    parser.add_argument("--revision", default="main",
                        help="HF model revision; ignored for a local directory")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Training windows on each GPU")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float,
                        help="Override strict linear scaling")
    parser.add_argument("--reference-lr", type=float, default=2e-4)
    parser.add_argument("--reference-global-batch-size", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.7)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--no-pin-memory", action="store_true")
    parser.add_argument("--no-persistent-workers", action="store_true")
    parser.add_argument("--no-non-blocking", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--progress-interval", type=int, default=20)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--wandb-project", default="bert-training-perf")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-skip", type=int, default=2)
    parser.add_argument("--profile-warmup", type=int, default=2)
    parser.add_argument("--profile-steps", type=int, default=5)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).parent / "results/run")
    args = parser.parse_args()

    output_dir = str(args.output_dir).rstrip("\r\n")
    if not output_dir or "\r" in output_dir or "\n" in output_dir:
        parser.error("--output-dir cannot contain a newline")
    if output_dir != str(args.output_dir):
        print("Removed trailing newline from --output-dir", flush=True)
        args.output_dir = Path(output_dir)
    for name in (
            "batch_size", "epochs", "progress_interval", "log_interval",
            "profile_warmup", "profile_steps", "prefetch_factor", "max_length",
            "max_steps", "max_examples", "reference_global_batch_size",
            "expected_world_size"):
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
    if not math.isfinite(args.reference_lr) or args.reference_lr <= 0:
        parser.error("--reference-lr must be finite and positive")
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be finite and positive")
    if not math.isfinite(args.gamma) or args.gamma <= 0:
        parser.error("--gamma must be finite and positive")
    return args


def save_pretrained(args, runtime, model, model_config, tokenizer):
    if args.strategy == "fsdp":
        with full_state_dict_context(model):
            model_state = model.state_dict()
    elif runtime.is_main:
        unwrapped = model.module if isinstance(model, DDP) else model
        model_state = {name: value.detach().cpu()
                       for name, value in unwrapped.state_dict().items()}
    else:
        model_state = None
    if runtime.is_main:
        saved_model = AutoModelForQuestionAnswering.from_config(model_config)
        saved_model.load_state_dict(model_state)
        saved_model.save_pretrained(args.output_dir / "model")
        tokenizer.save_pretrained(args.output_dir / "model")
    barrier(runtime)


def configure_batch_and_learning_rate(args, runtime):
    args.global_batch_size = args.batch_size * runtime.world_size
    if args.lr is None:
        args.lr = (args.reference_lr * args.global_batch_size
                   / args.reference_global_batch_size)
        args.lr_scaled = True
    else:
        args.lr_scaled = False


def run(args, runtime):
    configure_batch_and_learning_rate(args, runtime)

    if args.bf16 and runtime.device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support BF16")
    torch.manual_seed(args.seed)
    if runtime.device.type == "cuda":
        torch.cuda.manual_seed(args.seed)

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

    indexing_start = time.perf_counter()
    window_counts = None
    if runtime.is_main:
        window_counts = count_windows(
            examples, tokenizer, args.max_length, args.stride)
    window_counts = broadcast_object(runtime, window_counts)
    indexing_seconds = time.perf_counter() - indexing_start
    indexing_seconds = reduce_max(
        runtime, scalar_tensor(indexing_seconds, runtime)).item()
    dataset = SquadWindowDataset(
        examples, tokenizer, args.max_length, args.stride, window_counts)
    sampler = DistributedSampler(
        dataset,
        num_replicas=runtime.world_size,
        rank=runtime.rank,
        shuffle=True,
        seed=args.seed,
        drop_last=runtime.distributed,
    )
    args.non_blocking = runtime.device.type == "cuda" and not args.no_non_blocking
    loader_options = {
        "batch_size": args.batch_size,
        "sampler": sampler,
        "num_workers": args.num_workers,
        "pin_memory": runtime.device.type == "cuda" and not args.no_pin_memory,
        "drop_last": args.compile,
        "generator": torch.Generator().manual_seed(args.seed + runtime.rank),
    }
    if args.num_workers > 0:
        loader_options["prefetch_factor"] = args.prefetch_factor
        loader_options["persistent_workers"] = not args.no_persistent_workers
    train_loader = torch.utils.data.DataLoader(dataset, **loader_options)
    if len(train_loader) == 0:
        raise RuntimeError("The per-rank dataset is smaller than one batch")
    if args.profile:
        required_steps = args.profile_skip + args.profile_warmup + args.profile_steps
        if len(train_loader) < required_steps:
            raise RuntimeError("The dataset has too few batches for this profile schedule")

    base_model = AutoModelForQuestionAnswering.from_pretrained(args.model, **load_kwargs)
    model_config = base_model.config
    if args.max_length > model_config.max_position_embeddings:
        raise ValueError("max-length exceeds the model positional embedding limit")

    checkpoint = metadata = None
    if args.resume is not None:
        checkpoint, metadata = load_checkpoint_before_wrap(
            args.resume, args, runtime, base_model)
    model = build_model(args, runtime, base_model)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)
    if args.resume is None:
        start_epoch, global_step, epochs = 1, 0, []
        rng_states = None
    else:
        load_optimizer_state(args, runtime, model, optimizer, checkpoint)
        scheduler.load_state_dict(metadata["scheduler"])
        start_epoch = metadata["epoch"] + 1
        global_step = metadata["global_step"]
        epochs = metadata["epochs"]
        rng_states = metadata["rng_states"]
        if len(epochs) != metadata["epoch"] or sum(
                row["optimizer_steps"] for row in epochs) != global_step:
            raise ValueError("Checkpoint epoch history is inconsistent")
        if start_epoch > args.epochs:
            raise ValueError("--epochs must exceed the completed epoch in the checkpoint")
        print_main(runtime, "Resumed after epoch {} from {}".format(
            metadata["epoch"], args.resume))

    create_output_directory(args.output_dir, runtime)
    node_count = distributed_node_count(runtime)
    run_details = {
        "strategy": args.strategy,
        "fsdp_wrap": args.fsdp_wrap if args.strategy == "fsdp" else None,
        "world_size": runtime.world_size,
        "node_count": node_count,
        "per_gpu_batch_size": args.batch_size,
        "global_batch_size": args.global_batch_size,
        "learning_rate": args.lr,
        "learning_rate_scaled": args.lr_scaled,
        "reference_learning_rate": args.reference_lr,
        "reference_global_batch_size": args.reference_global_batch_size,
        "dataset_windows": len(dataset),
        "windows_per_rank_from_sampler": len(sampler),
        "batches_per_epoch": len(train_loader),
        "dataset_indexing_seconds": indexing_seconds,
        "drop_last": train_loader.drop_last,
    }
    print_main(runtime, json.dumps(run_details, sort_keys=True))

    wandb_run = None
    if runtime.is_main and not args.no_wandb:
        try:
            import wandb
        except ImportError as error:
            raise RuntimeError("Install wandb or pass --no-wandb") from error
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.output_dir.name,
            dir=str(args.output_dir),
            config={
                "mode": "profile_only" if args.profile else "train",
                "model": args.model,
                "data": str(args.data),
                "epochs": args.epochs,
                "max_length": args.max_length,
                "stride": args.stride,
                "seed": args.seed,
                "gpu": (torch.cuda.get_device_name(runtime.device)
                        if runtime.device.type == "cuda" else "CPU"),
                "precision": "bf16" if args.bf16 else "float32",
                "compiled": args.compile,
                "compile_mode": "default" if args.compile else None,
                "num_workers_per_rank": train_loader.num_workers,
                "prefetch_factor": train_loader.prefetch_factor,
                "persistent_workers": train_loader.persistent_workers,
                "pin_memory": train_loader.pin_memory,
                "non_blocking": args.non_blocking,
                **run_details,
            },
        )
        wandb_run.define_metric("train/*", step_metric="global_step")

    try:
        barrier(runtime)
        if args.resume is not None:
            restore_rng_state(rng_states, runtime)
        else:
            torch.manual_seed(args.seed + runtime.rank)
            if runtime.device.type == "cuda":
                torch.cuda.manual_seed(args.seed + runtime.rank)

        initial_result = log_initial_loss(
            args, runtime, model, train_loader, start_epoch, global_step, wandb_run)
        training_model = compile_wrapped_model(args, model)

        if args.profile:
            profile_summary, partial_result = run_profile(
                args, runtime, training_model, train_loader, optimizer,
                start_epoch, wandb_run, global_step)
            if runtime.is_main:
                summary = {
                    "mode": "profile_only",
                    **run_details,
                    **initial_result,
                    "profile": profile_summary,
                    "partial_training": partial_result,
                }
                (args.output_dir / "summary.json").write_text(
                    json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                print("Results saved in " + str(args.output_dir), flush=True)
            barrier(runtime)
            return

        epoch_handle = None
        if runtime.is_main:
            epoch_handle = (args.output_dir / "epochs.jsonl").open("w", encoding="utf-8")
            for old_result in epochs:
                epoch_handle.write(json.dumps(old_result) + "\n")
        try:
            for epoch in range(start_epoch, args.epochs + 1):
                result = train(
                    args, runtime, training_model, train_loader, optimizer, epoch,
                    wandb_run=wandb_run, global_step=global_step)
                epochs.append(result)
                global_step += result["optimizer_steps"]
                if epoch_handle is not None:
                    epoch_handle.write(json.dumps(result) + "\n")
                    epoch_handle.flush()
                scheduler.step()
                if args.checkpoint_every and (
                        epoch % args.checkpoint_every == 0 or epoch == args.epochs):
                    save_checkpoint(
                        args.output_dir / "checkpoints" / "epoch-{:04d}.pt".format(epoch),
                        args, runtime, model, optimizer, scheduler,
                        epoch, global_step, epochs)
        finally:
            if epoch_handle is not None:
                epoch_handle.close()

        total_seconds = sum(row["training_seconds"] for row in epochs)
        total_windows = sum(row["windows_processed"] for row in epochs)
        if runtime.is_main:
            if wandb_run is not None:
                wandb_run.summary["train/total_seconds"] = total_seconds
                wandb_run.summary["train/total_windows"] = total_windows
                wandb_run.summary["train/total_windows_per_second"] = total_windows / total_seconds
            summary = {
                **run_details,
                "training_seconds": total_seconds,
                "windows_processed": total_windows,
                "windows_per_second": total_windows / total_seconds,
                "epochs": epochs,
                **initial_result,
            }
            (args.output_dir / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if args.save_model:
            save_pretrained(args, runtime, model, model_config, tokenizer)
        barrier(runtime)
        print_main(runtime, "Results saved in " + str(args.output_dir))
    finally:
        if wandb_run is not None:
            wandb_run.finish()


def main():
    args = parse_args()
    runtime = None
    try:
        runtime = initialize_runtime(args)
        run(args, runtime)
    finally:
        if runtime is not None and runtime.distributed and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
