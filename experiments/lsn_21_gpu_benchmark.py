import argparse
import copy
import gc
import json
import math
import random
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.data.loaders import create_dataloaders
from src.models.cyclegan import CycleGAN
from src.training.schedulers import create_schedulers
from src.training.trainer import CycleGANTrainer, create_optimizers
from src.utils.checkpoints import (
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)
from train import load_config


RESOLUTIONS = (128, 256)
PRECISIONS = (("fp32", False), ("amp", True))
WARMUP_ITERATIONS = 50
MEASURED_ITERATIONS = 20
AMP_SMOKE_ITERATIONS = 5
BATCH_SIZE = 1
BASE_CHANNELS = 64
RESIDUAL_BLOCKS = 6
LAMBDA_CYCLE = 10.0
LAMBDA_IDENTITY = 5.0
POOL_SIZE = 50
ITERATIONS_PER_EPOCH = 171
OPTIMIZER_NAMES = ("optimizer_G", "optimizer_D_A", "optimizer_D_B")


def _resolve_from_root(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT_DIR / path


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _create_run(config, resolution, device, mixed_precision):
    train_loader, validation_loader, test_loader = create_dataloaders(
        dataset_root=_resolve_from_root(config["data"]["dataset_root"]),
        manifest_path=_resolve_from_root(config["data"]["manifest_path"]),
        image_size=resolution,
        batch_size=BATCH_SIZE,
        num_workers=config["data"]["num_workers"],
        seed=config["experiment"]["seed"],
    )
    model = CycleGAN(
        in_channels=config["model"]["input_channels"],
        out_channels=config["model"]["output_channels"],
        base_channels=BASE_CHANNELS,
        num_residual_blocks=RESIDUAL_BLOCKS,
    ).to(device=device, dtype=torch.float32)
    optimizer_G, optimizer_D_A, optimizer_D_B = create_optimizers(
        model,
        lr_G=config["training"]["learning_rate_G"],
        lr_D=config["training"]["learning_rate_D"],
        betas=(
            config["training"]["beta1"],
            config["training"]["beta2"],
        ),
    )
    trainer = CycleGANTrainer(
        model=model,
        optimizer_G=optimizer_G,
        optimizer_D_A=optimizer_D_A,
        optimizer_D_B=optimizer_D_B,
        lambda_cycle=LAMBDA_CYCLE,
        lambda_identity=LAMBDA_IDENTITY,
        pool_size=POOL_SIZE,
        device=device,
        mixed_precision=mixed_precision,
    )
    return {
        "train_loader": train_loader,
        "validation_loader": validation_loader,
        "test_loader": test_loader,
        "model": model,
        "trainer": trainer,
        "optimizer_G": optimizer_G,
        "optimizer_D_A": optimizer_D_A,
        "optimizer_D_B": optimizer_D_B,
        "batch_iterator": iter(train_loader),
    }


def _next_batch(run):
    try:
        return next(run["batch_iterator"])
    except StopIteration:
        run["batch_iterator"] = iter(run["train_loader"])
        return next(run["batch_iterator"])


def _assert_finite_losses(metrics, resolution, precision, phase, iteration):
    non_finite = [
        name for name, value in metrics.items()
        if not math.isfinite(value)
    ]
    if non_finite:
        raise RuntimeError(
            f"{resolution}x{resolution} {precision} {phase} iteration "
            f"{iteration} has non-finite losses: {', '.join(non_finite)}"
        )


def _make_step_hook(counters, optimizer_name):
    def count_optimizer_step(optimizer, args, kwargs):
        counters[optimizer_name] += 1

    return count_optimizer_step


def _benchmark_configuration(config, resolution, precision, mixed_precision, device):
    run = None
    step_hooks = []
    counters = {name: 0 for name in OPTIMIZER_NAMES}
    try:
        _seed_everything(config["experiment"]["seed"])
        run = _create_run(config, resolution, device, mixed_precision)
        run["model"].train()

        for optimizer_name in OPTIMIZER_NAMES:
            handle = run[optimizer_name].register_step_post_hook(
                _make_step_hook(counters, optimizer_name)
            )
            step_hooks.append(handle)

        initial_scale = (
            run["trainer"].scaler.get_scale() if mixed_precision else None
        )
        print(
            f"\n{resolution}x{resolution} {precision.upper()}: "
            f"warming up for {WARMUP_ITERATIONS} iterations..."
        )
        for iteration in range(1, WARMUP_ITERATIONS + 1):
            metrics = run["trainer"].train_step(_next_batch(run))
            _assert_finite_losses(
                metrics, resolution, precision, "warmup", iteration
            )

        trainer = run["trainer"]
        if (
            len(trainer.pool_a.images) != POOL_SIZE
            or len(trainer.pool_b.images) != POOL_SIZE
        ):
            raise RuntimeError("Warmup did not fill both image replay pools.")

        optimizer_states_initialized = {
            name: bool(run[name].state)
            for name in OPTIMIZER_NAMES
        }
        if not all(optimizer_states_initialized.values()):
            missing = [
                name
                for name, initialized in optimizer_states_initialized.items()
                if not initialized
            ]
            raise RuntimeError(
                f"Warmup did not initialize Adam state for: {', '.join(missing)}"
            )

        scale_after_warmup = (
            trainer.scaler.get_scale() if mixed_precision else None
        )
        warmup_optimizer_steps = dict(counters)
        warmup_skipped_steps = {
            name: WARMUP_ITERATIONS - counters[name]
            for name in OPTIMIZER_NAMES
        }
        for name in counters:
            counters[name] = 0
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        started_at = time.perf_counter()
        for iteration in range(1, MEASURED_ITERATIONS + 1):
            metrics = trainer.train_step(_next_batch(run))
            _assert_finite_losses(
                metrics, resolution, precision, "measured", iteration
            )
        torch.cuda.synchronize(device)
        elapsed_seconds = time.perf_counter() - started_at

        seconds_per_iteration = elapsed_seconds / MEASURED_ITERATIONS
        skipped_steps = {
            name: MEASURED_ITERATIONS - counters[name]
            for name in OPTIMIZER_NAMES
        }
        scale_factors = None
        if mixed_precision:
            scale_factors = {
                "initial": initial_scale,
                "after_warmup": scale_after_warmup,
                "after_measurement": trainer.scaler.get_scale(),
            }

        result = {
            "resolution": resolution,
            "precision": precision.upper(),
            "status": "ok",
            "warmup_iterations": WARMUP_ITERATIONS,
            "measured_iterations": MEASURED_ITERATIONS,
            "warmup_optimizer_steps": warmup_optimizer_steps,
            "warmup_optimizer_steps_skipped": warmup_skipped_steps,
            "adam_states_initialized": optimizer_states_initialized,
            "elapsed_seconds": elapsed_seconds,
            "average_seconds_per_iteration": seconds_per_iteration,
            "iterations_per_second": 1.0 / seconds_per_iteration,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device)
            / (1024**2),
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device)
            / (1024**2),
            "finite_losses_verified": True,
            "data_loading_included": True,
            "optimizer_steps_executed": dict(counters),
            "optimizer_steps_skipped": skipped_steps,
            "optimizer_step_skip_measurement": (
                "Public optimizer post-step hooks; one expected step per "
                "optimizer per iteration."
            ),
            "amp_scaling_factors": scale_factors,
            "epoch_estimates_seconds": {
                str(epochs): seconds_per_iteration * ITERATIONS_PER_EPOCH * epochs
                for epochs in (50, 100, 200)
            },
        }
        return result
    finally:
        for hook in step_hooks:
            hook.remove()
        if run is not None:
            run.clear()
        gc.collect()
        torch.cuda.empty_cache()


def _run_amp_smoke_and_checkpoint_test(config, device):
    run = resumed_run = None
    try:
        amp_config = copy.deepcopy(config)
        amp_config["training"]["mixed_precision"] = True
        _seed_everything(config["experiment"]["seed"])
        run = _create_run(amp_config, 128, device, mixed_precision=True)
        run["model"].train()

        print(
            f"\nAMP smoke test: running {AMP_SMOKE_ITERATIONS} iterations at 128x128..."
        )
        for iteration in range(1, AMP_SMOKE_ITERATIONS + 1):
            metrics = run["trainer"].train_step(_next_batch(run))
            _assert_finite_losses(metrics, 128, "AMP", "smoke", iteration)
        smoke_scale = run["trainer"].scaler.get_scale()
        if not math.isfinite(smoke_scale) or smoke_scale <= 0:
            raise RuntimeError(f"Invalid AMP scaling factor: {smoke_scale}")

        schedulers = create_schedulers(
            run["optimizer_G"],
            run["optimizer_D_A"],
            run["optimizer_D_B"],
            total_epochs=amp_config["training"]["epochs"],
            decay_start=amp_config["training"]["decay_start"],
        )
        with tempfile.TemporaryDirectory(prefix="grumpifycat-amp-checkpoint-") as directory:
            checkpoint_path = Path(directory) / "amp_checkpoint.pth"
            save_checkpoint(
                run["model"],
                run["trainer"],
                run["optimizer_G"],
                run["optimizer_D_A"],
                run["optimizer_D_B"],
                *schedulers,
                epoch=0,
                config=amp_config,
                history=[],
                save_path=checkpoint_path,
                tmp_path=Path(directory) / "tmp_amp_checkpoint.pth",
                train_loader=run["train_loader"],
            )
            if not checkpoint_path.is_file():
                raise RuntimeError("AMP checkpoint was not saved.")
            saved_state = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            if "scaler" not in saved_state or saved_state["scaler"] != run["trainer"].scaler.state_dict():
                raise RuntimeError("AMP scaler state was not saved correctly.")

            _seed_everything(config["experiment"]["seed"] + 1)
            resumed_run = _create_run(
                amp_config, 128, device, mixed_precision=True
            )
            resumed_schedulers = create_schedulers(
                resumed_run["optimizer_G"],
                resumed_run["optimizer_D_A"],
                resumed_run["optimizer_D_B"],
                total_epochs=amp_config["training"]["epochs"],
                decay_start=amp_config["training"]["decay_start"],
            )
            (
                epoch,
                _saved_config,
                _history,
                _metrics,
                replay_buffer_A,
                replay_buffer_B,
                scaler_state,
                rng_state,
            ) = load_checkpoint(
                checkpoint_path,
                resumed_run["model"],
                resumed_run["optimizer_G"],
                resumed_run["optimizer_D_A"],
                resumed_run["optimizer_D_B"],
                *resumed_schedulers,
                current_config=amp_config,
            )
            resumed_run["trainer"].pool_a.images = [
                image.to(device) for image in replay_buffer_A
            ]
            resumed_run["trainer"].pool_b.images = [
                image.to(device) for image in replay_buffer_B
            ]
            resumed_run["trainer"].scaler.load_state_dict(scaler_state)
            restore_rng_state(rng_state, resumed_run["train_loader"])
            if epoch != 0:
                raise RuntimeError(f"Unexpected checkpoint epoch: {epoch}")
            if resumed_run["trainer"].scaler.state_dict() != scaler_state:
                raise RuntimeError("AMP scaler state did not restore correctly.")
            if (
                len(resumed_run["trainer"].pool_a.images) != AMP_SMOKE_ITERATIONS
                or len(resumed_run["trainer"].pool_b.images) != AMP_SMOKE_ITERATIONS
            ):
                raise RuntimeError("Replay buffers did not restore from checkpoint.")

            resumed_run["model"].train()
            resumed_run["batch_iterator"] = iter(resumed_run["train_loader"])
            resumed_metrics = resumed_run["trainer"].train_step(
                _next_batch(resumed_run)
            )
            _assert_finite_losses(
                resumed_metrics, 128, "AMP", "post-resume", 1
            )

        print(
            "AMP smoke and checkpoint resume passed: 5 finite iterations, "
            f"scale {smoke_scale:g}, scaler/replay state restored, "
            "and one finite iteration completed after resume."
        )
        return {
            "status": "ok",
            "resolution": 128,
            "iterations": AMP_SMOKE_ITERATIONS,
            "finite_losses_verified": True,
            "amp_scaling_factor_after_smoke": smoke_scale,
            "checkpoint_saved": True,
            "checkpoint_resumed": True,
            "scaler_state_restored": True,
            "replay_buffers_restored": True,
            "finite_post_resume_iteration": True,
            "checkpoint_location": "temporary directory (removed after verification)",
        }
    finally:
        run = resumed_run = None
        gc.collect()
        torch.cuda.empty_cache()


def _format_duration(seconds):
    if seconds is None:
        return "unavailable"
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{int(hours)}h {int(minutes)}m {seconds:.1f}s"


def _print_result(result):
    resolution = result["resolution"]
    precision = result["precision"]
    if result["status"] == "oom":
        print(
            f"{resolution}x{resolution} {precision}: CUDA out of memory: "
            f"{result['error']}"
        )
        return

    print(
        f"{resolution}x{resolution} {precision}: "
        f"{result['average_seconds_per_iteration']:.4f} s/iteration, "
        f"{result['iterations_per_second']:.3f} iterations/s"
    )
    print(
        f"  Peak allocated {result['peak_allocated_mib']:.1f} MiB; "
        f"peak reserved {result['peak_reserved_mib']:.1f} MiB"
    )
    print(
        f"  Finite losses: yes; data loading included: yes; skipped optimizer "
        f"steps (warmup): {result['warmup_optimizer_steps_skipped']}; "
        f"(measured): {result['optimizer_steps_skipped']}"
    )
    if result["amp_scaling_factors"] is not None:
        print(f"  AMP scale factors: {result['amp_scaling_factors']}")
    for epochs, seconds in result["epoch_estimates_seconds"].items():
        print(
            f"  Estimated {epochs} epochs "
            f"({ITERATIONS_PER_EPOCH} iterations/epoch): "
            f"{_format_duration(seconds)}"
        )


def _compare_precisions(results):
    comparisons = {}
    for resolution in RESOLUTIONS:
        by_precision = {
            result["precision"]: result
            for result in results
            if result["resolution"] == resolution
        }
        fp32 = by_precision.get("FP32")
        amp = by_precision.get("AMP")
        if (
            fp32 is None
            or amp is None
            or fp32["status"] != "ok"
            or amp["status"] != "ok"
        ):
            comparisons[str(resolution)] = {
                "status": "unavailable",
                "reason": "Both precision runs must complete successfully.",
            }
            continue

        comparisons[str(resolution)] = {
            "status": "ok",
            "amp_speedup": (
                fp32["average_seconds_per_iteration"]
                / amp["average_seconds_per_iteration"]
            ),
            "allocated_memory_savings_mib": (
                fp32["peak_allocated_mib"] - amp["peak_allocated_mib"]
            ),
            "allocated_memory_savings_percent": (
                100
                * (fp32["peak_allocated_mib"] - amp["peak_allocated_mib"])
                / fp32["peak_allocated_mib"]
            ),
            "reserved_memory_savings_mib": (
                fp32["peak_reserved_mib"] - amp["peak_reserved_mib"]
            ),
            "reserved_memory_savings_percent": (
                100
                * (fp32["peak_reserved_mib"] - amp["peak_reserved_mib"])
                / fp32["peak_reserved_mib"]
            ),
            "amp_optimizer_steps_skipped": amp["optimizer_steps_skipped"],
        }
    return comparisons


def main():
    parser = argparse.ArgumentParser(
        description="Compare complete CycleGAN training iterations in FP32 and AMP."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT_DIR / "configs" / "grumpifycat.yaml",
        help="Training YAML config (default: configs/grumpifycat.yaml).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT_DIR / "experiments" / "benchmark_results" / "lsn_21_gpu_benchmark.json",
        help="Separate JSON report destination.",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this GPU benchmark cannot run.")

    config = load_config(_resolve_from_root(args.config))
    device = torch.device("cuda")
    device_properties = torch.cuda.get_device_properties(device)
    print(f"GPU: {device_properties.name}")
    print(
        "Settings: batch size 1, base channels 64, six residual blocks, "
        "cycle weight 10, identity weight 5, replay pool 50/domain."
    )
    print(
        "Optimizer: existing Adam implementation and config learning rates/betas; "
        "each precision/resolution uses a fresh model and optimizer."
    )
    print(
        f"Timing: {MEASURED_ITERATIONS} iterations after "
        f"{WARMUP_ITERATIONS} warmup iterations per configuration; the seed "
        "and DataLoader shuffle are reset for matching data sampling."
    )

    try:
        smoke_test = _run_amp_smoke_and_checkpoint_test(config, device)
    except torch.cuda.OutOfMemoryError as error:
        smoke_test = {
            "status": "oom",
            "error": str(error).strip(),
            "iterations": AMP_SMOKE_ITERATIONS,
        }
        gc.collect()
        torch.cuda.empty_cache()
        print(f"AMP smoke/checkpoint test ran out of CUDA memory: {error}")

    results = []
    for resolution in RESOLUTIONS:
        for precision, mixed_precision in PRECISIONS:
            try:
                result = _benchmark_configuration(
                    config,
                    resolution,
                    precision,
                    mixed_precision,
                    device,
                )
            except torch.cuda.OutOfMemoryError as error:
                result = {
                    "resolution": resolution,
                    "precision": precision.upper(),
                    "status": "oom",
                    "error": str(error).strip(),
                    "finite_losses_verified": None,
                    "data_loading_included": True,
                    "optimizer_steps_skipped": None,
                    "amp_scaling_factors": None,
                    "epoch_estimates_seconds": None,
                }
                gc.collect()
                torch.cuda.empty_cache()
            results.append(result)
            _print_result(result)

    comparisons = _compare_precisions(results)
    print("\nAMP relative to FP32:")
    for resolution, comparison in comparisons.items():
        if comparison["status"] != "ok":
            print(f"  {resolution}x{resolution}: unavailable")
            continue
        print(
            f"  {resolution}x{resolution}: "
            f"{comparison['amp_speedup']:.3f}x speedup; "
            f"allocated memory {comparison['allocated_memory_savings_mib']:.1f} MiB "
            f"({comparison['allocated_memory_savings_percent']:.1f}%) saved; "
            f"reserved memory {comparison['reserved_memory_savings_mib']:.1f} MiB "
            f"({comparison['reserved_memory_savings_percent']:.1f}%) saved."
        )

    report_path = _resolve_from_root(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": device_properties.name,
        "gpu_total_memory_mib": device_properties.total_memory / (1024**2),
        "configuration": {
            "resolutions": list(RESOLUTIONS),
            "precisions": [precision.upper() for precision, _ in PRECISIONS],
            "batch_size": BATCH_SIZE,
            "base_channels": BASE_CHANNELS,
            "residual_blocks": RESIDUAL_BLOCKS,
            "lambda_cycle": LAMBDA_CYCLE,
            "lambda_identity": LAMBDA_IDENTITY,
            "replay_pool_size_per_domain": POOL_SIZE,
            "warmup_iterations": WARMUP_ITERATIONS,
            "measured_iterations": MEASURED_ITERATIONS,
            "amp_smoke_iterations": AMP_SMOKE_ITERATIONS,
            "iterations_per_epoch": ITERATIONS_PER_EPOCH,
            "data_loading_included": True,
            "optimizer": "existing Adam settings from config",
            "same_seed_and_loader_settings_per_precision": True,
        },
        "amp_smoke_and_checkpoint_test": smoke_test,
        "results": results,
        "amp_vs_fp32": comparisons,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nBenchmark report saved to {report_path}")


if __name__ == "__main__":
    main()
