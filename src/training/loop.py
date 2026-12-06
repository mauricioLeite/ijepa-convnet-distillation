"""Shared training step for B, C, and the benchmark, plus the resumable training loop."""
import fcntl
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from dataset.loaders import supervised_loader
from evaluation.diagnostics import representation_diagnostics
from evaluation.extract import extract_features
from protocol import NUM_WORKERS
from training.run_dir import (append_metrics, check_resumable, finish_attempt, load_last, run_logger,
                              save_final, save_last, start_attempt)


def build_optimizer(params, lr: float, weight_decay: float) -> torch.optim.AdamW:
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def build_scheduler(opt, total_steps: int, warmup_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
    """Increase linearly from 0 to 1 over `warmup_steps`, then decay to 0 by `total_steps` with a cosine schedule."""
    def factor(s: int) -> float:
        if s < warmup_steps:
            return (s + 1) / warmup_steps
        return 0.5 * (1 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def to_device(batch, device):
    """Move tensors in nested lists or tuples to `device`, using `channels_last` for 4-D tensors."""
    if isinstance(batch, torch.Tensor):
        batch = batch.to(device)
        return batch.contiguous(memory_format=torch.channels_last) if batch.ndim == 4 else batch
    if isinstance(batch, (list, tuple)):
        return type(batch)(to_device(b, device) for b in batch)
    return batch


def train_step(batch, backbone, projector, compute_loss, opt, sch, device) -> torch.Tensor:
    """Take one optimization step. On CUDA, `compute_loss` runs under bf16 autocast.

    `compute_loss` must disable autocast for its own float32 loss calculation.
    """
    batch = to_device(batch, device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
        loss = compute_loss(batch, backbone, projector)
    assert loss.dtype == torch.float32, f"Expected a float32 loss, got {loss.dtype}"
    loss.backward()
    opt.step()
    sch.step()
    opt.zero_grad(set_to_none=True)
    return loss.detach()


def run_diagnostics(backbone, device, num_workers: int = NUM_WORKERS) -> dict[str, float]:
    """Fit diagnostics on the training split and query the validation split.

    Extract features fresh because intermediate weights have no cache identity.
    Restore the backbone to training mode afterward.
    """
    try:
        x_fit, y_fit = extract_features(backbone, supervised_loader("train", num_workers=num_workers), device)
        x_query, y_query = extract_features(backbone, supervised_loader("val", num_workers=num_workers), device)
    finally:
        backbone.train()
    d = representation_diagnostics(x_fit, y_fit, x_query, y_query)
    return {"knn_val": d["knn"], "dim_std": d["dim_std"], "nmi_val": d["nmi"], "ari_val": d["ari"]}


def _all_finite(*modules) -> bool:
    """Return whether all floating-point weights and buffers in the modules are finite."""
    return all(torch.isfinite(t).all() for m in modules for t in m.state_dict().values() if t.is_floating_point())


def _rng_state() -> dict:
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": np.random.get_state(), "random": random.getstate()}


def _set_rng_state(rng: dict) -> None:
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    np.random.set_state(rng["numpy"])
    random.setstate(rng["random"])


def train_loop(a, run_dir, backbone, projector, loader, compute_loss, diagnostics_fn=None, device=None) -> Path:
    """Train or resume the run in `run_dir` and return that directory.

    At the end of each epoch, `last.pt` saves the state needed to resume the run as if training
    had continued uninterrupted. A non-finite loss or weight raises FloatingPointError and
    leaves the previous checkpoint in place.
    """
    diagnostics_fn = diagnostics_fn or run_diagnostics  # Resolve at call time so tests can patch run_diagnostics.
    run_dir = Path(run_dir)
    check_resumable(run_dir)  # Reject finished runs before changing anything.
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    backbone.to(device, memory_format=torch.channels_last)
    projector.to(device)
    opt = build_optimizer(list(backbone.parameters()) + list(projector.parameters()), a.lr, a.weight_decay)
    steps_per_epoch = len(loader)  # The scheduler advances and tracks warmup and duration in steps.
    sch = build_scheduler(opt, a.epochs * steps_per_epoch, a.warmup_epochs * steps_per_epoch)

    start_epoch = 1
    if (run_dir / "last.pt").exists():
        last = load_last(run_dir)
        if last["epoch"] > a.epochs:
            raise ValueError(f"last.pt is at epoch {last['epoch']}, beyond epochs={a.epochs}")
        backbone.load_state_dict(last["backbone"])
        projector.load_state_dict(last["projector"])
        opt.load_state_dict(last["optimizer"])
        sch.load_state_dict(last["scheduler"])
        loader.generator.set_state(last["loader_generator"])
        _set_rng_state(last["rng"])
        start_epoch = last["epoch"] + 1

    logger = run_logger(run_dir)
    writer = SummaryWriter(run_dir / "tb")  # Set up the writer before recording a running attempt.
    attempt = start_attempt(run_dir, start_epoch)
    logger.info("%s run %s at epoch %d of %d (device %s)",
                "Resuming" if start_epoch > 1 else "Starting", run_dir.name, start_epoch, a.epochs, device)
    try:
        for epoch in range(start_epoch, a.epochs + 1):
            t0 = time.time()
            backbone.train()
            projector.train()
            loss_sum = torch.zeros((), device=device)  # Accumulate on the device to avoid synchronizing each step.
            for batch in loader:
                loss_sum += train_step(batch, backbone, projector, compute_loss, opt, sch, device)
            loss = loss_sum.item() / steps_per_epoch
            if not math.isfinite(loss) or not _all_finite(backbone, projector):
                raise FloatingPointError(f"Non-finite loss or weights at epoch {epoch} (loss {loss})")
            time_s = time.time() - t0

            diag = {}
            if epoch % a.diag_every == 0 or epoch == a.epochs:
                backbone.eval()
                diag = diagnostics_fn(backbone, device)
                backbone.train()
            row = {"attempt": attempt, "epoch": epoch, "step": epoch * steps_per_epoch, "loss": loss,
                   "lr": opt.param_groups[0]["lr"], "time_s": time_s, **diag}
            append_metrics(run_dir, row)
            for name, value in row.items():
                if name not in ("attempt", "timestamp", "epoch", "step"):
                    writer.add_scalar(name, value, epoch)
            writer.flush()
            save_last(run_dir, {
                "epoch": epoch, "backbone": backbone.state_dict(), "projector": projector.state_dict(),
                "optimizer": opt.state_dict(), "scheduler": sch.state_dict(),
                "loader_generator": loader.generator.get_state(), "rng": _rng_state(),
            })
            logger.info("epoch %d/%d loss %.5f lr %.2e %.1fs %s", epoch, a.epochs, loss, row["lr"], time_s, diag or "")
        save_final(run_dir, {"backbone": backbone.state_dict(), "projector": projector.state_dict(),
                             "config": asdict(a), "run_id": run_dir.name, "epoch": a.epochs})
    except BaseException as exc:  # Record Ctrl-C as a failed attempt and keep last.pt.
        logger.exception("Attempt %d failed", attempt)
        finish_attempt(run_dir, attempt, "failed", repr(exc))
        raise
    finally:
        writer.close()
    finish_attempt(run_dir, attempt, "finished")
    logger.info("Finished run %s", run_dir.name)
    return run_dir


def run_training(a, run_dir, device=None) -> Path:
    """Train or resume B and C with a method-specific `build` function.

    `scripts/train.py` and `scripts/resume.py` use this function. Resolve the device before
    `build` so C can place the teacher there on creation. Command-line training requires a
    GPU for comparable results. A lock on config.json prevents two processes from training
    the same run.
    """
    from training import distill, vicreg  # Defer importing transformers until training begins.
    device = torch.device(device or "cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No GPU available. CPU training would yield incomparable results.")
    run_dir = Path(run_dir)
    build = {"vicreg": vicreg.build, "distill": distill.build}[a.method]
    with open(run_dir / "config.json", "rb") as lock:  # The kernel releases the lock if the process dies.
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another process is already training {run_dir}") from None
        backbone, projector, loader, compute_loss = build(a, device)
        return train_loop(a, run_dir, backbone, projector, loader, compute_loss, device=device)
