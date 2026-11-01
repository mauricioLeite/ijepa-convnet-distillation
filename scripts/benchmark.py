"""Mede parâmetros, FLOPs, latência de inferência e custo por passo de treino (B e C).

O passo de treino medido é o `training.loop.train_step`, o mesmo de `train_loop`.
Nunca sobrescreve: o nome de saída leva o carimbo de tempo; se existir, sai com erro.
"""
import argparse
import gc
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dataset.loaders import supervised_loader
from dataset.splits import load_splits
from evaluation.extract import extract_features
from evaluation.probes import knn_accuracy
from models.student import build_initialized_student, load_student_from_init
from models.teacher import IJepaTeacher
from protocol import BATCH_SIZE, LR, NUM_WORKERS, SIZES, STUDENT_SIZE, UNLABELED_FRACS, WEIGHT_DECAY
from provenance import RESULTS_DIR, tracked, utc_stamp, write_new
from training import distill, vicreg
from training.config import TrainArgs
from training.loop import build_optimizer, build_scheduler, train_step

ENCODERS = [f"random_{size}" for size in SIZES] + ["teacher"]
WARMUP_STEPS = 3


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def _peak_mb(device) -> float | None:
    return torch.cuda.max_memory_allocated() / 2**20 if torch.device(device).type == "cuda" else None


def _free(device):
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def env_info() -> dict:
    cuda = torch.cuda.is_available()
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=30).stdout.split()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        driver = None
    try:
        meminfo = {k: v for k, v in (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())}
        ram_gb = round(int(meminfo["MemTotal"].split()[0]) / 2**20, 1)
    except (OSError, KeyError, ValueError):
        ram_gb = None
    return dict(gpu=torch.cuda.get_device_name() if cuda else None, driver=driver, torch=torch.__version__,
                cuda=torch.version.cuda, cpu_threads=os.cpu_count(), ram_gb=ram_gb)


def measure_params_flops(encoder, input_size=STUDENT_SIZE, batch=1) -> dict:
    """Parâmetros e FLOPs de um forward (convenção de `FlopCounterMode`) em float32."""
    from torch.utils.flop_counter import FlopCounterMode

    encoder.eval()
    x = torch.randn(batch, 3, input_size, input_size, device=next(encoder.parameters()).device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        encoder(x)
    return dict(params=sum(p.numel() for p in encoder.parameters()), flops=fc.get_total_flops(),
                num_features=encoder.num_features, input_size=input_size)


def measure_latency(encoder, device, batch=BATCH_SIZE, input_size=STUDENT_SIZE, warmup=10, iters=50) -> dict:
    """Latência de um forward em bf16 (autocast só em CUDA); a entrada já está no device."""
    device = torch.device(device)
    encoder.eval()
    x = torch.randn(batch, 3, input_size, input_size, device=device)
    cuda = device.type == "cuda"
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
        for _ in range(warmup):
            encoder(x)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        _sync(device)
        start = time.perf_counter()
        for _ in range(iters):
            encoder(x)
        _sync(device)
        seconds = (time.perf_counter() - start) / iters
    return dict(batch=batch, ms_per_batch=1000 * seconds, images_per_s=batch / seconds, peak_mem_mb=_peak_mb(device),
                dtype="bf16", includes_resize_to_224=isinstance(encoder, IJepaTeacher), transfer_included=False,
                device_name=torch.cuda.get_device_name() if cuda else "cpu")


def _train_step_ms(build, args, steps, device) -> tuple[float, float | None]:
    """ms por passo e pico de memória de `training.loop.train_step` sobre os batches do loader de `build`."""
    backbone, projector, loader, compute_loss = build(args, device)
    if len(loader) < WARMUP_STEPS + steps:
        raise ValueError(f"o loader tem {len(loader)} batches; --steps {steps} pede {WARMUP_STEPS + steps}")
    backbone.to(device, memory_format=torch.channels_last)   # como train_loop; o professor já veio no device
    projector.to(device)
    backbone.train()
    projector.train()
    opt = build_optimizer([*backbone.parameters(), *projector.parameters()], LR, WEIGHT_DECAY)
    sch = build_scheduler(opt, total_steps=WARMUP_STEPS + steps, warmup_steps=1)
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    total = 0.0
    for i, batch in enumerate(itertools.islice(loader, WARMUP_STEPS + steps)):   # a espera pelo loader fica fora do tempo
        _sync(device)
        start = time.perf_counter()
        train_step(batch, backbone, projector, compute_loss, opt, sch, device)
        _sync(device)
        if i >= WARMUP_STEPS:
            total += time.perf_counter() - start
    return 1000 * total / steps, _peak_mb(device)


def _loader_img_s(loader, steps) -> float:
    batches = iter(loader)
    next(batches)                                            # a partida dos workers fica fora do tempo
    start = time.perf_counter()
    n = sum(len(b[0]) for b in itertools.islice(batches, steps))
    return n / (time.perf_counter() - start)


def measure_step_costs(size, batch=BATCH_SIZE, steps=20, unlabeled_frac=1.0, device="cuda") -> dict:
    """Custos de B (VICReg) e C (distilação) por passo, do professor, da extração e de um k-NN."""
    res = dict(env=env_info(), batch=batch, dtype="bf16")
    args = lambda method: TrainArgs(method=method, size=size, seed=0, unlabeled_frac=unlabeled_frac, batch_size=batch)

    backbone, projector, loader, _ = vicreg.build(args("vicreg"), device)
    res["steps_per_epoch"] = len(loader)
    if len(loader) < 1 + steps:
        raise ValueError(f"o loader tem {len(loader)} batches; --steps {steps} pede {1 + steps}")
    res["loader_only_img_s"] = _loader_img_s(loader, steps)   # loader de B (duas views por imagem); conta imagens
    del backbone, projector, loader
    _free(device)

    res["vicreg_step_ms"], res["vicreg_peak_mb"] = _train_step_ms(vicreg.build, args("vicreg"), steps, device)
    _free(device)

    teacher = IJepaTeacher().to(device)
    teacher_cost = measure_latency(teacher, device, batch, STUDENT_SIZE, warmup=WARMUP_STEPS, iters=steps)
    res["teacher_fwd_img_s"], res["teacher_peak_mb"] = teacher_cost["images_per_s"], teacher_cost["peak_mem_mb"]
    del teacher
    _free(device)

    res["distill_step_ms"], res["distill_peak_mb"] = _train_step_ms(distill.build, args("distill"), steps, device)
    _free(device)

    student = load_student_from_init(size, 0).to(device)
    start = time.perf_counter()
    feats, _ = extract_features(student, itertools.islice(supervised_loader("train", batch, NUM_WORKERS), steps), device)
    res["extract_img_s"] = len(feats) / (time.perf_counter() - start)   # inclui o loader e a partida dos workers
    del student
    _free(device)

    splits, _ = load_splits()                                # k-NN a 100% dos rótulos: só as formas importam
    rng = np.random.default_rng(0)
    d = SIZES[size][-1]
    x_fit, x_query = rng.normal(size=(len(splits["train"]), d)), rng.normal(size=(len(splits["val"]), d))
    start = time.perf_counter()
    knn_accuracy(x_fit, np.arange(len(x_fit)) % 10, x_query, np.arange(len(x_query)) % 10)
    res["probe_knn_s"] = time.perf_counter() - start
    return res


def _load_encoder(name):
    return IJepaTeacher() if name == "teacher" else build_initialized_student(name.removeprefix("random_"), 0)


def _measure_inference(args) -> dict:
    out = {"env": env_info(), "args": dict(encoders=args.encoders, batch=args.batch, warmup=args.warmup, iters=args.iters)}
    for name in args.encoders:
        encoder = _load_encoder(name).to(args.device)
        out[name] = {**measure_params_flops(encoder, STUDENT_SIZE), **measure_latency(
            encoder, args.device, args.batch, STUDENT_SIZE, args.warmup, args.iters)}
        print(f"{name}: {out[name]['images_per_s']:.1f} img/s, {out[name]['params']:,} parâmetros")
        del encoder
        _free(args.device)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--what", choices=["inference", "train"], required=True)
    parser.add_argument("--encoders", nargs="+", choices=ENCODERS, help="com --what inference")
    parser.add_argument("--batch", type=int, default=BATCH_SIZE)
    parser.add_argument("--warmup", type=int, default=10, help="com --what inference")
    parser.add_argument("--iters", type=int, default=50, help="com --what inference")
    parser.add_argument("--size", choices=sorted(SIZES), help="com --what train")
    parser.add_argument("--steps", type=int, default=20, help="com --what train")
    parser.add_argument("--unlabeled-frac", type=float, choices=UNLABELED_FRACS, default=1.0, help="com --what train")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "benchmark")
    args = parser.parse_args()
    if args.what == "inference" and not args.encoders:
        parser.error("--what inference exige --encoders")
    if args.what == "train" and args.size is None:
        parser.error("--what train exige --size")
    if min(args.batch, args.steps, args.iters) < 1 or args.warmup < 0:
        parser.error("--batch, --steps e --iters devem ser positivos e --warmup não negativo")

    with tracked("benchmark", sys.argv[1:]) as rec:
        try:
            if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
                raise ValueError("--device cuda, mas não há GPU disponível")
            if args.what == "inference":
                result, name = _measure_inference(args), f"inference_{utc_stamp()}.json"
            else:
                result = measure_step_costs(args.size, args.batch, args.steps, args.unlabeled_frac, args.device)
                result["args"] = dict(size=args.size, steps=args.steps, unlabeled_frac=args.unlabeled_frac, batch=args.batch)
                name = f"train_{args.size}_u{round(args.unlabeled_frac * 100)}_{utc_stamp()}.json"
            rec["outputs"].append(str(write_new(args.out_dir / name, json.dumps(result, indent=2) + "\n")))
        except (ValueError, FileNotFoundError, FileExistsError) as exc:
            raise SystemExit(f"erro: {exc}")
        print(rec["outputs"][-1])


if __name__ == "__main__":
    main()
