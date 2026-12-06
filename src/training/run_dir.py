"""Files persisted in `results/runs/<run_id>/`.

config.json is immutable. run.json records the status and attempts, train.log holds
the training log, and metrics.csv is append-only. run.json and last.pt are the only
files replaced in place, and both are replaced atomically. final.pt is written once.
"""
import csv
import glob
import io
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch

from provenance import get_logger, git_state, utc_stamp, write_json_atomic, write_new
from training.config import TrainArgs, run_id, run_name

METRICS_COLUMNS = ["attempt", "timestamp", "epoch", "step", "loss", "lr", "time_s",
                   "knn_val", "dim_std", "nmi_val", "ari_val"]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def create_run(a: TrainArgs, stamp: str | None = None) -> Path:
    """Create a run directory with config.json and run.json, raising FileExistsError if it already exists."""
    rid = run_id(a, stamp)
    run_dir = Path(a.out_root) / rid
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir()  # Fail if another run already owns this directory.
    write_new(run_dir / "config.json", json.dumps({"run_id": rid, "config": asdict(a)}, indent=2))
    write_json_atomic(run_dir / "run.json", {
        "run_id": rid, "created_at": utc_stamp(), "status": "created", "attempts": [],
    })
    return run_dir


def load_config(run_dir) -> TrainArgs:
    return TrainArgs(**_read_json(Path(run_dir) / "config.json")["config"])


def find_runs(a: TrainArgs) -> list[Path]:
    """Return run directories with matching experiment settings in creation order."""
    # out_root controls storage location and is excluded from the comparison.
    wanted = {k: v for k, v in asdict(a).items() if k != "out_root"}
    found = []
    for d in sorted(Path(a.out_root).glob(f"{glob.escape(run_name(a))}__*")):
        config = d / "config.json"
        if not config.is_file():
            continue
        saved = {k: v for k, v in _read_json(config)["config"].items() if k != "out_root"}
        if saved == wanted:
            found.append(d)
    return found


def incomplete_runs_message(runs: list[Path]) -> str:
    """Format the train.py error for matching runs that are all missing final.pt."""
    commands = "\n".join(f"  python scripts/resume.py {d}" for d in runs)
    return f"error: an incomplete run with this configuration already exists. To resume it:\n{commands}"


def is_finished(run_dir) -> bool:
    return (Path(run_dir) / "final.pt").exists()


def check_resumable(run_dir) -> None:
    """Reject finished or invalid runs. A run without last.pt restarts at epoch 1."""
    run_dir = Path(run_dir)
    if is_finished(run_dir):
        raise RuntimeError(f"Run already finished (final.pt exists): {run_dir}")
    if not (run_dir / "config.json").exists():
        raise FileNotFoundError(f"Run directory is missing config.json: {run_dir}")


def start_attempt(run_dir, start_epoch: int) -> int:
    """Record a new attempt in run.json and return its number, starting at 1."""
    if is_finished(run_dir):
        raise RuntimeError(f"Run already finished (final.pt exists): {run_dir}")
    path = Path(run_dir) / "run.json"
    run = _read_json(path)
    attempt = len(run["attempts"]) + 1
    run["attempts"].append({
        "attempt": attempt,
        "started_at": utc_stamp(),
        "finished_at": None,
        "status": "running",
        "start_epoch": start_epoch,
        "git": git_state(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    })
    run["status"] = "running"
    write_json_atomic(path, run)
    return attempt


def finish_attempt(run_dir, attempt: int, status: str, error: str | None = None) -> None:
    if status not in ("finished", "failed"):
        raise ValueError(f"Invalid status: {status!r}")
    path = Path(run_dir) / "run.json"
    run = _read_json(path)
    if not 1 <= attempt <= len(run["attempts"]):
        raise ValueError(f"Unknown attempt: {attempt}")
    entry = run["attempts"][attempt - 1]
    entry.update(finished_at=utc_stamp(), status=status, error=error)
    run["status"] = status
    write_json_atomic(path, run)


def _check_metrics_file(path: Path) -> None:
    """Reject appends to a metrics.csv with an unexpected header or a truncated last line."""
    with open(path, "rb") as f:
        header = f.readline().decode("utf-8").rstrip("\r\n")
        f.seek(-1, os.SEEK_END)
        last_byte = f.read(1)
    if header != ",".join(METRICS_COLUMNS):
        raise ValueError(f"Header of {path} does not match METRICS_COLUMNS: {header!r}")
    if last_byte != b"\n":
        raise ValueError(f"{path} lacks a trailing newline (possibly an interrupted write)")


def append_metrics(run_dir, row: dict) -> None:
    """Append a row to metrics.csv, writing the header on the first write only."""
    path = Path(run_dir) / "metrics.csv"
    row = {"timestamp": utc_stamp(), **row}
    unknown = set(row) - set(METRICS_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown columns in metrics: {sorted(unknown)}")
    new_file = not path.exists() or path.stat().st_size == 0
    if not new_file:
        _check_metrics_file(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())  # Persist metrics so they stay current with last.pt after a crash.


def read_metrics(run_dir) -> pd.DataFrame:
    """Return the latest attempt's row for each epoch, retaining earlier attempts in the file."""
    path = Path(run_dir) / "metrics.csv"
    if not path.exists():
        return pd.DataFrame(columns=METRICS_COLUMNS)
    df = pd.read_csv(path)
    df = df.sort_values(["epoch", "attempt"], kind="stable")
    return df.drop_duplicates("epoch", keep="last").reset_index(drop=True)


def save_last(run_dir, state: dict) -> None:
    """Replace last.pt atomically to protect the previous checkpoint if the write is interrupted."""
    path = Path(run_dir) / "last.pt"
    tmp = path.with_name("last.pt.tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_last(run_dir) -> dict:
    # This local checkpoint stores NumPy arrays and random module tuples alongside weights.
    return torch.load(Path(run_dir) / "last.pt", map_location="cpu", weights_only=False)


def save_final(run_dir, state: dict) -> None:
    """Write final.pt once, raising FileExistsError if it already exists."""
    buf = io.BytesIO()
    torch.save(state, buf)
    write_new(Path(run_dir) / "final.pt", buf.getvalue())


def run_logger(run_dir) -> logging.Logger:
    run_dir = Path(run_dir)
    # Key by path so matching run IDs under different roots get separate loggers.
    return get_logger(f"run:{run_dir.resolve()}", run_dir / "train.log")
