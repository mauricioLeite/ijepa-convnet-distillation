"""Tudo o que é persistido em `results/runs/<run_id>/`.

config.json (imutável), run.json (status e tentativas), train.log, metrics.csv
(append-only), last.pt (troca atômica) e final.pt (escrito uma única vez).
Nada aqui apaga ou sobrescreve dados: as únicas regravações são run.json e last.pt,
sempre por troca atômica.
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
    """Cria a pasta do run com config.json e run.json; FileExistsError se a pasta já existe."""
    rid = run_id(a, stamp)
    run_dir = Path(a.out_root) / rid
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir()  # falha se existir: nunca reaproveita a pasta de outro run
    write_new(run_dir / "config.json", json.dumps({"run_id": rid, "config": asdict(a)}, indent=2))
    write_json_atomic(run_dir / "run.json", {
        "run_id": rid, "created_at": utc_stamp(), "status": "created", "attempts": [],
    })
    return run_dir


def load_config(run_dir) -> TrainArgs:
    return TrainArgs(**_read_json(Path(run_dir) / "config.json")["config"])


def find_runs(a: TrainArgs) -> list[Path]:
    """Pastas do mesmo experimento (config idêntica), em ordem de criação."""
    # out_root é onde o run mora, não o que o define: fica fora da comparação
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
    """Texto de erro de train.py quando find_runs só acha runs sem final.pt."""
    commands = "\n".join(f"  python scripts/resume.py {d}" for d in runs)
    return (f"erro: já existe run incompleto com esta configuração; para continuá-lo:\n{commands}\n"
            "Atenção: os runs versionados no repositório (results/runs/) não trazem final.pt nem last.pt;\n"
            "num clone eles aparecem aqui como incompletos e não devem ser retomados (misturaria treino novo\n"
            "com resultados históricos). Para reproduzir, aponte MO433_RESULTS_DIR e MO433_FEATURES_DIR\n"
            "para uma raiz nova, p.ex.:\n"
            "  MO433_RESULTS_DIR=repro/results MO433_FEATURES_DIR=repro/features python scripts/train.py ...")


def is_finished(run_dir) -> bool:
    return (Path(run_dir) / "final.pt").exists()


def check_resumable(run_dir) -> None:
    """Recusa só run concluído; sem last.pt o treino recomeça da época 1."""
    run_dir = Path(run_dir)
    if is_finished(run_dir):
        raise RuntimeError(f"run já concluído (final.pt existe): {run_dir}")
    if not (run_dir / "config.json").exists():
        raise FileNotFoundError(f"não é uma pasta de run (sem config.json): {run_dir}")


def start_attempt(run_dir, start_epoch: int) -> int:
    """Registra uma nova tentativa em run.json e devolve seu número (1, 2, ...)."""
    if is_finished(run_dir):
        raise RuntimeError(f"run já concluído (final.pt existe): {run_dir}")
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
        raise ValueError(f"status inválido: {status!r}")
    path = Path(run_dir) / "run.json"
    run = _read_json(path)
    if not 1 <= attempt <= len(run["attempts"]):
        raise ValueError(f"tentativa inexistente: {attempt}")
    entry = run["attempts"][attempt - 1]
    entry.update(finished_at=utc_stamp(), status=status, error=error)
    run["status"] = status
    write_json_atomic(path, run)


def _check_metrics_file(path: Path) -> None:
    """Recusa acrescentar a um metrics.csv com cabeçalho diferente ou última linha cortada."""
    with open(path, "rb") as f:
        header = f.readline().decode("utf-8").rstrip("\r\n")
        f.seek(-1, os.SEEK_END)
        last_byte = f.read(1)
    if header != ",".join(METRICS_COLUMNS):
        raise ValueError(f"cabeçalho de {path} difere de METRICS_COLUMNS: {header!r}")
    if last_byte != b"\n":
        raise ValueError(f"{path} termina sem quebra de linha (escrita interrompida?)")


def append_metrics(run_dir, row: dict) -> None:
    """Acrescenta uma linha a metrics.csv; o cabeçalho entra só na primeira escrita."""
    path = Path(run_dir) / "metrics.csv"
    row = {"timestamp": utc_stamp(), **row}
    unknown = set(row) - set(METRICS_COLUMNS)
    if unknown:
        raise ValueError(f"colunas desconhecidas em metrics: {sorted(unknown)}")
    new_file = not path.exists() or path.stat().st_size == 0
    if not new_file:
        _check_metrics_file(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())  # last.pt é fsynced: as métricas não podem ficar atrás dele após uma queda


def read_metrics(run_dir) -> pd.DataFrame:
    """Uma linha por época: a da maior tentativa (as anteriores continuam no arquivo)."""
    path = Path(run_dir) / "metrics.csv"
    if not path.exists():
        return pd.DataFrame(columns=METRICS_COLUMNS)
    df = pd.read_csv(path)
    df = df.sort_values(["epoch", "attempt"], kind="stable")
    return df.drop_duplicates("epoch", keep="last").reset_index(drop=True)


def save_last(run_dir, state: dict) -> None:
    """Regrava last.pt por troca atômica: uma queda no meio não corrompe o checkpoint anterior."""
    path = Path(run_dir) / "last.pt"
    tmp = path.with_name("last.pt.tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_last(run_dir) -> dict:
    # weights_only=False: o estado inclui arrays do numpy e tuplas do random (arquivo nosso)
    return torch.load(Path(run_dir) / "last.pt", map_location="cpu", weights_only=False)


def save_final(run_dir, state: dict) -> None:
    """Escreve final.pt uma única vez; FileExistsError se já existe."""
    buf = io.BytesIO()
    torch.save(state, buf)
    write_new(Path(run_dir) / "final.pt", buf.getvalue())


def run_logger(run_dir) -> logging.Logger:
    run_dir = Path(run_dir)
    # a chave é o caminho: run_ids iguais em raízes diferentes não compartilham logger
    return get_logger(f"run:{run_dir.resolve()}", run_dir / "train.log")
