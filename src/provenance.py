"""Proteção dos dados do experimento: nada é apagado nem sobrescrito.

Raízes de saída, carimbos de tempo, hashes, estado do git, escrita sem
sobrescrita, escrita atômica de run.json, "supersede", registro append-only de
execuções (`tracked`) e logger. Não importa `protocol`.
"""
import contextlib
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

# Únicas leituras dessas variáveis no projeto.
RESULTS_DIR = Path(os.environ.get("MO433_RESULTS_DIR", "results"))
FEATURES_DIR = Path(os.environ.get("MO433_FEATURES_DIR", "features"))
EXECUTIONS_LOG = RESULTS_DIR / "execucoes.jsonl"


def utc_stamp() -> str:
    """Instante UTC em ISO 8601 básico (20261031T230442Z); ordena como string."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


# Só o código sujo importa para a proveniência: editar docs/ durante a campanha não suja os runs.
CODE_PATHS = ["src", "scripts", "tests", "pyproject.toml", "uv.lock", "Dockerfile", "docker-compose.yml"]


def git_state() -> dict:
    """Commit atual e se o código (`CODE_PATHS`) tem mudanças; `None` onde o git não responde."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--", *CODE_PATHS)
    return {
        "commit": commit.strip() if commit is not None else None,
        "dirty": bool(status.strip()) if status is not None else None,
    }


def _write_temp(directory: Path, name: str, data: bytes) -> Path:
    """Grava `data` em um temporário na pasta de destino e devolve o caminho."""
    with tempfile.NamedTemporaryFile(dir=directory, prefix=f".{name}.", suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.chmod(tmp, 0o644)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return tmp


def write_new(path, data: str | bytes) -> Path:
    """Cria `path` com `data`; levanta FileExistsError se já existir (nunca sobrescreve).

    O conteúdo é gravado em um temporário e publicado com `os.link`, que é
    atômico e falha se o destino existe: ninguém vê o arquivo pela metade.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode("utf-8")
    tmp = _write_temp(path.parent, path.name, data)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def write_json_atomic(path, obj) -> Path:
    """Regrava `path` por troca atômica (temporário + `os.replace`). Só para run.json."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _write_temp(path.parent, path.name, json.dumps(obj, indent=2).encode("utf-8"))
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def supersede(path) -> Path:
    """Move arquivo ou pasta para `<pasta>/_superseded/<nome>__<stamp>`; nunca apaga."""
    path = Path(path)
    dest = path.parent / "_superseded" / f"{path.name}__{utc_stamp()}"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True)
    path.rename(dest)
    return dest


@contextlib.contextmanager
def tracked(command: str, argv: list[str]):
    """Acrescenta uma linha em EXECUTIONS_LOG ao sair do bloco, e repropaga a exceção.

    Entrega `rec`; o chamador registra as saídas com `rec["outputs"].append(str(path))`.
    `status`: "ok" (sem exceção ou SystemExit 0/None), "skipped" (SystemExit 3, nada
    feito) ou "failed" (qualquer outra exceção ou código, com `error = repr(exc)`).
    """
    rec = {
        "command": command,
        "argv": list(argv),
        "started_at": utc_stamp(),
        "finished_at": None,
        "status": None,
        "error": None,
        "outputs": [],
        "git": git_state(),
    }
    try:
        yield rec
    except BaseException as exc:
        if isinstance(exc, SystemExit) and exc.code in (0, None):
            rec["status"] = "ok"
        elif isinstance(exc, SystemExit) and exc.code == 3:
            rec["status"] = "skipped"
        else:
            rec["status"], rec["error"] = "failed", repr(exc)
        raise
    else:
        rec["status"] = "ok"
    finally:
        rec["finished_at"] = utc_stamp()
        EXECUTIONS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(EXECUTIONS_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")


def get_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """Logger em UTC para stdout e, se dado, para `log_file` (append).

    Chamar de novo com o mesmo nome não duplica handlers.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fmt.converter = time.gmtime

    if not any(type(h) is logging.StreamHandler for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(fmt)
        logger.addHandler(handler)

    if log_file is not None:
        log_file = Path(log_file).absolute()
        if not any(getattr(h, "baseFilename", None) == str(log_file) for h in logger.handlers):
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
            handler.setFormatter(fmt)
            logger.addHandler(handler)
    return logger
