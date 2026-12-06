"""Manage experiment output provenance and protect recorded data.

Provide output roots, timestamps, hashes, Git state, write-once output,
atomic run.json updates, archival moves, append-only execution tracking,
and logging. Independent of protocol.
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

# Read the output root environment variables here for the whole project.
RESULTS_DIR = Path(os.environ.get("MO433_RESULTS_DIR", "results"))
FEATURES_DIR = Path(os.environ.get("MO433_FEATURES_DIR", "features"))
EXECUTIONS_LOG = RESULTS_DIR / "executions.jsonl"


def utc_stamp() -> str:
    """Return a UTC timestamp in sortable basic ISO 8601 format (20261031T230442Z)."""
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


# Only code changes mark the run as dirty. The campaign can edit docs/ independently.
CODE_PATHS = ["src", "scripts", "tests", "pyproject.toml", "uv.lock", "Dockerfile", "docker-compose.yml"]


def git_state() -> dict:
    """Return the current commit and whether CODE_PATHS changed, with None for unavailable Git results."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--", *CODE_PATHS)
    return {
        "commit": commit.strip() if commit is not None else None,
        "dirty": bool(status.strip()) if status is not None else None,
    }


def _write_temp(directory: Path, name: str, data: bytes) -> Path:
    """Write data to a temporary file in the destination directory and return its path."""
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
    """Write data to a new path, raising FileExistsError if the destination exists.

    Publish the completed temporary file with os.link, which is atomic and
    fails if the destination already exists.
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
    """Replace path atomically using a temporary file and os.replace. Reserved for run.json."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _write_temp(path.parent, path.name, json.dumps(obj, indent=2).encode("utf-8"))
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def supersede(path) -> Path:
    """Move a file or directory into <parent>/_superseded/<name>__<stamp>."""
    path = Path(path)
    dest = path.parent / "_superseded" / f"{path.name}__{utc_stamp()}"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True)
    path.rename(dest)
    return dest


@contextlib.contextmanager
def tracked(command: str, argv: list[str]):
    """Append a record to EXECUTIONS_LOG when the block exits and propagate exceptions.

    The caller records outputs using rec["outputs"].append(str(path)).
    Status is "ok" for regular completion or SystemExit 0/None, "skipped" for
    SystemExit 3, and "failed" for other exceptions or exit codes with error = repr(exc).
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
    """Return a UTC logger for stdout and optionally append to log_file.

    Repeated calls with the same name reuse handlers.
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
