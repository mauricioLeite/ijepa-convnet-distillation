"""Tudo que define um run de treino e a identidade do run."""
import re
from dataclasses import dataclass, field

import protocol as P
import provenance


@dataclass
class TrainArgs:
    """Vai inteiro para config.json: dois runs com os mesmos campos são o mesmo experimento."""
    method: str  # "vicreg" | "distill"
    size: str  # chave de protocol.SIZES
    seed: int
    unlabeled_frac: float = 1.0
    lr: float = P.LR
    epochs: int = P.EPOCHS
    batch_size: int = P.BATCH_SIZE
    weight_decay: float = P.WEIGHT_DECAY
    warmup_epochs: int = P.WARMUP_EPOCHS
    diag_every: int = P.DIAG_EVERY
    tag: str = ""
    num_workers: int = P.NUM_WORKERS
    out_root: str = field(default_factory=lambda: str(provenance.RESULTS_DIR / "runs"))

    def __post_init__(self):
        if self.method not in ("vicreg", "distill"):
            raise ValueError(f"method inválido: {self.method!r}")
        if self.size not in P.SIZES:
            raise ValueError(f"size inválido: {self.size!r}; use {sorted(P.SIZES)}")
        if not re.fullmatch(r"[A-Za-z0-9-]*", self.tag):
            raise ValueError(f"tag inválida: {self.tag!r}; use só letras, dígitos e '-'")
        if self.unlabeled_frac not in P.UNLABELED_FRACS:
            raise ValueError(f"unlabeled_frac inválido: {self.unlabeled_frac!r}; use {P.UNLABELED_FRACS}")
        for name in ("epochs", "batch_size", "diag_every", "num_workers"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} inválido: {getattr(self, name)!r}; use um inteiro >= 1")
        if not self.lr > 0:
            raise ValueError(f"lr inválido: {self.lr!r}; use um valor > 0")
        if not self.weight_decay >= 0:
            raise ValueError(f"weight_decay inválido: {self.weight_decay!r}; use um valor >= 0")
        if not 0 <= self.warmup_epochs <= self.epochs:
            raise ValueError(f"warmup_epochs inválido: {self.warmup_epochs!r}; use 0 <= warmup_epochs <= epochs ({self.epochs})")


def run_name(a: TrainArgs) -> str:
    """Nome legível do experimento; lr e épocas entram para que mudá-los mude a identidade."""
    name = f"{a.method}_{a.size}_u{round(a.unlabeled_frac * 100)}_s{a.seed}_lr{a.lr:.0e}_e{a.epochs}"
    return f"{name}_{a.tag}" if a.tag else name


def run_id(a: TrainArgs, stamp: str | None = None) -> str:
    """Nome do experimento mais o instante de criação: cada execução tem sua própria pasta."""
    return f"{run_name(a)}__{stamp or provenance.utc_stamp()}"
