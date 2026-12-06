"""Training configuration and run identity."""
import re
from dataclasses import dataclass, field

import protocol as P
import provenance


@dataclass
class TrainArgs:
    """Store all fields in config.json. Runs with matching experiment settings share an identity."""
    method: str  # "vicreg" | "distill"
    size: str  # Key in protocol.SIZES.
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
            raise ValueError(f"Invalid method: {self.method!r}")
        if self.size not in P.SIZES:
            raise ValueError(f"Invalid size {self.size!r}. Choose from {sorted(P.SIZES)}.")
        if not re.fullmatch(r"[A-Za-z0-9-]*", self.tag):
            raise ValueError(f"Invalid tag {self.tag!r}. Use only letters, digits, and '-'.")
        if self.unlabeled_frac not in P.UNLABELED_FRACS:
            raise ValueError(f"Invalid unlabeled_frac {self.unlabeled_frac!r}. Choose from {P.UNLABELED_FRACS}.")
        for name in ("epochs", "batch_size", "diag_every", "num_workers"):
            if getattr(self, name) < 1:
                raise ValueError(f"Invalid {name} {getattr(self, name)!r}. Use an integer >= 1.")
        if not self.lr > 0:
            raise ValueError(f"Invalid lr {self.lr!r}. Use a value > 0.")
        if not self.weight_decay >= 0:
            raise ValueError(f"Invalid weight_decay {self.weight_decay!r}. Use a value >= 0.")
        if not 0 <= self.warmup_epochs <= self.epochs:
            raise ValueError(f"Invalid warmup_epochs {self.warmup_epochs!r}. Use 0 <= warmup_epochs <= epochs ({self.epochs}).")


def run_name(a: TrainArgs) -> str:
    """Return a readable experiment name that changes with the learning rate or epoch count."""
    name = f"{a.method}_{a.size}_u{round(a.unlabeled_frac * 100)}_s{a.seed}_lr{a.lr:.0e}_e{a.epochs}"
    return f"{name}_{a.tag}" if a.tag else name


def run_id(a: TrainArgs, stamp: str | None = None) -> str:
    """Append the creation timestamp to the experiment name so each run has its own directory."""
    return f"{run_name(a)}__{stamp or provenance.utc_stamp()}"
