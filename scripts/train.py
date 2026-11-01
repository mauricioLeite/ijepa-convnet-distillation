"""Treina um estudante (VICReg ou distilação) e grava o run em <out-root>/<run_id>/.

Nunca sobrescreve: se já existe um run concluído com a mesma configuração, não faz nada e sai
com código 3; se existe um incompleto, sai com código 1 e indica o comando de retomada.
"""
import argparse
import sys

import protocol as P
from provenance import RESULTS_DIR, tracked
from training.config import TrainArgs
from training.loop import run_training
from training.run_dir import create_run, find_runs, is_finished


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=["vicreg", "distill"], required=True)
    parser.add_argument("--size", choices=sorted(P.SIZES), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--unlabeled-frac", type=float, default=1.0, choices=P.UNLABELED_FRACS)
    parser.add_argument("--lr", type=float, default=P.LR)
    parser.add_argument("--epochs", type=int, default=P.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=P.BATCH_SIZE)
    parser.add_argument("--weight-decay", type=float, default=P.WEIGHT_DECAY)
    parser.add_argument("--warmup-epochs", type=int, default=P.WARMUP_EPOCHS)
    parser.add_argument("--diag-every", type=int, default=P.DIAG_EVERY)
    parser.add_argument("--tag", default="")
    parser.add_argument("--num-workers", type=int, default=P.NUM_WORKERS)
    parser.add_argument("--out-root", default=str(RESULTS_DIR / "runs"))
    args = parser.parse_args()
    try:
        a = TrainArgs(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))

    with tracked("train", sys.argv[1:]) as rec:
        existing = find_runs(a)
        finished = [d for d in existing if is_finished(d)]
        if finished:
            print(f"já concluído: {finished[0].name}")
            raise SystemExit(3)
        if existing:
            commands = "\n".join(f"  python scripts/resume.py {d}" for d in existing)
            raise SystemExit(f"erro: já existe run incompleto com esta configuração; para continuá-lo:\n{commands}")
        run_dir = create_run(a)
        rec["outputs"].append(str(run_dir))
        print(run_dir.name)
        run_training(a, run_dir)
        rec["outputs"].append(str(run_dir / "final.pt"))


if __name__ == "__main__":
    main()
