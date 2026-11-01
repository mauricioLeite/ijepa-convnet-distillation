"""Retoma um run interrompido a partir do config.json e do last.pt da pasta.

Aceita só a pasta do run: outro lr ou outras épocas são outro run (scripts/train.py).
Run já concluído: não faz nada e sai com código 3.
"""
import argparse
import sys
from pathlib import Path

from provenance import tracked
from training.loop import run_training
from training.run_dir import check_resumable, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()

    with tracked("resume", sys.argv[1:]) as rec:
        try:
            check_resumable(args.run_dir)
        except RuntimeError as exc:  # run concluído: nada a fazer
            print(exc)
            raise SystemExit(3)
        except FileNotFoundError as exc:
            raise SystemExit(f"erro: {exc}")
        rec["outputs"].append(str(args.run_dir))
        run_training(load_config(args.run_dir), args.run_dir)
        rec["outputs"].append(str(args.run_dir / "final.pt"))


if __name__ == "__main__":
    main()
