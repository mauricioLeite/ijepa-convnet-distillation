"""Resume an interrupted run from config.json and last.pt in its directory.

Pass the run directory. To change the learning rate or epoch count, start a new
run with scripts/train.py. If the run is complete, exit with code 3.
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
        except RuntimeError as exc:  # The run is already complete.
            print(exc)
            raise SystemExit(3)
        except FileNotFoundError as exc:
            raise SystemExit(f"error: {exc}")
        rec["outputs"].append(str(args.run_dir))
        run_training(load_config(args.run_dir), args.run_dir)
        rec["outputs"].append(str(args.run_dir / "final.pt"))


if __name__ == "__main__":
    main()
