"""Extract and cache features for a frozen encoder (untrained, teacher, or trained run).

Validate already extracted splits. If all exist and are valid, leave the cache
intact and exit with code 3. An identity mismatch exits with code 1.
"""
import argparse
import sys
from pathlib import Path

from evaluation.extract import extract_splits
from evaluation.features import SPLITS, encoder_id, features_dir
from protocol import NUM_WORKERS, SIZES, TEACHER_NORM
from provenance import tracked
from training.run_dir import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--kind", choices=["random", "teacher"])
    which.add_argument("--run", type=Path, help="results/runs/<run_id>")
    parser.add_argument("--size", choices=sorted(SIZES), help="with --kind random")
    parser.add_argument("--seed", type=int, help="with --kind random")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, required=True)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    args = parser.parse_args()
    if args.kind == "random" and (args.size is None or args.seed is None):
        parser.error("--kind random requires --size and --seed")
    if len(set(args.splits)) != len(args.splits):
        parser.error("--splits contains duplicates")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")

    with tracked("extract", sys.argv[1:]) as rec:
        if args.run is not None:
            kind, params = load_config(args.run).method, dict(run_dir=args.run)
        elif args.kind == "random":
            kind, params = "random", dict(size=args.size, seed=args.seed)
        else:
            kind, params = "teacher", dict(teacher_norm=TEACHER_NORM)
        out = features_dir(encoder_id(kind, **params))
        try:
            status = extract_splits(kind, args.splits, num_workers=args.num_workers, **params)
        except ValueError as exc:
            if out.is_dir():  # Offer a recovery hint if a cache directory exists.
                print(f"if the cache at {out} is stale, move it before extracting again:")
                print(f"  python -c \"from provenance import supersede; supersede({str(out)!r})\"")
            raise SystemExit(f"error: {exc}")  # Exit 1; tracked records the cause.
        for split, state in status.items():
            print(f"{split}: {'already exists and matches' if state == 'exists' else 'extracted'}")
            if state == "written":
                rec["outputs"] += [str(out / f"{split}.npz"), str(out / f"{split}.json")]
        if all(state == "exists" for state in status.values()):
            print(f"nothing done: {out}")
            raise SystemExit(3)


if __name__ == "__main__":
    main()
