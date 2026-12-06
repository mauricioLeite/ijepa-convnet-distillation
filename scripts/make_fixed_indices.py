"""Generate fixed indices: splits.npz if absent, unlabeled50.npz, and rbf_cap10k.npz.

If either unlabeled50.npz or rbf_cap10k.npz already exists, leave all outputs
intact and exit with code 3.
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
from torchvision.datasets import EuroSAT

from dataset.splits import build_splits, make_stratified_subset
from protocol import FIXED_SUBSET_SEED, RBF_CAP, UNLABELED50_SIZE
from provenance import tracked, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    with tracked("make_fixed_indices", sys.argv[1:]) as rec:
        subsets = {"unlabeled50.npz": UNLABELED50_SIZE, "rbf_cap10k.npz": RBF_CAP}
        existing = [args.out_dir / name for name in subsets if (args.out_dir / name).exists()]
        if existing:
            print(f"already exists; nothing done: {', '.join(map(str, existing))}")
            print("move existing files before regenerating both subsets together:")
            print(f"  python -c \"from provenance import supersede; {'; '.join(f'supersede({str(p)!r})' for p in existing)}\"")
            raise SystemExit(3)

        splits_path = args.out_dir / "splits.npz"
        if not splits_path.exists():
            build_splits(out=splits_path)
            rec["outputs"].append(str(splits_path))

        targets = np.asarray(EuroSAT(root="data", download=True).targets)
        y_train = targets[np.load(splits_path)["train"]]
        for name, n in subsets.items():
            buf = io.BytesIO()
            np.savez(buf, train_rel=make_stratified_subset(y_train, n, seed=FIXED_SUBSET_SEED))
            rec["outputs"].append(str(write_new(args.out_dir / name, buf.getvalue())))


if __name__ == "__main__":
    main()
