"""Run representation diagnostics for one encoder (k-NN, per-dimension standard deviation, NMI, ARI).

Fit on the training split and evaluate on --split. If the output CSV already
exists, leave it intact and exit with code 3.
"""
import argparse
import json
import sys

import pandas as pd

from evaluation.diagnostics import representation_diagnostics
from evaluation.features import features_dir, load_features
from evaluation.probes import probes_path
from provenance import tracked, utc_stamp, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--encoder-id", required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    args = parser.parse_args()

    with tracked("diagnose", sys.argv[1:]) as rec:
        out = probes_path(args.encoder_id, args.split, "_diagnostics")
        if out.exists():
            print(f"already exists; nothing done: {out}")
            print("move the existing file before regenerating:")
            print(f"  python -c \"from provenance import supersede; supersede({str(out)!r})\"")
            raise SystemExit(3)
        x_fit, y_fit, _ = load_features(args.encoder_id, "train")
        x_query, y_query, _ = load_features(args.encoder_id, args.split)
        meta = json.loads((features_dir(args.encoder_id) / "train.json").read_text(encoding="utf-8"))
        scores = representation_diagnostics(x_fit, y_fit, x_query, y_query)
        row = dict(encoder_id=args.encoder_id, kind=meta["kind"], size=meta["size"], seed=meta["seed"],
                   unlabeled_frac=meta["unlabeled_frac"], split=args.split, **scores, created_at=utc_stamp())
        rec["outputs"].append(str(write_new(out, pd.DataFrame([row]).to_csv(index=False))))
        print({k: row[k] for k in ("knn", "dim_std", "nmi", "ari")})


if __name__ == "__main__":
    main()
