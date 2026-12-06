"""Probe cached features: select chooses C/gamma once, and run evaluates the probes.

If the output already exists, leave it intact and exit with code 3.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from dataset.splits import rbf_cap_indices
from evaluation.features import load_features
from evaluation.probes import probes_path, run_probes, save_probes, select_svm_params, svm_reference
from protocol import PROBES
from provenance import tracked, utc_stamp, write_new

SVM_PARAMS_PATH = Path("artifacts/svm_params.json")
PRELIM_SVM_PARAMS = {"linear_C": 1.0, "rbf_C": None, "rbf_gamma": None}  # Validation results without fixed C/gamma.


def refuse(path):
    print(f"already exists; nothing done: {path}")
    print("move the existing file before regenerating:")
    print(f"  python -c \"from provenance import supersede; supersede({str(path)!r})\"")
    raise SystemExit(3)


def select(args, rec):
    if args.out.exists():
        refuse(args.out)
    try:
        encoder = svm_reference(pd.read_csv(args.campaign))
    except (ValueError, OSError) as exc:
        raise SystemExit(f"error: {exc}")  # Exit 1; tracked records the cause.
    x, y, _ = load_features(encoder, "train")
    params = select_svm_params(x, y, rbf_subset=rbf_cap_indices())
    data = {"encoder_id": encoder, **params, "created_at": utc_stamp()}
    rec["outputs"].append(str(write_new(args.out, json.dumps(data, indent=2) + "\n")))
    print(json.dumps(data, indent=2))


def run(args, rec):
    prelim = args.svm_params is None
    suffix = "_prelim" if prelim else ""
    out = probes_path(args.encoder_id, args.split, suffix)
    if out.exists():
        refuse(out)
    if prelim:
        df = run_probes(args.encoder_id, args.split, PRELIM_SVM_PARAMS, probes=("knn", "linear"))
    else:
        df = run_probes(args.encoder_id, args.split, json.loads(args.svm_params.read_text(encoding="utf-8")),
                        probes=PROBES)
    rec["outputs"].append(str(save_probes(df, args.encoder_id, args.split, suffix)))
    print(df.groupby(["label_frac", "probe"])["acc"].mean().round(4).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_sel = sub.add_parser("select", help="choose C/gamma by cross-validation on the reference encoder")
    p_sel.add_argument("--campaign", type=Path, default=Path("artifacts/campaign.csv"))
    p_sel.add_argument("--out", type=Path, default=SVM_PARAMS_PATH)
    p_run = sub.add_parser("run", help="evaluate the probes for one encoder")
    p_run.add_argument("--encoder-id", required=True)
    p_run.add_argument("--split", choices=["val", "test"], required=True)
    p_run.add_argument("--svm-params", type=Path, help=f"fixed C/gamma, e.g. {SVM_PARAMS_PATH}")
    args = parser.parse_args()
    if args.cmd == "run" and args.split == "test" and args.svm_params is None:
        parser.error("--split test requires --svm-params (fixed C/gamma)")

    with tracked(f"probe {args.cmd}", sys.argv[1:]) as rec:
        (select if args.cmd == "select" else run)(args, rec)


if __name__ == "__main__":
    main()
