"""Build the artifacts/campaign.csv manifest from completed runs in --runs-root.

List untagged runs with final.pt, random_* encoders, and the teacher. Validate
trained runs against the protocol grid. Unexpected runs always fail validation.
Missing runs are allowed with --partial for a rehearsal. If the manifest already
exists, leave it intact and exit with code 3.
"""
import argparse
import sys
from pathlib import Path

import evaluation.aggregate as aggregate
import protocol as P
from provenance import tracked, write_new

CAMPAIGN_PATH = Path("artifacts/campaign.csv")
# Trained runs in the grid (B and C), one untrained encoder per size and seed, and one teacher.
FULL_CAMPAIGN = (len(aggregate.TRAINED) * sum(len(seeds) for seeds in P.SEEDS.values()) * len(P.UNLABELED_FRACS)
                 + sum(len(seeds) for seeds in P.SEEDS.values()) + 1)


def grid_keys(df):
    """Return the expected (kind, size, seed, unlabeled_frac) keys and those found in trained runs."""
    expected = {(m, size, seed, frac) for m in aggregate.TRAINED for size in P.SIZES
                for seed in P.SEEDS[size] for frac in P.UNLABELED_FRACS}
    trained = df[df.kind.isin(aggregate.TRAINED)]
    found = {(r.kind, r.size, int(r.seed), r.unlabeled_frac) for r in trained.itertuples()}
    return expected, found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", type=Path, default=None, help="default: RESULTS_DIR/runs")
    parser.add_argument("--out", type=Path, default=CAMPAIGN_PATH)
    parser.add_argument("--partial", action="store_true",
                        help="allow missing runs (E12 rehearsal); unexpected runs are always rejected")
    args = parser.parse_args()

    with tracked("make_campaign", sys.argv[1:]) as rec:
        if args.out.exists():
            print(f"already exists; nothing done: {args.out}")
            print("move the existing file before regenerating:")
            print(f"  python -c \"from provenance import supersede; supersede({str(args.out)!r})\"")
            raise SystemExit(3)
        try:
            df = aggregate.campaign_rows(args.runs_root)
        except (ValueError, OSError) as exc:
            raise SystemExit(f"error: {exc}")  # Exit 1; tracked records the cause.
        expected, found = grid_keys(df)
        extra, missing = sorted(found - expected), sorted(expected - found)
        if extra:
            raise SystemExit(f"error: runs outside the protocol grid (kind, size, seed, unlabeled_frac): {extra}")
        if missing and not args.partial:
            raise SystemExit(f"error: missing completed runs (kind, size, seed, unlabeled_frac): {missing}\n"
                             "use --partial only for the rehearsal")
        try:
            aggregate.check_trained(df, aggregate.RUNS_ROOT if args.runs_root is None else args.runs_root)
        except (ValueError, OSError) as exc:
            raise SystemExit(f"error: {exc}")
        if missing:
            print(f"missing (--partial): {missing}")
        rec["outputs"].append(str(write_new(args.out, df.to_csv(index=False))))
        print(df.groupby(["kind", "unlabeled_frac"], dropna=False).size().rename("encoders").to_string())
        print(f"total: {len(df)} encoders (full campaign: {FULL_CAMPAIGN})")
        print(f"manifest: {args.out}")


if __name__ == "__main__":
    main()
