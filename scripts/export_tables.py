"""Export LaTeX tables for the report as tabular environments included with \\input.

Read only the CSVs in --tables (from aggregate.py), the inference JSON passed to
--benchmark, the --campaign manifest, and the run files from --runs (config.json,
run.json, and metrics.csv). Write to a new RESULTS_DIR/latex/<stamp>/ directory
with numbers.txt, which records values cited in the report and exact cost totals.
Existing outputs are preserved.

Wall-clock cost sums finished_at minus started_at for each attempt in run.json.
An interrupted attempt counts through its last epoch recorded in metrics.csv.
Epoch-only cost sums time_s. The I-JEPA paper reports a fixed teacher pretraining
cost of 1,200 A100 GPU-hours.
"""
import argparse
import json
import sys
from pathlib import Path

import evaluation.latex_tables as lt
from provenance import RESULTS_DIR, tracked, utc_stamp, write_new

EPILOG = """Exit codes:
  0  tables written
  1  missing or inconsistent input (nothing written)
  3  output directory for this timestamp already exists (nothing written)"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EPILOG,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", type=Path, required=True, help="directory containing the CSVs from aggregate.py")
    parser.add_argument("--benchmark", type=Path, required=True, help="inference benchmark JSON")
    parser.add_argument("--campaign", type=Path, default=Path("artifacts/campaign.csv"))
    parser.add_argument("--runs", type=Path, default=None, help="run directory (default: RESULTS_DIR/runs)")
    args = parser.parse_args()
    runs = args.runs if args.runs is not None else RESULTS_DIR / "runs"

    with tracked("export_tables", sys.argv[1:]) as rec:
        try:
            tables = lt.load_tables(args.tables)
            bench = json.loads(args.benchmark.read_text(encoding="utf-8"))
            campaign_runs, tagged_runs = lt.load_runs(args.campaign, runs)
            texts, notes = lt.build(tables, bench, campaign_runs, tagged_runs)
        except (ValueError, KeyError, OSError) as exc:
            # Use str() to show the path for OSError and label a missing key explicitly.
            detail = f"missing key {exc}" if isinstance(exc, KeyError) else str(exc)
            raise SystemExit(f"error: {detail}")  # Exit 1; tracked records the cause.
        out_dir = RESULTS_DIR / "latex" / utc_stamp()
        if out_dir.exists():
            print(f"already exists: {out_dir}", file=sys.stderr)
            raise SystemExit(3)
        sources = [f"tables: {args.tables}", f"benchmark: {args.benchmark}", f"campaign: {args.campaign}",
                   f"runs: {runs}"]
        for name in lt.TABLE_NAMES:
            rec["outputs"].append(str(write_new(out_dir / f"{name}.tex", texts[name])))
        rec["outputs"].append(str(write_new(out_dir / "numbers.txt", "\n".join(sources + [""] + notes) + "\n")))
        print(out_dir)


if __name__ == "__main__":
    main()
