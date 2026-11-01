"""Agrega os probes dos encoders do manifesto em tabelas (`per_run`, `by_seed`, `main`, `gap`, diagnósticos).

Lê só o manifesto, o `config.json` dos runs listados e os CSVs listados; qualquer
incompatibilidade aborta antes de gravar. Cada execução cria uma pasta nova
`RESULTS_DIR/tables/<stamp>/`; nada é sobrescrito.
"""
import argparse
import sys
from pathlib import Path

import evaluation.aggregate as aggregate
from provenance import RESULTS_DIR, tracked, utc_stamp, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign", type=Path, default=Path("artifacts/campaign.csv"))
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()

    with tracked("aggregate", sys.argv[1:]) as rec:
        try:
            tables = aggregate.aggregate(args.campaign, args.split)
            tables[f"diagnostics_{args.split}"] = aggregate.collect_diagnostics(args.campaign, args.split)
        except (ValueError, OSError) as exc:
            raise SystemExit(f"erro: {exc}")  # código 1; `tracked` guarda a causa no log
        out_dir = RESULTS_DIR / "tables" / utc_stamp()
        for name, df in tables.items():
            rec["outputs"].append(str(write_new(out_dir / f"{name}.csv", df.to_csv(index=False))))
        print(out_dir)


if __name__ == "__main__":
    main()
