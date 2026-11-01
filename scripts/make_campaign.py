"""Gera o manifesto `artifacts/campaign.csv` a partir dos runs concluídos em `--runs-root`.

Lista os runs sem tag com `final.pt`, os `random_*` e o professor. Confere os runs
treinados contra a grade do protocolo: run fora da grade sempre falha; run faltando
falha, salvo com `--partial` (ensaio). Nunca sobrescreve: se o manifesto já existe,
não faz nada e sai com código 3.
"""
import argparse
import sys
from pathlib import Path

import evaluation.aggregate as aggregate
import protocol as P
from provenance import tracked, write_new

CAMPAIGN_PATH = Path("artifacts/campaign.csv")
# runs treinados da grade (B e C) + random (um por size e seed) + 1 professor
FULL_CAMPAIGN = (len(aggregate.TRAINED) * sum(len(seeds) for seeds in P.SEEDS.values()) * len(P.UNLABELED_FRACS)
                 + sum(len(seeds) for seeds in P.SEEDS.values()) + 1)


def grid_keys(df):
    """(kind, size, seed, unlabeled_frac) esperados pelo protocolo e os encontrados entre os treinados."""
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
                        help="aceita runs faltando (ensaio de E12); runs fora da grade nunca")
    args = parser.parse_args()

    with tracked("make_campaign", sys.argv[1:]) as rec:
        if args.out.exists():
            print(f"já existe, nada feito: {args.out}")
            print("para regenerar, mova antes:")
            print(f"  python -c \"from provenance import supersede; supersede({str(args.out)!r})\"")
            raise SystemExit(3)
        try:
            df = aggregate.campaign_rows(args.runs_root)
        except (ValueError, OSError) as exc:
            raise SystemExit(f"erro: {exc}")  # código 1; `tracked` guarda a causa no log
        expected, found = grid_keys(df)
        extra, missing = sorted(found - expected), sorted(expected - found)
        if extra:
            raise SystemExit(f"erro: runs fora da grade do protocolo (kind, size, seed, unlabeled_frac): {extra}")
        if missing and not args.partial:
            raise SystemExit(f"erro: faltam runs concluídos (kind, size, seed, unlabeled_frac): {missing}\n"
                             "use --partial só no ensaio")
        try:
            aggregate.check_trained(df, aggregate.RUNS_ROOT if args.runs_root is None else args.runs_root)
        except (ValueError, OSError) as exc:
            raise SystemExit(f"erro: {exc}")
        if missing:
            print(f"faltam (--partial): {missing}")
        rec["outputs"].append(str(write_new(args.out, df.to_csv(index=False))))
        print(df.groupby(["kind", "unlabeled_frac"], dropna=False).size().rename("encoders").to_string())
        print(f"total: {len(df)} encoders (campanha completa: {FULL_CAMPAIGN})")
        print(f"manifesto: {args.out}")


if __name__ == "__main__":
    main()
