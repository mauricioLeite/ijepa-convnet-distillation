"""Exporta as tabelas LaTeX do relatório (corpos `tabular` que as seções fazem \\input).

Lê só arquivos versionados: os CSVs de `--tables` (saída de `aggregate.py`), o JSON
de `--benchmark` (`benchmark.py`, inferência), o manifesto `--campaign` e os runs de
`--runs` (`config.json`, `run.json`, `metrics.csv`). Grava as tabelas em uma pasta
nova `RESULTS_DIR/latex/<stamp>/`, com `numbers.txt` (números citados no texto e as
somas exatas de custo). Nada é sobrescrito.

Custos: relógio = `finished_at - started_at` de cada tentativa em `run.json` (uma
tentativa interrompida conta até a última época que gravou em `metrics.csv`); só
épocas = soma de `time_s`. O pré-treino do professor (1200 GPU-h de A100) é a
constante publicada no artigo do I-JEPA.
"""
import argparse
import json
import sys
from pathlib import Path

import evaluation.latex_tables as lt
from provenance import RESULTS_DIR, tracked, utc_stamp, write_new

EPILOG = """códigos de saída:
  0  tabelas gravadas
  1  entrada ausente ou inconsistente (nada gravado)
  3  a pasta de saída deste carimbo já existe (nada gravado)"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EPILOG,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", type=Path, required=True, help="pasta de CSVs de aggregate.py")
    parser.add_argument("--benchmark", type=Path, required=True, help="JSON de benchmark de inferência")
    parser.add_argument("--campaign", type=Path, default=Path("artifacts/campaign.csv"))
    parser.add_argument("--runs", type=Path, default=None, help="pasta de runs (padrão: RESULTS_DIR/runs)")
    args = parser.parse_args()
    runs = args.runs if args.runs is not None else RESULTS_DIR / "runs"

    with tracked("export_tables", sys.argv[1:]) as rec:
        try:
            tables = lt.load_tables(args.tables)
            bench = json.loads(args.benchmark.read_text(encoding="utf-8"))
            campaign_runs, tagged_runs = lt.load_runs(args.campaign, runs)
            texts, notes = lt.build(tables, bench, campaign_runs, tagged_runs)
        except (ValueError, KeyError, OSError) as exc:
            # str() de OSError traz o caminho (repr não); KeyError sozinho seria só a chave entre aspas
            detail = f"chave ausente {exc}" if isinstance(exc, KeyError) else str(exc)
            raise SystemExit(f"erro: {detail}")  # código 1; `tracked` guarda a causa no log
        out_dir = RESULTS_DIR / "latex" / utc_stamp()
        if out_dir.exists():
            print(f"já existe: {out_dir}", file=sys.stderr)
            raise SystemExit(3)
        sources = [f"tables: {args.tables}", f"benchmark: {args.benchmark}", f"campaign: {args.campaign}",
                   f"runs: {runs}"]
        for name in lt.TABLE_NAMES:
            rec["outputs"].append(str(write_new(out_dir / f"{name}.tex", texts[name])))
        rec["outputs"].append(str(write_new(out_dir / "numbers.txt", "\n".join(sources + [""] + notes) + "\n")))
        print(out_dir)


if __name__ == "__main__":
    main()
