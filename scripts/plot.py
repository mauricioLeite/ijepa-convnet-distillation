"""Figuras do relatório a partir das tabelas agregadas e das features do manifesto.

Lê `main.csv` e `gap.csv` de `--tables` e as features de A, B, C (pequeno, seed 0,
100% dos dados) e D, escolhidos no manifesto
(use o manifesto que gerou `--tables`). Recusa tabelas que não sejam do split test
ou cujos encoders não sejam os do manifesto.
Cada execução cria uma pasta nova `RESULTS_DIR/figures/<stamp>/`; nada é sobrescrito.
"""
import argparse
import io
import sys
from pathlib import Path

import pandas as pd

import evaluation.plots as plots
from evaluation.aggregate import read_manifest
from evaluation.diagnostics import tsne_2d
from evaluation.features import load_features
from provenance import RESULTS_DIR, tracked, utc_stamp, write_new


def tsne_inputs(ids: dict[str, str]):
    """Embeddings t-SNE (ajuste no treino, projeção do teste) e rótulos do teste de cada painel."""
    embeddings, labels = {}, {}
    for kind, encoder in ids.items():
        x_fit, _, _ = load_features(encoder, "train")
        x_test, y_test, _ = load_features(encoder, "test")
        embeddings[kind], labels[kind] = tsne_2d(x_fit, x_test, seed=0), y_test
    return embeddings, labels


def png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tables", type=Path, required=True, help="pasta results/tables/<stamp>")
    parser.add_argument("--campaign", type=Path, default=Path("artifacts/campaign.csv"))
    args = parser.parse_args()

    with tracked("plot", sys.argv[1:]) as rec:
        try:
            if not (args.tables / "diagnostics_test.csv").is_file():
                raise ValueError(f"{args.tables} não é uma agregação do teste (falta diagnostics_test.csv)")
            main_table = pd.read_csv(args.tables / "main.csv")
            gap = pd.read_csv(args.tables / "gap.csv")
            manifest = read_manifest(args.campaign)
            tabled = set(pd.read_csv(args.tables / "diagnostics_test.csv").encoder_id)
            if tabled != set(manifest.encoder_id):
                raise ValueError(f"{args.tables} não vem de {args.campaign}: encoder_id difere em "
                                 f"{sorted(tabled ^ set(manifest.encoder_id))}")
            ids = plots.tsne_encoder_ids(manifest)
            embeddings, labels = tsne_inputs(ids)
            figures = {"label_efficiency_small.png": plots.plot_label_efficiency(main_table, "small"),
                       "label_efficiency_large.png": plots.plot_label_efficiency(main_table, "large"),
                       "gap_vs_params.png": plots.plot_gap_vs_params(gap),
                       "ablation_grid.png": plots.plot_ablation_grid(gap),
                       "tsne_panel.png": plots.plot_tsne_panel(embeddings, labels)}
            images = {name: png_bytes(fig) for name, fig in figures.items()}
        except (ValueError, OSError) as exc:
            raise SystemExit(f"erro: {exc}")  # código 1; `tracked` guarda a causa no log
        out_dir = RESULTS_DIR / "figures" / utc_stamp()
        for name, data in images.items():
            rec["outputs"].append(str(write_new(out_dir / name, data)))
        print(out_dir)


if __name__ == "__main__":
    main()
