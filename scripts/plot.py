"""Figuras do relatório a partir das tabelas agregadas e das features do manifesto.

Lê `main.csv` e `gap.csv` de `--tables` e as features de A, B, C (pequeno, seed 0,
100% dos dados) e D, escolhidos no manifesto
(use o manifesto que gerou `--tables`). Recusa tabelas que não sejam do split test
ou cujos encoders não sejam os do manifesto.
Cada execução cria uma pasta nova `RESULTS_DIR/figures/<stamp>/`; nada é sobrescrito.

Ordem: primeiro as 5 figuras que vêm só dos CSVs; depois o painel t-SNE. Ao calcular
o t-SNE, grava também `tsne_coords.npz` (coordenadas e rótulos dos 4 painéis, ids dos
encoders, parâmetros). `--tsne-coords <npz>` desenha o painel desse arquivo, sem
features nem checkpoints. Sem features e sem `--tsne-coords`, o t-SNE é pulado com aviso.
"""
import argparse
import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import sklearn

import evaluation.plots as plots
from evaluation.aggregate import read_manifest
from evaluation.diagnostics import tsne_2d
from evaluation.features import load_features
from provenance import RESULTS_DIR, tracked, utc_stamp, write_new

EPILOG = """códigos de saída:
  0  figuras gravadas; inclui o caso sem features e sem --tsne-coords, em que só as
     5 figuras dos CSVs são gravadas e um aviso de t-SNE pulado sai no stderr
  1  erro de entrada (tabelas, manifesto, --tsne-coords ou features incompatíveis);
     se o erro vier do cálculo do t-SNE, as 5 figuras dos CSVs já gravadas ficam na pasta
"""
TSNE_SEED = 0
TSNE_COORDS = "tsne_coords.npz"


def tsne_params(feature_dims: dict[str, int]) -> dict:
    """Parâmetros de `evaluation.diagnostics.tsne_2d` usados em cada painel (registro, não configuração)."""
    return {"fit_split": "train", "query_split": "test", "standardize": "fit no treino",
            "pca_components": {k: min(50, d) for k, d in feature_dims.items()},
            "perplexity": 30, "random_state": TSNE_SEED, "sklearn": sklearn.__version__}


def tsne_inputs(ids: dict[str, str]):
    """Embeddings t-SNE (ajuste no treino, projeção do teste), rótulos do teste e parâmetros de cada painel."""
    embeddings, labels, dims = {}, {}, {}
    for kind, encoder in ids.items():
        x_fit, _, _ = load_features(encoder, "train")
        x_test, y_test, _ = load_features(encoder, "test")
        embeddings[kind], labels[kind] = tsne_2d(x_fit, x_test, seed=TSNE_SEED), y_test
        dims[kind] = int(x_test.shape[1])
    return embeddings, labels, tsne_params(dims)


def png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300)  # figuras no tamanho de impressão: 300 dpi no papel
    plt.close(fig)
    return buf.getvalue()


def csv_figures(main_table, gap) -> dict[str, bytes]:
    return {"label_efficiency.png": png_bytes(plots.plot_label_efficiency_grid(main_table)),
            "label_efficiency_small.png": png_bytes(plots.plot_label_efficiency(main_table, "small")),
            "label_efficiency_large.png": png_bytes(plots.plot_label_efficiency(main_table, "large")),
            "gap_vs_params.png": png_bytes(plots.plot_gap_vs_params(gap)),
            "ablation_grid.png": png_bytes(plots.plot_ablation_grid(gap))}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], epilog=EPILOG,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", type=Path, required=True, help="pasta results/tables/<stamp>")
    parser.add_argument("--campaign", type=Path, default=Path("artifacts/campaign.csv"))
    parser.add_argument("--tsne-coords", type=Path, default=None,
                        help=f"{TSNE_COORDS} de uma execução anterior: desenha o painel t-SNE dele, sem features")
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
            stored = None
            if args.tsne_coords is not None:
                stored = plots.load_tsne_coords(args.tsne_coords)
                if stored[2] != ids:
                    raise ValueError(f"{args.tsne_coords}: encoders {stored[2]} diferem dos do manifesto {ids}")
            images = csv_figures(main_table, gap)
        except (ValueError, OSError) as exc:
            raise SystemExit(f"erro: {exc}")  # código 1; `tracked` guarda a causa no log
        out_dir = RESULTS_DIR / "figures" / utc_stamp()

        def write(name, data):
            rec["outputs"].append(str(write_new(out_dir / name, data)))

        for name, data in images.items():
            write(name, data)
        try:
            if stored is not None:
                embeddings, labels, _, _ = stored
            else:
                embeddings, labels, params = tsne_inputs(ids)
                write(TSNE_COORDS, plots.tsne_coords_bytes(embeddings, labels, ids, params))
            # o mesmo desenho para coordenadas calculadas ou lidas: pixels idênticos
            write("tsne_panel.png", png_bytes(plots.plot_tsne_panel(embeddings, labels)))
        except FileNotFoundError as exc:
            print(f"aviso: t-SNE pulado, faltam features ou checkpoints ({exc}); "
                  f"use --tsne-coords <{TSNE_COORDS}> para desenhar o painel", file=sys.stderr)
        except (ValueError, OSError) as exc:
            print(out_dir)
            raise SystemExit(f"erro no t-SNE: {exc}")
        print(out_dir)


if __name__ == "__main__":
    main()
