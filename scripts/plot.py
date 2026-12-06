"""Draw report figures from aggregated tables and features for the encoders in the manifest.

Read main.csv and gap.csv from --tables and features for A, B, C (small, seed 0,
100% of the data), and D. Use the same manifest that produced --tables.
The tables must contain test results for the same encoders as the manifest.
Each execution creates a new RESULTS_DIR/figures/<stamp>/ directory.

Draw the five figures based on CSVs first, followed by the t-SNE panel.
When computing t-SNE, save tsne_coords.npz with coordinates and labels for
all four panels, encoder IDs, and parameters. Use --tsne-coords <npz> to draw
the panel from that file without features or checkpoints. If neither features
nor --tsne-coords are available, skip t-SNE and print a warning.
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

EPILOG = """Exit codes:
  0  figures written; if features and --tsne-coords are both unavailable,
     write the five CSV-based figures and warn on stderr that t-SNE was skipped
  1  invalid input (tables, manifest, --tsne-coords, or features);
     if t-SNE computation fails, keep the five CSV-based figures already written
"""
TSNE_SEED = 0
TSNE_COORDS = "tsne_coords.npz"


def tsne_params(feature_dims: dict[str, int]) -> dict:
    """Record the evaluation.diagnostics.tsne_2d parameters used for each panel."""
    return {"fit_split": "train", "query_split": "test", "standardize": "fit on the training split",
            "pca_components": {k: min(50, d) for k, d in feature_dims.items()},
            "perplexity": 30, "random_state": TSNE_SEED, "sklearn": sklearn.__version__}


def tsne_inputs(ids: dict[str, str]):
    """Return test-set t-SNE embeddings, labels, and parameters after scaling with training features."""
    embeddings, labels, dims = {}, {}, {}
    for kind, encoder in ids.items():
        x_fit, _, _ = load_features(encoder, "train")
        x_test, y_test, _ = load_features(encoder, "test")
        embeddings[kind], labels[kind] = tsne_2d(x_fit, x_test, seed=TSNE_SEED), y_test
        dims[kind] = int(x_test.shape[1])
    return embeddings, labels, tsne_params(dims)


def png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300)  # 300 dpi at print size.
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
    parser.add_argument("--tables", type=Path, required=True, help="results/tables/<stamp> directory")
    parser.add_argument("--campaign", type=Path, default=Path("artifacts/campaign.csv"))
    parser.add_argument("--tsne-coords", type=Path, default=None,
                        help=f"reuse {TSNE_COORDS} from an earlier run to draw the t-SNE panel without features")
    args = parser.parse_args()

    with tracked("plot", sys.argv[1:]) as rec:
        try:
            if not (args.tables / "diagnostics_test.csv").is_file():
                raise ValueError(f"{args.tables} lacks test results (missing diagnostics_test.csv)")
            main_table = pd.read_csv(args.tables / "main.csv")
            gap = pd.read_csv(args.tables / "gap.csv")
            manifest = read_manifest(args.campaign)
            tabled = set(pd.read_csv(args.tables / "diagnostics_test.csv").encoder_id)
            if tabled != set(manifest.encoder_id):
                raise ValueError(f"{args.tables} does not match {args.campaign}: encoder IDs differ in "
                                 f"{sorted(tabled ^ set(manifest.encoder_id))}")
            ids = plots.tsne_encoder_ids(manifest)
            stored = None
            if args.tsne_coords is not None:
                stored = plots.load_tsne_coords(args.tsne_coords)
                if stored[2] != ids:
                    raise ValueError(f"{args.tsne_coords}: encoders {stored[2]} differ from those in the manifest {ids}")
            images = csv_figures(main_table, gap)
        except (ValueError, OSError) as exc:
            raise SystemExit(f"error: {exc}")  # Exit 1; tracked records the cause.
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
            # Compute and load paths use the same plotting call to produce identical pixels.
            write("tsne_panel.png", png_bytes(plots.plot_tsne_panel(embeddings, labels)))
        except FileNotFoundError as exc:
            print(f"warning: t-SNE skipped because features or checkpoints are missing ({exc}); "
                  f"use --tsne-coords <{TSNE_COORDS}> to draw the panel", file=sys.stderr)
        except (ValueError, OSError) as exc:
            print(out_dir)
            raise SystemExit(f"t-SNE error: {exc}")
        print(out_dir)


if __name__ == "__main__":
    main()
