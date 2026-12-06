"""Draw report figures from aggregated main and gap tables and t-SNE embeddings.

Each function returns a Figure for the script to save. Empty data cells are
left blank. tsne_coords_bytes and load_tsne_coords let the script redraw the
t-SNE panel from stored coordinates without feature files.
"""
import io
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import protocol as P
from models.student import count_parameters, make_student

LETTERS = {"random": "A", "vicreg": "B", "distill": "C", "teacher": "D"}
# Use English labels and decimal points for the paper figures.
KIND_NAMES = {"random": "Untrained", "vicreg": "VICReg", "distill": "Distilled", "teacher": "Teacher"}
# EuroSAT class indices follow the alphabetical directory order in torchvision.datasets.EuroSAT.classes.
EUROSAT_CLASSES = ("AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
                   "Pasture", "PermanentCrop", "Residential", "River", "SeaLake")
PERCENT = 100  # Convert accuracy and gains to percentages and percentage points for plotting.
# Use the colorblind-safe Okabe-Ito palette with a fixed color and marker for each kind.
COLORS = {"random": "#999999", "vicreg": "#E69F00", "distill": "#0072B2", "teacher": "#009E73"}
MARKERS = {"random": "o", "vicreg": "s", "distill": "^", "teacher": "D"}
LINEAR = "linear"
# The combined figure's zoom range contains all B, C, and D points and bars (85.3% to 97.1% in the final tables).
ZOOM_YLIM = (84, 98)
# Draw full-width figures at the paper's print width (6.5 in) with actual font sizes in points.
TEXT_WIDTH = 6.5
SMALL_FONT, FONT = 8, 9


def params_by_size():
    """Count parameters for each student architecture in P.SIZES."""
    return {s: count_parameters(make_student(s)) for s in P.SIZES}


def _params_label(n):
    """Format parameter counts in millions with a decimal point, for example '1.23 M'."""
    return f"{n / 1e6:.2f} M"


def _text_color(rgba):
    """Choose black or white based on higher WCAG contrast against the background rgba."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    luminance = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "black" if (luminance + 0.05) / 0.05 >= 1.05 / (luminance + 0.05) else "white"


U100_NOTE = "VICReg and distilled: u100"


def _yerr(std):
    """Return percentage-point error bars. A single seed has NaN standard deviation."""
    return None if std.isna().all() else std.fillna(0) * PERCENT


def _kind_label(kind):
    return KIND_NAMES[kind]


def _select(main, kind, size):
    """Select linear SVM rows for one kind. B/C use 100% of the data and D has no size."""
    rows = main[(main.kind == kind) & (main.probe == LINEAR)]
    if kind != "teacher":
        rows = rows[rows["size"] == size]
    if kind in ("vicreg", "distill"):
        rows = rows[rows.unlabeled_frac == 1.0]
    return rows.sort_values("label_frac")


def _draw_label_efficiency(ax, main, size, kinds=tuple(LETTERS), **style):
    """Draw one linear SVM test curve per kind against labeled fraction on a log axis. Pass style to errorbar."""
    for kind in kinds:
        rows = _select(main, kind, size)
        if rows.empty:
            continue
        ax.errorbar(rows.label_frac, rows["mean"] * PERCENT, yerr=_yerr(rows["std"]), color=COLORS[kind],
                    marker=MARKERS[kind], capsize=3, label=_kind_label(kind), **style)
    ax.set_xscale("log")
    ax.set_xticks(P.FRACS, [f"{f:.0%}" for f in P.FRACS])
    ax.minorticks_off()


def plot_label_efficiency(main, size):
    """Plot linear SVM test accuracy against labeled fraction, one curve per kind."""
    fig, ax = plt.subplots(figsize=(5, 4))
    _draw_label_efficiency(ax, main, size)
    ax.set_xlabel("Labeled fraction (log scale)")
    ax.set_ylabel("Linear SVM test accuracy (%)")
    ax.set_title(f"Label efficiency, {size} student\n({U100_NOTE})")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="center left")  # Keep the legend placement stable across label widths.
    fig.tight_layout()
    return fig


def plot_label_efficiency_grid(main, zoom=ZOOM_YLIM):
    """Plot A–D on the full scale above a zoom of B, C, and D, in columns for the two student sizes."""
    sizes = tuple(P.SIZES)
    fig, axes = plt.subplots(2, len(sizes), figsize=(TEXT_WIDTH, 5.6), sharey="row")
    for j, size in enumerate(sizes):
        top, bottom = axes[0, j], axes[1, j]
        _draw_label_efficiency(top, main, size, markersize=5)  # Smaller markers keep error bars visible.
        _draw_label_efficiency(bottom, main, size, kinds=("vicreg", "distill", "teacher"), markersize=5)
        top.axhspan(*zoom, color="0.92", zorder=0)  # Highlight the range enlarged below.
        bottom.set_ylim(*zoom)
        top.set_title(f"{size.capitalize()} student", fontsize=FONT)
        bottom.set_title(f"{size.capitalize()} student, zoom ({zoom[0]}–{zoom[1]}%)", fontsize=FONT)
        bottom.set_xlabel("Labeled fraction (log scale)", fontsize=FONT)
        for ax in (top, bottom):
            ax.tick_params(labelsize=SMALL_FONT)
            ax.grid(axis="y", color="0.85", linewidth=0.5)
    axes[0, 0].set_ylabel("Linear SVM test accuracy (%)", fontsize=FONT)
    axes[1, 0].set_ylabel("Linear SVM test accuracy (%)", fontsize=FONT)
    handles, names = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, names, loc="lower center", ncol=len(handles), fontsize=FONT,
                   title=U100_NOTE, title_fontsize=FONT, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig


def _gap_linear(gap):
    return gap[gap.probe == LINEAR]


def plot_gap_vs_params(gap):
    """Plot C−B against parameter count, one line per labeled fraction, with 100% of unlabeled data."""
    fig, ax = plt.subplots(figsize=(0.6 * TEXT_WIDTH, 3.0))  # Draw at the size used in the paper.
    rows = _gap_linear(gap)
    rows = rows[rows.unlabeled_frac == 1.0]
    params = params_by_size()
    for frac, cell in rows.groupby("label_frac"):
        cell = cell.assign(params=cell["size"].map(params)).sort_values("params")
        ax.errorbar(cell.params, cell.gap_mean * PERCENT, yerr=_yerr(cell.gap_std), marker="o", capsize=3,
                    label=f"{frac:.0%} of labels")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(list(params.values()), [_params_label(p) for p in params.values()])
    ax.minorticks_off()
    ax.set_xlabel("Student parameters (log scale)", fontsize=FONT)
    ax.set_ylabel("Gap over VICReg (pp, linear SVM)", fontsize=FONT)
    ax.tick_params(labelsize=SMALL_FONT)
    if ax.get_legend_handles_labels()[0]:  # The legend and paper caption identify the plot.
        ax.legend(fontsize=SMALL_FONT, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.08))  # Above zero.
    fig.tight_layout()
    return fig


def plot_ablation_grid(gap):
    """Plot C−B in percentage points by unlabeled fraction and student size at 100% labels, using linear SVM."""
    fracs, sizes = P.UNLABELED_FRACS, tuple(P.SIZES)
    rows = _gap_linear(gap)
    rows = rows[rows.label_frac == 1.0]
    params = params_by_size()
    values = np.full((len(fracs), len(sizes)), np.nan)
    texts = {}
    for i, u in enumerate(fracs):
        for j, s in enumerate(sizes):
            cell = rows[(rows.unlabeled_frac == u) & (rows["size"] == s)]
            if len(cell):
                r = cell.iloc[0]
                mean, std = r.gap_mean * PERCENT, r.gap_std * PERCENT
                values[i, j] = mean
                texts[i, j] = f"{mean:+.2f}" + ("" if np.isnan(std) else f" ± {std:.2f}")
    fig, ax = plt.subplots(figsize=(5, 4))
    limit = np.nanmax(np.abs(values)) if texts else 1.0
    image = ax.imshow(np.ma.masked_invalid(values), cmap="RdBu", vmin=-limit, vmax=limit)  # Blue means C exceeds B.
    for (i, j), text in texts.items():
        ax.text(j, i, text, ha="center", va="center", color=_text_color(image.to_rgba(values[i, j])))
    ax.set_xticks(range(len(sizes)), [f"{s} ({_params_label(params[s])})" for s in sizes])
    ax.set_yticks(range(len(fracs)), [f"u{u * 100:.0f} ({u:.0%})" for u in fracs])
    ax.set_xlabel("Student (parameters)")
    ax.set_ylabel("Unlabeled data fraction")
    ax.set_title("Gap over VICReg (pp), 100% of labels\n(mean ± std across seeds)")
    fig.tight_layout()
    return fig


def plot_tsne_panel(embeddings, labels):
    """Draw a 2×2 t-SNE grid with A/B above C/D, class colors, and a legend below.

    Inputs are keyed by encoder kind. Omit axis ticks because the coordinates have no inherent meaning.
    """
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 7.0))
    cmap = plt.get_cmap("tab10")
    classes = sorted({int(c) for y in labels.values() for c in np.unique(y)})
    for ax, kind in zip(axes.flat, LETTERS):
        z, y = embeddings[kind], np.asarray(labels[kind])
        for c in classes:
            sel = y == c
            ax.scatter(z[sel, 0], z[sel, 1], s=3, color=cmap(c % 10), label=EUROSAT_CLASSES[c], linewidths=0)
        ax.set_title(_kind_label(kind), fontsize=FONT)
        ax.set_xticks([])
        ax.set_yticks([])
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=5, fontsize=SMALL_FONT, markerscale=3,
               frameon=False, columnspacing=1.2, handletextpad=0.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def tsne_coords_bytes(embeddings, labels, encoder_ids, params) -> bytes:
    """Serialize 2D coordinates and labels for each panel, plus JSON metadata.

    meta contains encoder_ids and params. Preserve array dtypes so load_tsne_coords
    returns the coordinates and labels supplied to plot_tsne_panel.
    """
    arrays = {}
    for kind in LETTERS:
        arrays[f"coords_{kind}"] = np.asarray(embeddings[kind])
        arrays[f"labels_{kind}"] = np.asarray(labels[kind])
    meta = json.dumps({"encoder_ids": {k: encoder_ids[k] for k in LETTERS}, "params": params}, sort_keys=True)
    buf = io.BytesIO()
    np.savez(buf, meta=np.array(meta), **arrays)
    return buf.getvalue()


def load_tsne_coords(path):
    """Load embeddings, labels, encoder IDs, and parameters, checking panel presence and shapes."""
    with np.load(path, allow_pickle=False) as z:
        missing = [k for kind in LETTERS for k in (f"coords_{kind}", f"labels_{kind}") if k not in z.files]
        if missing or "meta" not in z.files:
            raise ValueError(f"{path}: invalid tsne_coords.npz (missing {missing or ['meta']})")
        meta = json.loads(str(z["meta"]))
        embeddings = {kind: z[f"coords_{kind}"] for kind in LETTERS}
        labels = {kind: z[f"labels_{kind}"] for kind in LETTERS}
    for kind in LETTERS:
        z2, y = embeddings[kind], labels[kind]
        if z2.ndim != 2 or z2.shape[1] != 2 or y.shape != (len(z2),):
            raise ValueError(f"{path}: panel {kind} has shapes {z2.shape}/{y.shape} (expected (n, 2)/(n,))")
    return embeddings, labels, meta["encoder_ids"], meta["params"]


# (size, seed, unlabeled_frac) for the four t-SNE panels, with None where a field does not apply.
TSNE_KEYS = {"random": ("small", 0, None), "vicreg": ("small", 0, 1.0),
             "distill": ("small", 0, 1.0), "teacher": (None, None, None)}


def tsne_encoder_ids(campaign):
    """Find one manifest encoder_id for each t-SNE panel."""
    ids = {}
    for kind, (size, seed, frac) in TSNE_KEYS.items():
        rows = campaign[campaign.kind == kind]
        if size is not None:
            rows = rows[(rows["size"] == size) & (rows.seed == seed)]
        if frac is not None:
            rows = rows[rows.unlabeled_frac == frac]
        if len(rows) != 1:
            raise ValueError(f"expected one manifest encoder for t-SNE panel {kind} "
                             f"(size={size}, seed={seed}, unlabeled_frac={frac}): found {len(rows)}")
        ids[kind] = rows.encoder_id.iloc[0]
    return ids
