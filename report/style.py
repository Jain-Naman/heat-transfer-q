# ===============================================================================================
# report/style.py -- one compact visual style for every figure: small type, thin lines, small
# markers, left-aligned panel titles, light framed legends.

# Colours: Okabe-Ito palette (distinguishable under the common colour-vision deficiencies).
# Each entity has ONE colour and ONE marker, the same in every figure:
#     classical  near-black  circles     (the reference everything is compared with)
#     QSVT       vermillion  squares
#     VITE       green       triangles
#     beta = 0   blue circles, beta = 0.2 purple squares        (only in figures without methods)
#     QSVT mesh  vermillion ramp, light (coarse) -> dark (fine)  (only in QSVT-only panels)
#     analytic / expected trends: thin gray lines WITHOUT markers, labelled on the plot
# Line style carries the second variable of a panel (s, or beta).
# ===============================================================================================

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#222222"          # text, axes
INK_2 = "#777777"        # secondary text, reference and guide lines
GRID = "#ececec"         # recessive grid
TEXT_WIDTH_IN = 6.5      # \textwidth of a 1-inch-margin article page
FIG_HEIGHT_IN = 2.4      # height of a two-panel row

METHOD = {
    "classical": dict(label="Classical", color="#222222", marker="o"),
    "qsvt": dict(label="QSVT", color="#D55E00", marker="s"),
    "vite": dict(label="VITE", color="#009E73", marker="^"),
}
BETA = {
    0.0: dict(label=r"$\beta = 0$", color="#0072B2", marker="o"),
    0.2: dict(label=r"$\beta = 0.2$", color="#CC79A7", marker="s"),
}
QSVT_MESH_RAMP = ["#F4A582", "#D55E00", "#7F2704"]       # coarse -> fine
MESH_MARKERS = ["o", "s", "^"]


def apply():
    plt.rcParams.update({
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.title_fontsize": 6.5,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titlepad": 4,
        "lines.linewidth": 1.0, "lines.markersize": 3.2, "lines.markeredgewidth": 0.6,
        "legend.frameon": True, "legend.framealpha": 0.95, "legend.edgecolor": "#dddddd",
        "legend.fancybox": False, "legend.borderpad": 0.4, "legend.handlelength": 2.0,
        "legend.labelspacing": 0.3,
        "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def mkw(entry, ls="-", open_marker=False):
    """Line + marker keyword arguments for a METHOD or BETA entry. open_marker=True draws a hollow
    marker, for points that sit on top of another curve."""
    kw = dict(color=entry["color"], marker=entry["marker"], ls=ls)
    if open_marker:
        kw.update(mfc="white", ms=3.8, mew=0.8)
    return kw


def target_line(ax, eps, x_text, text=None, below=False):
    """Horizontal dotted line at the accuracy target, labelled just above (or below) it."""
    ax.axhline(eps, color=INK_2, lw=0.8, ls=":")
    ax.text(x_text, eps / 1.25 if below else eps * 1.25, text or rf"target $\varepsilon = {tex_num(eps)}$",
            color=INK_2, fontsize=6, va="top" if below else "bottom")


def guide(ax, x, y, text, xy_text, ls=":"):
    """An expected / analytic trend: thin gray line, no markers, with its label written on the plot."""
    ax.plot(x, y, color=INK_2, lw=0.8, ls=ls, marker="none", zorder=1)
    ax.text(*xy_text, text, color=INK_2, fontsize=6.5, ha="left", va="center")


def tex_num(x):
    """0.01 -> '10^{-2}', 2e-5 -> '2\\times10^{-5}', 0.3 -> '0.3' (for use inside $...$)."""
    mant, exp = f"{x:.0e}".split("e")
    if int(exp) >= -1:
        return f"{x:g}"
    return f"10^{{{int(exp)}}}" if mant == "1" else f"{mant}\\times10^{{{int(exp)}}}"


def save(fig, outdir, name):
    """name.pdf for LaTeX (no timestamp, so unchanged data gives an unchanged file) and name.png to view."""
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(os.path.join(outdir, name + ".png"), dpi=250)
    plt.close(fig)
    return os.path.join(outdir, name + ".pdf")
