# ===============================================================================================
# report/appendix_figures.py -- the appendix figures. Same conventions as report/figures.py: each
# figA* function reads the loaded results, draws ONE figure, saves PDF + PNG, runs no simulation.

#     figA1_qsvt_degree_collapse   QSVT degree against s for each mesh, and against s_tilde = alpha s,
#                                  where every mesh and beta fall on one ~sqrt(s_tilde) curve
#     figA2_qsvt_shot_noise        QSVT error against the number of shots, with the predicted
#                                  1-sigma band (~1/sqrt(shots)) and the accuracy target
#     figA3_near_set               why F(N) is not monotone: F and the discretised area of the
#                                  near set (|x - x_src| <= 1) against N, both relative to the finest mesh
# ===============================================================================================

# Run directly (e.g. the IDE's Run button): put the repo root on the import path; the __main__ block at
# the bottom then regenerates the whole report via make_report.py.
if __package__ in (None, ""):
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np

from report import style
from report.data import alpha, mesh_label, meshes, near_area_fraction, select, series
from resources import qsvt_resources

S_LS = {0.1: "--", 1.0: "-"}


def _degree(r):
    return r["deg_even"] + r["deg_odd"]


def _qsvt_mark(i, beta):
    """QSVT-only panels: colour = mesh (vermillion ramp), marker = beta (filled circle beta = 0,
    hollow square beta = 0.2)."""
    kw = dict(color=style.QSVT_MESH_RAMP[i], marker="o" if beta == 0.0 else "s")
    if beta != 0.0:
        kw.update(mfc="white", mew=0.8)
    return kw


# ------------------------------------------------------------------------------------------------
def figA1_qsvt_degree_collapse(data, cfg, outdir):
    """(a) QSVT degree d_e + d_o against s, one curve per (mesh, beta): finer meshes need higher degree.
    (b) the same points against s_tilde = alpha s (alpha = row-sum bound on ||S||): they collapse onto
        one curve, so the degree depends on mesh and beta ONLY through alpha s. Expected trend
        ~ sqrt(s_tilde) (gray, anchored at the largest s_tilde); at small s_tilde the log(1/eps) part
        of the degree dominates and the points lie above it."""
    rows = select(data["qsvt"], **cfg["qsvt"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH_IN, style.FIG_HEIGHT_IN))
    all_st, all_d = [], []
    for i, (n_theta, n_phi) in enumerate(meshes(rows)):
        for beta in (0.0, 0.2):
            sub = select(rows, beta=beta, n_theta=n_theta, n_phi=n_phi)
            if not sub:
                continue
            s, d = series(sub, "s", _degree)
            label = rf"$N={n_theta * n_phi}$, $\beta={beta:g}$"
            a.plot(s, d, label=label, ls="-" if beta == 0.0 else "--", **_qsvt_mark(i, beta))
            st = alpha(beta, n_theta, n_phi) * s
            b.loglog(st, d, label=label, ls="none", **_qsvt_mark(i, beta))
            all_st += list(st)
            all_d += list(d)

    a.set_title(rf"(a) QSVT degree vs. $s$ ($\varepsilon_{{\rm poly}}={style.tex_num(cfg['qsvt']['eps_poly'])}$)")
    a.set_xlabel("Dimensionless time $s$")
    a.set_ylabel(r"Degree $d_e + d_o$ (queries per shot)")
    a.legend(loc="upper left")

    k = int(np.argmax(all_st))
    x = np.geomspace(min(all_st), max(all_st), 50)
    style.guide(b, x, all_d[k] * np.sqrt(x / all_st[k]), r"$\propto \sqrt{\tilde s}$",
                (max(all_st) * 1.25, all_d[k]))
    b.plot([], [], color=style.INK_2, lw=0.8, ls=":", label="expected trend")
    b.set_xlim(right=max(all_st) * 4)
    b.set_title(r"(b) Same points vs. $\tilde s = \alpha s$")
    b.set_xlabel(r"$\tilde s = \alpha s$")
    b.set_ylabel(r"Degree $d_e + d_o$")
    b.legend(loc="upper left")
    fig.tight_layout(w_pad=2.0)
    return style.save(fig, outdir, "figA1_qsvt_degree_collapse")


# ------------------------------------------------------------------------------------------------
def figA2_qsvt_shot_noise(data, cfg, outdir):
    """On cfg['shot_mesh'], the four brief cases: |QSVT estimate - same-mesh classical reference|
    against the number of shots, for (a) F and (b) R. Each point is ONE finite-shot run, so it scatters
    around the prediction (mean |error| ~ 0.8 sigma for a Gaussian).
    Gray band: predicted 1-sigma for the four cases, sigma = x sqrt((1 - p) / (4 p n)) (resources.py),
    which falls as 1/sqrt(n). Dotted: accuracy target."""
    n_theta, n_phi = cfg["shot_mesh"]
    mesh = dict(n_theta=n_theta, n_phi=n_phi, eps_poly=cfg["qsvt"]["eps_poly"])
    rows = [r for r in select(data["qsvt"], **mesh) if r["shots"] is not None]
    n_all = np.array(sorted({r["shots"] for r in rows}), float)
    fig, axes = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH_IN, style.FIG_HEIGHT_IN), sharey=True)

    for ax, q, letter, p_key in ((axes[0], "heat_fraction", "F", "p_F"), (axes[1], "norm_retention", "R", "p_R")):
        sigma_at_1 = []                                         # predicted sigma for n = 1, per case
        for beta in (0.0, 0.2):
            for s in (0.1, 1.0):
                sub = select(rows, beta=beta, s=s)
                n, err = series(sub, "shots", lambda r: abs(r[q] - r["ref_" + q]))
                ax.loglog(n, err, label=rf"$\beta={beta:g}$, $s={s:g}$", **style.mkw(style.BETA[beta], S_LS[s]))
                exact = select(data["qsvt"], beta=beta, s=s, n_theta=n_theta, n_phi=n_phi, **cfg["qsvt"])[0]
                res = qsvt_resources(exact, cfg["eps"])
                p, x = res[p_key], exact[q]
                sigma_at_1.append(x * np.sqrt((1 - p) / (4 * p)))
        nn = np.geomspace(n_all.min() / 1.5, n_all.max() * 1.5, 50)
        ax.fill_between(nn, min(sigma_at_1) / np.sqrt(nn), max(sigma_at_1) / np.sqrt(nn),
                        color=style.INK_2, alpha=0.18, lw=0, label=r"predicted $1\sigma$ $\propto 1/\sqrt{n}$")
        ax.axhline(cfg["eps"], color=style.INK_2, lw=0.8, ls=":",            # target in the legend: the band
                   label=rf"target $\varepsilon = {style.tex_num(cfg['eps'])}$")  # leaves no room for a text label
        ax.set_title(f"({'a' if letter == 'F' else 'b'}) {'Heat fraction' if letter == 'F' else 'Norm retention'}"
                     f" error, {mesh_label(n_theta, n_phi)}")
        ax.set_xlabel("Number of shots $n$")
    axes[0].set_ylabel(r"$|$estimate $-$ classical$|$")
    axes[0].legend(loc="lower left", ncol=2, columnspacing=0.8)
    fig.tight_layout(w_pad=2.0)
    return style.save(fig, outdir, "figA2_qsvt_shot_noise")


# ------------------------------------------------------------------------------------------------
def figA3_near_set(data, cfg, outdir):
    """One panel per beta. Against N, each relative to its value on the finest mesh:
    the heat fraction F at s = 0.1 and s = 1 (beta colour), and the discretised near-set area
    sum_{near} m_i / sum m_i (black diamonds; geometry only). If the steps in F(N) come from vertices
    entering or leaving the near set, F follows the area curve - which it does."""
    cls = data["classical"]
    fig, axes = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH_IN, style.FIG_HEIGHT_IN), sharey=True)
    for ax, beta, tag in zip(axes, (0.0, 0.2), "ab"):
        ms = meshes(select(cls, beta=beta))
        N = np.array([nt * nph for nt, nph in ms], float)
        area = np.array([near_area_fraction(beta, nt, nph) for nt, nph in ms])
        ax.semilogx(N, area / area[-1], label="near-set area", color=style.INK, marker="D", ms=3, ls="-")
        for s in (0.1, 1.0):
            Ns, F = series(select(cls, beta=beta, s=s), "n_vertices", "heat_fraction")
            ax.semilogx(Ns, F / F[-1], label=f"heat fraction $F$, $s={s:g}$",
                        **style.mkw(style.BETA[beta], S_LS[s]))
        ax.axhline(1.0, color=style.INK_2, lw=0.5)
        ax.set_title(rf"({tag}) $\beta={beta:g}$")
        ax.set_xlabel("Number of vertices $N$")
        ax.legend(loc="upper right")
    axes[0].set_ylabel(rf"Value / value at $N={int(N[-1]):,}$")
    fig.tight_layout(w_pad=2.0)
    return style.save(fig, outdir, "figA3_near_set")


if __name__ == "__main__":
    import make_report
    make_report.main()
