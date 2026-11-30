# ===============================================================================================
# report/figures.py -- the three main-text figures. Each fig* function reads the loaded results
# (report/data.py), draws ONE figure and saves it as PDF + PNG. Nothing here runs a simulation.

#     fig1_classical_convergence   the reference itself: how F and R converge with the mesh size N,
#                                  and how large the discretisation error is on each mesh
#     fig2_vite_rejection          VITE vs QSVT vs classical on the same mesh: VITE misses the target
#     fig3_qsvt_scaling            QSVT queries vs classical mat-vecs against N (measured, with the
#                                  expected ~N and ~sqrt(N) trends), and p_flag against s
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
from report.data import mesh_label, meshes, select, series

S_LS = {0.1: "--", 1.0: "-"}          # line style encodes s in every panel that mixes both times


def _max_err(r):
    """Larger of the two absolute errors against the same-mesh classical reference."""
    return max(abs(r["heat_fraction"] - r["ref_heat_fraction"]),
               abs(r["norm_retention"] - r["ref_norm_retention"]))


# ------------------------------------------------------------------------------------------------
def fig1_classical_convergence(data, cfg, outdir):
    """(a) heat fraction F against N for the four brief cases.
    (b) mesh error against N: max(|F(N) - F(N_ref)|, |R(N) - R(N_ref)|), N_ref = finest mesh run,
        with the accuracy target and the largest mesh on which QSVT was run.
    Colour/marker = beta, line style = s."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH_IN, style.FIG_HEIGHT_IN))
    cls = data["classical"]
    n_ref = max(r["n_vertices"] for r in cls)
    for beta in (0.0, 0.2):
        for s in (0.1, 1.0):
            rows = select(cls, beta=beta, s=s)
            label = rf"$\beta={beta:g}$, $s={s:g}$"
            N, F = series(rows, "n_vertices", "heat_fraction")
            a.semilogx(N, F, label=label, **style.mkw(style.BETA[beta], S_LS[s]))
            ref = select(rows, n_vertices=n_ref)[0]
            coarse = [r for r in rows if r["n_vertices"] < n_ref]
            N, err = series(coarse, "n_vertices", lambda r: max(abs(r["heat_fraction"] - ref["heat_fraction"]),
                                                               abs(r["norm_retention"] - ref["norm_retention"])))
            b.loglog(N, err, label=label, **style.mkw(style.BETA[beta], S_LS[s]))

    a.set_title("(a) Heat fraction vs. mesh size")
    a.set_xlabel("Number of vertices $N$")
    a.set_ylabel("Heat fraction $F$")
    a.legend(loc="center right")

    n_q = max(r["n_vertices"] for r in select(data["qsvt"], **cfg["qsvt"]))
    style.target_line(b, cfg["eps"], x_text=1.4e2, below=True)
    b.axvline(n_q, color=style.INK_2, lw=0.8, ls="-.")
    b.text(n_q / 1.15, b.get_ylim()[0] * 1.6, f"largest QSVT\nmesh, $N={n_q}$", color=style.INK_2, fontsize=6,
           ha="right")
    b.set_title(rf"(b) Mesh error vs. $N_{{\rm ref}}={n_ref:}$")
    b.set_xlabel("Number of vertices $N$")
    b.set_ylabel(r"max$(|\Delta F|, |\Delta R|)$")
    b.set_ylim(top=0.6)
    b.legend(loc="upper right", ncol=2, columnspacing=0.8)
    fig.tight_layout(w_pad=2.0)
    return style.save(fig, outdir, "fig1_classical_convergence")


# ------------------------------------------------------------------------------------------------
def fig2_vite_rejection(data, cfg, outdir):
    """On cfg['compare_mesh'] (the only mesh with VITE runs), 1-layer VITE:
    (a) F(s) at beta = 0 for classical (line), QSVT (hollow squares on the line), VITE.
    (b) max(|dF|, |dR|) against the same-mesh classical reference, against s, for QSVT and VITE at
        both beta (line style = beta), with the accuracy target."""
    n_theta, n_phi = cfg["compare_mesh"]
    mesh = dict(n_theta=n_theta, n_phi=n_phi)
    vite = dict(cfg["vite"], n_layers=1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH_IN, style.FIG_HEIGHT_IN))

    where = dict(beta=0.0, **mesh)
    s, F = series(select(data["classical"], **where), "s", "heat_fraction")
    a.plot(s, F, label="Classical", color=style.METHOD["classical"]["color"], ls="-", marker="none")
    s, F = series(select(data["qsvt"], **where, **cfg["qsvt"]), "s", "heat_fraction")
    a.plot(s, F, label="QSVT", zorder=3, **style.mkw(style.METHOD["qsvt"], "none", open_marker=True))
    s, F = series(select(data["vite"], **where, **vite), "s", "heat_fraction")
    a.plot(s, F, label="VITE (1 layer)", **style.mkw(style.METHOD["vite"], "--"))
    a.set_title(rf"(a) Heat fraction, $\beta=0$, {mesh_label(n_theta, n_phi)}")
    a.set_xlabel("Dimensionless time $s$")
    a.set_ylabel("Heat fraction $F(s)$")
    a.legend(loc="upper right")

    for method, params in (("vite", vite), ("qsvt", cfg["qsvt"])):
        for beta, ls in ((0.0, "-"), (0.2, "--")):
            rows = select(data[method], beta=beta, **mesh, **params)
            s, err = series(rows, "s", _max_err)
            b.semilogy(s, err, label=rf"{style.METHOD[method]['label']}, $\beta={beta:g}$",
                       **style.mkw(style.METHOD[method], ls))
    style.target_line(b, cfg["eps"], x_text=0.1)
    b.set_ylim(top=3)
    b.set_title(f"(b) Error vs. classical, {mesh_label(n_theta, n_phi)}")
    b.set_xlabel("Dimensionless time $s$")
    b.set_ylabel(r"max$(|\Delta F|, |\Delta R|)$")
    b.legend(loc="center right", ncol=2, columnspacing=0.8)
    fig.tight_layout(w_pad=2.0)
    return style.save(fig, outdir, "fig2_vite_rejection")


# ------------------------------------------------------------------------------------------------
def fig3_qsvt_scaling(data, cfg, outdir):
    """beta = cfg['scaling_beta'] (the beta with QSVT on >= 3 meshes).
    (a) EMPIRICAL (markers): classical expm_multiply mat-vecs and the QSVT degree d_e + d_o (= U_Y
        queries per shot) against N, log-log, line style = s.
        EXPECTED (thin gray lines, no markers), each anchored at the largest-N point of the s = 1 series:
            classical  ~ N        Taylor degree grows with s ||S|| and ||S|| <= alpha ~ N on this mesh
            QSVT       ~ sqrt(N)  degree ~ sqrt(alpha s log(1/eps)) and alpha ~ N
    (b) post-selection success probability p_flag (%) against s, one curve per QSVT mesh, with the
        value at s = 1 on the finest mesh annotated."""
    beta = cfg["scaling_beta"]
    cls, qs = style.METHOD["classical"], style.METHOD["qsvt"]
    qrows = select(data["qsvt"], beta=beta, **cfg["qsvt"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.TEXT_WIDTH_IN, style.FIG_HEIGHT_IN))

    n_min = min(r["n_vertices"] for r in data["classical"])
    n_max = max(r["n_vertices"] for r in data["classical"])
    for s in (0.1, 1.0):
        N, mv = series(select(data["classical"], beta=beta, s=s), "n_vertices", "n_matvec")
        a.loglog(N, mv, label=f"Classical mat-vecs, $s={s:g}$", **style.mkw(cls, S_LS[s]))
        Nq, d = series(select(qrows, s=s), "n_vertices", lambda r: r["deg_even"] + r["deg_odd"])
        a.loglog(Nq, d, label=f"QSVT $d_e+d_o$, $s={s:g}$", **style.mkw(qs, S_LS[s]))
        if s == 1.0:
            x = np.geomspace(n_min, n_max, 50)
            style.guide(a, x, mv[-1] * x / N[-1], r"$\propto N$", (n_max * 1.3, mv[-1]))
            style.guide(a, x, d[-1] * np.sqrt(x / Nq[-1]), r"$\propto \sqrt{N}$",
                        (n_max * 1.3, d[-1] * np.sqrt(n_max / Nq[-1])))
    a.plot([], [], color=style.INK_2, lw=0.8, ls=":", label="expected trend")
    a.set_xlim(right=n_max * 6)                                  # room for the trend labels
    a.set_ylim(top=3e6)                                          # headroom for the legend
    a.set_title(rf"(a) Operation count vs. $N$ ($\beta={beta:g}$)")
    a.set_xlabel("Number of vertices $N$")
    a.set_ylabel("Mat-vecs / block-encoding queries")
    a.legend(loc="upper left", ncol=2, columnspacing=0.8)

    for i, (n_theta, n_phi) in enumerate(meshes(qrows)):
        s, pf = series(select(qrows, n_theta=n_theta, n_phi=n_phi), "s", "success_prob")
        b.plot(s, 100 * pf, label=f"$N={n_theta * n_phi}$", color=style.QSVT_MESH_RAMP[i],
               marker=style.MESH_MARKERS[i], ls="-")
    last = s[-1], 100 * pf[-1]
    b.annotate(rf"$p_{{\rm flag}} = {last[1]:.1f}\%$" + f"\n(1 success per {100 / last[1]:.0f} shots)",
               xy=last, xytext=(0.62, 15), fontsize=6,
               arrowprops=dict(arrowstyle="->", color=style.INK, lw=0.6),
               bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="#dddddd", lw=0.6))
    b.set_ylim(0, None)
    b.set_title(rf"(b) QSVT post-selection success ($\beta={beta:g}$)")
    b.set_xlabel("Dimensionless time $s$")
    b.set_ylabel(r"Success probability $p_{\rm flag}$ (%)")
    b.legend(title="QSVT mesh", loc="upper right")
    fig.tight_layout(w_pad=2.0)
    return style.save(fig, outdir, "fig3_qsvt_scaling")


if __name__ == "__main__":
    import make_report
    make_report.main()
