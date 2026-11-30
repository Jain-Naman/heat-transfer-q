# ===============================================================================================
# report/tables.py -- the tables of the write-up, as LaTeX (booktabs) files to \input{}.
# Each tab_* function reads the loaded results (report/data.py) and writes ONE .tex file.
# Needs \usepackage{booktabs} in the preamble.

#     tab_brief_cases   F and R for beta in {0, 0.2}, s in {0.1, 1}: every method, side by side
# ===============================================================================================

# Run directly (e.g. the IDE's Run button): put the repo root on the import path; the __main__ block at
# the bottom then regenerates the whole report via make_report.py.
if __package__ in (None, ""):
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os

from report.data import select

BRIEF = [(beta, s) for beta in (0.0, 0.2) for s in (0.1, 1.0)]


def _value(rows, q, digits=4):
    """The quantity from the single matching row, or -- if that case was not run."""
    return f"{rows[0][q]:.{digits}f}" if rows else "--"


def _center(cell):
    """Centre a header cell over a right-aligned number column."""
    return rf"\multicolumn{{1}}{{c}}{{{cell}}}" if cell else ""


def _shots_label(n):
    """100000 -> $10^{5}$, 2000 -> 2000."""
    k = len(str(n)) - 1
    return rf"$10^{{{k}}}$" if n == 10**k else str(n)


def write_table(outdir, name, colspec, header_lines, body, caption, label):
    """booktabs table: header_lines and body are lists of LaTeX row strings (without the final \\\\);
    "MIDRULE" in body becomes a \\midrule."""
    os.makedirs(outdir, exist_ok=True)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"]
    lines += [h if h.startswith("\\cmidrule") else h + r" \\" for h in header_lines]
    lines.append(r"\midrule")
    lines += [r"\midrule" if b == "MIDRULE" else b + r" \\" for b in body]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path = os.path.join(outdir, name + ".tex")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


def tab_brief_cases(data, cfg, outdir):
    """Rows: mesh, beta, s. Columns, for F and for R: classical | QSVT exact | QSVT with shots |
    VITE for each ansatz depth in cfg['vite_layers']."""
    shots = cfg["qsvt_shots"]
    methods = [                                      # (header line 1, header line 2, row lookup)
        ("Classical", "", lambda w: select(data["classical"], **w)),
        ("QSVT", "exact", lambda w: select(data["qsvt"], **w, **cfg["qsvt"])),
        ("QSVT", f"{_shots_label(shots)} shots",
         lambda w: select(data["qsvt"], **w, eps_poly=cfg["qsvt"]["eps_poly"], shots=shots)),
    ] + [
        ("VITE", f"{L} layer" + ("s" if L > 1 else ""),
         lambda w, L=L: select(data["vite"], **w, **cfg["vite"], n_layers=L))
        for L in cfg["vite_layers"]
    ]
    body = []
    for i, (n_theta, n_phi) in enumerate(cfg["table_meshes"]):
        if i:
            body.append("MIDRULE")
        for beta, s in BRIEF:
            where = dict(beta=beta, s=s, n_theta=n_theta, n_phi=n_phi)
            found = [get(where) for _, _, get in methods]
            cells = [rf"{n_theta}$\times${n_phi}", f"{beta:g}", f"{s:g}"]
            cells += [_value(r, "heat_fraction") for r in found]
            cells += [_value(r, "norm_retention") for r in found]
            body.append(" & ".join(cells))

    k = len(methods)
    header = [
        r" & & & \multicolumn{%d}{c}{heat fraction $F$} & \multicolumn{%d}{c}{norm retention $R$}" % (k, k),
        r"\cmidrule(lr){4-%d} \cmidrule(lr){%d-%d}" % (3 + k, 4 + k, 3 + 2 * k),
        r"mesh & $\beta$ & $s$ & " + " & ".join(_center(top) for top, _, _ in methods * 2),
        r" & & & " + " & ".join(_center(sub) for _, sub, _ in methods * 2),
    ]
    caption = ("Heat fraction $F$ and norm retention $R$ for the four brief cases. Classical: the supplied "
               "\\texttt{expm\\_multiply} reference. QSVT: exact outcome probabilities, and estimated from "
               "a finite number of shots. VITE: "
               f"ansatz with {' or '.join(str(L) for L in cfg['vite_layers'])} layers, RK4 step $\\Delta s = {cfg['vite']['dt']:g}$. "
               "-- = not run on that mesh.")
    return write_table(outdir, "tab_brief_cases", "lrr" + "r" * 2 * k, header, body, caption,
                       "tab:brief_cases")


if __name__ == "__main__":
    import make_report
    make_report.main()
