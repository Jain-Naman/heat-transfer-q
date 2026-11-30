# =======================================================================================================
# make_report.py -- regenerate every figure and table of the write-up from the CSVs in results/.
# Runs no simulation: run the run_*.py sweeps first (see CLAUDE.md), then this script.

#     python make_report.py            # figures/ (PDF + PNG) and tables/ (LaTeX)

# In LaTeX:  \usepackage{booktabs, graphicx}
#            \input{tables/tab_brief_cases.tex}
#            \includegraphics[width=\textwidth]{figures/fig1_classical_convergence.pdf}

# CONFIG chooses WHICH rows of the CSVs are shown, so every figure and table uses the same run
# parameters. Change them here, not inside report/.
# =======================================================================================================

import argparse
import os

from report import appendix_figures, figures, style, tables
from report.data import load_results

CONFIG = {
    "qsvt": dict(eps_poly=1e-6, shots=None),        # QSVT rows: exact outcome probabilities
    "qsvt_shots": 100000,                           # QSVT rows with this many shots (table column)
    "vite": dict(dt=0.01, shots=None),              # VITE rows ...
    "vite_layers": (1, ),                          # ... for each of these ansatz depths
    "compare_mesh": (8, 16),                        # the only mesh with VITE runs (Fig. 2)
    "table_meshes": [(8, 16), (16, 32)],            # meshes shown in the brief-cases table
    "eps": 1e-2,                                    # accuracy target for shot counts (std of F and R)
    "scaling_beta": 0.0,                            # beta with QSVT on >= 3 meshes (Fig. 3)
    "shot_mesh": (16, 32),                          # mesh with the most QSVT shot counts (Fig. A2)
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = os.path.dirname(os.path.abspath(__file__))       # paths work from any working directory
    p.add_argument("--results", default=os.path.join(root, "results"))
    p.add_argument("--figures", default=os.path.join(root, "figures"))
    p.add_argument("--tables", default=os.path.join(root, "tables"))
    args = p.parse_args()

    style.apply()
    data = load_results(args.results)
    print("rows:", {k: len(v) for k, v in data.items()})

    outputs = [
        figures.fig1_classical_convergence(data, CONFIG, args.figures),
        figures.fig2_vite_rejection(data, CONFIG, args.figures),
        figures.fig3_qsvt_scaling(data, CONFIG, args.figures),
        tables.tab_brief_cases(data, CONFIG, args.tables),
        appendix_figures.figA1_qsvt_degree_collapse(data, CONFIG, args.figures),
        appendix_figures.figA2_qsvt_shot_noise(data, CONFIG, args.figures),
        appendix_figures.figA3_near_set(data, CONFIG, args.figures),
    ]
    print("wrote:\n  " + "\n  ".join(outputs))


if __name__ == "__main__":
    main()
