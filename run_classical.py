# =======================================================================================================
# run_classical.py -- run the measured classical baseline over a grid of parameters and append one row
# per run to a CSV. The same rows give the mesh-convergence study (quantities against N).

# Examples
#     python run_classical.py                                  # both beta, both s, 8x16 ... 256x512
#     python run_classical.py --mesh 16x32 32x64 --s 0.1 0.25 0.5 1.0 --out results/x.csv

# Each row has the parameters, N, the two quantities, the best-of-`repeats` wall time of the solve and
# the number of sparse matrix-vector products. Rows are appended. Meshes need not be powers of two.
# =======================================================================================================

import argparse

from classical_baseline import run_classical
from problem import build_problem
from sweep_io import append_row, parse_mesh, print_row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--beta", type=float, nargs="+", default=[0.0, 0.2])
    p.add_argument("--mesh", type=parse_mesh, nargs="+",
                   default=[(8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 512)],
                   help="n_theta x n_phi, e.g. 16x32")
    p.add_argument("--s", type=float, nargs="+", default=[0.1, 1.0])
    p.add_argument("--repeats", type=int, default=3, help="wall time is the best of this many solves")
    p.add_argument("--out", default="results/classical_runs.csv")
    args = p.parse_args()

    for beta in args.beta:
        for n_theta, n_phi in args.mesh:
            problem = build_problem(beta, n_theta, n_phi)
            for s in args.s:
                row, _ = run_classical(beta, n_theta, n_phi, s, args.repeats, problem)
                append_row(args.out, row)
                print_row(row)
    print("appended to", args.out)


if __name__ == "__main__":
    main()
