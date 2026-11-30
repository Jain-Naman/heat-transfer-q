# =======================================================================================================
# run_vite.py -- run the variational ITE method over a grid of parameters and append rows to a CSV.

# One run integrates ONE trajectory from s = 0 with a fixed RK4 step dt and writes one row at every
# time in --s, so the whole F(s), R(s) curve costs a single run. Each time in --s must be a whole
# number of steps dt.

# Examples
#     python run_vite.py                                       # both beta, 8x16, s = 0.1 ... 1.0, dt = 0.01
#     python run_vite.py --beta 0.2 --s 0.1 1.0 --layers 1 2 4
#     python run_vite.py --s 0.1 1.0 --dt 0.01 0.005 0.0025 --out results/vite_dt.csv   # dt convergence
#     python run_vite.py --shots 10000                         # shot noise on <S> and the overlap only

# Each row starts with sweep_io.KEY_COLUMNS, then the vITE parameters, the two quantities, the logical
# depths of the ansatz and overlap circuits (resources.vite_logical_depths) and (unless --no-reference)
# the classical reference values. Rows are appended. Derived resources (circuits, shots for eps):
#     python resources.py results/vite_runs.csv --eps 1e-2
# =======================================================================================================

import argparse

from problem import build_problem
from reference import classical_reference
from resources import vite_logical_depths
from sweep_io import append_row, parse_mesh, parse_shots, print_row
from vite_heat import run_vite

S_GRID = [round(0.1 * k, 10) for k in range(1, 11)]          # 0.1, 0.2, ..., 1.0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--beta", type=float, nargs="+", default=[0.0, 0.2])
    p.add_argument("--mesh", type=parse_mesh, nargs="+", default=[(8, 16)],
                   help="n_theta x n_phi, e.g. 8x16 (n_theta*n_phi must be a power of two)")
    p.add_argument("--s", type=float, nargs="+", default=S_GRID, help="read-out times along the trajectory")
    p.add_argument("--layers", type=int, nargs="+", default=[1], help="ansatz layers (cost per step grows ~ layers^2)")
    p.add_argument("--dt", type=float, nargs="+", default=[0.01], help="RK4 step")
    p.add_argument("--shots", type=parse_shots, nargs="+", default=[None],
                   help="'exact' for exact expectation values, or an integer number of shots")
    p.add_argument("--rcond", type=float, default=1e-8, help="lstsq cutoff for the McLachlan solve")
    p.add_argument("--out", default="results/vite_runs.csv")
    p.add_argument("--no-reference", action="store_true")
    args = p.parse_args()

    for beta in args.beta:
        for n_theta, n_phi in args.mesh:
            problem = build_problem(beta, n_theta, n_phi)
            refs = None if args.no_reference else {s: classical_reference(problem, s) for s in args.s}
            for n_layers in args.layers:
                for dt in args.dt:
                    for shots in args.shots:
                        rows, _, _, gates = run_vite(beta, n_theta, n_phi, args.s, n_layers, dt, shots,
                                                     args.rcond, problem)
                        depth_ansatz, depth_overlap = vite_logical_depths(problem, gates)
                        for row in rows:
                            row["depth_ansatz"], row["depth_overlap"] = depth_ansatz, depth_overlap
                            if refs is not None:
                                row["ref_heat_fraction"], row["ref_norm_retention"] = refs[row["s"]]
                            append_row(args.out, row)
                            print_row(row)
    print("appended to", args.out)


if __name__ == "__main__":
    main()
