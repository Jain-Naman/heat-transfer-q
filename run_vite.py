# =======================================================================================================
# run_vite.py -- run the variational ITE method over a grid of parameters and append one row per run to a CSV.

# Examples
#     python run_vite.py                                       # 4 brief cases on 8x16, 1 layer, exact (~20 min)
#     python run_vite.py --beta 0.2 --mesh 8x16 --s 1.0 --layers 1 2 4
#     python run_vite.py --mesh 8x16 --s 0.1 --steps 50 100 200 --out results/vite_dt.csv
#     python run_vite.py --shots 10000                         # shot noise on <S> and the overlap only

# Each row has the parameters, the number of variational parameters, the two quantities and
# (unless --no-reference) the classical reference values. Rows are appended.
# =======================================================================================================

import argparse

from qsvt_heat import build_problem
from qsvt_validation import classical_reference
from run_qsvt import append_row, parse_mesh, parse_shots
from vite_heat import run_vite


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--beta", type=float, nargs="+", default=[0.0, 0.2])
    p.add_argument("--mesh", type=parse_mesh, nargs="+", default=[(8, 16)],
                   help="n_theta x n_phi, e.g. 8x16 (n_theta*n_phi must be a power of two)")
    p.add_argument("--s", type=float, nargs="+", default=[0.1, 1.0])
    p.add_argument("--layers", type=int, nargs="+", default=[1], help="ansatz layers (cost per step grows ~ layers^2)")
    p.add_argument("--steps", type=int, nargs="+", default=[100], help="RK4 steps from 0 to s")
    p.add_argument("--shots", type=parse_shots, nargs="+", default=[None],
                   help="'exact' for exact expectation values, or an integer number of shots")
    p.add_argument("--rcond", type=float, default=1e-8, help="lstsq cutoff for the McLachlan solve")
    p.add_argument("--out", default="results/vite_runs.csv")
    p.add_argument("--no-reference", action="store_true")
    args = p.parse_args()

    for beta in args.beta:
        for n_theta, n_phi in args.mesh:
            problem = build_problem(beta, n_theta, n_phi)
            for s in args.s:
                ref = None if args.no_reference else classical_reference(problem, s)
                for n_layers in args.layers:
                    for steps in args.steps:
                        for shots in args.shots:
                            row, *_ = run_vite(beta, n_theta, n_phi, s, n_layers, steps, shots,
                                               args.rcond, problem)
                            if ref is not None:
                                row["ref_heat_fraction"], row["ref_norm_retention"] = ref
                            append_row(args.out, row)
                            print(", ".join(f"{k}={v:.8g}" if isinstance(v, float) else f"{k}={v}"
                                            for k, v in row.items()), flush=True)
    print("appended to", args.out)


if __name__ == "__main__":
    main()
