# =======================================================================================================
# run_qsvt.py -- run the QSVT method over a grid of parameters and append one row per run to a CSV.

# Examples
#     python run_qsvt.py                                      # 4 brief cases on 8x16 and 16x32, exact probabilities
#     python run_qsvt.py --beta 0.2 --mesh 8x16 --s 1.0 --shots 10000
#     python run_qsvt.py --mesh 8x16 16x32 --s 0.1 1.0 --eps 1e-4 1e-6 --out results/eps_sweep.csv
#     python run_qsvt.py --no-reference                       # skip the classical reference

# Each row has the parameters, the two QSVT degrees, the success probability, the two quantities
# and (unless --no-reference) the classical reference values. Rows are appended.
# =======================================================================================================

import argparse
import csv
import os

from qsvt_heat import build_problem, run_qsvt
from qsvt_validation import classical_reference


def parse_mesh(text):
    n_theta, n_phi = text.lower().split("x")
    return int(n_theta), int(n_phi)


def parse_shots(text):
    return None if text.lower() in ("none", "exact") else int(text)


def append_row(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = not os.path.exists(path)
    if not new_file:
        with open(path, newline="") as f:
            header = next(csv.reader(f), None)
        if header != list(row):
            raise ValueError(f"{path} has different columns; use a new --out file")
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--beta", type=float, nargs="+", default=[0.0, 0.2])
    p.add_argument("--mesh", type=parse_mesh, nargs="+", default=[(8, 16), (16, 32)],
                   help="n_theta x n_phi, e.g. 16x32 (n_theta*n_phi must be a power of two)")
    p.add_argument("--s", type=float, nargs="+", default=[0.1, 1.0])
    p.add_argument("--eps", type=float, nargs="+", default=[1e-6], help="polynomial accuracy target")
    p.add_argument("--shots", type=parse_shots, nargs="+", default=[None],
                   help="'exact' for exact probabilities, or an integer number of shots")
    p.add_argument("--out", default="results/qsvt_runs.csv")
    p.add_argument("--no-reference", action="store_true")
    args = p.parse_args()

    for beta in args.beta:
        for n_theta, n_phi in args.mesh:
            problem = build_problem(beta, n_theta, n_phi)        # reused across s, eps, shots
            for s in args.s:
                ref = None if args.no_reference else classical_reference(problem, s)
                for eps in args.eps:
                    for shots in args.shots:
                        row, *_ = run_qsvt(beta, n_theta, n_phi, s, eps, shots, problem)
                        if ref is not None:
                            row["ref_heat_fraction"], row["ref_norm_retention"] = ref
                        append_row(args.out, row)
                        print(", ".join(f"{k}={v:.8g}" if isinstance(v, float) else f"{k}={v}"
                                        for k, v in row.items()), flush=True)
    print("appended to", args.out)


if __name__ == "__main__":
    main()
