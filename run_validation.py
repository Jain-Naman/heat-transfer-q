# =======================================================================================================
# run_validation.py -- run the QSVT pipeline checks of qsvt_validation.py over a grid of parameters and
# append one row per case to a CSV (the validation table of the appendix).

# Examples
#     python run_validation.py                                 # both beta, 8x16 and 16x32, s = 0.1, 1.0
#     python run_validation.py --mesh 8x16 --s 0.1 1.0 --eps 1e-4 1e-6

# Each row starts with sweep_io.KEY_COLUMNS, then eps_poly, the two degrees and
#     angle_error      max |QSVT scalar response - target Chebyshev polynomial|  (angle solver)
#     poly_error       max |(P_even + P_odd)/kappa - f| on [-1, 1]                (polynomial fit vs eps_poly)
#     unitarity_error  max |U_Y^T U_Y - I|                                         (block encoding)
#     block_error      max |top-left block of U_Y - Y|                             (block encoding)
# The end-to-end check against the classical reference is in the ref_* columns of results/qsvt_runs.csv.
# The block-encoding checks cost O(N^3); keep them to small meshes.
# =======================================================================================================

import argparse

from problem import build_problem
from qsvt_heat import encode_operator, plan_polynomials, rescale_operator
from qsvt_validation import angle_reproduction_error, block_encoding_error, polynomial_error
from sweep_io import append_row, parse_mesh, print_row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--beta", type=float, nargs="+", default=[0.0, 0.2])
    p.add_argument("--mesh", type=parse_mesh, nargs="+", default=[(8, 16), (16, 32)])
    p.add_argument("--s", type=float, nargs="+", default=[0.1, 1.0])
    p.add_argument("--eps", type=float, nargs="+", default=[1e-6], help="polynomial accuracy target")
    p.add_argument("--out", default="results/qsvt_validation.csv")
    args = p.parse_args()

    for beta in args.beta:
        for n_theta, n_phi in args.mesh:
            problem = build_problem(beta, n_theta, n_phi)
            alpha, U_Y = encode_operator(problem)
            _, S_tilde = rescale_operator(problem.S)
            unitarity, block = block_encoding_error(U_Y, S_tilde)       # independent of s and eps
            for s in args.s:
                for eps in args.eps:
                    plan = plan_polynomials(alpha, s, eps)
                    row = dict(
                        method="qsvt", beta=beta, n_theta=n_theta, n_phi=n_phi,
                        n_vertices=problem.n_vertices, s=s, eps_poly=eps,
                        deg_even=plan.deg_even, deg_odd=plan.deg_odd,
                        angle_error=angle_reproduction_error(plan), poly_error=polynomial_error(plan),
                        unitarity_error=unitarity, block_error=block,
                    )
                    append_row(args.out, row)
                    print_row(row)
    print("appended to", args.out)


if __name__ == "__main__":
    main()
