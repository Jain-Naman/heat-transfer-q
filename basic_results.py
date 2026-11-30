# =======================================================================================================
# basic_results.py -- the basic results of the project in ONE script.
#
# For beta in {0, 0.2} and s in {0.1, 1} it computes the two quantities of interest,
#     F = fraction of the total heat within distance 1 of the source,   R = ||psi(s)|| / ||psi(0)||,
# with all three methods, on small meshes:
#     1. classical reference  the supplied scipy expm_multiply solver           (milliseconds)
#     2. QSVT                 simulated quantum algorithm, exact probabilities  (seconds per case)
#     3. VITE                 variational imaginary-time evolution              (MINUTES, see below)
# and prints one table with every value and its error against the classical reference on the same mesh.
# The table is also written to results/basic_results.csv (overwritten on every run).
#
# Usage
#     python basic_results.py                      # everything: classical + QSVT on 8x16 and 16x32,
#                                                  # VITE on 8x16 (about 10-15 min in total, almost all VITE)
#     python basic_results.py --skip-vite          # classical + QSVT only (about 1 min)
#     python basic_results.py --mesh 8x16          # a single mesh for classical + QSVT
#
# !! VITE TAKES LONG. Each RK4 step evaluates the full metric tensor (O(P^2) circuits) four times, and
# !! the state vector is simulated exactly. With the default 1-layer ansatz (13 parameters) and step
# !! dt = 0.01 on 8x16, one trajectory from s = 0 to 1 is 100 steps at ~3-4 s each: ~5-7 min per beta.
# !! One trajectory gives both s = 0.1 and s = 1. A 2-layer ansatz is several times slower per step.
#
# The methods themselves live in classical_baseline.py, qsvt_heat.py and vite_heat.py; this script only
# calls them. The parameter sweeps behind the figures are run_classical.py, run_qsvt.py and run_vite.py.
# =======================================================================================================

import argparse
import csv
import os
import time

from classical_baseline import run_classical
from problem import build_problem
from qsvt_heat import encode_operator, run_qsvt
from sweep_io import parse_mesh
from vite_heat import run_vite

BETAS = (0.0, 0.2)
S_VALUES = (0.1, 1.0)
EPS_POLY = 1e-6          # QSVT: max error of the polynomial approximation of exp(-s S) on the spectrum
VITE_LAYERS = 1          # VITE: ansatz layers (13 parameters on 8x16)
VITE_DT = 0.01           # VITE: RK4 step; 0.1 and 1.0 must be whole numbers of steps

COLUMNS = ["beta", "mesh", "n_vertices", "s", "method", "heat_fraction", "norm_retention",
           "abs_err_F", "abs_err_R", "wall_time_s"]


def row(beta, mesh, problem, s, method, F, R, ref, seconds):
    """One table row; the errors are against the classical reference on the same mesh."""
    return dict(beta=beta, mesh=f"{mesh[0]}x{mesh[1]}", n_vertices=problem.n_vertices, s=s, method=method,
                heat_fraction=F, norm_retention=R,
                abs_err_F=abs(F - ref[0]), abs_err_R=abs(R - ref[1]), wall_time_s=seconds)


def classical_and_qsvt(beta, mesh):
    """Classical reference and QSVT for both s on one mesh. Returns (rows, {s: (F_ref, R_ref)})."""
    problem = build_problem(beta, *mesh)
    t0 = time.perf_counter()
    encoding = encode_operator(problem)          # block encoding: depends on (beta, mesh) only, reused for both s
    t_encode = time.perf_counter() - t0
    rows, refs = [], {}
    for s in S_VALUES:
        t0 = time.perf_counter()
        c, _ = run_classical(beta, *mesh, s, repeats=1, problem=problem)
        refs[s] = (c["heat_fraction"], c["norm_retention"])
        rows.append(row(beta, mesh, problem, s, "classical", *refs[s], refs[s], time.perf_counter() - t0))

        t0 = time.perf_counter()
        q, *_ = run_qsvt(beta, *mesh, s, eps_poly=EPS_POLY, problem=problem, encoding=encoding)
        seconds = time.perf_counter() - t0 + t_encode / len(S_VALUES)   # share of the block-encoding time
        rows.append(row(beta, mesh, problem, s, "qsvt", q["heat_fraction"], q["norm_retention"], refs[s], seconds))
    return rows, refs


def vite(beta, mesh, refs):
    """VITE for both s from ONE trajectory (slow). wall_time_s is the time of the whole trajectory."""
    problem = build_problem(beta, *mesh)
    t0 = time.perf_counter()
    results, *_ = run_vite(beta, *mesh, S_VALUES, n_layers=VITE_LAYERS, dt=VITE_DT, problem=problem)
    seconds = time.perf_counter() - t0
    return [row(beta, mesh, problem, r["s"], "vite", r["heat_fraction"], r["norm_retention"], refs[r["s"]], seconds)
            for r in results]


def print_table(rows):
    print(f"\n{'beta':>4} {'mesh':>6} {'s':>4} {'method':>9} {'F':>8} {'R':>8} {'|dF|':>9} {'|dR|':>9} {'time[s]':>8}")
    for r in sorted(rows, key=lambda r: (r["beta"], r["n_vertices"], r["s"], r["method"])):
        print(f"{r['beta']:>4g} {r['mesh']:>6} {r['s']:>4g} {r['method']:>9} {r['heat_fraction']:8.4f} "
              f"{r['norm_retention']:8.4f} {r['abs_err_F']:9.1e} {r['abs_err_R']:9.1e} {r['wall_time_s']:8.2f}")


def main():
    p = argparse.ArgumentParser(description="Basic results: classical, QSVT and VITE for the four brief cases.")
    p.add_argument("--mesh", type=parse_mesh, nargs="+", default=[(8, 16), (16, 32)],
                   help="meshes for classical + QSVT, e.g. 8x16 16x32 (n_theta*n_phi must be a power of two)")
    p.add_argument("--vite-mesh", type=parse_mesh, default=(8, 16), help="mesh for VITE (keep it small: slow)")
    p.add_argument("--skip-vite", action="store_true", help="skip VITE (saves ~10 min)")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "results", "basic_results.csv"))
    args = p.parse_args()

    rows, vite_refs = [], {}
    for beta in BETAS:
        for mesh in args.mesh:
            print(f"classical + QSVT: beta={beta:g}, mesh {mesh[0]}x{mesh[1]}", flush=True)
            new, refs = classical_and_qsvt(beta, mesh)
            rows += new
            if mesh == args.vite_mesh:
                vite_refs[beta] = refs

    if not args.skip_vite:
        for beta in BETAS:
            refs = vite_refs.get(beta) or classical_and_qsvt(beta, args.vite_mesh)[1]
            print(f"VITE (slow, ~5-7 min): beta={beta:g}, mesh {args.vite_mesh[0]}x{args.vite_mesh[1]}", flush=True)
            rows += vite(beta, args.vite_mesh, refs)

    print_table(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
