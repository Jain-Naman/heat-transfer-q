# ===============================================================================================
# resources.py -- quantum and classical resource counts.

# Part A, measured when a run is made (called by run_qsvt.py and run_vite.py, stored in the CSV):
#     qsvt_logical_depth     depth of the QSVT circuit
#     vite_logical_depths    depth of the vITE ansatz circuit and of the Hadamard-test overlap circuit
#   "Logical" depth: StatePrep, the block encoding U_Y (and its adjoint), MultiRZ and PauliRot each
#   count as ONE gate, with their controlled versions. Decomposing them further would only measure
#   the simulation shortcuts (dense QubitUnitary, generic StatePrep), not the algorithm. A gate-level
#   (e.g. T) count = these logical counts x a per-gate cost that depends on the oracle construction,
#   which is an assumption to state separately.
#
# Part B, derived afterwards from the CSV rows (not stored; recomputed from the parameters):
#     qsvt_resources       qubits, U_Y queries per shot, shots / amplitude-estimation calls for eps
#     vite_resources       qubits, circuits per run, shots on <S> and on the overlap for eps
#     classical_resources  nnz and flops of the expm_multiply solve
#
# Shot formulas (direct sampling). A quantity x = c sqrt(p_hat), with p_hat a binomial frequency over
# n shots, has std(x) ~ (c / 2) sqrt((1 - p) / n) with c = x / sqrt(p). For std(x) <= eps:
#     n(eps) = x^2 (1 - p) / (4 p eps^2)
# Amplitude estimation (leading order, constant factors of the median trick ignored) instead needs
#     M(eps) ~ pi x sqrt((1 - p) / p) / eps   calls of the circuit and its inverse.
#
# Usage:  python resources.py results/qsvt_runs.csv --eps 1e-2
# ===============================================================================================

import argparse
import csv
from functools import lru_cache

import numpy as np
import pennylane as qp
from pennylane import numpy as pnp

from problem import build_problem, prepare_states
from qsvt_heat import build_circuit, kappa_for, operator_alpha
from vite_heat import ansatz_gates, build_qnodes


# ------------------------------------------------------------------------------------------------
# Part A: logical circuit depth, measured from the circuit PennyLane builds
# ------------------------------------------------------------------------------------------------
def _expand_wrappers(ops, names=("QSVT", "ChangeOpBasis")):
    """Decompose only the QSVT template wrappers, so U_Y calls and phase gates appear one by one."""
    out = []
    for op in ops:
        if any(n in op.name for n in names):
            out += _expand_wrappers(op.decomposition(), names)
        else:
            out.append(op)
    return out


def qsvt_logical_depth(problem, plan, U_Y):
    """Depth of the QSVT circuit with each U_Y / U_Y^dagger query and each phase gate counted once.

    Both parity branches act on the same wires, so they run one after the other:
    depth = (deg_even + deg_odd) queries + (deg_even + deg_odd + 2) phases + state preparation and
    the Hadamard / X layers. The circuit is only built, not executed.
    """
    init_state, area_vec, *_ = prepare_states(problem)
    circuit = build_circuit(U_Y, plan, problem.n_sys)
    tape = qp.workflow.construct_tape(circuit)(init_state, area_vec)
    expanded = qp.tape.QuantumScript(_expand_wrappers(tape.operations), tape.measurements)
    return int(expanded.specs["resources"].depth)


def vite_logical_depths(problem, gates):
    """(depth of the ansatz circuit used for <S>, metric and gradient; depth of the overlap circuit).

    In the overlap circuit every gate is controlled on the same Hadamard-test qubit, so the controlled
    ansatz is fully sequential. The circuits are only built, not executed.
    """
    init_state, area_vec, *_ = prepare_states(problem)
    energy, _, _, overlap = build_qnodes(problem, init_state, area_vec, gates)
    params = pnp.zeros(len(gates), requires_grad=False)
    depth_ansatz = qp.specs(energy)(params).resources.depth
    depth_overlap = qp.specs(overlap)(params).resources.depth
    return int(depth_ansatz), int(depth_overlap)


# ------------------------------------------------------------------------------------------------
# Part B: resources derived from CSV rows
# ------------------------------------------------------------------------------------------------
def load_csv(path):
    """Rows as dicts with numbers converted (empty -> None)."""
    def convert(v):
        if v == "":
            return None
        try:
            f = float(v)
        except ValueError:
            return v
        return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
    with open(path, newline="") as f:
        return [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(f)]


@lru_cache(maxsize=None)
def _problem(beta, n_theta, n_phi):
    return build_problem(float(beta), int(n_theta), int(n_phi))


def _shots(x, p, eps):
    return x**2 * (1 - p) / (4 * p * eps**2)


def _ae_calls(x, p, eps):
    return np.pi * x * np.sqrt((1 - p) / p) / eps


def qsvt_resources(row, eps):
    """Derived QSVT costs for one CSV row, to reach std <= eps on BOTH quantities.

    Both quantities come from the same shots: R from P(flags = 0) (= success_prob), F from
    P(flags = 0 and system in |vI_hat>) = (kappa/2)^2 <vI_hat|exp(-sS)|psi0_hat>^2.
    """
    problem = _problem(row["beta"], row["n_theta"], row["n_phi"])
    _, _, norm_psi0, norm_vI, total_heat = prepare_states(problem)
    alpha = operator_alpha(problem.S)
    kappa = kappa_for(alpha * row["s"])
    F, R = row["heat_fraction"], row["norm_retention"]
    p_R = row["success_prob"]
    p_F = (kappa / 2 * F * total_heat / (norm_vI * norm_psi0)) ** 2
    queries = row["deg_even"] + row["deg_odd"]
    shots = max(_shots(F, p_F, eps), _shots(R, p_R, eps))
    # Relative target std(x) <= eps * x: put eps -> eps x in _shots, the x^2 cancels and
    # n = (1 - p) / (4 p eps^2), i.e. the 1/p post-selection penalty. (For an ABSOLUTE target the
    # x^2 / p factor is ~ 4 / kappa^2 for R, so the shot count barely depends on s.)
    shots_rel = max(_shots(1.0, p_F, eps), _shots(1.0, p_R, eps))
    ae = max(_ae_calls(F, p_F, eps), _ae_calls(R, p_R, eps))
    return dict(
        alpha=alpha, s_tilde=alpha * row["s"], kappa=kappa,
        n_qubits=problem.n_sys + 3,                        # system + anc + par + re
        queries_per_shot=queries, p_F=p_F, p_R=p_R,
        shots=shots, shots_rel=shots_rel, total_queries=shots * queries,
        ae_calls=ae, ae_total_queries=ae * queries,
    )


@lru_cache(maxsize=None)
def _metric_circuits(beta, n_theta, n_phi, n_layers):
    """Number of circuits PennyLane runs for one exact metric tensor (counted from its tapes)."""
    problem = _problem(beta, n_theta, n_phi)
    init_state, area_vec, *_ = prepare_states(problem)
    gates = ansatz_gates(problem.n_sys, int(n_layers))
    _, metric, _, _ = build_qnodes(problem, init_state, area_vec, gates)
    tapes, _ = qp.workflow.construct_batch(metric, level="device")(
        pnp.full(len(gates), 0.1, requires_grad=True))
    return len(tapes)


def vite_resources(row, eps):
    """Derived vITE costs for one CSV row (trajectory from 0 to row['s'] with step row['dt']).

    Circuits: every RK4 step evaluates (metric, gradient, <S>) 4 times. The gradient is parameter
    shift: 2P + 1 circuits. The shot estimates assume that the metric and the gradient are exact (as
    in the simulation), so they are LOWER bounds on the real shot cost.
      <S>:     ln R = -integral <S>. With n shots per evaluation and Var(S) <= alpha^2 / 4, the RK4
               weights (1, 2, 2, 1)/6 give std(ln R) = s sigma sqrt(10/36) / sqrt(n steps).
               std(R) <= eps needs n_S = (s alpha / 2)^2 (10/36) R^2 / (steps eps^2) per evaluation.
      overlap: F = c (P0 - P1), std = c sqrt(1 - ov^2) / sqrt(n), c = F / ov.
    """
    problem = _problem(row["beta"], row["n_theta"], row["n_phi"])
    _, _, norm_psi0, norm_vI, total_heat = prepare_states(problem)
    alpha = operator_alpha(problem.S)
    P, steps = row["n_params"], int(round(row["s"] / row["dt"]))
    F, R = row["heat_fraction"], row["norm_retention"]
    n_metric = _metric_circuits(row["beta"], row["n_theta"], row["n_phi"], row["n_layers"])
    circuits_per_eval = n_metric + (2 * P + 1) + 1
    ov = F * total_heat / (norm_vI * norm_psi0 * R)
    shots_S = (row["s"] * alpha / 2) ** 2 * (10 / 36) * R**2 / (steps * eps**2)
    shots_overlap = (F / ov) ** 2 * (1 - ov**2) / eps**2
    return dict(
        alpha=alpha, n_qubits=problem.n_sys + 2,          # system + Hadamard-test qubit + metric aux
        steps=steps, metric_circuits=n_metric, circuits=4 * steps * circuits_per_eval,
        shots_S_per_eval=shots_S, shots_S_total=4 * steps * shots_S, shots_overlap=shots_overlap,
    )


def classical_resources(row):
    """nnz of S and the flop count 2 nnz n_matvec of the measured expm_multiply solve."""
    problem = _problem(row["beta"], row["n_theta"], row["n_phi"])
    nnz = problem.S.nnz
    return dict(nnz=nnz, flops=2 * nnz * row["n_matvec"])


def derive(row, eps):
    method = row["method"]
    if method == "qsvt":
        return qsvt_resources(row, eps)
    if method == "vite":
        return vite_resources(row, eps)
    if method == "classical":
        return classical_resources(row)
    raise ValueError(f"unknown method {method}")


def main():
    p = argparse.ArgumentParser(description="Print derived resources for every row of a results CSV.")
    p.add_argument("csv")
    p.add_argument("--eps", type=float, default=1e-2, help="target std on each quantity")
    args = p.parse_args()
    for row in load_csv(args.csv):
        key = ", ".join(f"{k}={row[k]}" for k in ("method", "beta", "n_theta", "n_phi", "s"))
        res = derive(row, args.eps)
        print(key + " | " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                      for k, v in res.items()))


if __name__ == "__main__":
    main()
