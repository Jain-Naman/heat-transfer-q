# ===============================================================================================
# vite_heat.py -- variational imaginary-time evolution (McLachlan VarQITE) estimate of the heat
# fraction and the norm retention. This is the variational algorithm class, compared against QSVT.

# Idea
#     psi(tau) = exp(-tau S) psi0. A circuit with P parameters holds only the NORMALISED state
#     phi(theta) ~ psi / ||psi||. McLachlan's variational principle gives the parameter dynamics
#         A theta_dot = -C,   A_ij = Re<d_i phi | d_j phi>,   C_i = Re<d_i phi | S | phi> = (1/2) d_i <S>
#     and the lost norm follows from d ln||psi|| / dtau = -<phi|S|phi>, so
#         ln(||psi(s)|| / ||psi0||) = -int_0^s <S> dtau.
#     (theta, ln-norm) are integrated together with RK4.

# Quantities
#     norm retention = exp(lnorm(s))
#     heat fraction  = ||vI|| ||psi0|| norm_retention Re<vI_hat|phi(s)> / total_heat
#                      (Re<vI_hat|phi> from a Hadamard test)

# Ansatz
#     StatePrep(psi0_hat), then n_layers of [RY on every qubit, PauliRot "YZ" on neighbouring pairs].
#     Each generator is a Pauli string with exactly one Y, so every gate is a REAL rotation and is
#     the identity at theta = 0. So theta = 0 is exactly psi0, and the state stays real like
#     exp(-sS) psi0 (the Berry-phase term of McLachlan then vanishes, so A is the metric tensor).

# Pipeline (one call to `run_vite` does all of it):
#     build_problem, prepare_states     shared, from problem.py
#     ansatz_gates                      the list of (pauli word, wires), one per parameter
#     build_qnodes                      energy, metric tensor, gradient, overlap
#     mclachlan_rhs / rk4_step          the parameter dynamics
#     run_vite                          integrates ONE trajectory and reads out the two quantities
#                                       at every requested s (so F(s), R(s) cost a single run)
# Classical reference: reference.classical_reference.  Sweeps: run_vite.py.
# ===============================================================================================

import numpy as onp
import pennylane as qp
from pennylane import numpy as pnp

from problem import build_problem, prepare_states


# ------------------------------------------------------------------------------------------------
# Ansatz
# ------------------------------------------------------------------------------------------------
def ansatz_gates(n_sys, n_layers):
    """One (pauli_word, wire indices) per parameter: per layer, RY on each qubit, then YZ on (q, q+1)."""
    gates = []
    for _ in range(n_layers):
        gates += [("Y", (q,)) for q in range(n_sys)]
        gates += [("YZ", (q, q + 1)) for q in range(n_sys - 1)]
    return gates


# CLASSICAL-COST: O(N) gates for the generic StatePrep of psi0 (see prepare_states in qsvt_heat.py).
#    Real implementation: structured polylog(N) preparation of the Gaussian hot spot.
def ansatz(params, init_state, gates, sys_wires):
    qp.StatePrep(init_state, wires=sys_wires)
    for theta, (word, idx) in zip(params, gates):
        qp.PauliRot(theta, word, wires=[sys_wires[i] for i in idx])


# ------------------------------------------------------------------------------------------------
# Circuits
# ------------------------------------------------------------------------------------------------
# CLASSICAL-COST: <S> with finite shots is measured as qp.Hermitian(dense S), which PennyLane samples
#    in the eigenbasis of S (O(N^3) eigh, O(N^2) memory). The variance is also only Var_phi(S), which is
#    smaller than what a real device pays.
#    Real implementation: measure <S> as a sum of Pauli groups (or with a sparse block encoding plus
#    amplitude estimation). The number of shots for a fixed precision grows like ||S||^2, and
#    ||S|| ~ lambda_max ~ N on this mesh.
#    (With shots=None, SparseHamiltonian gives exact expectation values and none of this applies.)
def build_qnodes(problem, init_state, area_vec, gates, shots=None):
    """Returns (energy, metric, grad, overlap).

    energy, metric and grad drive the dynamics and are always exact (shots=None): the metric tensor
    and gradient are O(P^2) and O(P) circuits per evaluation, and simulating them with shots would make
    the sweep far too slow. `shots` applies to the two read-outs that enter the quantities:
    <S> (integrated into the norm) and the Hadamard-test overlap.
    """
    n_sys = problem.n_sys
    sys_wires = [f"q{i}" for i in range(n_sys)]
    dev = qp.device("default.qubit", wires=sys_wires + ["had", "aux"])
    S_sparse = qp.SparseHamiltonian(problem.S.tocsr(), wires=sys_wires)

    @qp.qnode(dev)
    def energy_exact(params):
        ansatz(params, init_state, gates, sys_wires)
        return qp.expval(S_sparse)

    if shots is None:
        energy = energy_exact
    else:
        S_dense = qp.Hermitian(problem.S.toarray(), wires=sys_wires)

        @qp.set_shots(shots=shots)
        @qp.qnode(dev)
        def energy(params):
            ansatz(params, init_state, gates, sys_wires)
            return qp.expval(S_dense)

    # Hadamard test: branch had=0 prepares phi(theta), branch had=1 prepares vI_hat.
    # P(had=0) - P(had=1) = Re<vI_hat|phi>.
    # CLASSICAL-COST: O(N) gates for the controlled StatePrep of vI (as in qsvt_heat.prepare_states).
    @qp.set_shots(shots=shots)
    @qp.qnode(dev)
    def overlap(params):
        qp.Hadamard("had")
        qp.ctrl(ansatz, control="had", control_values=0)(params, init_state, gates, sys_wires)
        qp.ctrl(qp.StatePrep, control="had", control_values=1)(area_vec, wires=sys_wires)
        qp.Hadamard("had")
        return qp.probs(wires="had")

    metric = qp.metric_tensor(energy_exact, approx=None, aux_wire="aux")   # A_ij, exact (not block-diag)
    grad = qp.grad(energy_exact)                                            # d_i <S> = 2 C_i
    return energy, metric, grad, overlap


# ------------------------------------------------------------------------------------------------
# McLachlan dynamics
# ------------------------------------------------------------------------------------------------
def mclachlan_rhs(params, metric, grad, rcond):
    """theta_dot solving A theta_dot = -C by least squares (A is singular for redundant parameters)."""
    p = pnp.array(params, requires_grad=True)
    A = onp.asarray(metric(p))
    C = 0.5 * onp.asarray(grad(p))
    theta_dot, *_ = onp.linalg.lstsq(A, -C, rcond=rcond)
    return theta_dot


def rk4_step(params, lnorm, dt, energy, metric, grad, rcond):
    """One RK4 step of y = (theta, ln||psi||) with dy/dtau = (theta_dot, -<S>)."""
    def f(th):
        return mclachlan_rhs(th, metric, grad, rcond), -float(energy(pnp.array(th, requires_grad=False)))

    k1t, k1n = f(params)
    k2t, k2n = f(params + 0.5 * dt * k1t)
    k3t, k3n = f(params + 0.5 * dt * k2t)
    k4t, k4n = f(params + dt * k3t)
    params = params + dt / 6 * (k1t + 2 * k2t + 2 * k3t + k4t)
    lnorm = lnorm + dt / 6 * (k1n + 2 * k2n + 2 * k3n + k4n)
    return params, lnorm


def run_vite(beta, n_theta, n_phi, s_out, n_layers=1, dt=0.01, shots=None, rcond=1e-8, problem=None):
    """vITE estimate along ONE trajectory, read out at every time in s_out.

    The state is integrated from 0 with a fixed RK4 step dt, and the two quantities are measured
    whenever the trajectory reaches a time in s_out. Every time in s_out must be a whole number of
    steps. Returns (list of results dicts, one per time in s_out; problem; final params; gates).
    """
    problem = problem or build_problem(beta, n_theta, n_phi)
    s_out = sorted(s_out)
    targets = [round(s / dt) for s in s_out]
    for s, k in zip(s_out, targets):
        if abs(k * dt - s) > 1e-9 * max(1.0, s):
            raise ValueError(f"s = {s} is not a whole number of steps dt = {dt}")

    init_state, area_vec, norm_psi0, norm_vI, total_heat = prepare_states(problem)
    gates = ansatz_gates(problem.n_sys, n_layers)
    energy, metric, grad, overlap = build_qnodes(problem, init_state, area_vec, gates, shots)

    params = onp.zeros(len(gates))          # theta = 0  <=>  phi = psi0_hat exactly
    lnorm = 0.0
    step = 0
    rows = []
    for s, k in zip(s_out, targets):
        while step < k:
            params, lnorm = rk4_step(params, lnorm, dt, energy, metric, grad, rcond)
            step += 1
        probs = overlap(pnp.array(params, requires_grad=False))
        ov = float(probs[0] - probs[1])
        norm_retention = float(onp.exp(lnorm))
        heat_fraction = norm_vI * norm_psi0 * norm_retention * ov / total_heat
        rows.append(dict(
            method="vite", beta=beta, n_theta=n_theta, n_phi=n_phi, n_vertices=problem.n_vertices, s=s,
            n_layers=n_layers, n_params=len(gates), dt=dt, shots=shots,
            heat_fraction=heat_fraction, norm_retention=norm_retention,
        ))
    return rows, problem, params, gates
