# ===============================================================================================
# problem.py -- the problem definition shared by every method (QSVT, vITE, classical baseline).

#     Problem          mesh, operator S, initial state, observable vectors v and v_I
#     build_problem    builds a Problem from the supplied candidate package
#     prepare_states   normalised amplitude vectors + the classical constants needed to undo them
# ===============================================================================================

from dataclasses import dataclass

import numpy as np

from candidate.shell_mesh import build_mesh
from candidate.shell_operator import build_operators, initial_state

R = 3.0                                    # major radius (units of r0)
X_SRC = np.array([R + 1.0, 0.0, 0.0])      # source point
RADIUS = 1.0                               # "within distance 1 of the source"


@dataclass
class Problem:
    beta: float
    n_theta: int
    n_phi: int
    X: np.ndarray          # (N, 3) vertex positions
    m: np.ndarray          # (N,) lumped areas
    S: object              # (N, N) sparse symmetric operator
    psi0: np.ndarray       # (N,) initial state, unnormalised
    v: np.ndarray          # sqrt(m): <v, psi> = total heat
    vI: np.ndarray         # v restricted to the vertices within RADIUS of the source

    @property
    def n_vertices(self):
        return len(self.m)

    @property
    def n_sys(self):
        n = int(np.log2(self.n_vertices))
        if 2**n != self.n_vertices:
            raise ValueError(f"N = {self.n_vertices} is not a power of two (needs padding)")
        return n


def build_problem(beta, n_theta, n_phi):
    """Mesh, operator, initial state and observable vectors from the supplied candidate package."""
    X, triangles = build_mesh(beta, n_theta, n_phi)
    W, m, S = build_operators(X, triangles)
    u0, psi0 = initial_state(X, m)
    near = np.linalg.norm(X - X_SRC, axis=1) <= RADIUS
    v = np.sqrt(m)
    vI = np.where(near, v, 0.0)
    return Problem(beta, n_theta, n_phi, X, m, S, psi0, v, vI)


# CLASSICAL-COST: O(N) per vector (norms, total heat) + O(N) gates per generic StatePrep.
#    Loading an arbitrary N-vector into amplitudes needs O(N) gates, and the normalisations
#    ||psi0||, ||vI||, <v, psi0> are O(N) classical sums. That is already as much work as one
#    classical sparse mat-vec.
#    Real implementation: prepare psi0 (a Gaussian times sqrt(m)) and vI (an indicator times sqrt(m))
#    with a structured polylog(N) state preparation from closed-form expressions (e.g. Grover-Rudolph
#    on integrable profiles), and compute the norms analytically or by quadrature.
def prepare_states(problem):
    """Normalised amplitude vectors and the classical normalisation constants needed to undo them."""
    norm_psi0 = np.linalg.norm(problem.psi0)
    norm_vI = np.linalg.norm(problem.vI)
    total_heat = float(problem.v @ problem.psi0)      # conserved in time, so the s = 0 value is valid
    return problem.psi0 / norm_psi0, problem.vI / norm_vI, norm_psi0, norm_vI, total_heat
