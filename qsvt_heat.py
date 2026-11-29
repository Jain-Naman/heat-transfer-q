# ===============================================================================================
# qsvt_heat.py -- core routines: QSVT estimate of the heat fraction and the norm retention.

# Pipeline (one call to `run_qsvt` does all of it):
#     build_problem        mesh, operator S, initial state, observable vector v_I
#     rescale_operator     S_tilde = S / alpha, spectrum in [0, 1]
#     plan_polynomials     smooth target f(y) = exp(-s_tilde (y+1)/2) on Y = 2 S_tilde - I,
#                          split into even + odd parts, Chebyshev fits, QSVT angles
#     block_encoding_unitary   unitary U_Y with top-left block Y
#     build_circuit        LCU over parity (qubit "par") and the real-part trick (qubit "re")
#     run_qsvt             runs the circuit and converts the probabilities to the two quantities

# Validation (angle checks, classical reference) is in qsvt_validation.py.
# Parameter sweeps and recording results are in run_qsvt.py.
# ===============================================================================================

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import Chebyshev

import pennylane as qp
# PennyLane's iterative QSP-angle optimiser (Dong, Meng, Whaley, Lin 2021, arXiv:2002.11649). It is a
# private function. The public qp.poly_to_angles only accepts monomial coefficients, and those become
# numerically useless above degree ~40 (coefficients ~1e10 that must cancel). This function takes the
# Chebyshev coefficients directly, which stay O(1).
from pennylane.templates.subroutines.qsvt import _qsp_optimization_scipy

from candidate.shell_mesh import build_mesh
from candidate.shell_operator import build_operators, initial_state

R = 3.0                                    # major radius (units of r0)
X_SRC = np.array([R + 1.0, 0.0, 0.0])      # source point
RADIUS = 1.0                               # "within distance 1 of the source"
KAPPA_MARGIN = 0.95                        # |QSVT polynomial| <= 0.95 on [-1, 1]
GRID = np.linspace(-1, 1, 2001)            # grid for checking polynomial fits


# ------------------------------------------------------------------------------------------------
# Problem set-up
# ------------------------------------------------------------------------------------------------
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


# CLASSICAL-COST: alpha O(nnz) = O(N); dense S_tilde O(N^2) memory.
#    The exact max row sum reads every non-zero of S. The dense matrix is only there because the
#    simulator needs it.
#    Real implementation: an a-priori bound for alpha (max vertex degree x max |cot weight| / min
#    mass, from mesh geometry) and sparse-access oracles that compute S_ij on the fly in polylog(N).
def rescale_operator(S):
    """alpha >= ||S|| (row-sum bound) and S_tilde = S / alpha with spectrum in [0, 1]."""
    alpha = float(np.max(np.abs(S).sum(axis=1)))
    return alpha, (S / alpha).toarray()


# ------------------------------------------------------------------------------------------------
# Polynomial approximation and QSVT angles  (cost independent of N: depends only on s_tilde, eps)
# ------------------------------------------------------------------------------------------------
# exp(-s S) = exp(-s_tilde S_tilde) = f(Y),  Y = 2 S_tilde - I,  f(y) = exp(-s_tilde (y + 1) / 2).
# f is analytic on [-1, 1], so the degree needed grows like sqrt(s_tilde log(1/eps)). (The earlier
# target exp(-s_tilde |x|) had a kink at the zero eigenvalue, which made convergence ~1/deg.)
# QSVT with real angles makes only even or odd polynomials, so f = f_even + f_odd.

@dataclass
class QSVTPlan:
    s: float
    alpha: float
    s_tilde: float
    eps_poly: float
    kappa: float               # both parity parts scaled by kappa so |P| <= KAPPA_MARGIN
    deg_even: int
    deg_odd: int
    cheb_even: np.ndarray      # Chebyshev coefficients of P_even ~ kappa * f_even
    cheb_odd: np.ndarray       # Chebyshev coefficients of P_odd  ~ kappa * f_odd
    angles_even: np.ndarray
    angles_odd: np.ndarray


def target_parts(s_tilde):
    """(f, f_even, f_odd) for f(y) = exp(-s_tilde (y + 1) / 2)."""
    def f(y):
        return np.exp(-s_tilde * (y + 1) / 2)

    def f_even(y):
        return (f(y) + f(-y)) / 2          # = e^{-s~/2} cosh(s~ y / 2)

    def f_odd(y):
        return (f(y) - f(-y)) / 2          # = -e^{-s~/2} sinh(s~ y / 2)
    return f, f_even, f_odd


def chebyshev_fit(func, parity, eps, max_deg=100):
    """Lowest-degree Chebyshev interpolant of the given parity with max error < eps on [-1, 1]."""
    for deg in range(2 + parity, max_deg + 1, 2):
        coeffs = Chebyshev.interpolate(func, deg).coef
        coeffs[1 - parity::2] = 0.0        # drop the wrong-parity terms (zero up to round-off)
        if np.abs(Chebyshev(coeffs)(GRID) - func(GRID)).max() < eps:
            return deg, coeffs
    raise RuntimeError(f"no Chebyshev fit below degree {max_deg}")


def qsvt_angles(coeffs, deg):
    """QSVT angles for the definite-parity polynomial with these Chebyshev coefficients."""
    parity = deg % 2
    phis_qsp, _ = _qsp_optimization_scipy(deg, coeffs[parity::2])
    return qp.transform_angles(phis_qsp, "QSP", "QSVT")


def plan_polynomials(alpha, s, eps_poly):
    """Choose kappa, degrees and angles so that (kappa/2)(P_even + P_odd) = (kappa/2) f to within eps."""
    s_tilde = alpha * s
    _, f_even, f_odd = target_parts(s_tilde)
    kappa = KAPPA_MARGIN / max(np.abs(f_even(GRID)).max(), np.abs(f_odd(GRID)).max())
    # The error in f is at most the sum of the two parts' errors, so each part gets eps/2.
    deg_even, cheb_even = chebyshev_fit(lambda y: kappa * f_even(y), 0, kappa * eps_poly / 2)
    deg_odd, cheb_odd = chebyshev_fit(lambda y: kappa * f_odd(y), 1, kappa * eps_poly / 2)
    return QSVTPlan(s, alpha, s_tilde, eps_poly, kappa, deg_even, deg_odd, cheb_even, cheb_odd,
                    qsvt_angles(cheb_even, deg_even), qsvt_angles(cheb_odd, deg_odd))


# ------------------------------------------------------------------------------------------------
# Block encoding and circuit
# ------------------------------------------------------------------------------------------------
# CLASSICAL-COST: O(N^3) time (full eigendecomposition), O(N^2) memory.
#    This builds U_Y = [[Y, sqrt(I-Y^2)], [sqrt(I-Y^2), -Y]] by diagonalising Y. Once you have the
#    eigendecomposition you could compute exp(-sS) psi0 directly, so this is far more expensive
#    than the classical solve.
#    Real implementation: a sparse-access block encoding of S_tilde (row/column oracles plus an
#    O(1)-sparsity rotation; polylog(N) gates per query), and Y = 2 S_tilde - I by an LCU with I.
#    Caveat: that LCU can carry a subnormalisation of up to 3, which raises the effective s_tilde
#    and so the degree. (qp.BlockEncode is also not an option: it silently divides Y by
#    ||Y Y^T||_inf = 1.00-1.07 here.)
def block_encoding_unitary(S_tilde):
    """Exact unitary dilation of Y = 2 S_tilde - I (top-left block, ancilla |0>, is Y)."""
    Y = 2 * S_tilde - np.eye(S_tilde.shape[0])
    lam, V = np.linalg.eigh(Y)
    lam = np.clip(lam, -1.0, 1.0)
    comp = (V * np.sqrt(1.0 - lam**2)) @ V.T          # sqrt(I - Y^2)
    return np.block([[Y, comp], [comp, -Y]])


# Real part: QSVT with real angles gives the block P(Y) + i Q(Y). For a real block
# encoding, flipping every angle phi -> -phi gives P(Y) - i Q(Y). With qubit "re" in |+>, angles +phi
# if re = 0 and -phi if re = 1, then a Hadamard again: the re = 0 component is (U_phi + U_-phi)/2,
# whose block is exactly P(Y). PCPhase(phi, dim = 2^n_sys) equals RZ(-2 phi) on the ancilla, so the
# +/- phi choice is one MultiRZ(-2 phi) on (re, anc), and the block encoding is not controlled.
# Parity LCU: qubit "par" in |+> picks the even branch (par = 0) or the odd branch (par = 1).
# The par = re = anc = 0 block is (1/2)(P_even + P_odd)(Y) = (kappa/2) exp(-s S).
LCU_WIRES = ["par", "re"]
ANCILLA_WIRES = ["anc"]


def _real_part_qsvt(U_Y, be_wires, angles):
    projectors = [qp.MultiRZ(-2 * phi, wires=["re", "anc"]) for phi in angles]
    return qp.QSVT(qp.QubitUnitary(U_Y, wires=be_wires), projectors)


def build_circuit(U_Y, plan, n_sys, shots=None):
    """QNode(init_state, area_vector) -> (probs over all wires, probs over the flag wires).

    probs_all[0]   = P(par = re = anc = 0 and system back in |area_vector>)
    probs_flags[0] = P(par = re = anc = 0)  (success probability of the whole block)
    shots=None gives exact probabilities; an integer samples them, as a real device would.
    """
    sys_wires = [f"q{i}" for i in range(n_sys)]
    be_wires = ANCILLA_WIRES + sys_wires
    all_wires = LCU_WIRES + be_wires
    device = qp.device("default.qubit", wires=all_wires)

    @qp.set_shots(shots=shots)
    @qp.qnode(device)
    def qsvt_heat_kernel(init_state, area_vector):
        qp.StatePrep(init_state, sys_wires)
        qp.Hadamard("par")
        qp.Hadamard("re")
        qp.ctrl(_real_part_qsvt, control="par", control_values=0)(U_Y, be_wires, plan.angles_even)
        qp.ctrl(_real_part_qsvt, control="par", control_values=1)(U_Y, be_wires, plan.angles_odd)
        qp.Hadamard("par")
        qp.Hadamard("re")
        qp.adjoint(qp.StatePrep)(area_vector, sys_wires)
        return qp.probs(wires=all_wires), qp.probs(wires=LCU_WIRES + ANCILLA_WIRES)

    return qsvt_heat_kernel


# ------------------------------------------------------------------------------------------------
# End to end
# ------------------------------------------------------------------------------------------------
def estimate_quantities(probs_all, probs_flags, plan, norm_psi0, norm_vI, total_heat):
    """Turn measured probabilities into (heat_fraction, norm_retention).

    The successful block is (kappa/2) exp(-sS) psi0_hat, so undo the factor kappa/2.
    The square root loses the sign of <vI, psi(s)>, which is harmless because heat is positive.
    """
    scale = 2 / plan.kappa
    overlap = scale * np.sqrt(probs_all[0])          # |<vI_hat| exp(-sS) |psi0_hat>|
    heat_fraction = norm_vI * norm_psi0 * overlap / total_heat
    norm_retention = scale * np.sqrt(probs_flags[0])
    return float(heat_fraction), float(norm_retention)


def run_qsvt(beta, n_theta, n_phi, s, eps_poly=1e-6, shots=None, problem=None):
    """Full QSVT estimate for one parameter set. Returns (results dict, problem, plan, U_Y)."""
    problem = problem or build_problem(beta, n_theta, n_phi)
    init_state, area_vec, norm_psi0, norm_vI, total_heat = prepare_states(problem)
    alpha, S_tilde = rescale_operator(problem.S)
    plan = plan_polynomials(alpha, s, eps_poly)
    U_Y = block_encoding_unitary(S_tilde)
    circuit = build_circuit(U_Y, plan, problem.n_sys, shots=shots)
    probs_all, probs_flags = circuit(init_state, area_vec)
    hf, nr = estimate_quantities(probs_all, probs_flags, plan, norm_psi0, norm_vI, total_heat)
    results = dict(
        beta=beta, n_theta=n_theta, n_phi=n_phi, s=s, eps_poly=eps_poly, shots=shots,
        deg_even=plan.deg_even, deg_odd=plan.deg_odd,
        success_prob=float(probs_flags[0]),
        heat_fraction=hf, norm_retention=nr,
    )
    return results, problem, plan, U_Y
