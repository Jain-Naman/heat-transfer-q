from candidate.shell_operator import build_operators, initial_state
from candidate.shell_mesh import build_mesh

import numpy as np
from numpy.polynomial import Chebyshev
from scipy.sparse.linalg import expm_multiply

import pennylane as qp
# PennyLane's iterative QSP-angle optimiser (Dong, Meng, Whaley, Lin 2021, arXiv:2002.11649). It is a
# private function. The public qp.poly_to_angles only accepts monomial coefficients, and those become
# numerically useless above degree ~40 (coefficients ~1e10 that must cancel). This function takes the
# Chebyshev coefficients directly, which stay O(1).
from pennylane.templates.subroutines.qsvt import _qsp_optimization_scipy

BETA = 0.0
N_THETA = 16
N_PHI = 32
R = 3.0                      # major radius (units of r0)
X_SRC = np.array([R + 1.0, 0.0, 0.0])   # source point
radius = 1.0
s = 0.1
EPS_POLY = 1e-6              # target max error of the polynomial approximation of exp on [-1, 1]

X, triangles = build_mesh(BETA, N_THETA, N_PHI)
W, m, S = build_operators(X, triangles)
u0, psi0 = initial_state(X, m) # both are unnormalized

norm_psi0 = np.linalg.norm(psi0)

near = np.linalg.norm(X - X_SRC, axis=1) <= radius # the set of points I

v = np.sqrt(m)
vI = v.copy()
vI[~near] = 0
norm_vI = np.linalg.norm(vI)

n_sys = int(np.log2(S.shape[0]))
dim = 2**n_sys

alpha = float(np.max(np.abs(S).sum(axis=1)))   # row-sum bound >= ||S||, so the spectrum of S/alpha lies in [0, 1]

S_tilde = (S / alpha).toarray() # instantiates the full matrix in mem. can be replaced with an oracle access to the matrix elements because of sparsity

s_tilde = alpha * s # rescale appropriately

# ---------------------------------------------------------------------------------------------
# Issue 4: make the target function smooth by shifting the spectrum.
#
# The previous target exp(-s_tilde |x|) has a kink at x = 0, which is exactly the zero eigenvalue
# (the conserved constant mode), so the Chebyshev error fell only like ~1/deg.
# Shift instead: Y = 2 S_tilde - I has eigenvalues y in [-1, 1], and
#       exp(-s S) = exp(-s_tilde S_tilde) = f(Y),      f(y) = exp(-s_tilde (y + 1) / 2).
# f is analytic on [-1, 1], so its Chebyshev error decays super-exponentially once
# deg >~ sqrt(s_tilde * log(1/eps)).
# The price: f has no definite parity, and QSVT with real angles only makes even or odd polynomials.
# So f = f_even + f_odd is built from two QSVT sequences, combined with an LCU (see the circuit).
# ---------------------------------------------------------------------------------------------
Y = 2 * S_tilde - np.eye(dim)

def f(y):
    return np.exp(-s_tilde * (y + 1) / 2)

def f_even(y):
    return (f(y) + f(-y)) / 2      # = e^{-s~/2} cosh(s~ y / 2)

def f_odd(y):
    return (f(y) - f(-y)) / 2      # = -e^{-s~/2} sinh(s~ y / 2)

# A QSVT polynomial must satisfy |P| <= 1 on [-1, 1]. kappa scales both parts to at most 0.95.
# The 0.05 margin keeps the angle finder well conditioned.
grid = np.linspace(-1, 1, 2001)
kappa = 0.95 / max(np.abs(f_even(grid)).max(), np.abs(f_odd(grid)).max())

def chebyshev_fit(func, parity, eps):
    """Lowest-degree Chebyshev interpolant of the given parity with max error < eps on [-1, 1]."""
    for deg in range(2 + parity, 401, 2):
        coeffs = Chebyshev.interpolate(func, deg).coef
        coeffs[1 - parity::2] = 0.0                 # drop the wrong-parity terms (zero up to round-off)
        if np.abs(Chebyshev(coeffs)(grid) - func(grid)).max() < eps:
            return deg, coeffs
    raise RuntimeError("no Chebyshev fit below degree 400")

def qsvt_angles(coeffs, deg):
    """QSVT angles for the definite-parity polynomial with these Chebyshev coefficients."""
    parity = deg % 2
    phis_qsp, _ = _qsp_optimization_scipy(deg, coeffs[parity::2])
    return qp.transform_angles(phis_qsp, "QSP", "QSVT")

deg_even, cheb_even = chebyshev_fit(lambda y: kappa * f_even(y), 0, kappa * EPS_POLY / 2)
deg_odd, cheb_odd = chebyshev_fit(lambda y: kappa * f_odd(y), 1, kappa * EPS_POLY / 2)
angles_even = qsvt_angles(cheb_even, deg_even)
angles_odd = qsvt_angles(cheb_odd, deg_odd)

# Check that the angles reproduce the polynomials (scalar QSVT, real part of the top-left entry).
def qsvt_scalar_response(angles, y):
    U = qp.matrix(qp.QSVT(qp.BlockEncode(y, wires=[0]), [qp.PCPhase(p, dim=1, wires=[0]) for p in angles]), wire_order=[0])
    return U[0, 0].real
check_pts = np.linspace(-1, 1, 21)
angle_err = max(max(abs(qsvt_scalar_response(angles_even, y) - Chebyshev(cheb_even)(y)) for y in check_pts),
                max(abs(qsvt_scalar_response(angles_odd, y) - Chebyshev(cheb_odd)(y)) for y in check_pts))

# Block encoding of Y. qp.BlockEncode would silently divide Y by ||Y Y^T||_inf, which is 1.0-1.07 here.
# That is the same problem as issue 2, and it would change the evolution time. So build the standard
# unitary dilation exactly from the eigendecomposition (simulation only; on hardware, U_Y comes from
# sparse access or from an LCU of U_{S_tilde} and I):
#       U_Y = [[Y, sqrt(I - Y^2)], [sqrt(I - Y^2), -Y]],   top-left block = ancilla |0>.
lam, V = np.linalg.eigh(Y)
lam = np.clip(lam, -1.0, 1.0)
comp = (V * np.sqrt(1.0 - lam**2)) @ V.T          # sqrt(I - Y^2)
U_Y = np.block([[Y, comp], [comp, -Y]])

# ---------------------------------------------------------------------------------------------
# Issue 1: QSVT with real angles gives the block P(Y) + i Q(Y), not P(Y).
# For a real block encoding, flipping every angle phi -> -phi gives the conjugate, P(Y) - i Q(Y).
# So with an extra qubit "re" in |+>, apply angles +phi if re = 0 and -phi if re = 1, then a
# Hadamard again; the re = 0 component is (U_phi + U_-phi)/2, whose block is exactly P(Y).
# The projector phase PCPhase(phi, dim = 2^n_sys) is just RZ(-2 phi) on the ancilla. So the
# +/- phi choice is a single MultiRZ(-2 phi) on (re, anc), and the block encoding is not controlled.
#
# Parity LCU: a second qubit "par" in |+> picks the even branch (par = 0) or the odd branch (par = 1).
# After the final Hadamards, the par = re = anc = 0 block is
#       (1/2) (P_even(Y) + P_odd(Y)) = (kappa / 2) f(Y) = (kappa / 2) exp(-s S).
# ---------------------------------------------------------------------------------------------
lcu_wires = ["par", "re"]
ancilla_wires = ["anc"]
sys_wires = [f"q{i}" for i in range(n_sys)]
all_wires = lcu_wires + ancilla_wires + sys_wires
be_wires = ancilla_wires + sys_wires

def real_part_qsvt(angles):
    """QSVT sequence whose block, after the 're' Hadamards, is Re of the QSVT polynomial."""
    block_encoding = qp.QubitUnitary(U_Y, wires=be_wires)
    projectors = [qp.MultiRZ(-2 * phi, wires=["re", "anc"]) for phi in angles]
    return qp.QSVT(block_encoding, projectors)

device = qp.device("default.qubit", wires=all_wires)

@qp.set_shots(shots=10000)
@qp.qnode(device)
def qsvt_heat_kernel(init_state, area_vector):
    qp.StatePrep(init_state, sys_wires)

    qp.Hadamard("par")
    qp.Hadamard("re")
    qp.ctrl(real_part_qsvt, control="par", control_values=0)(angles_even)
    qp.ctrl(real_part_qsvt, control="par", control_values=1)(angles_odd)
    qp.Hadamard("par")
    qp.Hadamard("re")

    qp.adjoint(qp.StatePrep)(area_vector, sys_wires)

    # probs_all[0]   = P(par = re = anc = 0 and system back in |area_vector>)
    # probs_flags[0] = P(par = re = anc = 0)  (success probability of the whole block)
    return qp.probs(wires=all_wires), qp.probs(wires=lcu_wires + ancilla_wires)

init_state = psi0/norm_psi0
area_vec = vI/norm_vI

probs_all, probs_flags = qsvt_heat_kernel(init_state, area_vec)

# The successful block is (kappa/2) exp(-sS) psi0_hat, so undo the factor kappa/2.
scale = 2 / kappa
aI = scale * np.sqrt(probs_all[0])            # |<vI_hat| exp(-sS) |psi0_hat>|  (heat is positive, so no sign is lost)
norm_retention = scale * np.sqrt(probs_flags[0])
init_total_heat = np.sum(v*psi0)               # total heat is conserved, so the s = 0 value is valid

fs = (norm_vI*norm_psi0*aI)/init_total_heat

# Classical reference: the same computation as candidate/shell_reference.evolve (expm_multiply).
psi_ref = expm_multiply(-s * S, psi0)
fs_ref = np.sum(vI * psi_ref) / init_total_heat
nr_ref = np.linalg.norm(psi_ref) / norm_psi0

print("beta: ", BETA)
print("n_theta: ", N_THETA)
print("n_phi: ", N_PHI)
print("n_vertices: ", N_THETA*N_PHI)
print("s: ", s, "  s_tilde: ", s_tilde)
print(f"QSVT degrees: even {deg_even}, odd {deg_odd}   (max angle-reproduction error {angle_err:.1e})")
print(f"Success probability of the block: {probs_flags[0]:.4f}")
print(f"Heat fraction:  {fs:.10f}   (reference {fs_ref:.10f}, error {abs(fs - fs_ref):.1e})")
print(f"Norm retention: {norm_retention:.10f}   (reference {nr_ref:.10f}, error {abs(norm_retention - nr_ref):.1e})")
