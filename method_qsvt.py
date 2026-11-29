from candidate.shell_operator import build_operators, initial_state
from candidate.shell_mesh import build_mesh

import numpy as np
import scipy.sparse as sp
import pyqsp

import pennylane as qp

BETA = 0.0
N_THETA = 16
N_PHI = 32
R = 3.0                      # major radius (units of r0)
X_SRC = np.array([R + 1.0, 0.0, 0.0])   # source point
radius = 1.0
s = 0.1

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

alpha = float(np.max(np.abs(S).sum(axis=1)))
print(alpha)

S_tilde = (S / alpha).toarray() # instantiates the full matrix in mem. can be replaced with an oracle access to the matrix elements because of sparsity

s_tilde = alpha * s # rescale appropriately

deg = 32

def target_even_function(x):
    return np.exp(-s_tilde*np.abs(x))

cheb_fit = np.polynomial.Chebyshev.interpolate(target_even_function, deg=deg)
poly_coeffs = cheb_fit.convert(kind=np.polynomial.Polynomial).coef

# verify odd degree terms are close to 0
assert np.allclose(poly_coeffs[1::2], 0.0, atol=1e-7)

poly_coeffs[1::2] = 0.0 # Force exact zero on all odd powers
# print(poly_coeffs)

angles = qp.poly_to_angles(poly_coeffs, routine="QSVT")

ancilla_wires = ["anc"]
sys_wires = [f"q{i}" for i in range(n_sys)]
all_wires = ancilla_wires + sys_wires

device = qp.device("default.qubit", wires=all_wires)

@qp.set_shots(shots=None)
@qp.qnode(device)
def qsvt_heat_kernel(init_state, area_vector):
    qp.StatePrep(init_state, sys_wires)

    block_encoding = qp.BlockEncode(S_tilde, wires = all_wires)
    projectors = [qp.PCPhase(phi, dim = dim, wires = all_wires) for phi in angles]

    qp.QSVT(block_encoding, projectors)

    qp.adjoint(qp.StatePrep)(area_vector, sys_wires)

    return qp.probs(wires=all_wires), qp.probs(wires=ancilla_wires)

init_state = psi0/norm_psi0
area_vec = vI/norm_vI

probs_all, probs_anc = qsvt_heat_kernel(init_state, area_vec)

aI = np.sqrt(probs_all[0])
anc_zero = np.sqrt(probs_anc[0])
init_total_heat = np.sum(v*psi0)

fs = (norm_vI*norm_psi0*aI)/init_total_heat

print("beta: ", BETA)
print("n_theta: ", N_THETA)
print("n_phi: ", N_PHI)
print("s: ", s)
print(f"Heat fraction: {fs}")
print(f"Norm retention: {anc_zero}")