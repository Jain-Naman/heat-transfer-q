from candidate.shell_operator import build_operators, initial_state
from candidate.shell_mesh import build_mesh

import numpy as np
import scipy as sp
from scipy.sparse.linalg import svds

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

# spectral_norm = svds(S, k=1, return_singular_vectors=False, which="LM")[0]
# print(spectral_norm)
norm_psi0 = np.linalg.norm(psi0)

psi0_state = psi0.reshape(-1, 1) / norm_psi0
psi0_state[np.abs(psi0_state) < 1e-9] = 0

near = np.linalg.norm(X - X_SRC, axis=1) <= radius # the set of points I
v = np.sqrt(m)

vI = v.copy()
vI[~near] = 0
norm_vI = np.linalg.norm(vI)

vI_state = vI.reshape(-1, 1)/norm_vI

print(S.shape)
print(vI_state.shape)
print(psi0_state.shape)

# TODO
# Implementation of LCU decomposition of the operator 
# S = M^{-1/2} W M^{-1/2} = \sum_i c_{i} P_i where P_i is a unitary operator (Pauli operator) and c_{i} >= 0
# The decomposition is possible because S is a symmetric postiive sem-deifinte matrix

# Block encode S into U_S.
# Approximate e^{-sS} = 1 - sS + (sS)^2/2! + ...
# Write this as the polynomial approximation and implement using QSVT
# Construct operators that implement psi0 and vI

n_sys = int(np.log2(len(psi0_state)))

alpha = float(np.max(np.abs(S).sum(axis=1)))
s_tilde = s * alpha

S_tilde = (S / alpha).toarray()

deg = 32
delta = 1e-5

def target_even_poly(x):
    return 0.999*np.exp(-s_tilde*(np.sqrt(x**2 + delta**2) - delta))

cheb_fit = np.polynomial.Chebyshev.interpolate(target_even_poly, deg)
poly_coeffs = cheb_fit.convert(kind=np.polynomial.Polynomial).coef
# Force exact zero on all odd powers
poly_coeffs[1::2] = 0.0
print(poly_coeffs)

angles = qp.poly_to_angles(poly_coeffs, routine="QSVT")

ancilla_wires = ["anc"]
sys_wires = [f"q{i}" for i in range(n_sys)]
all_wires = ancilla_wires + sys_wires

device = qp.device("default.qubit", wires=all_wires)

@qp.set_shots(shots=None)
@qp.qnode(device)
def qsvt_heat_kernel(init_state, heat_mass_state):
    qp.StatePrep(init_state, sys_wires)

    block_encoding = qp.BlockEncode(S_tilde, wires=all_wires)
    projectors = [qp.PCPhase(phi, dim=2**n_sys, wires=all_wires) for phi in angles]

    qp.QSVT(block_encoding, projectors)

    qp.adjoint(qp.StatePrep)(heat_mass_state, sys_wires)

    return qp.probs(wires=all_wires), qp.probs(wires=ancilla_wires)

# full_state = qsvt_heat_kernel(psi0/norm_psi0)

# # Post-select on ancilla wires being |0...0> (first 'dim' entries) and undo 0.999 scaling
# qsvt_result = np.real(full_state[:2**n_sys]) * norm_psi0 / 0.999
# exact_result = sp.sparse.linalg.expm_multiply(-s * S, psi0)

# print("QSVT approximation:", np.round(qsvt_result, 5))
# print("Exact exp(-sS) v:  ", np.round(exact_result, 5))
# print("Max absolute error:", np.round(np.sum((qsvt_result[:2**n_sys] - exact_result)**2), 5))

probs_all, probs_anc = qsvt_heat_kernel(psi0/norm_psi0, vI/norm_vI)
aI = np.sqrt(probs_all[0])

print("beta: ", BETA)
print("n_theta: ", N_THETA)
print("n_phi: ", N_PHI)
print("s: ", s)

f_s = norm_psi0*norm_vI*aI/np.sum(v*psi0)
print(f_s)

r_s = probs_anc[0]
print(r_s)
