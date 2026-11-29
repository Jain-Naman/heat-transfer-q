# =======================================================================================================
# qsvt_validation.py -- checks of the QSVT pipeline in qsvt_heat.py. None of this is part of the
# algorithm; it exists to verify it.

#     qsvt_scalar_response     real part of the QSVT block for a scalar input y
#     angle_reproduction_error do the angles reproduce the Chebyshev polynomials?
#     polynomial_error         max |(kappa/2)(P_even + P_odd) - (kappa/2) f| on [-1, 1], undoing kappa/2
#     block_encoding_error     is U_Y unitary, and is its top-left block Y?

# The classical reference is in reference.py. Call these checks directly when needed.

# =======================================================================================================


import numpy as np
from numpy.polynomial import Chebyshev
import pennylane as qp

from qsvt_heat import target_parts, GRID


def qsvt_scalar_response(angles, y):
    """Re of the top-left entry of the QSVT unitary for the 1x1 block encoding y."""
    U = qp.matrix(qp.QSVT(qp.BlockEncode(y, wires=[0]),
                          [qp.PCPhase(p, dim=1, wires=[0]) for p in angles]), wire_order=[0])
    return U[0, 0].real


def angle_reproduction_error(plan, n_points=21):
    """Max over [-1, 1] of |QSVT response - target Chebyshev polynomial|, for both parities."""
    pts = np.linspace(-1, 1, n_points)
    err_even = max(abs(qsvt_scalar_response(plan.angles_even, y) - Chebyshev(plan.cheb_even)(y)) for y in pts)
    err_odd = max(abs(qsvt_scalar_response(plan.angles_odd, y) - Chebyshev(plan.cheb_odd)(y)) for y in pts)
    return float(max(err_even, err_odd))


def polynomial_error(plan):
    """Max over [-1, 1] of |(P_even + P_odd)/kappa - f|, the approximation error of exp(-sS)."""
    f, _, _ = target_parts(plan.s_tilde)
    approx = (Chebyshev(plan.cheb_even)(GRID) + Chebyshev(plan.cheb_odd)(GRID)) / plan.kappa
    return float(np.abs(approx - f(GRID)).max())


def block_encoding_error(U_Y, S_tilde):
    """(max |U^T U - I|, max |top-left block - Y|). Expensive: O(N^3). Use on small meshes only."""
    n = S_tilde.shape[0]
    Y = 2 * S_tilde - np.eye(n)
    unitarity = np.abs(U_Y.conj().T @ U_Y - np.eye(2 * n)).max()
    block = np.abs(U_Y[:n, :n] - Y).max()
    return float(unitarity), float(block)
