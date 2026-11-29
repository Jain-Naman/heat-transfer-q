# ===============================================================================================
# classical_baseline.py -- the measured classical baseline: the supplied reference solver
# (scipy expm_multiply, Al-Mohy & Higham 2011, truncated Taylor series with scaling) timed, and its
# cost counted in sparse matrix-vector products.

#     time_evolve        wall time of the supplied shell_reference.evolve (best of `repeats`)
#     CountingOperator   S wrapped as a LinearOperator that counts every product with a vector
#     count_matvecs      the same expm_multiply run through CountingOperator
#     run_classical      both, plus the two quantities, for one parameter set

# Why two runs: expm_multiply does not report how many products it used. Passing S as a
# LinearOperator lets us count them, including the products spent estimating ||A^p||_1 to choose
# the Taylor degree and the number of scaling steps. On a sparse matrix scipy computes ||A||_1
# exactly instead of estimating it, so the two runs can differ slightly in work. run_classical checks
# that both give the same psi(s); the timed run is the unmodified supplied solver.

# Cost model: one product costs O(nnz) = O(N) (about 7 non-zeros per row on this mesh), and the
# number of products grows with s ||S||, which itself grows like N here (alpha ~ 0.1 N).
# Sweeps: run_classical.py.
# ===============================================================================================

import time

import numpy as np
from scipy.sparse.linalg import LinearOperator, expm_multiply

from problem import build_problem
from reference import evolve, quantities


class CountingOperator(LinearOperator):
    """A sparse matrix as a LinearOperator; n_matvec counts products with single vectors."""

    def __init__(self, A):
        super().__init__(dtype=A.dtype, shape=A.shape)
        self.A = A
        self.n_matvec = 0

    def _matvec(self, x):
        self.n_matvec += 1
        return self.A @ x

    def _matmat(self, X):
        self.n_matvec += X.shape[1]          # a block of k vectors costs k products
        return self.A @ X

    def _rmatvec(self, x):
        self.n_matvec += 1
        return self.A.T @ x

    def _rmatmat(self, X):
        self.n_matvec += X.shape[1]
        return self.A.T @ X


def time_evolve(S, psi0, s, repeats=3):
    """(psi(s), best wall time in seconds) of the supplied reference solver."""
    best = np.inf
    for _ in range(repeats):
        t0 = time.perf_counter()
        psi = evolve(S, psi0, s)
        best = min(best, time.perf_counter() - t0)
    return psi, best


def count_matvecs(S, psi0, s):
    """(psi(s), number of sparse products) from expm_multiply on a counting LinearOperator."""
    A = (-s * S).tocsr()
    op = CountingOperator(A)
    psi = expm_multiply(op, psi0, traceA=float(A.diagonal().sum()))   # exact trace: O(N), no products
    return psi, op.n_matvec


def run_classical(beta, n_theta, n_phi, s, repeats=3, problem=None, rtol=1e-8):
    """Classical baseline for one parameter set. Returns (results dict, problem).

    The wall time covers the solve only, not building the mesh and operator.
    """
    problem = problem or build_problem(beta, n_theta, n_phi)
    psi, wall_time = time_evolve(problem.S, problem.psi0, s, repeats)
    psi_counted, n_matvec = count_matvecs(problem.S, problem.psi0, s)
    rel = np.linalg.norm(psi_counted - psi) / np.linalg.norm(psi)
    if rel > rtol:
        raise RuntimeError(f"counting run differs from the timed run: relative error {rel:.2e}")
    hf, nr = quantities(problem.X, problem.m, problem.psi0, psi)
    results = dict(
        method="classical", beta=beta, n_theta=n_theta, n_phi=n_phi, n_vertices=problem.n_vertices, s=s,
        heat_fraction=float(hf), norm_retention=float(nr),
        wall_time_s=wall_time, n_matvec=n_matvec,
    )
    return results, problem
