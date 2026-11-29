# ===============================================================================================
# reference.py -- access to the supplied classical reference (candidate/shell_reference.py).

#     evolve, quantities    re-exported unchanged from candidate/shell_reference.py
#     classical_reference   (heat_fraction, norm_retention) for a Problem at time s

# The supplied package uses bare sibling imports (from shell_mesh import ...), so shell_reference
# can only be imported with candidate/ on the path. We import it; we never modify it, and we never
# run it as a script (that rewrites candidate/reference_values.csv).
# ===============================================================================================

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "candidate"))
from shell_reference import evolve, quantities  # noqa: E402,F401


def classical_reference(problem, s):
    """(heat_fraction, norm_retention) from the supplied classical reference (expm_multiply).

    Note: quantities() computes the heat fraction with the total heat at time s, while the quantum
    estimates use the total heat at s = 0. Agreement also confirms that total heat is conserved.
    """
    psi = evolve(problem.S, problem.psi0, s)
    hf, nr = quantities(problem.X, problem.m, problem.psi0, psi)
    return float(hf), float(nr)
