# ===============================================================================================
# report/data.py -- read the results CSVs and select rows. No computation of new results here.

#     load_results    {method: rows}, duplicates removed (the LAST run of a parameter set wins)
#     select          rows matching given column values (floats compared with a tolerance)
#     series          (x, y) arrays from rows, sorted by x
#     power_fit       exponent and prefactor of y = c N^p by least squares in log-log
#     alpha           alpha = max row sum of S for a mesh (recomputed from the operator)
#     near_area_fraction  share of the surface area (lumped masses) in the near set |x - x_src| <= 1
# ===============================================================================================

import os
from functools import lru_cache

import numpy as np

from problem import build_problem
from qsvt_heat import operator_alpha
from resources import load_csv
from sweep_io import KEY_COLUMNS

FILES = {
    "classical": "classical_runs.csv",
    "qsvt": "qsvt_runs.csv",
    "vite": "vite_runs.csv",
    "validation": "qsvt_validation.csv",
}
# Columns that, together with KEY_COLUMNS, identify one parameter set of each method.
PARAM_COLUMNS = {
    "classical": [],
    "qsvt": ["eps_poly", "shots"],
    "vite": ["n_layers", "dt", "shots"],
    "validation": ["eps_poly"],
}


def _dedupe(rows, columns):
    unique = {}
    for row in rows:                                 # later rows overwrite earlier ones
        unique[tuple(row[c] for c in columns)] = row
    return list(unique.values())


def load_results(results_dir="results"):
    data = {}
    for name, fname in FILES.items():
        path = os.path.join(results_dir, fname)
        rows = load_csv(path) if os.path.exists(path) else []
        data[name] = _dedupe(rows, KEY_COLUMNS + PARAM_COLUMNS[name])
    return data


def _match(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and np.isclose(float(a), float(b), rtol=1e-9, atol=1e-12)
    return a == b


def select(rows, **conditions):
    return [r for r in rows if all(_match(r[k], v) for k, v in conditions.items())]


def series(rows, x, y):
    """Sorted arrays; y may be a column name or a function of the row."""
    rows = sorted(rows, key=lambda r: r[x])
    get = y if callable(y) else (lambda r: r[y])
    return np.array([r[x] for r in rows], float), np.array([get(r) for r in rows], float)


def meshes(rows):
    """Sorted unique (n_theta, n_phi) in the rows."""
    return sorted({(r["n_theta"], r["n_phi"]) for r in rows}, key=lambda m: m[0] * m[1])


def mesh_label(n_theta, n_phi):
    return rf"{n_theta}$\times${n_phi}"


def power_fit(N, y):
    """(p, c) with y ~ c N^p, least squares on log y against log N."""
    p, logc = np.polyfit(np.log(N), np.log(y), 1)
    return float(p), float(np.exp(logc))


@lru_cache(maxsize=None)
def alpha(beta, n_theta, n_phi):
    return operator_alpha(build_problem(float(beta), int(n_theta), int(n_phi)).S)


@lru_cache(maxsize=None)
def near_area_fraction(beta, n_theta, n_phi):
    """sum_{near} m_i / sum_i m_i: the discretised area of the region within distance 1 of the source,
    as a fraction of the total area. Geometry only (mesh + lumped masses), no time evolution."""
    p = build_problem(float(beta), int(n_theta), int(n_phi))
    near = p.vI > 0
    return float(p.m[near].sum() / p.m.sum())
