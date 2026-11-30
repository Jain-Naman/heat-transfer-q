# Heat on a curved shell: simulated quantum algorithms

Heat diffuses on a torus-shaped shell. After discretisation, the scaled state $\psi = M^{1/2}u$ evolves as
$$\psi(s) = \text{exp}(-sS) \psi(0) \qquad S = M^{-1/2} W M^{1/2} = S^{T} \succeq 0$$

This repository computes two quantities for $\beta \in \{0.0, 0.2\}$ (the corrugation of the shell) and $s \in \{0.1, 1.0\}$:

- the heat fraction **F**: the share of the total heat $\sum_i m_i u_i$ within straight-line distance 1 of the source;
- the norm retention **R** = $\|\ \psi(s) \|\ /\|\ \psi(0) \|\ $

Three methods are compared:

| Method | Class | Where |
|---|---|---|
| Classical reference | action of the matrix exponential by truncated Taylor series with scaling (`scipy` `expm_multiply`, Al-Mohy & Higham) | `candidate/shell_reference.py`, timed and counted in `classical_baseline.py` |
| **QSVT** | block encoding + quantum singular value transformation | `qsvt_heat.py` |
| VITE | variational imaginary-time evolution (McLachlan) | `vite_heat.py` |

Both quantum methods run as exact state-vector simulations in PennyLane (`default.qubit`). They also run
with finite shots where stated.

## Setup

Python 3.13 with numpy, scipy, pennylane and matplotlib. Versions used: numpy 2.5.5, scipy 1.18.1,
pennylane 0.45.1, matplotlib 3.11.2.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install numpy scipy pennylane matplotlib
```

All commands below run from the repository root.

## Quick start: the basic results

```bash
python basic_results.py --skip-vite     # classical + QSVT, 4 cases x meshes 8x16 and 16x32   (~1 min)
python basic_results.py                 # also VITE on 8x16                                   (~10-15 min)
```

This prints F and R for every case and method, with the absolute error against the classical reference on
the same mesh, and writes `results/basic_results.csv`.

**VITE is slow.** Every RK4 step evaluates the full quantum metric tensor four times. One trajectory to
s = 1 on 8×16 takes about 5–7 min for each $\beta$.

## Full pipeline

The figures and tables are built in two stages.

1. **Sweeps** run the methods and **append** rows to `results/*.csv`. The committed CSVs already hold the
   runs used in the write-up, so this stage is only needed to reproduce or extend them.

   ```bash
   python run_classical.py     # classical baseline + mesh convergence, 8x16 ... 256x512 (~2 min)
   python run_qsvt.py          # QSVT, 4 brief cases on 8x16 and 16x32; options: --mesh --s --eps --shots
   python run_vite.py          # VITE trajectories, s = 0.1 ... 1.0 on 8x16 (slow); options: --layers --dt
   python run_validation.py    # QSVT pipeline checks (angles, polynomial, block encoding)
   ```

   Every script takes `--help`. For example, `python run_qsvt.py --mesh 32x64 --s 0.1 1.0` adds the
   32×64 mesh.

2. **Report** reads the CSVs, runs no simulation, and regenerates every figure and table (~5 s):

   ```bash
   python make_report.py       # -> figures/*.pdf, *.png  and  tables/*.tex
   ```

   `CONFIG` at the top of `make_report.py` selects which CSV rows are shown.

Resource counts derived from the CSVs, such as qubits, queries per shot and shots for a target accuracy:

```bash
python resources.py results/qsvt_runs.csv --eps 1e-2
```

## Repository layout

| File | Purpose |
|---|---|
| `candidate/` | **Supplied** package, read-only: mesh, cotangent operator, classical reference, self-check (`candidate/README.md`) |
| `problem.py` | Builds the problem (mesh, S, ψ₀, observable vectors) from `candidate/`; state normalisation |
| `reference.py` | Imports the supplied `evolve` / `quantities`; `classical_reference(problem, s)` |
| `classical_baseline.py` | Measured classical baseline: wall time and matrix-vector product count of `expm_multiply` |
| `qsvt_heat.py` | QSVT algorithm: rescaling, Chebyshev polynomial plan, QSP angles, block encoding, circuit, estimates |
| `qsvt_validation.py` | QSVT checks: angle reproduction, polynomial error, block-encoding unitarity |
| `vite_heat.py` | VITE algorithm: ansatz, McLachlan equations, RK4, Hadamard-test read-out |
| `resources.py` | Logical circuit depth (measured at run time) and derived resource estimates |
| `sweep_io.py` | Shared CLI parsing and CSV recording for the sweeps |
| `basic_results.py` | One-script basic results (see Quick start) |
| `run_classical.py`, `run_qsvt.py`, `run_vite.py`, `run_validation.py` | Parameter sweeps that append to `results/` |
| `make_report.py` | Regenerates every figure and table from `results/` |
| `report/` | Report code: `data.py` (load/select), `style.py`, `figures.py` (main text), `appendix_figures.py`, `tables.py` |
| `results/` | Recorded runs: `classical_runs.csv`, `qsvt_runs.csv`, `vite_runs.csv`, `qsvt_validation.csv` |

Every row of a results CSV starts with the same key columns:
`method, beta, n_theta, n_phi, n_vertices, s`.

## Simulation shortcuts

The simulations take shortcuts whose real cost would cancel a quantum speed-up:
- generic state preparation, $\mathcal{O}(N)$ gates;
- the exact operator norm bound α;
- a dense $\mathcal{O}(N^3)$ unitary dilation used as the block encoding, in place of a sparse-access oracle.
