# Parallel N-Body Particle Simulation with Performance Scaling Study

All-pairs $O(N^2)$ gravitational N-body particle simulation comparing pure Python, blocked NumPy vectorization, Numba serial JIT, and Numba shared-memory CPU parallelism (`@njit(parallel=True)` with `prange`), paired with physics validation, strong/weak scaling benchmarks, performance plots, and a 3D rotating-disk animation.

## Setup

Create and activate a Python 3.12 virtual environment inside `nbody/`, then install dependencies:

```powershell
cd nbody
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Commands

Run all project tasks through the unified CLI (`main.py`):

```powershell
python main.py test
python main.py validate
python main.py compare
python main.py benchmark
python main.py benchmark --quick
python main.py plot
python main.py animate
python main.py animate --save
```

- `test`: Runs all 24 contract tests with `pytest -v`.
- `validate`: Verifies the two-body circular orbit separation stays within 1% over 5000 steps and 200-particle total energy stays within 1% over 1000 steps.
- `compare`: Checks that `numpy`, `numba_serial`, and `numba_parallel` match pure Python within `1e-9` max absolute difference at $N = 100, 1000, 2000$.
- `benchmark`: Saves hardware/library specs to `results/system.txt` and runs the full `baseline`, `strong`, and `weak` scaling suite (5 repeats each) into `results/results.csv`. Use `--quick` to run a fast smoke benchmark into `results/results_quick.csv`.
- `plot`: Reads `results/results.csv` and generates median-based scaling plots in `results/`.
- `animate`: Opens an interactive dark-theme 3D animation of 500 particles in a rotating disk coloured by speed (add `--save` to write `results/nbody_disk.gif`).

## Folder Layout

```text
nbody/
├── config.py             # Shared constants (G, EPS, DT, SEED, benchmark grid)
├── common.py             # Particle generator, semi-implicit Euler integrator, energy, backend registry
├── sequential.py         # Pure Python O(N^2) force calculation
├── vectorized.py         # NumPy 500-row blocked broadcasting force calculation
├── parallel.py           # Numba @njit serial and @njit(parallel=True) prange backends
├── validate.py           # Two-body orbit and 200-particle energy conservation checks
├── compare.py            # Backend numerical accuracy comparison against pure Python
├── benchmark.py          # System info capture and baseline / strong / weak timing harness
├── plots.py              # Median-based Matplotlib performance scaling plots from CSV
├── animate.py            # Dark-theme 3D rotating-disk particle animation and GIF export
├── main.py               # Unified CLI entry point
├── conftest.py           # Pytest configuration
├── requirements.txt      # Python package dependencies
├── tests/
│   └── test_contract.py  # 24 backend contract and momentum conservation tests
├── results/              # Benchmark CSVs, system.txt, PNG plots, and GIF animation
├── README.md
└── REPORT.md
```

## Team

| Member | Role |
|---|---|
| Nabeeha Zia | Physics model, sequential baseline, validation |
| Noor Fatima | NumPy vectorized backend, numerical comparison |
| Bareera Usman | Numba parallel implementation |
| Ayesha Saleem | Benchmarking, plots, animation |
