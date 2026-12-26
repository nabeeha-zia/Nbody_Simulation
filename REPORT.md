# Performance Scaling Report: Parallel N-Body Simulation

> **Core-Affinity Note**: All main benchmark results in `results/results.csv` were collected with **process affinity fixed to the 8 homogeneous Efficiency cores (E-cores, logical CPUs 4–11, verified Windows kernel mask `0xff0`)** so every thread count ($p = 1, 2, 4, 8$) executes on identical CPU cores without P-core/E-core heterogeneity skew. For comparison, the unpinned run is preserved in `results/results_unpinned.csv`.

## 1. Method

### Physics & Numerical Integration
Each particle $i \in \{0, \dots, N-1\}$ experiences softened all-pairs gravitational acceleration:

$$\mathbf{a}_i = G \sum_{j=0}^{N-1} \frac{m_j (\mathbf{r}_j - \mathbf{r}_i)}{\left(\|\mathbf{r}_j - \mathbf{r}_i\|^2 + \varepsilon^2\right)^{3/2}}$$

Fixed parameters across all experiments are $G = 1.0$, softening $\varepsilon = 0.05$, timestep $\Delta t = 0.001$, `float64` precision, and RNG seed `42`. All backends share the same semi-implicit Euler integrator in `common.py` (updating velocities first, then positions) and compute the full $O(N^2)$ pair matrix without Newton's third law symmetry shortcuts or `fastmath`.

### Implementations
1. **Pure Python (`sequential.py`)**: Nested Python `for` loops over $i$ and $j$ using `math.sqrt`.
2. **NumPy Vectorized (`vectorized.py`)**: Broadcasting over 500-row blocks (`pos[None, :, :] - pos[start:end, None, :]`) without `dot` or `matmul`, bounding peak temporary array memory at large $N$.
3. **Numba Serial (`parallel.py: accelerations_serial`)**: Compiled to native machine code via `@njit` with a sequential outer loop.
4. **Numba Parallel (`parallel.py: accelerations`)**: Compiled with `@njit(parallel=True)` using `prange` on the outer particle loop only, thread-local scalar accumulators `(ax, ay, az)`, and disjoint per-row writes `acc[i, :]` to eliminate race conditions.

### Experimental Setup
Recorded in `results/system.txt`:
- **OS**: `Windows-11-10.0.26200-SP0`
- **CPU**: `13th Gen Intel(R) Core(TM) i7-1355U` (10 physical cores, 12 logical cores: 2 Hyper-Threaded P-cores on CPUs `0–3` and 8 E-cores on CPUs `4–11`)
- **RAM**: `7.53 GiB`
- **Software**: Python `3.12.16`, NumPy `2.5.5`, Numba `0.68.1` (`omp` threading layer, `NUMBA_NUM_THREADS=12`), Matplotlib `3.11.2`, Pytest `9.2.0`
- **Affinity**: `SetProcessAffinityMask` pinned the process (and all OpenMP worker threads) to `0xff0` (CPUs `4–11`), verified via `GetProcessAffinityMask` (`0xff0`) and `GetCurrentProcessorNumber` (`4..11`).

Timing used `time.perf_counter()` around a single force evaluation, 5 repeats per configuration, with medians reported from `results/results.csv`. The process paused 30 seconds before each configuration to let the CPU cool. `numba_serial`, strong and weak experiments ran before `numpy` and pure Python.

---

## 2. Correctness & Validation

- **Unit Contract Suite (`pytest -v`)**: **24 / 24 passed**, verifying shape, `float64` dtype, input immutability, reference accuracy (`rtol=1e-9, atol=1e-12`), and linear momentum conservation across all 4 backends.
- **Physics Validation (`validate.py`)**:
  - Two-body circular orbit over 5000 steps: maximum relative separation deviation = `4.977029e-04` (0.050%, below the 1% threshold).
  - 200-particle system over 1000 steps: $E_0 = -0.450394$, $E_1 = -0.450658$, relative energy change = `5.859516e-04` (0.059%, below the 1% threshold).
- **Backend Comparison (`compare.py`)**: Maximum absolute difference vs pure Python across $N \in \{100, 1000, 2000\}$:
  - `numpy`: `1.110e-16` ($N=100$), `1.665e-16` ($N=1000$), `2.220e-16` ($N=2000$)
  - `numba_serial`: `0.000e+00` at all three sizes
  - `numba_parallel`: `0.000e+00` at all three sizes

---

## 3. Baseline Results (Pinned to 8 E-Cores)

Median time of one force evaluation, in seconds:

| $N$ | Pure Python | NumPy | Numba Serial | Numba Parallel (p=1) | Numba Parallel (p=8) | Python / Numba 8T |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 0.647819 | 0.171221 | 0.010795 | 0.009159 | 0.002631 | 246x |
| 2000 | 2.628429 | 0.497693 | 0.036916 | 0.049409 | 0.008582 | 306x |
| 4000 | 10.354783 | 2.076740 | 0.146318 | 0.144677 | 0.027475 | 377x |
| 8000 | not run | 10.057178 | 0.622896 | 0.569317 | 0.109819 | not run |

Runtime grows roughly with $N^2$: doubling $N$ from 4000 to 8000 multiplies the Numba serial time by 4.3. At $N=4000$, Numba serial is 71x faster than pure Python. The last column combines compilation and threading, so it is an optimization gain and not parallel speedup.

One-thread parallel time compared with serial time:

| $N$ | Difference |
|---:|---:|
| 1000 | -15.2% |
| 2000 | +33.8% |
| 4000 | -1.1% |
| 8000 | -8.6% |

---

## 4. Strong Scaling, Speedup and Efficiency

Speedup and efficiency are defined relative to `numba_serial`:

$$\text{Speedup}(N, p) = \frac{T_{\text{serial}}(N)}{T_{\text{parallel}}(N, p)}, \qquad \text{Efficiency}(N, p) = \frac{\text{Speedup}(N, p)}{p}$$

| $N$ | p=1 (s) | p=2 (s) | p=4 (s) | p=8 (s) | Speedup (p=1 / 2 / 4 / 8) | Efficiency (p=1 / 2 / 4 / 8) |
|---:|---:|---:|---:|---:|---:|---:|
| 1000 | 0.009159 | 0.004598 | 0.004018 | 0.002631 | 1.18x / 2.35x / 2.69x / 4.10x | 1.179 / 1.174 / 0.672 / 0.513 |
| 2000 | 0.049409 | 0.018267 | 0.011703 | 0.008582 | 0.75x / 2.02x / 3.15x / 4.30x | 0.747 / 1.010 / 0.789 / 0.538 |
| 4000 | 0.144677 | 0.080938 | 0.037720 | 0.027475 | 1.01x / 1.81x / 3.88x / 5.33x | 1.011 / 0.904 / 0.970 / 0.666 |
| 8000 | 0.569317 | 0.288766 | 0.146054 | 0.109819 | 1.09x / 2.16x / 4.26x / 5.67x | 1.094 / 1.079 / 1.066 / 0.709 |

See `results/speedup.png` and `results/efficiency.png`.

### Observations
- Median time falls with every increase in thread count at all four sizes.
- Speedup on 8 threads is between 4.10x and 5.67x (efficiency 0.51 to 0.71).
- Several efficiencies exceed 1.0. The one-thread parallel kernel did not run at the same speed as the serial kernel, so we do not claim superlinear speedup.
- At $N=2000$ all five one-thread parallel runs (0.045 to 0.080 s) were slower than all five serial runs (0.037 to 0.040 s). We have not identified the cause.
- At $N=1000$ with 8 threads the five runs ranged from 1.8 to 4.0 ms, so that point is the least reliable.

---

## 5. Weak Scaling

For an $O(N^2)$ kernel, keeping work per thread constant requires $N(p) = \text{round}(4000\sqrt{p})$:

$$\text{Weak Efficiency}(p) = \frac{T_{\text{parallel}}(1, 4000)}{T_{\text{parallel}}(p, N_p)}$$

| Threads ($p$) | Particles ($N_p$) | Median Time (s) | Weak Efficiency |
|---:|---:|---:|---:|
| 1 | 4000 | 0.147542 | 1.000 |
| 2 | 5657 | 0.145290 | 1.016 |
| 4 | 8000 | 0.151137 | 0.976 |
| 8 | 11314 | 0.232233 | 0.635 |

See `results/weak_scaling.png`. Efficiency stays close to 1.0 up to 4 threads and falls to 0.635 at 8 threads. The five 8-thread runs were close together (0.231 to 0.235 s). We have not isolated the cause.

---

## 6. P-Cores, E-Cores and the Unpinned Run

### Single-Core Timing: P-Core vs. E-Core
In a separate diagnostic, profiling of `numba_serial` at $N = 4000$ (3 runs per logical CPU) and pure Python at $N = 1000$ (5 runs):
- **P-cores (CPUs `0–3`, 2 cores with Hyper-Threading)**: `numba_serial` ($N=4000$) took `0.04149–0.04572s`; pure Python ($N=1000$) took `0.2267s` (CPU 0) to `0.3056s` (CPU 2).
- **E-cores (CPUs `4–11`, 8 cores, no Hyper-Threading)**: `numba_serial` ($N=4000$) took `0.10896–0.11409s` (~**2.6x slower** per core than P-cores); pure Python ($N=1000$) took `0.7101–0.7141s` (~**2.3–3.1x slower**).

### Pinned Run vs. Earlier Unpinned Run

The unpinned run (`results/results_unpinned.csv`) also had no cooling pauses, so the two runs differ in more than affinity.

| Experiment | $N$ | p | Pinned (s) | Unpinned (s) | Pinned vs. unpinned |
|---|---:|---:|---:|---:|---:|
| python | 4000 | 1 | 10.354783 | 8.666019 | +19.5% |
| numpy | 8000 | 1 | 10.057178 | 7.979893 | +26.0% |
| numba_serial | 4000 | 1 | 0.146318 | 0.119956 | +22.0% |
| strong | 1000 | 8 | 0.002631 | 0.001905 | +38.1% |
| strong | 4000 | 8 | 0.027475 | 0.020885 | +31.6% |
| strong | 8000 | 8 | 0.109819 | 0.081824 | +34.2% |
| weak | 11314 | 8 | 0.232233 | 0.156699 | +48.2% |

We pinned the process so that every thread count uses the same type of core. This gives up the faster P-cores.

---

## 7. Connection to PDC Concepts

Section numbers below refer to Hwang, Fox and Dongarra [1].

### Types of Parallelism
The book distinguishes bit-level, instruction-level, data-level and task-level parallelism (Section 1.1). In our program the particles are the data that is divided: every thread runs the same force calculation on a different set of particles. This is data decomposition, carried out by threads on separate cores.

### Multicore CPUs and Multithreading
Section 1.2.1 explains that clock rates reached power and heat limits, and that processors now provide several cores which software must use through multiple threads. Our parallel version does this with one process and shared memory. Our CPU also shows that cores are not always identical: it has P-cores with Hyper-Threading and slower E-cores.

### Shared-Memory Model and OpenMP
All threads read the same `pos` and `mass` arrays, so no data is sent between them as messages. Each iteration writes only its own row `acc[i]` and keeps its running sums in local variables, which avoids race conditions without locks. Every particle needs the same $N$ interactions, so the iterations carry equal work.

The book mentions OpenMP as one of the programming tools for parallel systems. We use Numba instead, which fills the same role for Python:

| Our Numba code | Comparable OpenMP idea |
|---|---|
| `@njit(parallel=True)` with `prange` | `#pragma omp parallel for` |
| `ax`, `ay`, `az` created inside the loop body | private variables |
| `numba.set_num_threads(p)` | `omp_set_num_threads(p)` |
| End of the `prange` loop | implicit barrier |

### Amdahl's Law (Fixed Workload)
Section 1.5.1.4 gives the speedup on $n$ processors, where $\alpha$ is the fraction that must run sequentially:

$$S = \frac{1}{\alpha + (1-\alpha)/n}, \qquad E = \frac{S}{n}$$

Our strong-scaling test is the fixed-workload case. Solving for $\alpha$ from our measured 8-thread speedups gives:

| $N$ | Speedup at 8 threads | Implied $\alpha$ |
|---:|---:|---:|
| 1000 | 4.10 | 0.136 |
| 2000 | 4.30 | 0.123 |
| 4000 | 5.33 | 0.072 |
| 8000 | 5.67 | 0.059 |

This implied value is not the measured share of sequential code. It collects every source of lost speedup, including thread overhead and timing variation. It is smaller for larger $N$, meaning less is lost on larger problems.

### Gustafson's Law (Scaled Workload)
Section 1.5.1.6 considers a problem that grows with the number of processors:

$$S' = \alpha + (1-\alpha)n, \qquad E' = \frac{\alpha}{n} + (1-\alpha)$$

Our weak-scaling test follows this idea by increasing $N$ with the thread count. Because the work is proportional to $N^2$, we use $N(p) = 4000\sqrt{p}$. The measured efficiency stayed near 1.0 up to 4 threads and fell to 0.635 at 8 threads, so the ideal scaled-workload behaviour was not reached there.

---

## 8. Limitations

1. **Algorithmic Complexity ($O(N^2)$)**: All-pairs evaluation is exact and regular for scaling studies, but impractical beyond tens of thousands of particles without tree methods (e.g., Barnes-Hut $O(N \log N)$).
2. **No Symmetry Shortcut**: Computing both $(i, j)$ and $(j, i)$ doubles arithmetic operations relative to Newton's third law, traded intentionally here to avoid write conflicts and reduction arrays in `prange`.
3. **E-Core Only**: Results describe eight E-cores of one laptop, not the whole CPU or other machines.
4. **First-Order Integrator**: Semi-implicit Euler preserves phase-space structure at small $\Delta t = 0.001$, though higher-order symplectic schemes (e.g., Velocity Verlet) provide tighter energy conservation for long-horizon simulations.
5. **Run-to-Run Variation**: An earlier pinned run without cooling pauses gave different values (for example 7.32x instead of 4.10x at $N=1000$, p=8, and weak efficiency 0.759 instead of 0.635 at p=8). Cooling pauses did not remove the variation, so small differences between configurations should not be treated as significant.

---

## References

[1] K. Hwang, G. C. Fox and J. J. Dongarra, *Distributed and Cloud Computing: From Parallel Processing to the Internet of Things*, Morgan Kaufmann, 2012.
