\# My Contribution: Vectorized Gravity \& Benchmarking (vectorized.py, compare.py)



In `vectorized.py`, I replaced the slow nested Python loops with NumPy broadcasting to compute gravitational accelerations across entire arrays at once. To avoid running out of RAM on large particle counts (since an $N \\times N \\times 3$ array at $N = 8000$ takes over 1.5 GB per array), I processed the particles in chunks using `BLOCK\_SIZE = 500`, keeping peak memory around 96 MB without changing the math. For each block, the code calculates pairwise displacement vectors, applies softening ($\\epsilon^2$), scales by distance$^{-3/2}$, and sums the mass-weighted forces. 



I also wrote `compare.py` to verify accuracy and benchmark speed against the pure Python baseline across $N = 100, 1000,$ and $2000$. All implementations passed the $10^{-9}$ error tolerance), and at N = 4000, my NumPy version ran in 2.08 s—roughly 5x faster than pure Python (10.35 s).

