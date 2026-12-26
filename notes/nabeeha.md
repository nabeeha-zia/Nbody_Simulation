\# My Contribution: Core Setup, Sequential Baseline \& Validation (`config.py`, `common.py, `sequential.py`, `validate.py`)



I set up the core simulation framework and pure Python baseline so all four implementations run under identical conditions. In `config.py` and `common.py`, I defined shared constants ($G = 1$, softening $\\epsilon = 0.05$, $dt = 0.001$, fixed seed `42`), particle initialization, the leapfrog-style position/velocity update loop, backend selection, and total energy calculation. 



I also built the pure Python baseline (`sequential.py`) using nested loops to sum all pairwise gravitational forces—taking \~10 seconds for $N = 4000$ particles, which serves as the ground-truth reference for the faster versions. Finally, in `validate.py`, I verified physical accuracy by confirming that a two-body circular orbit maintains its radius within 0.05% and a 200-particle system conserves total energy within 0.06% over 1,000 steps (both well under our 1% tolerance).

