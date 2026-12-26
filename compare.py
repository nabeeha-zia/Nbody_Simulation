import sys
import numpy as np
from common import get_backend, make_particles
from config import EPS, G

COMPARE_SIZES = [100, 1000, 2000]
COMPARE_BACKENDS = ["numpy", "numba_serial", "numba_parallel"]
TOLERANCE = 1e-9


def main():
    ref_fn = get_backend("python")
    backends = {name: get_backend(name) for name in COMPARE_BACKENDS}
    all_ok = True
    for n in COMPARE_SIZES:
        pos, _, mass = make_particles(n)
        ref = ref_fn(pos, mass, G, EPS)
        for name, fn in backends.items():
            acc = fn(pos, mass, G, EPS)
            diff = float(np.max(np.abs(acc - ref)))
            ok = diff < TOLERANCE
            if not ok:
                all_ok = False
            print(f"N={n:4d} | {name:14s} | max_abs_diff={diff:.3e} | {'PASS' if ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
