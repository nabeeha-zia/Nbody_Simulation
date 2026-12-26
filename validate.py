import math
import sys
import numpy as np
from common import get_backend, make_particles, simulate, total_energy
from config import EPS


def check_two_body(accel, steps=5000, tol=0.01):
    a = 0.5 / ((1.0 + EPS * EPS) ** 1.5)
    s = math.sqrt(0.5 * a)
    pos = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    vel = np.array([[0.0, -s, 0.0], [0.0, s, 0.0]], dtype=np.float64)
    mass = np.array([0.5, 0.5], dtype=np.float64)
    max_dev = 0.0
    for _ in range(steps):
        pos, vel = simulate(pos, vel, mass, 1, accel)
        sep = float(np.linalg.norm(pos[1] - pos[0]))
        dev = abs(sep - 1.0)
        if dev > max_dev:
            max_dev = dev
    return max_dev < tol, max_dev


def check_energy_conservation(accel, n=200, steps=1000, tol=0.01):
    pos, vel, mass = make_particles(n)
    e0 = total_energy(pos, vel, mass)
    pos_end, vel_end = simulate(pos, vel, mass, steps, accel)
    e1 = total_energy(pos_end, vel_end, mass)
    rel_err = abs(e1 - e0) / abs(e0)
    return rel_err < tol, rel_err, e0, e1


def main(backend="python"):
    accel = get_backend(backend)
    orbit_ok, max_dev = check_two_body(accel)
    energy_ok, rel_err, e0, e1 = check_energy_conservation(accel)
    print(f"Two-body orbit (5000 steps): max_rel_sep_dev={max_dev:.6e} -> {'PASS' if orbit_ok else 'FAIL'}")
    print(
        f"Energy conservation (N=200, 1000 steps): E0={e0:.6f}, E1={e1:.6f}, "
        f"rel_err={rel_err:.6e} -> {'PASS' if energy_ok else 'FAIL'}"
    )
    return 0 if (orbit_ok and energy_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
