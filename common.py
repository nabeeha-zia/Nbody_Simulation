import importlib
import numpy as np
from config import G, EPS, DT, SEED

BACKENDS = {
    "python": ("sequential", "accelerations"),
    "numpy": ("vectorized", "accelerations"),
    "numba_serial": ("parallel", "accelerations_serial"),
    "numba_parallel": ("parallel", "accelerations"),
}


def make_particles(n, seed=SEED):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-1.0, 1.0, (n, 3))
    vel = rng.normal(0.0, 0.1, (n, 3))
    mass = np.full(n, 1.0 / n)
    vel -= vel.mean(axis=0)
    return pos, vel, mass


def get_backend(name):
    module, func = BACKENDS[name]
    return getattr(importlib.import_module(module), func)


def simulate(pos, vel, mass, steps, accel, dt=DT):
    pos, vel = pos.copy(), vel.copy()
    for _ in range(steps):
        vel += accel(pos, mass, G, EPS) * dt
        pos += vel * dt
    return pos, vel


def total_energy(pos, vel, mass):
    kinetic = 0.5 * np.sum(mass * np.sum(vel * vel, axis=1))
    potential = 0.0
    for i in range(len(mass) - 1):
        d = pos[i + 1:] - pos[i]
        r = np.sqrt(np.sum(d * d, axis=1) + EPS * EPS)
        potential -= G * mass[i] * np.sum(mass[i + 1:] / r)
    return kinetic + potential
