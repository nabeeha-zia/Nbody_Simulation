import math
import numpy as np
from numba import njit, prange


@njit(inline="always")
def compute_particle_acc(i, pos, mass, g_val, eps2):
    n = pos.shape[0]
    xi = pos[i, 0]
    yi = pos[i, 1]
    zi = pos[i, 2]
    ax = 0.0
    ay = 0.0
    az = 0.0
    for j in range(n):
        dx = pos[j, 0] - xi
        dy = pos[j, 1] - yi
        dz = pos[j, 2] - zi
        dist2 = dx * dx + dy * dy + dz * dz + eps2
        inv = 1.0 / (dist2 * math.sqrt(dist2))
        factor = mass[j] * inv
        ax += dx * factor
        ay += dy * factor
        az += dz * factor
    return g_val * ax, g_val * ay, g_val * az


@njit
def accelerations_serial(pos, mass, G, eps):
    n = pos.shape[0]
    acc = np.empty((n, 3), dtype=np.float64)
    eps2 = eps * eps
    for i in range(n):
        ax, ay, az = compute_particle_acc(i, pos, mass, G, eps2)
        acc[i, 0] = ax
        acc[i, 1] = ay
        acc[i, 2] = az
    return acc


@njit(parallel=True)
def accelerations(pos, mass, G, eps):
    n = pos.shape[0]
    acc = np.empty((n, 3), dtype=np.float64)
    eps2 = eps * eps
    for i in prange(n):
        ax, ay, az = compute_particle_acc(i, pos, mass, G, eps2)
        acc[i, 0] = ax
        acc[i, 1] = ay
        acc[i, 2] = az
    return acc
