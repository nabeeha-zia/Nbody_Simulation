import math
import numpy as np


def accelerations(pos, mass, G, eps):
    n = len(mass)
    acc = np.zeros((n, 3), dtype=np.float64)
    px = pos[:, 0].tolist()
    py = pos[:, 1].tolist()
    pz = pos[:, 2].tolist()
    m = mass.tolist()
    eps2 = float(eps) * float(eps)
    g_val = float(G)
    for i in range(n):
        xi = px[i]
        yi = py[i]
        zi = pz[i]
        ax = 0.0
        ay = 0.0
        az = 0.0
        for j in range(n):
            dx = px[j] - xi
            dy = py[j] - yi
            dz = pz[j] - zi
            dist2 = dx * dx + dy * dy + dz * dz + eps2
            inv = 1.0 / (dist2 * math.sqrt(dist2))
            factor = m[j] * inv
            ax += dx * factor
            ay += dy * factor
            az += dz * factor
        acc[i, 0] = g_val * ax
        acc[i, 1] = g_val * ay
        acc[i, 2] = g_val * az
    return acc
