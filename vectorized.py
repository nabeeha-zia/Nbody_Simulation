import numpy as np

BLOCK_SIZE = 500


def accelerations(pos, mass, G, eps):
    n = len(mass)
    acc = np.empty((n, 3), dtype=np.float64)
    eps2 = eps * eps
    for start in range(0, n, BLOCK_SIZE):
        end = min(start + BLOCK_SIZE, n)
        diff = pos[None, :, :] - pos[start:end, None, :]
        dist2 = np.sum(diff * diff, axis=2) + eps2
        inv = dist2 ** -1.5
        weighted = inv * mass[None, :]
        acc[start:end] = G * np.sum(diff * weighted[:, :, None], axis=1)
    return acc
