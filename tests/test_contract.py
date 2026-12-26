import numpy as np
import pytest
from common import BACKENDS, get_backend, make_particles, simulate
from config import G, EPS


def reference(pos, mass, G, eps):
    d = pos[None, :, :] - pos[:, None, :]
    inv = (np.sum(d * d, axis=2) + eps * eps) ** -1.5
    return G * np.sum(d * (inv * mass[None, :])[:, :, None], axis=1)


@pytest.mark.parametrize("name", BACKENDS)
@pytest.mark.parametrize("n", [1, 2, 7, 128, 1203])
def test_matches_reference(name, n):
    pos, _, mass = make_particles(n)
    mass = mass * np.linspace(0.5, 1.5, n)
    p0, m0 = pos.copy(), mass.copy()
    acc = get_backend(name)(pos, mass, G, EPS)
    assert acc.shape == (n, 3) and acc.dtype == np.float64
    np.testing.assert_allclose(acc, reference(pos, mass, G, EPS), rtol=1e-9, atol=1e-12)
    assert np.array_equal(pos, p0) and np.array_equal(mass, m0)


@pytest.mark.parametrize("name", BACKENDS)
def test_momentum_conserved(name):
    pos, vel, mass = make_particles(100)
    _, v = simulate(pos, vel, mass, 20, get_backend(name))
    np.testing.assert_allclose(mass @ v, mass @ vel, atol=1e-12)
