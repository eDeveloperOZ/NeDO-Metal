import mlx.core as mx
import numpy as np
import pytest

from nedo_metal.cloth import bending, hanging_cloth, stretching
from nedo_metal.cli import validate_rollout
from nedo_metal.network import load_optimizer
from nedo_metal.solver import simulate


@pytest.mark.parametrize("energy", [stretching, bending])
def test_elastic_gradient(energy):
    cloth = hanging_cloth(3)
    rng = np.random.default_rng(128)
    x = np.asarray(cloth.rest) + rng.uniform(-0.1, 0.1, size=(9, 3)).astype(np.float32)
    fun = lambda values: energy(values, cloth)
    actual = np.asarray(mx.grad(fun)(mx.array(x)))
    numerical = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        shift = np.zeros_like(x)
        shift[index] = 0.001
        numerical[index] = (fun(mx.array(x + shift)).item() - fun(mx.array(x - shift)).item()) / 0.002
    np.testing.assert_allclose(actual, numerical, rtol=3e-3,
                               atol=8e-4 if energy is stretching else 2e-6)


def test_release():
    cloth = hanging_cloth(5)
    frames, _ = simulate(cloth, load_optimizer(), steps=4)
    validate_rollout(frames, cloth)
    np.testing.assert_allclose(np.sum(np.asarray(cloth.mass)), 0.2, rtol=1e-6)


def test_fully_pinned_mesh():
    cloth = hanging_cloth(3)
    cloth.pinned = mx.ones_like(cloth.pinned)
    frames, _ = simulate(cloth, load_optimizer(), steps=300)
    np.testing.assert_array_equal(frames, np.broadcast_to(np.asarray(cloth.rest), frames.shape))
