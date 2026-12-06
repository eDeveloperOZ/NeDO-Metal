import mlx.core as mx
import numpy as np
import pytest

from nedo_metal.network import Optimizer, initial_history, load_optimizer
from nedo_metal.two_layers.garment_network import GarmentOptimizer
from nedo_metal.two_layers.neighbors import neighbor_sum


@pytest.mark.parametrize("count", [131, 8193])
def test_garment_replay_matches_reference_for_partial_tiles(count):
    rng = np.random.default_rng(count)
    degree = rng.integers(1, 13, size=(count, 1), dtype=np.int32)
    indices = rng.integers(0, count, size=(count, 12), dtype=np.int32)
    indices[np.arange(12) >= degree] = count
    graph = mx.array(indices), mx.array(degree)
    pins = mx.zeros((count,), dtype=mx.bool_)

    reference = load_optimizer(Optimizer)
    for layer in [
        *reference.input_encoder,
        *reference.blocks,
        reference.output_norm,
        *reference.direction_head,
    ]:
        layer.set_dtype(mx.float16)
    reference.blocks[0].neighbor_sum = neighbor_sum
    optimized = GarmentOptimizer()
    optimized.update(reference.parameters())
    gradient = mx.array(rng.normal(size=(count, 3)).astype(np.float32))
    _, _, log_scale = initial_history(gradient)
    history = gradient * 0.9, gradient * 1e-5, log_scale

    def predict(model):
        @mx.compile
        def call(g, state):
            displacement, (raw, _, scale) = model(g, state, pins, graph)
            return displacement, raw, scale

        return call(gradient, history)

    for expected, actual in zip(predict(reference), predict(optimized), strict=True):
        np.testing.assert_array_equal(np.asarray(expected), np.asarray(actual))

    hidden = mx.array(rng.normal(size=(count, 96)).astype(np.float16))
    np.testing.assert_array_equal(
        np.asarray(optimized.pool(hidden)), np.asarray(reference.pool(hidden))
    )
