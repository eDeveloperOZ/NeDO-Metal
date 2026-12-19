import mlx.core as mx
import numpy as np
import pytest

from nedo_metal.network import Optimizer, initial_history, load_optimizer
from nedo_metal.two_layers.fused_garment_network import FusedGarmentOptimizer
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


@pytest.mark.parametrize("count", [131, 8193])
@pytest.mark.parametrize("with_pins", [False, True])
def test_fused_garment_optimizer_matches_reference(count, with_pins):
    rng = np.random.default_rng(count + (1000 if with_pins else 0))
    degree = rng.integers(1, 13, size=(count, 1), dtype=np.int32)
    indices = rng.integers(0, count, size=(count, 12), dtype=np.int32)
    indices[np.arange(12) >= degree] = count
    graph = mx.array(indices), mx.array(degree)
    pin_arr = np.zeros((count,), dtype=bool)
    if with_pins:
        pin_arr[::17] = True
    pins = mx.array(pin_arr)

    reference = load_optimizer(GarmentOptimizer)
    fused = FusedGarmentOptimizer()
    for model in (reference, fused):
        for layer in [
            *model.input_encoder,
            *model.blocks,
            model.output_norm,
            *model.direction_head,
        ]:
            layer.set_dtype(mx.float16)
    fused.update(reference.parameters())

    gradient = mx.array(rng.normal(size=(count, 3)).astype(np.float32))
    _, _, log_scale = initial_history(gradient)
    history = gradient * 0.9, gradient * 1e-5, log_scale

    def predict(model):
        @mx.compile
        def call(g, state):
            displacement, (raw, _, scale) = model(g, state, pins, graph)
            return displacement, raw, scale

        return call(gradient, history)

    exp_u, exp_raw, exp_scale = predict(reference)
    act_u, act_raw, act_scale = predict(fused)
    mx.eval(exp_u, exp_raw, exp_scale, act_u, act_raw, act_scale)

    np.testing.assert_array_equal(np.asarray(act_raw), np.asarray(exp_raw))
    np.testing.assert_allclose(np.asarray(act_u), np.asarray(exp_u), atol=1e-5, rtol=2e-2)
    np.testing.assert_allclose(np.asarray(act_scale), np.asarray(exp_scale), atol=2e-3)


def test_fused_garment_optimizer_handles_zero_gradients():
    count = 67
    degree = np.ones((count, 1), dtype=np.int32)
    indices = np.arange(count, dtype=np.int32)[:, None]
    graph = mx.array(indices), mx.array(degree)
    pins = mx.zeros((count,), dtype=mx.bool_)

    fp32_ref = load_optimizer(Optimizer)
    fused = FusedGarmentOptimizer()
    fused.update(fp32_ref.parameters())
    for layer in [
        *fused.input_encoder,
        *fused.blocks,
        fused.output_norm,
        *fused.direction_head,
    ]:
        layer.set_dtype(mx.float16)

    zero_g = mx.zeros((count, 3), dtype=mx.float32)
    history = initial_history(zero_g)
    exp_u, (_, _, exp_scale) = fp32_ref(zero_g, history, pins, graph)
    act_u, (_, _, act_scale) = fused(zero_g, history, pins, graph)
    mx.eval(exp_u, exp_scale, act_u, act_scale)

    assert np.all(np.isfinite(np.asarray(act_u)))
    assert np.all(np.isfinite(np.asarray(act_scale)))
    np.testing.assert_allclose(np.asarray(act_u), np.asarray(exp_u), atol=1e-5, rtol=2e-2)
    np.testing.assert_allclose(np.asarray(act_scale), np.asarray(exp_scale), atol=2.5e-2)
