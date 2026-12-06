import mlx.core as mx
import numpy as np

from nedo_metal.two_layers.neighbors import neighbor_sum


def test_fused_half_neighbor_sum_preserves_mlx_rounding():
    rng = np.random.default_rng(27)
    n = 2048
    features = mx.array(rng.normal(size=(n, 96)).astype(np.float16))
    degree = rng.integers(1, 12, size=(n, 1), dtype=np.int32)
    neighbors = rng.integers(0, n, size=(n, 11), dtype=np.int32)
    neighbors[np.arange(11) >= degree] = n
    indices = mx.array(neighbors)
    padded = mx.concatenate([features, mx.zeros_like(features[:1])])
    reference = padded[indices].sum(axis=1)
    actual = neighbor_sum(features, indices, mx.array(degree))
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(reference))
