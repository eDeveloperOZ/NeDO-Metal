"""Regressions for the scene's GPU pair search and contact projection."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

wp = pytest.importorskip("warp")
from nedo_metal.two_layers.collision import ContactSolver, array
from nedo_metal.two_layers.metal_search import MetalPairs


def test_vt_search_grows_capacity_without_dropping_pairs():
    # Forty distinct faces close to vertex zero exceed the initial 32 slots.
    triangle = [[-0.01, 0, -0.01], [0.02, 0, -0.01], [-0.01, 0, 0.02]]
    vertices = np.array([[0, 0.003, 0]] + triangle * 40, np.float32)
    faces = np.arange(1, 121, dtype=np.int32).reshape(-1, 3)
    search = MetalPairs(faces, vertices, True)
    vertices = mx.array(vertices)
    src, dst = search.pairs(vertices, 0.008)
    np.testing.assert_array_equal(np.sort(dst[src == 0]), np.arange(40))
    assert not np.any(np.any(faces[dst] == src[:, None], axis=1))


def test_ee_search_returns_each_close_nonincident_pair_once():
    x = np.array(
        [[-0.1, 0, 0], [0.1, 0, 0], [0, 0.001, -0.1], [0, 0.001, 0.1], [0.1, 0, 0.1]],
        np.float32,
    )
    edges = np.array([[0, 1], [2, 3], [1, 4]], np.int32)
    first, second = MetalPairs(edges, x, False).pairs(mx.array(x), 0.008)
    assert list(zip(first.tolist(), second.tolist())) == [(0, 1)]


def test_dat_preserves_layer_order():
    corners = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0, 0.1], [0.1, 0, 0.1]], np.float32)
    rest = np.vstack([corners, corners + [0, 0.001, 0]]).astype(np.float32)
    square = np.array([[0, 2, 1], [1, 2, 3]], np.int32)
    faces = np.vstack([square, square + 4])
    scene = SimpleNamespace(
        rest=rest, positions=rest, faces=faces, body_faces=square, bodies=[corners]
    )
    geometry = ContactSolver(scene)
    target = rest.copy()
    target[4:, 1] -= 0.002
    actual = geometry.project(array(rest, wp.vec3), array(target, wp.vec3)).numpy()
    assert geometry.nvt and geometry.nee
    assert actual[4:, 1].min() > actual[:4, 1].max()
    assert actual[4:, 1].mean() < rest[4:, 1].mean()
