"""Regressions for the scene's GPU pair search and contact projection."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

wp = pytest.importorskip("warp")
from nedo_metal.two_layers import culling
from nedo_metal.two_layers.collision import ContactSolver, CPU_WORKERS, array
from nedo_metal.two_layers.metal_search import MetalPairs


def test_vt_search_grows_capacity_without_dropping_pairs():
    # Forty distinct faces close to vertex zero exceed the initial 32 slots.
    triangle = [[-0.01, 0, -0.01], [0.02, 0, -0.01], [-0.01, 0, 0.02]]
    vertices = np.array([[0, 0.003, 0]] + triangle * 40, np.float32)
    faces = np.arange(1, 121, dtype=np.int32).reshape(-1, 3)
    search = MetalPairs(faces, vertices, True)
    vertices = mx.array(vertices)
    src, dst = search.pairs(vertices, 0.008)
    # A full right-first traversal emits the real leaves in reverse Morton order.
    np.testing.assert_array_equal(dst[src == 0], np.asarray(search.order)[::-1])
    assert not np.any(np.any(faces[dst] == src[:, None], axis=1))


def test_ee_search_returns_each_close_nonincident_pair_once():
    x = np.array(
        [[-0.1, 0, 0], [0.1, 0, 0], [0, 0.001, -0.1], [0, 0.001, 0.1], [0.1, 0, 0.1]],
        np.float32,
    )
    edges = np.array([[0, 1], [2, 3], [1, 4]], np.int32)
    first, second = MetalPairs(edges, x, False).pairs(mx.array(x), 0.008)
    assert list(zip(first.tolist(), second.tolist())) == [(0, 1)]


@pytest.fixture
def two_sheets():
    corners = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0, 0.1], [0.1, 0, 0.1]], np.float32)
    rest = np.vstack([corners, corners + [0, 0.001, 0]]).astype(np.float32)
    square = np.array([[0, 2, 1], [1, 2, 3]], np.int32)
    faces = np.vstack([square, square + 4])
    scene = SimpleNamespace(
        rest=rest, positions=rest, faces=faces, body_faces=square, bodies=[corners]
    )
    return scene


def test_dat_preserves_layer_order(two_sheets):
    geometry = ContactSolver(two_sheets)
    rest = two_sheets.rest
    target = rest.copy()
    target[4:, 1] -= 0.002
    actual = geometry.project(array(rest, wp.vec3), array(target, wp.vec3)).numpy()
    assert geometry.nvt and geometry.nee
    assert actual[4:, 1].min() > actual[:4, 1].max()
    assert actual[4:, 1].mean() < rest[4:, 1].mean()


def test_concurrent_contact_matches_unfiltered_serial_solve(two_sheets, monkeypatch):
    # Deform both sheets and move one toward the other. Vertices shared by
    # several primitives exercise both the ordered sum and minimum reductions.
    rest = two_sheets.rest
    x = array(rest, wp.vec3)
    target = rest.copy()
    target[1::2, 0] += 0.0003
    target[4:, 1] -= 0.002
    with ThreadPoolExecutor(max_workers=CPU_WORKERS) as pool:
        parallel = ContactSolver(two_sheets, pool)
        serial = ContactSolver(two_sheets)
        results = []
        for solver in (parallel, serial):
            if solver is serial:
                monkeypatch.setattr(
                    culling,
                    "contact_mask",
                    lambda x, pairs, radius: mx.ones((len(pairs.a),), dtype=mx.bool_),
                )
            solver.prepare_body(x, two_sheets.bodies[0], two_sheets.bodies[0])
            projected = solver.project(x, array(target, wp.vec3))
            gradient = solver.gradient(projected, x, x)
            results.append((projected.numpy().copy(), gradient.copy()))
        for parallel_output, serial_output in zip(*results, strict=True):
            np.testing.assert_array_equal(parallel_output, serial_output)


@pytest.mark.parametrize("vt", [True, False], ids=["vertex-face", "edge-edge"])
def test_culling_keeps_close_pairs_including_degenerate_primitives(vt):
    if vt:
        # The two points have the same in-plane coordinates as the triangle.
        positions = [
            [0, 0.00199, 0],
            [0, 0.006, 0],
            [-0.02, 0, -0.02],
            [0.02, 0, -0.02],
            [0, 0, 0.02],
            [0, 0, 0],
        ]
        primitives, first, second = [[2, 3, 4], [5, 5, 5]], [0, 1, 0], [0, 0, 1]
    else:
        positions = [
            [-0.02, 0, 0],
            [0.02, 0, 0],
            [0, 0.00199, -0.02],
            [0, 0.00199, 0.02],
            [0, 0.006, -0.02],
            [0, 0.006, 0.02],
            [0, 0.001, 0],
        ]
        primitives, first, second = (
            [[0, 1], [2, 3], [4, 5], [6, 6]],
            [0, 0, 0],
            [1, 2, 3],
        )
    pairs = SimpleNamespace(
        search=SimpleNamespace(vt=vt, ids=mx.array(primitives)),
        left=mx.array(first),
        right=mx.array(second),
    )
    keep = culling.contact_mask(
        mx.array(positions, dtype=mx.float32), pairs, mx.array([0.002])
    )
    np.testing.assert_array_equal(np.asarray(keep), [True, False, True])
