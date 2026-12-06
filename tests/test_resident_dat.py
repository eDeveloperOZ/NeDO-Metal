"""Compare the device-resident DAT with the reference at contact and trust boundaries."""

import mlx.core as mx
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from nedo_metal.two_layers import resident_dat, truncate
from nedo_metal.two_layers.collision import GAMMA, QUERY_RADIUS, array, empty, launch


def _reference(x, proposed, ref, faces, edges, vt, ee):
    v = array(x, wp.vec3)
    y = array(proposed, wp.vec3)
    f, e = array(faces, int), array(edges, int)
    fractions, dx, refresh = empty(len(x), float), empty(len(x), wp.vec3), empty(1, int)
    vb, fb, eb = [
        empty((size, 2), wp.vec3) for size in (len(x), len(faces), len(edges))
    ]
    launch(truncate._init_projection, len(x), [y, v, dx, vb, fractions, refresh])
    launch(
        truncate._build_prim_bounds, max(len(faces), len(edges)), [v, dx, f, e, fb, eb]
    )
    if len(vt[0]):
        launch(
            truncate._vt_truncate,
            len(vt[0]),
            [
                v,
                dx,
                vb,
                fb,
                f,
                *(array(a, int) for a in vt),
                empty(0, int),
                len(vt[0]),
                GAMMA,
                fractions,
            ],
        )
    if len(ee[0]):
        launch(
            truncate._ee_truncate,
            len(ee[0]),
            [
                v,
                dx,
                eb,
                e,
                *(array(a, int) for a in ee),
                empty(0, int),
                len(ee[0]),
                GAMMA,
                fractions,
            ],
        )
    radius = QUERY_RADIUS * GAMMA / 2
    launch(
        truncate._apply_truncation,
        len(x),
        [
            array(ref, wp.vec3),
            v,
            dx,
            fractions,
            radius,
            y,
            radius * (1 - 1e-6),
            -1,
            refresh,
        ],
    )
    return fractions.numpy(), y.numpy(), bool(refresh.numpy()[0])


def _check(x, y, ref, faces, edges, vt, ee):
    expected, positions, redo = _reference(x, y, ref, faces, edges, vt, ee)

    def ints(seq):
        return tuple(mx.array(a, dtype=mx.int32) for a in seq)

    states = tuple(mx.array(a, dtype=mx.float32) for a in (x, y))
    topology = (mx.array(faces), mx.array(edges), ints(vt), ints(ee))
    fraction = resident_dat.fractions(*states, *topology)
    result, refresh = resident_dat.project(*states, mx.array(ref), *topology)
    np.testing.assert_allclose(np.asarray(fraction), expected, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(result), positions, atol=2e-8, rtol=1e-7)
    assert bool(refresh.item()) == redo
    return np.asarray(result), np.asarray(fraction)


@pytest.mark.parametrize("gap", [0.002, 0.0001, 1.3e-6])
@pytest.mark.parametrize(
    "kind",
    [
        "vertex-face",
        "crossing-edges",
        "parallel-edges",
        "degenerate-triangle",
        "point-edge",
    ],
)
def test_device_projection_matches_reference(kind, gap):
    is_vt = kind in ("vertex-face", "degenerate-triangle")
    x = np.array(
        [[0, gap, 0], [-0.01, 0, -0.01], [0.01, 0, -0.01], [0, 0, 0.01]]
        if is_vt
        else [[-0.01, gap, 0], [0.01, gap, 0], [0, 0, -0.01], [0, 0, 0.01]],
        np.float32,
    )
    if kind == "parallel-edges":
        x[2:] = [[-0.01, 0, 0], [0.01, 0, 0]]
    if kind == "degenerate-triangle":
        x[1:] = [[-0.01, 0, 0], [0, 0, 0], [0.01, 0, 0]]
    if kind == "point-edge":
        x[:2] = [0, gap, 0]
    x += np.array([1.25, 0.12, -0.125], np.float32)
    y = x.copy()
    y[: 1 if is_vt else 2, 1] -= 2 * gap
    faces = np.array([[1, 2, 3]], np.int32)
    edges = np.array([[0, 1], [2, 3]], np.int32)
    vt = ([0], [0]) if is_vt else ([], [])
    ee = ([], []) if is_vt else ([0], [1])
    result, fractions = _check(x, y, x, faces, edges, vt, ee)
    assert fractions.min() < 1
    assert min(result[: 1 if is_vt else 2, 1]) >= max(result[1 if is_vt else 2 :, 1])


def test_budget_without_pairs():
    base = np.zeros((4, 3), np.float32)
    x = base.copy()
    x[0, 0] = 0.0029
    y = x.copy()
    y[0, 0] = 0.007
    y[1, 0] = -0.001
    f = np.array([[1, 2, 3]], np.int32)
    e = np.array([[0, 1], [2, 3]], np.int32)
    _check(x, y, base, f, e, ([], []), ([], []))
