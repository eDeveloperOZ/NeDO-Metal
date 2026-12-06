"""Compare the optimized and reference DAT narrow phase at the clipping boundary."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

wp = pytest.importorskip("warp")
from nedo_metal.two_layers import dat_metal, truncate
from nedo_metal.two_layers.collision import array, empty, GAMMA, launch


@pytest.mark.parametrize("case", ["vertex-face", "edge-edge"])
@pytest.mark.parametrize("gap", [0.0001, 0.002])
def test_dat_fractions_match_reference(case, gap):
    # Moving a vertex through a triangle and crossing two edges exercise both
    # division-plane routines. Translate the pair to expose FP32 box rounding.
    if case == "vertex-face":
        p = [[0, gap, 0], [-0.01, 0, -0.01], [0.01, 0, -0.01], [0, 0, 0.01]]
    else:
        p = [[-0.01, gap, 0], [0.01, gap, 0], [0, 0, -0.01], [0, 0, 0.01]]
    p = np.array(p, np.float32) + [1.25, 0.1, -0.25]
    proposed = p.copy()
    proposed[0, 1] -= gap * 2
    proposed[1, 1] -= gap * 2 if case == "edge-edge" else 0
    x, y = array(p, wp.vec3), array(proposed, wp.vec3)
    faces, edges = np.array([[1, 2, 3]], np.int32), np.array([[0, 1], [2, 3]], np.int32)

    def pairs(ids, left, right):
        return SimpleNamespace(
            search=SimpleNamespace(ids=mx.array(ids)),
            a=array(left, int),
            b=array(right, int),
            left=mx.array(left, dtype=mx.int32),
            right=mx.array(right, dtype=mx.int32),
        )

    vt = pairs(faces, [0], [0]) if case == "vertex-face" else pairs(faces, [], [])
    ee = pairs(edges, [0], [1]) if case == "edge-edge" else pairs(edges, [], [])
    local_min = np.ones((1, 4), np.float32)
    solver = SimpleNamespace(
        n=4,
        faces=array(faces, int),
        edges=array(edges, int),
        vt=vt,
        ee=ee,
        disp=empty(4, wp.vec3),
        fractions=empty(4, float),
        refresh=empty(1, int),
        parts=1,
        local_min=local_min,
        fraction_rows=[wp.array(local_min[0], dtype=float, copy=False)],
        each=lambda fn, jobs: list(map(fn, jobs)),
    )
    vb, fb, eb = [empty((n, 2), wp.vec3) for n in (4, 1, 2)]
    launch(
        truncate._init_projection,
        4,
        [y, x, solver.disp, vb, solver.fractions, empty(1, int)],
    )
    launch(
        truncate._build_prim_bounds,
        2,
        [x, solver.disp, solver.faces, solver.edges, fb, eb],
    )
    if len(vt.a):
        launch(
            truncate._vt_truncate,
            1,
            [
                x,
                solver.disp,
                vb,
                fb,
                solver.faces,
                vt.a,
                vt.b,
                empty(0, int),
                1,
                GAMMA,
                solver.fractions,
            ],
        )
    if len(ee.a):
        launch(
            truncate._ee_truncate,
            1,
            [
                x,
                solver.disp,
                eb,
                solver.edges,
                ee.a,
                ee.b,
                empty(0, int),
                1,
                GAMMA,
                solver.fractions,
            ],
        )
    expected = solver.fractions.numpy().copy()
    assert expected.min() < 1
    solver.fractions.fill_(1.0)
    dat_metal.fractions(solver, x, y, GAMMA)
    np.testing.assert_array_equal(solver.fractions.numpy(), expected)
