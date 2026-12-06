"""Compare the Metal moving-body search with Warp's signed mesh query."""

from types import SimpleNamespace

import numpy as np
import pytest

wp = pytest.importorskip("warp")


def test_signed_body_planes_match_warp_after_refit():
    from nedo_metal.two_layers.body_query import BodyQuery
    from nedo_metal.two_layers.collision import BodyContacts, array

    # Two closed tetrahedra exercise interior/exterior rays, shared edges,
    # equidistant faces, tangential body motion, and hierarchy refits.
    tetra = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int32)
    body = np.vstack([tetra, tetra + np.float32(2)])
    triangles = np.vstack([faces, faces + 4])
    points = np.array(
        [
            [0.2, 0.3, -0.04],
            [0.2, 0.3, 0.04],
            [0.5, -0.1, -0.1],
            [0.2, 0.2, 0.2],
            [0, 0, 0],
            [2.1, 2.2, 2.05],
            [4, 4, 4],
        ],
        np.float32,
    )
    scene = SimpleNamespace(rest=points, body_faces=triangles, bodies=[body])
    reference, accelerated = BodyContacts(scene, None), BodyContacts(scene, None)
    accelerated.body_query = BodyQuery(accelerated.mesh, triangles, points)
    queries = array(points, wp.vec3)
    for offset in (0.0, 0.003, -0.002):
        moved = body.copy()
        moved[1::2, 0] += offset
        for solver in (reference, accelerated):
            solver.prepare_body(queries, body, moved)
        for actual, expected in zip(accelerated.planes, reference.planes, strict=True):
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())
        np.testing.assert_array_equal(accelerated.hint.numpy(), reference.hint.numpy())
        result = np.asarray(
            accelerated.body_query(points, moved, accelerated.hint.numpy())
        )
        assert (result[:, 0] >= 0).any()
        assert (result[:, 0] < 0).any()
        assert result[0, 3] == 1 and result[1, 3] == -1
        body = moved
