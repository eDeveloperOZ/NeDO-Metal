from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

wp = pytest.importorskip("warp")
from nedo_metal.two_layers import forces
from nedo_metal.two_layers.collision import array, launch
from nedo_metal.two_layers.elastic_metal import ElasticGradient, _reference_angles
from nedo_metal.two_layers.gpu_forces import _ANGLE_HEADER
from nedo_metal.two_layers.scene import rest_geometry


@pytest.mark.parametrize("collapsed", [False, True])
def test_elastic_metal_matches_reference(collapsed):
    rest = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0.1, 0.1, 0]], np.float32)
    faces = np.array([[0, 1, 2], [1, 3, 2]], np.int32)
    scene = SimpleNamespace(rest=rest, faces=faces)
    _, h, w, dm, area, _ = rest_geometry(scene)
    x = rest.copy()
    x[0] += [0.04, 0.02, 0.03]
    x[3] += [0.01, -0.01, 0.05]
    if collapsed:
        x[0] = x[1]
    base = np.arange(12, dtype=np.float32).reshape(4, 3) * 0.0123
    reference = array(base, wp.vec3)
    rows = max(len(faces), len(h))
    launch(
        forces.elasticity_gradient,
        rows,
        [
            array(x, wp.vec3),
            array(faces, int),
            array(dm, float),
            array(area, float),
            array(h, int),
            array(w, float),
            15.0,
            40.0,
            -2.75e11,
            array(np.arange(rows), int),
            0,
            len(rest),
            reference,
        ],
    )
    compute = ElasticGradient(faces, h, dm, area, w, len(rest))
    result = np.asarray(compute(mx.array(x), mx.array(base)))
    np.testing.assert_array_equal(result, reference.numpy())


def test_device_hinge_angles_at_float_rounding_boundaries():
    # These representable sine/cosine ratios put atan2f within a few parts in
    # 10^14 of a float32 rounding midpoint. Paired floats alone can miss one bit.
    pairs = np.array(
        [
            [0.6375910043716431, 0.6818650364875793],
            [0.06539547443389893, 0.19691675901412964],
            [0.288526713848114, 0.8513840436935425],
            [0.3009945750236511, 0.9015608429908752],
            [0.0, 1.0],
            [-0.0, 1.0],
            [1.0, 1.0],
            [2**-22, -1.0],
        ],
        dtype=np.float32,
    )
    pairs = np.concatenate(
        [
            a * np.array(signs, np.float32)
            for a in (pairs, pairs[:, ::-1])
            for signs in ((1, 1), (1, -1), (-1, 1), (-1, -1))
        ]
    )
    probe = mx.fast.metal_kernel(
        name="nedo_test_hinge_angle",
        input_names=["operands"],
        output_names=["angles"],
        header=_ANGLE_HEADER,
        source="""
            uint i = thread_position_in_grid.x;
            angles[i] = hinge_angle(operands[2*i], operands[2*i+1]);
        """,
    )
    (angles,) = probe(
        inputs=[mx.array(pairs)],
        grid=(len(pairs), 1, 1),
        threadgroup=(len(pairs), 1, 1),
        output_shapes=[(len(pairs),)],
        output_dtypes=[mx.float32],
    )
    reference = wp.empty(len(pairs), dtype=float, device="cpu")
    launch(_reference_angles, len(pairs), [array(pairs, wp.vec2), reference])
    np.testing.assert_array_equal(
        np.asarray(angles).view(np.uint32), reference.numpy().view(np.uint32)
    )
