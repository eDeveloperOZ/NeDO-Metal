"""Check the complete resident gradient against the independent Warp kernels."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

wp = pytest.importorskip("warp")
from nedo_metal.two_layers import forces
from nedo_metal.two_layers.collision import array, empty, launch
from nedo_metal.two_layers.gpu_forces import _HEADER, DeviceForces
from nedo_metal.two_layers.scene import DT, rest_geometry


def test_perturbed_layers_with_moving_body_and_many_contacts():
    # Vertex zero lies above 18 distinct, overlapping triangles. Each one
    # contributes to the same vertex, exceeding the 16-entry local sort.
    ncontacts = 18
    corners = np.array(
        [[-0.02, 0, -0.02], [0.02, 0, -0.02], [-0.02, 0, 0.02], [0.02, 0, 0.02]],
        np.float32,
    )
    top = corners + np.array([0.016, 0.0014, 0.024], np.float32)
    layers = [corners + [0, layer * 0.00002, 0] for layer in range(ncontacts)]
    rest = np.vstack([top, *layers]).astype(np.float32)
    square = np.array([[0, 2, 3], [3, 1, 0]], np.int32)
    faces = np.concatenate([square + 4 * i for i in range(ncontacts + 1)])
    scene = SimpleNamespace(rest=rest, faces=faces)
    edges, hinges, weights, dm, area, mass = geometry = rest_geometry(scene)
    x = rest.copy()
    x[1] += [0.0004, 0.0003, -0.0005]
    x[6::4, 1] += 0.00004
    inertial = x + np.array([0.00001, -0.00001, 0.00001], np.float32)
    previous = x.copy()
    previous[:4] -= [0.000025, 0, -0.000006]

    # Every vertex has a horizontal body plane within the 5 mm body radius.
    # The plane moves tangentially farther than the cloth, reversing the slip.
    points = x.copy()
    points[:, 1] = -0.002
    motion = np.zeros_like(x)
    motion[:, 0] = 0.00008
    normals = np.zeros_like(x)
    normals[:, 1] = 1
    planes = (points, motion, normals)

    vt = (np.zeros(ncontacts, np.int32), np.arange(2, len(faces), 2, dtype=np.int32))
    # The top sheet edge 0--1 crosses the first lower sheet's edge 5--7.
    edge_number = {tuple(edge): i for i, edge in enumerate(edges)}
    ee = tuple(np.array([edge_number[e]], np.int32) for e in [(0, 1), (5, 7)])
    reference = empty(len(x), wp.vec3)
    coord, inertia, prev = (array(p, wp.vec3) for p in (x, inertial, previous))
    launch(
        forces.vertex_gradient,
        len(x),
        [
            coord,
            inertia,
            prev,
            array(mass, float),
            DT,
            9.81,
            *(array(p[:, None, :], wp.vec3) for p in planes),
            0.005,
            2000.0,
            0.7,
            0.01 * DT,
            reference,
        ],
    )
    assert reference.numpy()[0, 0] < -0.1
    launch(
        forces.elasticity_gradient,
        len(faces),
        [
            coord,
            array(faces, int),
            array(dm, float),
            array(area, float),
            array(hinges, int),
            array(weights, float),
            15.0,
            40.0,
            -2.75e11,
            array(np.arange(len(faces)), int),
            0,
            len(x),
            reference,
        ],
    )
    contact = [0.002, 1000.0, 0.8, 0.01 * DT]
    # Check that rows beyond the local capacity carry real force.
    for part in (slice(0, 16), slice(16, None)):
        before = reference.numpy()[0].copy()
        first, second = (array(a[part], int) for a in vt)
        launch(
            forces.cloth_vt_gradient,
            len(first),
            [coord, prev, array(faces, int), first, second, *contact, reference],
        )
        assert before[1] - reference.numpy()[0, 1] > 0.1
    before = reference.numpy().copy()
    launch(
        forces.cloth_ee_gradient,
        1,
        [
            coord,
            prev,
            array(edges, int),
            *(array(a, int) for a in ee),
            *contact,
            1.0e-5,
            reference,
        ],
    )
    assert np.max(np.abs(reference.numpy() - before)) > 0.01

    evaluate = DeviceForces(scene, *geometry).evaluate
    actual = evaluate(
        mx.array(x),
        mx.array(inertial),
        mx.array(previous),
        tuple(map(mx.array, planes)),
        tuple(map(mx.array, vt)),
        tuple(map(mx.array, ee)),
    )
    np.testing.assert_allclose(
        np.asarray(actual), reference.numpy(), rtol=2e-6, atol=3e-6
    )


def test_force_culling_guard_tracks_world_coordinate_scale():
    # A 2.2 mm gap exceeds Warp's cutoff near the origin (2.04 mm).
    # At 128 m the FP32 guard grows, so this pair reaches the exact force check.
    probe = mx.fast.metal_kernel(
        name="test_nedo_force_culling_guard",
        input_names=["translation"],
        output_names=["keep"],
        header=_HEADER,
        source="""
        uint i = thread_position_in_grid.x;
        float3 a(translation[i], 0.f, 0.f);
        float3 b = a + float3(0.f, 0.0022f, 0.f);
        keep[i] = contact_boxes_overlap(a, a, b, b, 0.002f);
        """,
    )
    (result,) = probe(
        inputs=[mx.array([0., 128.])],
        grid=(2, 1, 1),
        threadgroup=(2, 1, 1),
        output_shapes=[(2,)],
        output_dtypes=[mx.bool_],
    )
    assert result.tolist() == [False, True]
