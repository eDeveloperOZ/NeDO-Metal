"""Rest geometry and the contact-free NeDO incremental potential (see NOTICE)."""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .network import graph_neighbors

DT = 1 / 300
GRAVITY = 9.81
ITERATIONS = 30


@dataclass
class Cloth:
    rest: mx.array
    faces: mx.array
    hinges: mx.array
    dm_inv: mx.array
    area: mx.array
    bend_weight: mx.array
    mass: mx.array
    pinned: mx.array
    graph: tuple


def hanging_cloth(size=17):
    """Horizontal one-metre square, Y up, anchored at the back two corners."""
    axis = np.linspace(0, 1, size, dtype=np.float32)
    x, z = np.meshgrid(axis - 0.5, axis)
    rest = np.stack([x, np.zeros_like(x), z], axis=-1).reshape(-1, 3)
    faces = []
    for row in range(size - 1):
        for col in range(size - 1):
            a = row * size + col
            faces.extend([(a, a + size, a + 1), (a + 1, a + size, a + size + 1)])
    faces = np.array(faces, dtype=np.int32)
    opposite = {}
    for i, j, k in faces:
        for a, b, tip in [(i, j, k), (j, k, i), (k, i, j)]:
            opposite.setdefault(tuple(sorted((a, b))), []).append(tip)
    edges = sorted(opposite)
    hinges = np.array([(*opposite[e], *e) for e in edges if len(opposite[e]) == 2])
    bend_weight = 0.001 * np.linalg.norm(rest[hinges[:, 3]] - rest[hinges[:, 2]], axis=1)
    p, q, r = rest[faces].transpose(1, 0, 2)
    u, v = q - p, r - p
    normal = np.cross(u, v)
    double_area = np.linalg.norm(normal, axis=1)
    basis0 = u / np.linalg.norm(u, axis=1, keepdims=True)
    basis1 = np.cross(normal / double_area[:, None], basis0)
    dm = np.stack([basis0, basis1], axis=1) @ np.stack([u, v], axis=-1)
    mass = np.zeros(len(rest), dtype=np.float32)
    for idx in faces.T:
        np.add.at(mass, idx, 0.2 * double_area / 6)
    pins = np.zeros(len(rest), dtype=bool)
    pins[[0, size - 1]] = True
    return Cloth(mx.array(rest), mx.array(faces), mx.array(hinges.astype(np.int32)),
                 mx.array(np.linalg.inv(dm)), mx.array(double_area / 2),
                 mx.array(bend_weight), mx.array(mass), mx.array(pins),
                 graph_neighbors(edges, len(rest)))


def stretching(x, cloth):
    tri = x[cloth.faces]
    ds = mx.stack([tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]], axis=-1)
    deformation = ds @ cloth.dm_inv
    normal = mx.linalg.cross(deformation[:, :, 0], deformation[:, :, 1])
    determinant = mx.sum(normal * normal, axis=1)
    ratio = mx.sqrt(mx.maximum(determinant, 1e-20))
    invariant = mx.sum(deformation ** 2, axis=(1, 2))
    mu, bulk = 10.0, 30.0
    density = 0.5 * mu * (invariant - 2 * ratio) + 0.5 * bulk * (ratio - 1) ** 2
    slope = (bulk * (1e-10 - 1) - mu) / 2e-10
    density = density + mx.minimum(determinant - 1e-20, 0) * slope
    return mx.sum(cloth.area * density)


def bending(x, cloth):
    quad = x[cloth.hinges]
    a, b, c, d = (quad[:, i] for i in range(4))
    vectors = (mx.linalg.cross(c - a, d - a), mx.linalg.cross(d - b, c - b), d - c)
    squared = [mx.sum(v * v, axis=1, keepdims=True) for v in vectors]
    valid = (squared[0] >= 1e-12) & (squared[1] >= 1e-12) & (squared[2] >= 1e-12)
    n1, n2, tangent = [v * mx.rsqrt(mx.maximum(length, 1e-12))
                       for v, length in zip(vectors, squared)]
    sine = mx.sum(tangent * mx.linalg.cross(n1, n2), axis=1)
    cosine = mx.sum(n1 * n2, axis=1)
    # Set the atan2 inputs before differentiation, including for collapsed hinges.
    angle = mx.arctan2(mx.where(valid[:, 0], sine, 0), mx.where(valid[:, 0], cosine, 1))
    return mx.sum(0.5 * cloth.bend_weight * angle ** 2)


def incremental_potential(x, inertial, cloth):
    displacement = x - inertial
    inertia = 0.5 / DT ** 2 * mx.sum(cloth.mass[:, None] * displacement ** 2)
    gravity = GRAVITY * mx.sum(cloth.mass * x[:, 1])
    return inertia + gravity + stretching(x, cloth) + bending(x, cloth)
