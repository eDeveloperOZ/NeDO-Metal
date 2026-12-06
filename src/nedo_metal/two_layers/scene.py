"""Inputs for the released NeDO stair-climbing sequence."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

DT = 1 / 300
DIGESTS = {
    "garment.npz": "3639d915e4cf8151824861cb35c64115df00b0397e658979e59e21ee2a1edbf0",
    "body.npz": "7d284b373f863434647eee6f8ec833e4fc57ef18a90a08714efab79a208372cf",
}


@dataclass
class Sequence:
    rest: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    faces: np.ndarray
    components: np.ndarray
    bodies: np.ndarray
    times: np.ndarray
    body_faces: np.ndarray

    def body_at(self, step):
        t = step * DT
        index = np.searchsorted(self.times, t, side="right") - 1
        index = np.clip(index, 0, len(self.times) - 2)
        weight = np.float32(
            np.clip(
                (t - self.times[index]) / (self.times[index + 1] - self.times[index]),
                0,
                1,
            )
        )
        return self.bodies[index] + weight * (
            self.bodies[index + 1] - self.bodies[index]
        )


def verify_files(directory):
    directory = Path(directory)
    for name, expected in DIGESTS.items():
        with (directory / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"{name} differs from the authors' two-layers data")


def load_sequence(directory):
    directory = Path(directory)
    verify_files(directory)
    with np.load(directory / "garment.npz") as g, np.load(directory / "body.npz") as b:
        return Sequence(
            g["rest"],
            g["cloth_positions"],
            g["cloth_velocities"],
            g["triangles"],
            g["component_id"],
            b["vertices"],
            b["timestamps"],
            b["body_triangles"],
        )


def rest_geometry(scene):
    faces, rest = scene.faces, scene.rest
    a, b, c = rest[faces].transpose(1, 0, 2)
    u, v = b - a, c - a
    n = np.cross(u, v)
    double_area = np.linalg.norm(n, axis=1)
    if np.any(double_area <= 2e-12):
        raise ValueError("Degenerate rest triangle")
    t = u / np.linalg.norm(u, axis=1, keepdims=True)
    bitangent = np.cross(n / double_area[:, None], t)
    dm = np.stack([t, bitangent], axis=1) @ np.stack([u, v], axis=-1)
    mass = np.zeros(len(rest), np.float32)
    for corner in faces.T:
        np.add.at(mass, corner, 0.25 * double_area / 6)
    adjacent = {}
    for a, b, c in faces.tolist():
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            adjacent.setdefault(tuple(sorted((i, j))), []).append(k)
    if any(len(v) > 2 for v in adjacent.values()):
        raise ValueError("Nonmanifold garment mesh")
    edges = np.array(sorted(adjacent), dtype=np.int32)
    hinges = np.array(
        [(*v, *e) for e, v in adjacent.items() if len(v) == 2], dtype=np.int32
    )
    weights = 0.0005 * np.linalg.norm(rest[hinges[:, 2]] - rest[hinges[:, 3]], axis=1)
    return edges, hinges, weights, np.linalg.inv(dm), double_area / 2, mass
