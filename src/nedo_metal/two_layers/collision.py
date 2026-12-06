"""Metal cloth pair search and host contact forces and projection for Two layers."""

import mlx.core as mx
import numpy as np
import warp as wp

from . import broadphase, forces, truncate
from .metal_search import MetalPairs
from .scene import DT, rest_geometry

# Table 4 specifies 7 mm for the timed Two layers experiment.
# The simplified release uses 8 mm in its example configuration.
QUERY_RADIUS = 0.007
GAMMA = 0.85


def array(values, dtype):
    return wp.array(np.ascontiguousarray(values), dtype=dtype, device="cpu")


def empty(shape, dtype):
    return wp.empty(shape, dtype=dtype, device="cpu")


def launch(kernel, dim, args):
    if dim:
        wp.launch(kernel, dim, inputs=args, device="cpu")


class PairSearch:
    def __init__(self, ids, initial, vt):
        self.search = MetalPairs(ids, initial, vt)

    def update(self, x):
        # Slightly enlarge the candidate radius for conservative FP32 boundary
        # comparisons. Force and projection radii retain the released values.
        a, b = self.search.pairs(x, QUERY_RADIUS + 2.0e-6)
        self.a, self.b = array(a, int), array(b, int)
        return len(a)


class ContactSolver:
    def __init__(self, scene):
        e, h, w, dm, area, mass = rest_geometry(scene)
        self.edge_ids = e
        self.n = len(scene.rest)
        self.faces = array(scene.faces, int)
        self.edges, self.hinges = array(e, int), array(h, int)
        self.weight, self.dm = array(w, float), array(dm, float)
        self.area, self.mass = array(area, float), array(mass, float)
        self.vt, self.ee = (
            PairSearch(scene.faces, scene.positions, True),
            PairSearch(e, scene.positions, False),
        )
        self.ref = None
        self.refresh = empty(1, int)
        self.disp, self.grad = (empty(self.n, wp.vec3) for _ in range(2))
        self.fractions = empty(self.n, float)
        self.vertbox, self.facebox, self.edgebox = (
            empty((n, 2), wp.vec3) for n in (self.n, len(self.faces), len(self.edges))
        )
        self.fs, self.es = (
            empty(len(ids), wp.vec4) for ids in (self.faces, self.edges)
        )
        self.counts = empty(2, int)
        self.body_faces = array(scene.body_faces, int)
        self.body = array(scene.bodies[0], wp.vec3)
        self.mesh = wp.Mesh(self.body, array(scene.body_faces.reshape(-1), int))
        self.hint = array(np.full(self.n, -1, np.int32), int)
        self.planes = [empty((self.n, 1), wp.vec3) for _ in range(3)]
        self.refreshes = 0

    def prepare_body(self, x, body_now, body_next):
        self.body.assign(body_next)
        self.mesh.refit()
        launch(
            broadphase.body_planes,
            self.n,
            [
                x,
                array(body_now, wp.vec3),
                self.body,
                self.body_faces,
                self.mesh.id,
                self.hint,
                *self.planes,
            ],
        )

    def detect(self, x):
        self.ref = wp.clone(x)
        device_x = mx.array(x.numpy())
        self.nvt, self.nee = self.vt.update(device_x), self.ee.update(device_x)
        self.counts.assign(np.array([self.nvt, self.nee], np.int32))
        self.refreshes += 1

    def gradient(self, x, inertial, previous):
        launch(
            forces.vertex_gradient,
            self.n,
            [
                x,
                inertial,
                previous,
                self.mass,
                DT,
                9.81,
                *self.planes,
                0.005,
                2000.0,
                0.7,
                0.01 * DT,
                self.grad,
            ],
        )
        mu, bulk = 15.0, 40.0
        slope = (bulk * (1e-10 - 1) - mu) / 2e-10
        launch(
            forces.elasticity_gradient,
            max(len(self.faces), len(self.hinges)),
            [
                x,
                self.faces,
                self.dm,
                self.area,
                self.hinges,
                self.weight,
                mu,
                bulk,
                slope,
                self.grad,
            ],
        )
        launch(
            forces.build_primitive_spheres,
            max(len(self.faces), len(self.edges)),
            [x, self.faces, self.edges, self.fs, self.es],
        )
        contact = [0.002, 1000.0, 0.8, 0.01 * DT]
        launch(
            forces.cloth_vt_gradient,
            self.nvt,
            [
                x,
                previous,
                self.faces,
                self.fs,
                self.vt.a,
                self.vt.b,
                *contact,
                self.counts,
                self.nvt,
                self.grad,
            ],
        )
        launch(
            forces.cloth_ee_gradient,
            self.nee,
            [
                x,
                previous,
                self.edges,
                self.es,
                self.ee.a,
                self.ee.b,
                *contact,
                1.0e-5,
                self.counts,
                self.nee,
                self.grad,
            ],
        )
        return self.grad.numpy()

    def project(self, current, proposed):
        if self.ref is None:
            self.detect(current)
        launch(
            truncate._init_projection,
            self.n,
            [proposed, current, self.disp, self.vertbox, self.fractions, self.refresh],
        )
        launch(
            truncate._build_prim_bounds,
            max(len(self.faces), len(self.edges)),
            [current, self.disp, self.faces, self.edges, self.facebox, self.edgebox],
        )
        launch(
            truncate._vt_truncate,
            self.nvt,
            [
                current,
                self.disp,
                self.vertbox,
                self.facebox,
                self.faces,
                self.vt.a,
                self.vt.b,
                self.counts,
                self.nvt,
                GAMMA,
                self.fractions,
            ],
        )
        launch(
            truncate._ee_truncate,
            self.nee,
            [
                current,
                self.disp,
                self.edgebox,
                self.edges,
                self.ee.a,
                self.ee.b,
                self.counts,
                self.nee,
                GAMMA,
                self.fractions,
            ],
        )
        radius = GAMMA * QUERY_RADIUS / 2
        launch(
            truncate._apply_truncation,
            self.n,
            [
                self.ref,
                current,
                self.disp,
                self.fractions,
                radius,
                proposed,
                radius * (1 - 1e-6),
                -1,
                self.refresh,
            ],
        )
        if self.refresh.numpy()[0]:
            self.detect(proposed)
        return proposed
