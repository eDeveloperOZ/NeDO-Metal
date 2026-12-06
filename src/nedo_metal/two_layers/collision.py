"""Metal cloth pair search and host contact forces and projection for Two layers."""

import mlx.core as mx
import numpy as np
import warp as wp

from . import broadphase, forces, truncate, culling, dat_metal
from .elastic_metal import ElasticGradient
from .metal_search import MetalPairs
from .scene import DT, rest_geometry

# Table 4 specifies 7 mm for the timed Two layers experiment.
# The simplified release uses 8 mm in its example configuration.
QUERY_RADIUS = 0.007
GAMMA = 0.85
CPU_WORKERS = 4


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
        a, b = self.search.device_pairs(x, QUERY_RADIUS + 2.0e-6)
        self.left, self.right = a, b
        self.a, self.b = (
            wp.array(np.asarray(ids), dtype=int, device="cpu", copy=False)
            for ids in (a, b)
        )
        return len(a)

    def selected(self, mask):
        eligible = np.asarray(mask)
        return tuple(
            wp.array(np.asarray(ids)[eligible], dtype=int, device="cpu", copy=False)
            for ids in (self.left, self.right)
        )


class BodyContacts:
    """Moving-body proximity queries shared by the two garment solvers."""

    def __init__(self, scene, workers):
        self.workers = workers
        self.n = len(scene.rest)
        self.parts = CPU_WORKERS if workers else 1
        self.body_faces = array(scene.body_faces, int)
        self.body = array(scene.bodies[0], wp.vec3)
        self.mesh = wp.Mesh(self.body, array(scene.body_faces.reshape(-1), int))
        self.hint = array(np.full(self.n, -1, np.int32), int)
        self.planes = [empty((self.n, 1), wp.vec3) for _ in range(3)]
        self.body_query = None
        self.no_candidates = empty(0, wp.vec4)
        self.refreshes = 0
        if workers:
            wp.load_module(module=broadphase, device="cpu")

    def each(self, fn, jobs):
        if self.workers is None:
            for job in jobs:
                fn(job)
        else:
            list(self.workers.map(fn, jobs))

    def prepare_body(self, x, body_now, body_next):
        self.body.assign(body_next)
        self.mesh.refit()
        previous = array(body_now, wp.vec3)

        candidates = (
            array(
                np.asarray(self.body_query(x.numpy(), body_next, self.hint.numpy())),
                wp.vec4,
            )
            if self.body_query and self.body_query.supported
            else None
        )

        def query(bounds):
            start, stop = bounds
            launch(
                broadphase.body_planes,
                stop - start,
                [
                    x[start:stop],
                    previous,
                    self.body,
                    self.body_faces,
                    self.mesh.id,
                    self.hint[start:stop],
                    candidates[start:stop]
                    if candidates is not None
                    else self.no_candidates,
                    *(plane[start:stop] for plane in self.planes),
                ],
            )

        # Each query reads the same mesh and writes an independent output row.
        chunk = (self.n + 2 * self.parts - 1) // (2 * self.parts)
        self.each(query, [(i, min(i + chunk, self.n)) for i in range(0, self.n, chunk)])


def predict_and_sync(predict, gradient, history):
    result = predict(mx.array(gradient), history)
    mx.eval(*result)
    return result


class ContactSolver(BodyContacts):
    def __init__(self, scene, workers=None):
        super().__init__(scene, workers)
        e, h, w, dm, area, mass = rest_geometry(scene)
        self.edge_ids = e
        self.faces = array(scene.faces, int)
        self.edges, self.mass = array(e, int), array(mass, float)
        self.elastic = ElasticGradient(scene.faces, h, dm, area, w, self.n)
        self.vt, self.ee = (
            PairSearch(scene.faces, scene.positions, True),
            PairSearch(e, scene.positions, False),
        )
        self.ref = None
        self.refresh = empty(1, int)
        self.disp, self.grad = (empty(self.n, wp.vec3) for _ in range(2))
        self.fractions = empty(self.n, float)
        self.local_min = np.ones((self.parts, self.n), np.float32)
        self.fraction_rows = [
            wp.array(row, dtype=float, device="cpu", copy=False)
            for row in self.local_min
        ]
        if workers:
            wp.load_module(module=dat_metal._narrow.module, device="cpu")

    def detect(self, x):
        self.ref = wp.clone(x)
        device_x = mx.array(x.numpy())
        self.nvt, self.nee = self.vt.update(device_x), self.ee.update(device_x)
        self.refreshes += 1

    def gradient(self, x, inertial, previous):
        device_x = mx.array(x.numpy())
        radius = mx.array([0.002])
        vmask = culling.contact_mask(device_x, self.vt, radius)
        emask = culling.contact_mask(device_x, self.ee, radius)
        mx.async_eval(vmask, emask)
        terms = self.elastic.terms(device_x)
        mx.async_eval(terms)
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
        elastic = self.elastic.add(mx.array(self.grad.numpy()), terms)
        self.grad.assign(np.asarray(elastic))
        va, vb = self.vt.selected(vmask)
        ea, eb = self.ee.selected(emask)
        contact = [0.002, 1000.0, 0.8, 0.01 * DT]
        launch(
            forces.cloth_vt_gradient,
            len(va),
            [
                x,
                previous,
                self.faces,
                va,
                vb,
                *contact,
                self.grad,
            ],
        )
        launch(
            forces.cloth_ee_gradient,
            len(ea),
            [
                x,
                previous,
                self.edges,
                ea,
                eb,
                *contact,
                1.0e-5,
                self.grad,
            ],
        )
        return self.grad.numpy()

    def project(self, current, proposed):
        if self.ref is None:
            self.detect(current)
        dat_metal.fractions(self, current, proposed, GAMMA)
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

    def advance(self, prev, inertia, hist, predict, iterations):
        inertial = array(inertia, wp.vec3)
        candidate = self.project(prev, wp.clone(inertial))
        for _ in range(iterations):
            grad = self.gradient(candidate, inertial, prev)
            update, raw, scale = predict_and_sync(predict, grad, hist)
            orig = candidate.numpy()
            candidate = self.project(
                candidate, array(orig + np.asarray(update), wp.vec3)
            )
            hist = (raw, mx.array(candidate.numpy() - orig), scale)
        nxt = candidate.numpy().copy()
        return nxt, hist
