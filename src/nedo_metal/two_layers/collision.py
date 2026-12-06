"""Metal cloth pair search and host contact forces and projection for Two layers."""

import mlx.core as mx
import numpy as np
import warp as wp

from . import broadphase, forces, truncate, culling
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


class ContactSolver:
    def __init__(self, scene, workers=None):
        self.workers = workers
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
        self.parts = CPU_WORKERS if workers else 1
        self.elastic_batches = []
        for part in range(self.parts):
            low, high = self.n * part // self.parts, self.n * (part + 1) // self.parts
            # A worker owns its vertices. Adjacent triangles/hinges are visited
            # in original row order to keep the FP32 scatter sum reproducible.
            rows = np.union1d(
                *[
                    np.flatnonzero(((ids >= low) & (ids < high)).any(axis=1))
                    for ids in (scene.faces, h)
                ]
            )
            self.elastic_batches.append((array(rows, int), low, high))
        self.local_min = np.ones((self.parts, self.n), np.float32)
        self.fraction_rows = [
            wp.array(row, dtype=float, device="cpu", copy=False)
            for row in self.local_min
        ]
        self.no_counts = empty(0, int)
        self.body_faces = array(scene.body_faces, int)
        self.body = array(scene.bodies[0], wp.vec3)
        self.mesh = wp.Mesh(self.body, array(scene.body_faces.reshape(-1), int))
        self.hint = array(np.full(self.n, -1, np.int32), int)
        self.planes = [empty((self.n, 1), wp.vec3) for _ in range(3)]
        self.refreshes = 0
        if workers:
            for module in (
                broadphase,
                truncate._vt_truncate.module,
                truncate._ee_truncate.module,
                forces.elasticity_gradient.module,
            ):
                wp.load_module(module=module, device="cpu")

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
                    *(plane[start:stop] for plane in self.planes),
                ],
            )

        # Each query reads the same mesh and writes an independent output row.
        chunk = (self.n + 2 * self.parts - 1) // (2 * self.parts)
        self.each(query, [(i, min(i + chunk, self.n)) for i in range(0, self.n, chunk)])

    def detect(self, x):
        self.ref = wp.clone(x)
        device_x = mx.array(x.numpy())
        self.nvt, self.nee = self.vt.update(device_x), self.ee.update(device_x)
        self.dat_batches = []
        for i, fractions in enumerate(self.fraction_rows):
            # Warp CPU atomics are local to one launch. Separate rows keep
            # concurrent minimum updates race-free, including shared vertices.
            batches = []
            for pairs in (self.vt, self.ee):
                size = len(pairs.a)
                start, stop = size * i // self.parts, size * (i + 1) // self.parts
                batches.append(
                    (pairs.a[start:stop], pairs.b[start:stop]) if stop > start else None
                )
            self.dat_batches.append((fractions, *batches))
        self.refreshes += 1

    def gradient(self, x, inertial, previous):
        device_x = mx.array(x.numpy())
        radius = mx.array([0.002])
        vmask = culling.contact_mask(device_x, self.vt, radius)
        emask = culling.contact_mask(device_x, self.ee, radius)
        mx.async_eval(vmask, emask)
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

        def elasticity(batch):
            rows, low, high = batch
            launch(
                forces.elasticity_gradient,
                len(rows),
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
                    rows,
                    low,
                    high,
                    self.grad,
                ],
            )

        self.each(elasticity, self.elastic_batches)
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

        def truncate_batch(batch):
            fractions, vt, ee = batch
            if vt is not None:
                size = len(vt[0])
                launch(
                    truncate._vt_truncate,
                    size,
                    [
                        current,
                        self.disp,
                        self.vertbox,
                        self.facebox,
                        self.faces,
                        *vt,
                        self.no_counts,
                        size,
                        GAMMA,
                        fractions,
                    ],
                )
            if ee is not None:
                size = len(ee[0])
                launch(
                    truncate._ee_truncate,
                    size,
                    [
                        current,
                        self.disp,
                        self.edgebox,
                        self.edges,
                        *ee,
                        self.no_counts,
                        size,
                        GAMMA,
                        fractions,
                    ],
                )

        self.local_min.fill(1)
        self.each(truncate_batch, self.dat_batches)
        np.min(self.local_min, axis=0, out=self.fractions.numpy())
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
