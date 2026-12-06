"""Solve the cloth iterations on Metal, reusing the moving-body planes for each step."""

import mlx.core as mx
import numpy as np

from . import resident_dat
from .body_query import BodyQuery
from .collision import BodyContacts, GAMMA, QUERY_RADIUS
from .gpu_forces import DeviceForces
from .metal_search import MetalPairs
from .scene import rest_geometry


class MetalSolver(BodyContacts):
    def __init__(self, scene, workers=None):
        super().__init__(scene, workers)
        edges, hinges, weights, dm, area, mass = rest_geometry(scene)
        self.body_query = BodyQuery(self.mesh, scene.body_faces, scene.positions)
        self.edge_ids = edges
        self.force = DeviceForces(scene, edges, hinges, weights, dm, area, mass)
        self.vertex_face = MetalPairs(scene.faces, scene.positions, True)
        self.edge_edge = MetalPairs(edges, scene.positions, False)
        self.reference = None

    def detect(self, positions):
        # Match the conservative margin used by the hybrid candidate search.
        radius = QUERY_RADIUS + 2.0e-6
        self.vt = self.vertex_face.device_pairs(positions, radius)
        self.ee = self.edge_edge.device_pairs(positions, radius)
        self.reference = positions
        self.nvt, self.nee = len(self.vt[0]), len(self.ee[0])
        self.refreshes += 1

    def project(self, current, proposed):
        if self.reference is None:
            self.detect(current)
        positions, refresh = resident_dat.project(
            current,
            proposed,
            self.reference,
            self.vertex_face.ids,
            self.edge_edge.ids,
            self.vt,
            self.ee,
            radius=GAMMA * QUERY_RADIUS / 2,
            gamma=GAMMA,
        )
        if refresh.item():
            self.detect(positions)
        return positions

    def advance(self, prev, inertia, history, predict, iterations):
        previous, inertial = mx.array(prev.numpy()), mx.array(inertia)
        planes = tuple(mx.array(plane.numpy().reshape(-1, 3)) for plane in self.planes)
        candidate = self.project(previous, inertial)
        for _ in range(iterations):
            gradient = self.force.evaluate(
                candidate, inertial, previous, planes, self.vt, self.ee
            )
            update, raw, scale = predict(gradient, history)
            accepted = self.project(candidate, candidate + update)
            history = raw, accepted - candidate, scale
            candidate = accepted
        return np.asarray(candidate).copy(), history
