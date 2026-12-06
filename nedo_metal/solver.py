"""Implicit Euler with NeDO updates and fixed position constraints."""

from time import perf_counter

import mlx.core as mx
import numpy as np

from .cloth import DT, ITERATIONS, incremental_potential
from .network import initial_history


def simulate(cloth, network, steps=300, iterations=ITERATIONS):
    rest, pins = cloth.rest, cloth.pinned[:, None]
    energy_gradient = mx.grad(lambda x, inertial: incremental_potential(x, inertial, cloth))

    @mx.compile
    def iterate(x, inertial, history):
        gradient = energy_gradient(x, inertial)
        update, (raw, _, scale) = network(gradient, history, cloth.pinned, cloth.graph)
        next_x = mx.where(pins, rest, x + update)
        return next_x, (raw, next_x - x, scale)

    x, velocity = rest, mx.zeros_like(rest)
    history = initial_history(rest)
    mx.eval(x, velocity, history)
    started = perf_counter()
    if mx.all(pins).item():
        # This mesh has no free degrees of freedom.
        frames = np.repeat(np.asarray(rest)[None], steps + 1, axis=0)
        return frames, perf_counter() - started
    frames = [np.array(x)]
    for _ in range(steps):
        inertial = mx.where(pins, rest, x + DT * velocity)
        candidate = inertial
        for _ in range(iterations):
            candidate, history = iterate(candidate, inertial, history)
        velocity = (candidate - x) / DT
        x = candidate
        mx.eval(x, velocity, history)
        frames.append(np.array(x))
    return np.stack(frames), perf_counter() - started
