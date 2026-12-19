"""Time the five real network inputs from the first Two layers physics step."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import mlx.core as mx

from nedo_metal.two_layers.metal_solver import MetalSolver
from nedo_metal.two_layers.run import run


def capture_first_step(data, fused_network=False):
    calls = []
    edges = None
    advance = MetalSolver.advance

    def capture(solver, previous, inertia, history, predict, iterations):
        nonlocal edges
        edges = solver.edge_ids
        def record(gradient, state):
            mx.eval(gradient, *state)
            calls.append((predict, gradient, state))
            return predict(gradient, state)

        return advance(solver, previous, inertia, history, record, iterations)

    with TemporaryDirectory() as tmp, patch.object(MetalSolver, "advance", capture):
        with redirect_stdout(sys.stderr):
            run(
                data,
                Path(tmp) / "first-step",
                iterations=5,
                steps=1,
                fused_network=fused_network,
            )
    assert len(calls) == 5
    return calls, edges


def measure(data, repeats, fused_network=False):
    calls, _ = capture_first_step(data, fused_network=fused_network)

    def replay():
        for predict, gradient, history in calls:
            mx.eval(*predict(gradient, history))

    replay()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        replay()
        samples.append(1000 * (perf_counter() - start))
    return {
        "device": mx.device_info()["device_name"],
        "network": "fused" if fused_network else "garment",
        "vertices": calls[0][1].shape[0],
        "calls_per_sample": len(calls),
        "samples": repeats,
        "median_ms_per_five_calls": median(samples),
        "min_ms_per_five_calls": min(samples),
        "max_ms_per_five_calls": max(samples),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("outputs/nedo-examples/two-layers")
    )
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument(
        "--fused",
        action="store_true",
        help="Benchmark the opt-in simdgroup_half8x8 FusedGarmentOptimizer",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps(measure(args.data, args.repeats, fused_network=args.fused), indent=2))
