"""Measure elapsed time in the main solver phases on the first N physics steps."""

import argparse
from contextlib import ExitStack
import cProfile
import json
from pathlib import Path
from pstats import Stats
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mlx.core as mx

from nedo_metal.two_layers.collision import ContactSolver, predict_and_sync
from nedo_metal.two_layers.gpu_forces import DeviceForces
from nedo_metal.two_layers.metal_solver import MetalSolver
from nedo_metal.two_layers.run import run


def profile(data, steps, backend="metal"):
    # Fence lazy GPU phases for attribution. Production runs keep the normal
    # scheduling and provide the full-sequence comparison in the README.
    solver = MetalSolver if backend == "metal" else ContactSolver
    network_method = predict_and_sync
    force_method = ContactSolver.gradient
    with TemporaryDirectory() as temporary, ExitStack() as changes:
        if backend == "metal":
            advance, force = MetalSolver.advance, DeviceForces.evaluate

            def synchronized_force(self, *args):
                gradient = force(self, *args)
                mx.eval(gradient)
                return gradient

            def synchronized_network(predict, gradient, history):
                result = predict(gradient, history)
                mx.eval(*result)
                return result

            def profiled_step(self, prev, inertia, history, predict, iterations):
                def network(gradient, history):
                    return synchronized_network(predict, gradient, history)

                return advance(self, prev, inertia, history, network, iterations)

            changes.enter_context(
                patch.object(DeviceForces, "evaluate", synchronized_force)
            )
            changes.enter_context(patch.object(MetalSolver, "advance", profiled_step))
            network_method, force_method = synchronized_network, synchronized_force

        rollout = Path(temporary) / "physics"
        profiler = cProfile.Profile()
        profiler.runcall(run, data, rollout, 5, steps, backend)
        elapsed = json.loads((rollout / "result.json").read_text())[
            "simulation_seconds"
        ]
    stats = Stats(profiler).stats

    def wall_time(method):
        code = method.__code__
        return stats[(code.co_filename, code.co_firstlineno, code.co_name)][3]

    search = wall_time(solver.detect)
    phases = {
        "moving_body_queries": wall_time(solver.prepare_body),
        "cloth_pair_search_and_refresh": search,
        "cloth_projection_excluding_search": wall_time(solver.project) - search,
        "force_gradients": wall_time(force_method),
        "network_including_device_sync": wall_time(network_method),
    }
    phases["other_step_work"] = elapsed - sum(phases.values())
    return dict(
        backend=backend,
        steps=steps,
        iterations=5,
        solver_seconds=elapsed,
        phase_seconds=phases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("outputs/nedo-examples/two-layers")
    )
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--backend", choices=("metal", "hybrid"), default="metal")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(profile(args.data, args.steps, args.backend), indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    print(report, end="")
