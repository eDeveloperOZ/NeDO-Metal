"""Measure elapsed time in the main solver phases on the first N physics steps."""

import argparse
import cProfile
import json
from pathlib import Path
from pstats import Stats
from tempfile import TemporaryDirectory

from nedo_metal.two_layers.collision import ContactSolver
from nedo_metal.two_layers.run import run


def profile(data, steps):
    with TemporaryDirectory() as temporary:
        rollout = Path(temporary) / "physics"
        profiler = cProfile.Profile()
        profiler.runcall(run, data, rollout, 5, steps)
        elapsed = json.loads((rollout / "result.json").read_text())[
            "simulation_seconds"
        ]
    stats = Stats(profiler).stats

    def wall_time(method):
        code = method.__code__
        return stats[(code.co_filename, code.co_firstlineno, code.co_name)][3]

    search = wall_time(ContactSolver.detect)
    phases = {
        "moving_body_queries": wall_time(ContactSolver.prepare_body),
        "cloth_pair_search_and_refresh": search,
        "cloth_projection_excluding_search": wall_time(ContactSolver.project) - search,
        "force_gradients": wall_time(ContactSolver.gradient),
    }
    phases["network_synchronization_and_other_step_work"] = elapsed - sum(
        phases.values()
    )
    return dict(steps=steps, iterations=5, solver_seconds=elapsed, phase_seconds=phases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("outputs/nedo-examples/two-layers")
    )
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(profile(args.data, args.steps), indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    print(report, end="")
