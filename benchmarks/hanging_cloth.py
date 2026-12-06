"""Measure solver wall time for the paper's iteration budgets and the Mac demo."""

import json
import platform
from importlib.metadata import version
from statistics import median

import mlx.core as mx

from nedo_metal.cli import validate_rollout
from nedo_metal.cloth import DT, hanging_cloth
from nedo_metal.config import read_example
from nedo_metal.network import load_optimizer
from nedo_metal.solver import simulate


def main():
    mx.set_default_device(mx.gpu)
    settings = read_example()
    cloth = hanging_cloth(settings.grid_size)
    model = load_optimizer()
    report = {
        "device": mx.device_info()["device_name"],
        "memory_bytes": mx.device_info()["memory_size"],
        "macOS": platform.mac_ver()[0],
        "python": platform.python_version(),
        "mlx": version("mlx"),
        "scene": "hanging-cloth",
        "triangles": len(cloth.faces),
        "vertices": len(cloth.rest),
        "steps": settings.steps,
        "dt": DT,
        "warmup_runs_per_budget": 1,
        "reference_hz": 60,
        "results": [],
    }
    for iterations in (5, 20, settings.iterations):
        times = []
        for run in range(4):
            frames, elapsed = simulate(cloth, model, settings.steps, iterations)
            validate_rollout(frames, cloth)
            if run > 0:
                times.append(elapsed)
        seconds = median(times)
        report["results"].append({
            "iterations": iterations,
            "wall_seconds": times,
            "median_seconds": seconds,
            "effective_fps_60hz": 60 * settings.steps * DT / seconds,
        })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
