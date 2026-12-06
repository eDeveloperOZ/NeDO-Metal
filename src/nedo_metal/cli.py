import argparse
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from .cloth import DT, hanging_cloth
from .config import read_example
from .network import load_optimizer
from .render import render_video
from .solver import simulate


def validate_rollout(frames, cloth):
    pins = np.asarray(cloth.pinned)
    mass = np.asarray(cloth.mass)
    if not np.isfinite(frames).all():
        raise ValueError("Non-finite coordinates in rollout")
    drift = float(np.abs(frames[:, pins] - frames[0, pins]).max())
    if drift != 0:
        raise ValueError(f"Pinned vertex moved by {drift} m")
    center_y = np.average(frames[:, :, 1], weights=mass, axis=1)
    if center_y[1] >= center_y[0] or center_y[-1] >= center_y[0]:
        raise ValueError("Expected center of mass to fall after release")
    return {"max_pin_drift_m": drift, "final_center_of_mass_y_m": float(center_y[-1]),
            "lowest_center_of_mass_y_m": float(center_y.min())}


def run_example(config=None):
    if not mx.metal.is_available():
        raise RuntimeError("An Apple GPU with Metal support is required")
    mx.set_default_device(mx.gpu)
    settings = read_example(config)
    cloth = hanging_cloth(settings.grid_size)
    frames, elapsed = simulate(cloth, load_optimizer(), settings.steps, settings.iterations)
    metrics = {"device": mx.device_info()["device_name"], "vertices": len(cloth.rest),
               "steps": len(frames) - 1, "dt": DT, "iterations_per_step": settings.iterations,
               "simulation_seconds": elapsed, **validate_rollout(frames, cloth)}
    return frames, np.asarray(cloth.faces), np.asarray(cloth.pinned), metrics


def main():
    parser = argparse.ArgumentParser(description="Simulate cloth using NeDO on Apple Silicon")
    demo = parser.add_subparsers(dest="command", required=True).add_parser("demo")
    demo.add_argument("scene", choices=["hanging-cloth"])
    demo.add_argument("--output", type=Path, default=Path("outputs/hanging-cloth.mp4"))
    args = parser.parse_args()
    frames, faces, pins, metrics = run_example()
    started = perf_counter()
    render_video(frames, faces, pins, args.output)
    print(json.dumps({**metrics, "render_seconds": perf_counter() - started,
                      "output": str(args.output)}, indent=2))
