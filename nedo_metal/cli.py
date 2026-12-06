import argparse
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from .cloth import DT, ITERATIONS, hanging_cloth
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


def main():
    parser = argparse.ArgumentParser(description="Simulate cloth using NeDO on Apple Silicon")
    demo = parser.add_subparsers(dest="command", required=True).add_parser("demo")
    demo.add_argument("scene", choices=["hanging-cloth"])
    demo.add_argument("--output", type=Path, default=Path("outputs/hanging-cloth.mp4"))
    args = parser.parse_args()
    if not mx.metal.is_available():
        parser.error("An Apple GPU with Metal support is required")
    mx.set_default_device(mx.gpu)
    cloth = hanging_cloth()
    frames, elapsed = simulate(cloth, load_optimizer())
    metrics = validate_rollout(frames, cloth)
    started = perf_counter()
    render_video(frames, np.asarray(cloth.faces), np.asarray(cloth.pinned), args.output)
    print(json.dumps({"device": mx.device_info()["device_name"], "vertices": len(cloth.rest),
                      "steps": len(frames) - 1, "dt": DT, "iterations_per_step": ITERATIONS,
                      "simulation_seconds": elapsed, "render_seconds": perf_counter() - started,
                      **metrics, "output": str(args.output)}, indent=2))
