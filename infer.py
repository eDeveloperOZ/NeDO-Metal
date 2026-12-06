"""Simulate an example and save the trajectory for rendering or analysis."""

import argparse
import json
from pathlib import Path

import numpy as np

from nedo_metal.cli import run_example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Example YAML (default: hanging cloth)")
    parser.add_argument("--output", type=Path, default=Path("outputs/hanging-cloth"))
    args = parser.parse_args()
    frames, faces, pins, metrics = run_example(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "rollout.npz", positions=frames, faces=faces, pinned=pins)
    report = json.dumps(metrics, indent=2)
    (args.output / "result.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
