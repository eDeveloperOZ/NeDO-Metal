"""Render a saved NeDO-Metal trajectory as an MP4."""

import argparse
from pathlib import Path

import numpy as np

from nedo_metal.render import render_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.rollout_dir / "hanging-cloth.mp4"
    with np.load(args.rollout_dir / "rollout.npz", allow_pickle=False) as data:
        render_video(data["positions"], data["faces"], data["pinned"], output)
    print(output)


if __name__ == "__main__":
    main()
