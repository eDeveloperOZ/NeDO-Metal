"""Count intersecting triangle pairs in saved frames independently of the solver."""

import argparse
import json
from pathlib import Path

from igl.copyleft.cgal import intersect_other, remesh_self_intersections
import numpy as np

from nedo_metal.two_layers.scene import load_sequence


def audit(data, rollout):
    scene = load_sequence(data)
    result = json.loads((rollout / "result.json").read_text())
    steps = np.load(rollout / "steps.npy")
    frames = np.load(rollout / "positions.npy", mmap_mode="r")
    if steps[-1] != result["steps"] or len(frames) != len(steps):
        raise ValueError("Incomplete rollout")
    faces = scene.faces.astype(np.int64)
    body_faces = scene.body_faces.astype(np.int64)
    layer = scene.components[faces[:, 0]]
    counts = []
    for step, cloth in zip(steps, frames):
        cloth = cloth.astype(np.float64)
        body = scene.body_at(int(step)).astype(np.float64)
        pairs = remesh_self_intersections(cloth, faces, detect_only=True)[2]
        cross = (
            np.count_nonzero(layer[pairs[:, 0]] != layer[pairs[:, 1]])
            if len(pairs)
            else 0
        )
        body_pairs = intersect_other(cloth, faces, body, body_faces, detect_only=True)[
            0
        ]
        counts.append([len(pairs) - int(cross), int(cross), len(body_pairs)])
    counts = np.asarray(counts)
    return dict(
        frames=len(counts),
        frame_rate_hz=30,
        categories=["self", "layer", "body"],
        mean_pairs_per_frame=counts.mean(axis=0).tolist(),
        max_pairs_per_frame=counts.max(axis=0).tolist(),
        frames_with_pairs=(counts > 0).sum(axis=0).tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--rollout", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.data, args.rollout), indent=2))
