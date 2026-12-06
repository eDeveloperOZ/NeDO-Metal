"""Convert the pinned upstream checkpoint, preserving every float32 tensor."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

DIGEST = "2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != DIGEST:
        parser.error("Expected the official NeDO 2026-12-05 checkpoint")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["network"]
    arrays = {key: tensor.contiguous().numpy() for key, tensor in state.items()}
    if any(a.dtype != np.float32 for a in arrays.values()):
        raise ValueError("Unexpected checkpoint dtype")
    save_file(arrays, str(args.output))
    print(f"Converted {len(arrays)} tensors, {sum(a.size for a in arrays.values())} parameters")


if __name__ == "__main__":
    main()
