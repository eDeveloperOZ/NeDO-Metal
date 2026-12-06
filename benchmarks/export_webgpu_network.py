"""Prepare a loopback-only browser replay of the authors' published WGSL kernels."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from urllib.request import Request, urlopen

import numpy as np

from nedo_metal.network import graph_neighbors, load_optimizer
from replay_network import capture_first_step


BUNDLE_NAME = "SimulationExamples.astro_astro_type_script_index_0_lang.BjV3vGyv.js"
BUNDLE_URL = f"https://zhoujingyu.com/_astro/{BUNDLE_NAME}"
BUNDLE_SHA256 = "ee870641db7fb58b21b22a985acf98579a3652d12b3d023ff1d5caba3782727e"


def export(data, output, bundle=None):
    if bundle:
        source = bundle.read_bytes()
    else:
        request = Request(
            BUNDLE_URL,
            headers={
                "User-Agent": "NeDO-Metal/0.1 (WebGPU network benchmark)",
                "Accept": "*/*",
            },
        )
        with urlopen(request, timeout=30) as response:
            source = response.read()
    if sha256(source).hexdigest() != BUNDLE_SHA256:
        raise ValueError("The WebGPU bundle differs from the measured release")
    calls, edges = capture_first_step(data)
    output.mkdir(parents=True, exist_ok=False)
    (output / "official.js").write_bytes(source)
    shutil.copyfile(
        Path(__file__).with_name("webgpu_network.html"), output / "index.html"
    )
    fixture = output / "data"
    fixture.mkdir()

    def save(name, value):
        np.ascontiguousarray(value).tofile(fixture / name)

    vertices = len(calls[0][1])
    indices, degree = map(np.asarray, graph_neighbors(edges, vertices))
    save("ptr", np.r_[0, np.cumsum(degree)].astype(np.uint32))
    save("src", indices[np.arange(indices.shape[1]) < degree].astype(np.uint32))

    # The demo packs weights in this order before its FP16 conversion.
    # Supply the released garment checkpoint, including its own scale head.
    model = load_optimizer()
    block = model.blocks[0]
    layers = [
        model.input_encoder[0],
        model.input_encoder[2],
        block.norm1,
        block.projection,
        block.norm2,
        block.mlp[0],
        block.mlp[2],
        model.output_norm,
        model.direction_head[0],
        model.direction_head[2],
        model.scale_head[0],
        model.scale_head[2],
    ]
    # Round the same layers as the MLX garment solver before the WebGPU packer.
    tensors = []
    for layer in layers:
        for tensor in (layer.weight, layer.bias):
            array = np.asarray(tensor)
            if layer is not model.scale_head[0] and layer is not model.scale_head[2]:
                array = array.astype(np.float16)
            tensors.append(array.ravel())
    save("weights", np.concatenate(tensors).astype(np.float32))
    for i, (predict, gradient, history) in enumerate(calls):
        for name, tensor in zip(
            ("grad", "lastGrad", "lastUpdate", "scale"),
            (gradient, *history),
            strict=True,
        ):
            save(f"{name}{i}", np.asarray(tensor, dtype=np.float32))
        save(f"ref{i}", np.asarray(predict(gradient, history)[0], dtype=np.float32))
    (fixture / "shape.json").write_text(
        json.dumps({"vertices": vertices, "calls": len(calls)})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("outputs/nedo-examples/two-layers")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--bundle", type=Path, help="Use a local copy of the pinned official JS bundle"
    )
    args = parser.parse_args()
    export(args.data, args.output, args.bundle)
