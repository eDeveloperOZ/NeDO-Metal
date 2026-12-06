"""Compare the shipped MLX model against the unmodified upstream CPU network."""

import argparse
from importlib import import_module
from pathlib import Path
import sys
import types

import mlx.core as mx
import numpy as np
import torch

from nedo_metal.cloth import ITERATIONS, hanging_cloth, incremental_potential
from nedo_metal.network import graph_neighbors, initial_history, load_optimizer


def reference_network(root):
    # Load the original modules without running upstream's CUDA/Warp package initializers.
    for name, path in [("nedo_reference", root / "nedo"), ("nedo_reference.nn", root / "nedo/nn")]:
        namespace = types.ModuleType(name)
        namespace.__path__ = [str(path)]
        sys.modules[name] = namespace
    return import_module("nedo_reference.nn.network")


def check_first_cloth_step(original, cpu, gpu):
    """Replay each gradient and accepted history from the demo on both networks."""
    cloth = hanging_cloth()
    faces = np.asarray(cloth.faces)
    edges = np.unique(np.sort(np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    vertices = len(cloth.rest)
    loops = np.stack([np.arange(vertices)] * 2)
    directed = np.concatenate([edges.T, edges.T[::-1], loops], axis=1)
    graph = original.MeshGraph.build(torch.tensor(directed), vertices)
    pinned = torch.tensor(np.asarray(cloth.pinned))
    gradient_at = mx.grad(lambda x: incremental_potential(x, cloth.rest, cloth))
    x, history = cloth.rest, initial_history(cloth.rest)
    for step in range(ITERATIONS):
        gradient = gradient_at(x)
        ref_history = original.History(*(torch.tensor(np.asarray(v))[None] for v in history))
        with torch.no_grad():
            reference, ref_next = cpu(gradient=torch.tensor(np.asarray(gradient))[None],
                                      history=ref_history, pinned=pinned, graph=graph)
        update, next_history = gpu(gradient, history, cloth.pinned, cloth.graph)
        for value, ref in zip([update, *next_history],
                              [reference, ref_next.last_gradient, ref_next.last_update, ref_next.log_scale]):
            np.testing.assert_allclose(np.asarray(value), ref[0].numpy(), atol=1e-6, rtol=1e-4,
                                       equal_nan=False, err_msg=f"demo iteration {step + 1}")
        next_x = mx.where(cloth.pinned[:, None], cloth.rest, x + update)
        history = (next_history[0], next_x - x, next_history[2])
        x = next_x
    print(f"All {ITERATIONS} optimizer calls in the first hanging-cloth step matched")


def compare(root, include_all_pinned=False):
    original = reference_network(root)
    state = torch.load(root / "checkpoints/2026-12-05.pt", weights_only=True, map_location="cpu")
    cpu = original.LearnedOptimizer().eval()
    cpu.load_state_dict(state["network"])
    gpu = load_optimizer()
    from mlx.utils import tree_flatten
    for name, param in tree_flatten(gpu.parameters()):
        np.testing.assert_array_equal(np.asarray(param), state["network"][name].numpy())
    check_first_cloth_step(original, cpu, gpu)
    edges = np.array([(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 4)], dtype=np.int32)
    count = 6  # Include an isolated vertex with its self loop.
    loops = np.stack([np.arange(count)] * 2)
    directed = np.concatenate([edges.T, edges.T[::-1], loops], axis=1)
    graph = original.MeshGraph.build(torch.tensor(directed), count)
    mlx_graph = graph_neighbors(edges, count)
    rng = np.random.default_rng(42)
    maxima = np.zeros(4)
    cases = ["free", "two pins"]
    if include_all_pinned:
        cases.append("all pinned")
    for case in cases:
        pins = np.zeros(count, dtype=bool)
        if case == "two pins":
            pins[[1, 3]] = True
        if case == "all pinned":
            pins[:] = True
        history = cpu.initial_history(torch.zeros((1, count, 3)))
        mlx_history = initial_history(mx.zeros((count, 3)))
        for step in range(16):
            gradient = rng.standard_normal((count, 3)).astype(np.float32)
            if step in {0, 5}:
                gradient.fill(0)
            with torch.no_grad():
                update, history = cpu(gradient=torch.from_numpy(gradient)[None], history=history,
                                      pinned=torch.from_numpy(pins), graph=graph)
            prediction, mlx_history = gpu(mx.array(gradient), mlx_history, mx.array(pins), mlx_graph)
            for i, (actual, expected) in enumerate(zip(
                [prediction, *mlx_history],
                [update, history.last_gradient, history.last_update, history.log_scale],
            )):
                actual, expected = np.asarray(actual), expected[0].numpy()
                if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                    raise AssertionError(f"Non-finite result at {case}, step {step}")
                np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-4,
                                           err_msg=f"{case}, step {step}, quantity {i}")
                maxima[i] = max(maxima[i], float(np.abs(actual - expected).max()))
    print(f"{16 * len(cases)} recurrent steps passed on the GPU/CPU")
    print("Maximum absolute errors for checked quantities")
    for label, error in zip(["update", "previous gradient", "previous update", "log scale"], maxima):
        print(f"  {label}: {error:.8g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream_checkout", type=Path)
    parser.add_argument("--include-all-pinned", action="store_true",
                        help="Additionally stress the raw network with all vertices pinned")
    args = parser.parse_args()
    if not mx.metal.is_available():
        parser.error("This check requires a Metal GPU")
    mx.set_default_device(mx.gpu)
    compare(args.upstream_checkout.resolve(), args.include_all_pinned)
