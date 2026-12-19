"""Run the original Two layers sequence on an Apple Silicon Mac."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
import warp as wp

from ..network import Optimizer, load_optimizer, graph_neighbors, initial_history
from .scene import load_sequence, DT
from .garment_network import GarmentOptimizer
from .fused_garment_network import FusedGarmentOptimizer
from .neighbors import neighbor_sum
from .collision import ContactSolver, CPU_WORKERS, QUERY_RADIUS, array


def run(data, output, iterations=5, steps=None, backend="metal", fused_network=False):
    with ThreadPoolExecutor(max_workers=CPU_WORKERS) as workers:
        return _run(data, output, iterations, steps, workers, backend, fused_network)


def _run(data, output, iterations, steps, workers, backend, fused_network=False):
    scene = load_sequence(data)
    total = round(scene.times[-1] / DT)
    steps = total if steps is None else steps
    if not 1 <= steps <= total or iterations not in (5, 20):
        raise ValueError("Use a valid sequence length and 5 or 20 iterations")
    if backend == "hybrid":
        solver = ContactSolver
    elif backend == "metal":
        from .metal_solver import MetalSolver

        solver = MetalSolver
    else:
        raise ValueError(f"Unknown garment backend {backend!r}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    mx.set_default_device(mx.gpu)
    geo = solver(scene, workers)
    if fused_network and backend != "metal":
        raise ValueError("fused_network requires backend='metal'")
    network_cls = (
        FusedGarmentOptimizer
        if fused_network
        else (GarmentOptimizer if backend == "metal" else Optimizer)
    )
    network = load_optimizer(network_cls)
    # The paper uses half precision for the network and float for simulation state.
    # Keep the original scale controller in float, matching upstream fused inference.
    for name in ("input_encoder", "blocks", "output_norm", "direction_head"):
        layers = getattr(network, name)
        for layer in layers if isinstance(layers, list) else [layers]:
            layer.set_dtype(mx.float16)
    if backend == "hybrid":
        for block in network.blocks:
            block.neighbor_sum = neighbor_sum
    mx.eval(network.parameters())
    graph = graph_neighbors(geo.edge_ids, geo.n)
    pins = mx.zeros(geo.n, dtype=mx.bool_)

    @mx.compile
    def predict(g, hist):
        u, (raw, _, scale) = network(g, hist, pins, graph)
        return u, raw, scale

    x, v = scene.positions.copy(), scene.velocities.copy()
    hist = initial_history(mx.array(x))
    body = scene.body_at(0)
    saved_steps = np.unique(np.r_[np.arange(0, steps + 1, 10), steps])
    frames = np.lib.format.open_memmap(
        output / "positions.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(saved_steps), geo.n, 3),
    )
    frames[0] = x
    np.save(output / "steps.npy", saved_steps)
    frame_index = 0
    timings = []
    for step in range(1, steps + 1):
        start = perf_counter()
        bnext = scene.body_at(step)
        prev = array(x, wp.vec3)
        inertia = x + DT * v
        geo.prepare_body(prev, body, bnext)
        nxt, hist = geo.advance(prev, inertia, hist, predict, iterations)
        if not np.isfinite(nxt).all():
            raise FloatingPointError(f"Nonfinite cloth state at step {step}")
        v = (nxt - x) / DT
        x, body = nxt, bnext
        if step % 10 == 0 or step == steps:
            frame_index += 1
            frames[frame_index] = x
        timings.append(perf_counter() - start)
        if step == 1 or step == steps or step % 100 == 0:
            progress = dict(
                step=step,
                saved_frames=frame_index + 1,
                iterations=iterations,
                seconds=sum(timings),
                total_steps=steps,
            )
            tmp = output / "progress.tmp"
            frames.flush()
            tmp.write_text(json.dumps(progress))
            tmp.replace(output / "progress.json")
            print(
                f"step {step}/{steps}, {sum(timings):.2f}s, {geo.nvt} VT, {geo.nee} EE",
                flush=True,
            )
    elapsed = sum(timings)
    report = dict(
        scene="two-layers",
        backend=backend,
        device=mx.device_info()["device_name"],
        vertices=geo.n,
        triangles=len(scene.faces),
        body_triangles=len(scene.body_faces),
        iterations=iterations,
        steps=steps,
        dt=DT,
        query_radius_m=QUERY_RADIUS,
        simulation_seconds=elapsed,
        effective_fps=60 * steps * DT / elapsed,
        contact_refreshes=geo.refreshes,
        frame_stride=10,
        first_step_seconds=timings[0],
    )
    frames.flush()
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, choices=(5, 20), default=5)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--backend", choices=("metal", "hybrid"), default="metal")
    parser.add_argument(
        "--fused-network",
        action="store_true",
        help="Use opt-in simdgroup_half8x8 fused FP16 garment network (metal backend only)",
    )
    args = parser.parse_args()
    run(
        args.data,
        args.output,
        args.iterations,
        args.steps,
        args.backend,
        fused_network=args.fused_network,
    )


if __name__ == "__main__":
    main()
