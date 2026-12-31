#!/usr/bin/env python3
"""Generate deterministic Python/MLX/Warp reference fixtures for Rust parity tests.

Usage (from repository root):
    uv run --locked --python 3.12 --extra garments \
        python rust/scripts/generate_parity_fixtures.py \
        --data outputs/nedo-examples/two-layers \
        --output /tmp/nedo_parity_fixtures
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mlx.core as mx
from mlx.utils import tree_flatten
import numpy as np
import warp as wp

from nedo_metal.cloth import ITERATIONS, hanging_cloth, incremental_potential
from nedo_metal.network import WEIGHTS, Optimizer, graph_neighbors, initial_history, load_optimizer
from nedo_metal.two_layers import forces, truncate
from nedo_metal.two_layers.body_query import BodyQuery
from nedo_metal.two_layers.collision import BodyContacts, GAMMA, QUERY_RADIUS, array, empty, launch
from nedo_metal.two_layers.garment_network import GarmentOptimizer
from nedo_metal.two_layers.metal_solver import MetalSolver
from nedo_metal.two_layers.run import run as run_two_layers_py
from nedo_metal.two_layers.scene import DT, load_sequence, rest_geometry


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_dat_ref(x, y, ref, faces, edges, vt, ee):
    v = array(x, wp.vec3)
    yw = array(y, wp.vec3)
    f, e = array(faces, int), array(edges, int)
    frac, dx, refr = empty(len(x), float), empty(len(x), wp.vec3), empty(1, int)
    vb, fb, eb = [empty((s, 2), wp.vec3) for s in (len(x), len(faces), len(edges))]
    launch(truncate._init_projection, len(x), [yw, v, dx, vb, frac, refr])
    launch(truncate._build_prim_bounds, max(len(faces), len(edges)), [v, dx, f, e, fb, eb])
    if len(vt[0]):
        launch(
            truncate._vt_truncate,
            len(vt[0]),
            [v, dx, vb, fb, f, *(array(a, int) for a in vt), empty(0, int), len(vt[0]), GAMMA, frac],
        )
    if len(ee[0]):
        launch(
            truncate._ee_truncate,
            len(ee[0]),
            [v, dx, eb, e, *(array(a, int) for a in ee), empty(0, int), len(ee[0]), GAMMA, frac],
        )
    rad = QUERY_RADIUS * GAMMA / 2
    launch(
        truncate._apply_truncation,
        len(x),
        [array(ref, wp.vec3), v, dx, frac, rad, yw, rad * (1 - 1e-6), -1, refr],
    )
    return frac.numpy(), yw.numpy(), bool(refr.numpy()[0])


MARKER_FILE = ".nedo_rust_parity_fixtures"


def _validate_output_target(dest: Path, overwrite: bool):
    if not dest.exists():
        return
    if not dest.is_dir():
        raise FileExistsError(f"Output path exists and is not a directory: {dest}")
    entries = list(dest.iterdir())
    if not entries:
        return
    if not overwrite:
        raise FileExistsError(
            f"Output directory '{dest}' already exists and is non-empty "
            f"(pass --overwrite to replace a previously generated fixture directory)"
        )
    if not (dest / MARKER_FILE).is_file():
        raise RuntimeError(
            f"Refusing to overwrite '{dest}': missing marker file '{MARKER_FILE}' "
            f"(this directory does not appear to be a parity fixture directory)"
        )


def generate(data_dir: Path, destination: Path, overwrite: bool = False):
    destination = destination.resolve()
    _validate_output_target(destination, overwrite)
    destination.parent.mkdir(parents=True, exist_ok=True)
    mx.set_default_device(mx.gpu)

    with TemporaryDirectory(dir=destination.parent, prefix=".nedo-parity-stage-") as tmp:
        root = Path(tmp) / "fixtures"
        root.mkdir(parents=True, exist_ok=False)
        _generate_into(data_dir, root)
        (root / MARKER_FILE).write_text("nedo-metal-rs parity fixtures\n")

        # Publish staged directory safely: move any old marker-verified target aside first,
        # rename staged fixtures into place, then clean up the old backup.
        backup = None
        if destination.exists():
            backup = Path(tmp) / "old_fixtures"
            destination.rename(backup)
        try:
            root.rename(destination)
        except Exception:
            if backup is not None and backup.exists() and not destination.exists():
                backup.rename(destination)
            raise
    print(f"Parity fixtures written to {destination}")


def _generate_into(data_dir: Path, root: Path):

    # 0. Checkpoint file & per-tensor SHA-256 identity
    net32 = load_optimizer(Optimizer)
    ckpt_bytes = Path(WEIGHTS).read_bytes()
    tensor_hashes = {}
    for name, param in tree_flatten(net32.parameters()):
        arr = np.ascontiguousarray(np.asarray(param), dtype=np.float32)
        tensor_hashes[name] = {
            "shape": list(arr.shape),
            "sha256": sha256_bytes(arr.tobytes()),
        }
    (root / "checkpoint_meta.json").write_text(
        json.dumps(
            {
                "file_sha256": sha256_bytes(ckpt_bytes),
                "tensor_count": len(tensor_hashes),
                "tensors": tensor_hashes,
            },
            indent=2,
        )
    )

    # 1. Hanging-cloth first-step 30 updates
    d1 = root / "hanging_step1"
    d1.mkdir()
    cloth = hanging_cloth()
    grad_fn = mx.grad(lambda x: incremental_potential(x, cloth.rest, cloth))
    x, hist = cloth.rest, initial_history(cloth.rest)
    for it in range(ITERATIONS):
        g = grad_fn(x)
        u, next_h = net32(g, hist, cloth.pinned, cloth.graph)
        mx.eval(g, u, *next_h)
        np.save(d1 / f"g_{it}.npy", np.asarray(g))
        np.save(d1 / f"pg_{it}.npy", np.asarray(hist[0]))
        np.save(d1 / f"pu_{it}.npy", np.asarray(hist[1]))
        np.save(d1 / f"ls_in_{it}.npy", np.asarray(hist[2]).reshape(3))
        np.save(d1 / f"u_{it}.npy", np.asarray(u))
        np.save(d1 / f"raw_{it}.npy", np.asarray(next_h[0]))
        np.save(d1 / f"ls_out_{it}.npy", np.asarray(next_h[2]).reshape(3))
        next_x = mx.where(cloth.pinned[:, None], cloth.rest, x + u)
        hist = (next_h[0], next_x - x, next_h[2])
        x = next_x

    # 2. 16-iteration recurrent histories on 6-vertex mesh (free & two pins, zero grads at 0 and 5)
    d2 = root / "recurrent_16"
    d2.mkdir()
    edges6 = np.array([(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 4)], dtype=np.int32)
    graph6 = graph_neighbors(edges6, 6)
    rng = np.random.default_rng(42)
    for case in ("free", "two_pins"):
        pins = np.zeros(6, dtype=bool)
        if case == "two_pins":
            pins[[1, 3]] = True
        h = initial_history(mx.zeros((6, 3)))
        for step in range(16):
            g = rng.standard_normal((6, 3)).astype(np.float32)
            if step in {0, 5}:
                g.fill(0)
            u, h = net32(mx.array(g), h, mx.array(pins), graph6)
            mx.eval(u, *h)
            np.save(d2 / f"{case}_g_{step}.npy", g)
            np.save(d2 / f"{case}_u_{step}.npy", np.asarray(u))
            np.save(d2 / f"{case}_raw_{step}.npy", np.asarray(h[0]))
            np.save(d2 / f"{case}_pu_{step}.npy", np.asarray(h[1]))
            np.save(d2 / f"{case}_ls_{step}.npy", np.asarray(h[2]).reshape(3))

    # 3. Garment FP16 partial tiles (131 and 8193)
    d3 = root / "garment_tiles"
    d3.mkdir()
    net16 = load_optimizer(GarmentOptimizer)
    for name in ("input_encoder", "blocks", "output_norm", "direction_head"):
        layers = getattr(net16, name)
        for layer in (layers if isinstance(layers, list) else [layers]):
            layer.set_dtype(mx.float16)
    mx.eval(net16.parameters())
    for count in (131, 8193):
        rng_t = np.random.default_rng(count)
        degree = rng_t.integers(1, 13, size=(count, 1), dtype=np.int32)
        indices = rng_t.integers(0, count, size=(count, 12), dtype=np.int32)
        indices[np.arange(12) >= degree] = count
        graph_t = (mx.array(indices), mx.array(degree))
        pins_t = mx.zeros((count,), dtype=mx.bool_)
        g = rng_t.normal(size=(count, 3)).astype(np.float32)
        _, _, ls0 = initial_history(mx.array(g))
        hist_t = (mx.array(g * 0.9), mx.array(g * 1e-5), ls0)
        u, (raw, _, ls) = net16(mx.array(g), hist_t, pins_t, graph_t)
        mx.eval(u, raw, ls)
        np.save(d3 / f"idx_{count}.npy", indices)
        np.save(d3 / f"deg_{count}.npy", degree.reshape(-1))
        np.save(d3 / f"g_{count}.npy", g)
        np.save(d3 / f"u_{count}.npy", np.asarray(u))
        np.save(d3 / f"ls_{count}.npy", np.asarray(ls).reshape(3))

    # 4. Real two-layers rest geometry, initial VT/EE ordered pairs, and first-step 5 garment inputs
    d4 = root / "garment_step1"
    d4.mkdir()
    scene = load_sequence(data_dir)
    edges, hinges, weights_b, dm_inv, area, mass = rest_geometry(scene)
    np.save(d4 / "rest_edges.npy", edges.astype(np.int32))
    np.save(d4 / "rest_hinges.npy", hinges.astype(np.int32))
    np.save(d4 / "rest_bend_weights.npy", weights_b.astype(np.float32))
    np.save(d4 / "rest_dm_inv.npy", dm_inv.astype(np.float32))
    np.save(d4 / "rest_area.npy", area.astype(np.float32))
    np.save(d4 / "rest_mass.npy", mass.astype(np.float32))

    geo = MetalSolver(scene, None)
    graph_g = graph_neighbors(geo.edge_ids, geo.n)
    pins_g = mx.zeros(geo.n, dtype=mx.bool_)
    x0, v0 = scene.positions.copy(), scene.velocities.copy()
    hist_g = initial_history(mx.array(x0))
    geo.prepare_body(array(x0, wp.vec3), scene.body_at(0), scene.body_at(1))
    previous, inertial = mx.array(x0), mx.array(x0 + DT * v0)
    planes = tuple(mx.array(p.numpy().reshape(-1, 3)) for p in geo.planes)
    cand = geo.project(previous, inertial)
    mx.eval(cand, *geo.vt, *geo.ee)
    np.save(d4 / "init_vt_a.npy", np.asarray(geo.vt[0], dtype=np.int32))
    np.save(d4 / "init_vt_b.npy", np.asarray(geo.vt[1], dtype=np.int32))
    np.save(d4 / "init_ee_a.npy", np.asarray(geo.ee[0], dtype=np.int32))
    np.save(d4 / "init_ee_b.npy", np.asarray(geo.ee[1], dtype=np.int32))
    for it in range(5):
        g = geo.force.evaluate(cand, inertial, previous, planes, geo.vt, geo.ee)
        u, (raw, _, scale) = net16(g, hist_g, pins_g, graph_g)
        mx.eval(g, u, raw, scale, *hist_g)
        np.save(d4 / f"g_{it}.npy", np.asarray(g))
        np.save(d4 / f"pg_{it}.npy", np.asarray(hist_g[0]))
        np.save(d4 / f"pu_{it}.npy", np.asarray(hist_g[1]))
        np.save(d4 / f"ls_in_{it}.npy", np.asarray(hist_g[2]).reshape(3))
        np.save(d4 / f"u_{it}.npy", np.asarray(u))
        np.save(d4 / f"ls_out_{it}.npy", np.asarray(scale).reshape(3))
        acc = geo.project(cand, cand + u)
        hist_g = (raw, acc - cand, scale)
        cand = acc

    # 5. Independent Warp moving-body query parity fixtures (deforming two-tetrahedra refits)
    d_body = root / "body_query"
    d_body.mkdir()
    tetra = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    tfaces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int32)
    body = np.vstack([tetra, tetra + np.float32(2)])
    triangles = np.vstack([tfaces, tfaces + 4])
    points = np.array(
        [
            [0.2, 0.3, -0.04],
            [0.2, 0.3, 0.04],
            [0.5, -0.1, -0.1],
            [0.2, 0.2, 0.2],
            [0, 0, 0],
            [2.1, 2.2, 2.05],
            [4, 4, 4],
        ],
        np.float32,
    )
    sc_b = SimpleNamespace(rest=points, body_faces=triangles, bodies=[body])
    ref_body = BodyContacts(sc_b, None)
    ref_body.body_query = BodyQuery(ref_body.mesh, triangles, points)
    queries = array(points, wp.vec3)
    np.save(d_body / "triangles.npy", triangles)
    np.save(d_body / "points.npy", points)
    np.save(d_body / "body_init.npy", body)
    offsets = [0.0, 0.003, -0.002]
    for step_idx, offset in enumerate(offsets):
        moved = body.copy()
        moved[1::2, 0] += offset
        ref_body.prepare_body(queries, body, moved)
        np.save(d_body / f"body_now_{step_idx}.npy", body)
        np.save(d_body / f"body_next_{step_idx}.npy", moved)
        np.save(d_body / f"pts_{step_idx}.npy", ref_body.planes[0].numpy().reshape(-1, 3))
        np.save(d_body / f"mot_{step_idx}.npy", ref_body.planes[1].numpy().reshape(-1, 3))
        np.save(d_body / f"nrm_{step_idx}.npy", ref_body.planes[2].numpy().reshape(-1, 3))
        np.save(d_body / f"hint_{step_idx}.npy", ref_body.hint.numpy().astype(np.int32))
        body = moved

    # 6. DeviceForces 18-contact perturbed layers reference
    d5 = root / "device_forces"
    d5.mkdir()
    ncontacts = 18
    corners = np.array(
        [[-0.02, 0, -0.02], [0.02, 0, -0.02], [-0.02, 0, 0.02], [0.02, 0, 0.02]],
        np.float32,
    )
    top = corners + np.array([0.016, 0.0014, 0.024], np.float32)
    layers = [corners + [0, layer * 0.00002, 0] for layer in range(ncontacts)]
    rest5 = np.vstack([top, *layers]).astype(np.float32)
    square = np.array([[0, 2, 3], [3, 1, 0]], np.int32)
    faces5 = np.concatenate([square + 4 * i for i in range(ncontacts + 1)])
    sc5 = SimpleNamespace(rest=rest5, faces=faces5)
    edges5, hinges5, w5, dm5, area5, mass5 = rest_geometry(sc5)
    x5 = rest5.copy()
    x5[1] += [0.0004, 0.0003, -0.0005]
    x5[6::4, 1] += 0.00004
    inert5 = x5 + np.array([0.00001, -0.00001, 0.00001], np.float32)
    prev5 = x5.copy()
    prev5[:4] -= [0.000025, 0, -0.000006]
    pts5 = x5.copy()
    pts5[:, 1] = -0.002
    mot5 = np.zeros_like(x5)
    mot5[:, 0] = 0.00008
    nrm5 = np.zeros_like(x5)
    nrm5[:, 1] = 1
    vt5 = (np.zeros(ncontacts, np.int32), np.arange(2, len(faces5), 2, dtype=np.int32))
    edge_num = {tuple(edge): i for i, edge in enumerate(edges5)}
    ee5 = tuple(np.array([edge_num[e]], np.int32) for e in [(0, 1), (5, 7)])
    ref5 = empty(len(x5), wp.vec3)
    coord, inert_w, prev_w = (array(p, wp.vec3) for p in (x5, inert5, prev5))
    launch(
        forces.vertex_gradient,
        len(x5),
        [
            coord, inert_w, prev_w, array(mass5, float), DT, 9.81,
            *(array(p[:, None, :], wp.vec3) for p in (pts5, mot5, nrm5)),
            0.005, 2000.0, 0.7, 0.01 * DT, ref5,
        ],
    )
    launch(
        forces.elasticity_gradient,
        len(faces5),
        [
            coord, array(faces5, int), array(dm5, float), array(area5, float),
            array(hinges5, int), array(w5, float), 15.0, 40.0, -2.75e11,
            array(np.arange(len(faces5)), int), 0, len(x5), ref5,
        ],
    )
    contact = [0.002, 1000.0, 0.8, 0.01 * DT]
    launch(
        forces.cloth_vt_gradient,
        len(vt5[0]),
        [coord, prev_w, array(faces5, int), *(array(a, int) for a in vt5), *contact, ref5],
    )
    launch(
        forces.cloth_ee_gradient,
        1,
        [coord, prev_w, array(edges5, int), *(array(a, int) for a in ee5), *contact, 1.0e-5, ref5],
    )
    np.save(d5 / "grad_ref.npy", ref5.numpy())

    # 7. ResidentDat 15 cases + budget_without_pairs
    d6 = root / "resident_dat"
    d6.mkdir()
    dat_meta = []
    for kind in ("vertex-face", "crossing-edges", "parallel-edges", "degenerate-triangle", "point-edge"):
        for gap in (0.002, 0.0001, 1.3e-6):
            is_vt = kind in ("vertex-face", "degenerate-triangle")
            xd = np.array(
                [[0, gap, 0], [-0.01, 0, -0.01], [0.01, 0, -0.01], [0, 0, 0.01]]
                if is_vt
                else [[-0.01, gap, 0], [0.01, gap, 0], [0, 0, -0.01], [0, 0, 0.01]],
                np.float32,
            )
            if kind == "parallel-edges":
                xd[2:] = [[-0.01, 0, 0], [0.01, 0, 0]]
            if kind == "degenerate-triangle":
                xd[1:] = [[-0.01, 0, 0], [0, 0, 0], [0.01, 0, 0]]
            if kind == "point-edge":
                xd[:2] = [0, gap, 0]
            xd += np.array([1.25, 0.12, -0.125], np.float32)
            yd = xd.copy()
            yd[: 1 if is_vt else 2, 1] -= 2 * gap
            fd = np.array([[1, 2, 3]], np.int32)
            ed = np.array([[0, 1], [2, 3]], np.int32)
            vtd = ([0], [0]) if is_vt else ([], [])
            eed = ([], []) if is_vt else ([0], [1])
            frac, pos, refr = run_dat_ref(xd, yd, xd, fd, ed, vtd, eed)
            tag = f"{kind}_{gap}"
            np.save(d6 / f"{tag}_x.npy", xd)
            np.save(d6 / f"{tag}_y.npy", yd)
            np.save(d6 / f"{tag}_frac.npy", frac)
            np.save(d6 / f"{tag}_pos.npy", pos)
            dat_meta.append({"tag": tag, "is_vt": is_vt, "refresh": refr})
    (d6 / "meta.json").write_text(json.dumps(dat_meta, indent=2))

    # 8. Python 30-step two-layers rollout for live trajectory parity comparison
    d7 = root / "py_rollout_30"
    run_two_layers_py(data_dir, d7, iterations=5, steps=30, backend="metal")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("outputs/nedo-examples/two-layers")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("/tmp/nedo_parity_fixtures")
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=f"Replace an existing fixture directory (requires {MARKER_FILE} marker or empty dir)",
    )
    args = parser.parse_args()
    generate(args.data, args.output, overwrite=args.overwrite)
