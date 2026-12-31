#!/usr/bin/env python3
"""Generate deterministic Python/MLX/Warp parity fixtures for the native Blood port.

Covers:
  1. Checkpoint 24-tensor exact SHA-256 identity (`checkpoints/nedo.safetensors`)
  2. Hanging-cloth 30 first-step updates + 16-iteration recurrent histories (free & two-pin,
     including a zero-gradient step) + 30-step hanging-cloth rollout
  3. Garment FP16 partial tiles (131 & 8,193 verts) + 5 real step-1 inputs
  4. Independent Warp moving-body signed query across refits (faces, signs, fallback, planes)
  5. Real-scene initial VT/EE contact pair counts and exact ordering
  6. Full 15-case `resident_dat` geometry/gap matrix + trust-budget-without-pairs vs Warp
  7. 30-step `two-layers` rollout reference (5 iterations/step)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import sys

import mlx.core as mx
import numpy as np
from safetensors.numpy import load_file as load_safetensors
import warp as wp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from benchmarks.replay_network import capture_first_step
from nedo_metal.cloth import hanging_cloth, incremental_potential
from nedo_metal.network import Optimizer, graph_neighbors, initial_history, load_optimizer
from nedo_metal.solver import simulate as simulate_hanging
from nedo_metal.two_layers.collision import BodyContacts, GAMMA, QUERY_RADIUS, array, empty, launch
from nedo_metal.two_layers.garment_network import GarmentOptimizer
from nedo_metal.two_layers.metal_search import MetalPairs
from nedo_metal.two_layers.neighbors import neighbor_sum
from nedo_metal.two_layers.run import run as run_two_layers
from nedo_metal.two_layers.scene import load_sequence, rest_geometry
from nedo_metal.two_layers import truncate


def _save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.ascontiguousarray(arr))


def gen_checkpoint_fixture(out_dir: Path) -> None:
    ckpt_path = REPO_ROOT / "checkpoints" / "nedo.safetensors"
    tensors = load_safetensors(str(ckpt_path))
    assert len(tensors) == 24, f"expected 24 tensors, got {len(tensors)}"
    expected = {}
    for name, arr in tensors.items():
        arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
        assert np.all(np.isfinite(arr_f32)), f"non-finite value in {name}"
        expected[name] = {
            "count": int(arr_f32.size),
            "sha256": hashlib.sha256(arr_f32.tobytes()).hexdigest(),
        }
    (out_dir / "checkpoint").mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoint" / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")


def gen_hanging_fixtures(out_dir: Path) -> None:
    model = load_optimizer()

    # 1. 30 first-step updates on standard 17x17 hanging cloth
    cloth = hanging_cloth(17)
    energy_gradient = mx.grad(lambda x_val, inert_val: incremental_potential(x_val, inert_val, cloth))
    indices, degree = cloth.graph
    x = cloth.rest
    inertial = cloth.rest
    history = initial_history(x)
    base_step1 = out_dir / "hanging_step1"
    for it in range(30):
        it_dir = base_step1 / f"iter_{it:02d}"
        grad = energy_gradient(x, inertial)
        mx.eval(grad, *history)
        update, (raw, _, scale) = model(grad, history, cloth.pinned, cloth.graph)
        mx.eval(update, raw, scale)
        _save_npy(it_dir / "gradient.npy", np.asarray(grad, dtype="<f4"))
        _save_npy(it_dir / "prev_grad.npy", np.asarray(history[0], dtype="<f4"))
        _save_npy(it_dir / "prev_update.npy", np.asarray(history[1], dtype="<f4"))
        _save_npy(it_dir / "log_scale.npy", np.asarray(history[2], dtype="<f4"))
        _save_npy(it_dir / "pinned.npy", np.asarray(cloth.pinned, dtype="<i4"))
        _save_npy(it_dir / "indices.npy", np.asarray(indices, dtype="<i4"))
        _save_npy(it_dir / "degree.npy", np.asarray(degree, dtype="<i4"))
        _save_npy(it_dir / "expected_update.npy", np.asarray(update, dtype="<f4"))
        _save_npy(it_dir / "expected_raw.npy", np.asarray(raw, dtype="<f4"))
        _save_npy(it_dir / "expected_log_scale.npy", np.asarray(scale, dtype="<f4"))
        next_x = mx.where(cloth.pinned[:, None], cloth.rest, x + update)
        history = (raw, next_x - x, scale)
        x = next_x

    # 2. Both 16-iteration recurrent histories (free + two-pin, including zero-gradient step)
    for variant, pin_corners in [("free", False), ("two_pin", True)]:
        c3 = hanging_cloth(3)
        pins_np = np.zeros((c3.rest.shape[0],), dtype=np.bool_)
        if pin_corners:
            pins_np[0] = True
            pins_np[2] = True
        pins_mx = mx.array(pins_np)
        idx3, deg3 = c3.graph
        rng = np.random.default_rng(100 if not pin_corners else 200)
        hist = initial_history(c3.rest)
        vdir = out_dir / "hanging_recurrent" / variant
        _save_npy(vdir / "pinned.npy", pins_np.astype("<i4"))
        _save_npy(vdir / "indices.npy", np.asarray(idx3, dtype="<i4"))
        _save_npy(vdir / "degree.npy", np.asarray(deg3, dtype="<i4"))
        _save_npy(vdir / "init_prev_grad.npy", np.asarray(hist[0], dtype="<f4"))
        _save_npy(vdir / "init_prev_update.npy", np.asarray(hist[1], dtype="<f4"))
        _save_npy(vdir / "init_log_scale.npy", np.asarray(hist[2], dtype="<f4"))
        for it in range(16):
            if it == 7:
                # Exact zero gradient iteration exercises RMS floor & zero-update stability
                g_np = np.zeros((9, 3), dtype="<f4")
            else:
                g_np = (rng.normal(size=(9, 3)) * (0.05 if it % 3 == 0 else 1.5)).astype("<f4")
            g_mx = mx.array(g_np)
            upd, hist = model(g_mx, hist, pins_mx, c3.graph)
            mx.eval(upd, *hist)
            _save_npy(vdir / f"grad_{it:02d}.npy", g_np)
            _save_npy(vdir / f"expected_update_{it:02d}.npy", np.asarray(upd, dtype="<f4"))
            _save_npy(vdir / f"expected_raw_{it:02d}.npy", np.asarray(hist[0], dtype="<f4"))
            _save_npy(vdir / f"expected_log_scale_{it:02d}.npy", np.asarray(hist[2], dtype="<f4"))

    # 3. 30-step hanging-cloth rollout reference (size 17, 30 iters/step)
    frames, _ = simulate_hanging(hanging_cloth(17), model, steps=30, iterations=30)
    _save_npy(out_dir / "hanging_rollout" / "expected_frames.npy", np.asarray(frames, dtype="<f4"))


def gen_garment_network_fixtures(out_dir: Path, data_dir: Path) -> None:
    reference = load_optimizer(Optimizer)
    for layer in [
        *reference.input_encoder,
        *reference.blocks,
        reference.output_norm,
        *reference.direction_head,
    ]:
        layer.set_dtype(mx.float16)
    reference.blocks[0].neighbor_sum = neighbor_sum
    optimized = GarmentOptimizer()
    optimized.update(reference.parameters())

    # 1. Partial-tile sizes: 131 and 8,193 vertices (exact test_garment_network.py setup)
    for count in (131, 8193):
        rng = np.random.default_rng(count)
        degree = rng.integers(1, 13, size=(count, 1), dtype=np.int32)
        indices = rng.integers(0, count, size=(count, 12), dtype=np.int32)
        indices[np.arange(12) >= degree] = count
        graph = (mx.array(indices), mx.array(degree))
        pins = mx.zeros((count,), dtype=mx.bool_)
        grad = mx.array(rng.normal(size=(count, 3)).astype(np.float32))
        _, _, log_scale = initial_history(grad)
        history = (grad * 0.9, grad * 1e-5, log_scale)
        upd, (_, _, out_ls) = optimized(grad, history, pins, graph)
        mx.eval(upd, out_ls)

        tdir = out_dir / "garment_tiles" / str(count)
        _save_npy(tdir / "gradient.npy", np.asarray(grad, dtype="<f4"))
        _save_npy(tdir / "prev_grad.npy", np.asarray(history[0], dtype="<f4"))
        _save_npy(tdir / "prev_update.npy", np.asarray(history[1], dtype="<f4"))
        _save_npy(tdir / "log_scale.npy", np.asarray(history[2], dtype="<f4"))
        _save_npy(tdir / "indices.npy", indices.astype("<i4"))
        _save_npy(tdir / "degree.npy", degree.astype("<i4"))
        _save_npy(tdir / "expected_update.npy", np.asarray(upd, dtype="<f4"))
        _save_npy(tdir / "expected_log_scale.npy", np.asarray(out_ls, dtype="<f4"))

    # 2. Five real step-1 garment-network inputs from the two-layers scene
    scene = load_sequence(data_dir)
    edges, *_ = rest_geometry(scene)
    calls, _ = capture_first_step(data_dir)
    assert len(calls) == 5
    g_indices_mx, g_degree_mx = graph_neighbors(np.asarray(edges, dtype=np.int32), scene.rest.shape[0])
    g_indices = np.asarray(g_indices_mx, dtype="<i4")
    g_degree = np.asarray(g_degree_mx, dtype="<i4")

    for idx, (predict, grad, hist) in enumerate(calls):
        upd, _, out_ls = predict(grad, hist)
        mx.eval(upd, out_ls)
        idir = out_dir / "garment_step1" / f"iter_{idx}"
        _save_npy(idir / "gradient.npy", np.asarray(grad, dtype="<f4"))
        _save_npy(idir / "prev_grad.npy", np.asarray(hist[0], dtype="<f4"))
        _save_npy(idir / "prev_update.npy", np.asarray(hist[1], dtype="<f4"))
        _save_npy(idir / "log_scale.npy", np.asarray(hist[2], dtype="<f4"))
        _save_npy(idir / "indices.npy", g_indices)
        _save_npy(idir / "degree.npy", g_degree)
        _save_npy(idir / "expected_update.npy", np.asarray(upd, dtype="<f4"))
        _save_npy(idir / "expected_log_scale.npy", np.asarray(out_ls, dtype="<f4"))


def gen_body_query_fixtures(out_dir: Path) -> None:
    # Exact two-tetrahedra fixture from tests/test_body_query.py against pure Warp BodyContacts
    tetra = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int32)
    body = np.vstack([tetra, tetra + np.float32(2)])
    triangles = np.vstack([faces, faces + 4])
    points = np.array(
        [
            [0.2, 0.3, -0.04],
            [0.2, 0.3, 0.04],
            [0.5, -0.1, -0.1],
            [0.2, 0.2, 0.2],
            [0.0, 0.0, 0.0],
            [2.1, 2.2, 2.05],
            [4.0, 4.0, 4.0],
        ],
        np.float32,
    )
    scene = SimpleNamespace(rest=points, body_faces=triangles, bodies=[body])
    reference = BodyContacts(scene, None)
    queries = array(points, wp.vec3)

    for step_idx, offset in enumerate((0.0, 0.003, -0.002)):
        moved = body.copy()
        moved[1::2, 0] += offset
        hint_in = reference.hint.numpy().astype("<i4").copy()
        reference.prepare_body(queries, body, moved)
        pts_exp, mot_exp, norm_exp = [p.numpy().astype("<f4").reshape(-1, 3) for p in reference.planes]
        hint_exp = reference.hint.numpy().astype("<i8")

        sdir = out_dir / "body_query" / f"step_{step_idx}"
        _save_npy(sdir / "cloth_x.npy", points.astype("<f4"))
        _save_npy(sdir / "body_now.npy", body.astype("<f4"))
        _save_npy(sdir / "body_next.npy", moved.astype("<f4"))
        _save_npy(sdir / "body_faces.npy", triangles.astype("<i4"))
        _save_npy(sdir / "hint.npy", hint_in)
        _save_npy(sdir / "expected_points.npy", pts_exp)
        _save_npy(sdir / "expected_motion.npy", mot_exp)
        _save_npy(sdir / "expected_normals.npy", norm_exp)
        _save_npy(sdir / "expected_hint.npy", hint_exp)
        body = moved


def gen_cloth_pairs_fixture(out_dir: Path, data_dir: Path) -> None:
    scene = load_sequence(data_dir)
    edges_raw, *_ = rest_geometry(scene)
    pos = np.asarray(scene.positions, dtype="<f4")
    faces = np.asarray(scene.faces, dtype="<i4")
    edges = np.asarray(edges_raw, dtype="<i4")

    vt = MetalPairs(faces, pos, True)
    ee = MetalPairs(edges, pos, False)
    radius = QUERY_RADIUS + 2.0e-6
    vt_l, vt_r = vt.device_pairs(mx.array(pos), radius)
    ee_l, ee_r = ee.device_pairs(mx.array(pos), radius)
    mx.eval(vt_l, vt_r, ee_l, ee_r)

    cdir = out_dir / "cloth_pairs"
    _save_npy(cdir / "positions.npy", pos)
    _save_npy(cdir / "faces.npy", faces)
    _save_npy(cdir / "edges.npy", edges)
    _save_npy(cdir / "expected_vt_left.npy", np.asarray(vt_l, dtype="<i8"))
    _save_npy(cdir / "expected_vt_right.npy", np.asarray(vt_r, dtype="<i8"))
    _save_npy(cdir / "expected_ee_left.npy", np.asarray(ee_l, dtype="<i8"))
    _save_npy(cdir / "expected_ee_right.npy", np.asarray(ee_r, dtype="<i8"))


def _warp_dat_reference(x, proposed, ref, faces, edges, vt, ee):
    v = array(x, wp.vec3)
    y = array(proposed, wp.vec3)
    f, e = array(faces, int), array(edges, int)
    fractions, dx, refresh = empty(len(x), float), empty(len(x), wp.vec3), empty(1, int)
    vb, fb, eb = [empty((size, 2), wp.vec3) for size in (len(x), len(faces), len(edges))]
    launch(truncate._init_projection, len(x), [y, v, dx, vb, fractions, refresh])
    launch(truncate._build_prim_bounds, max(len(faces), len(edges)), [v, dx, f, e, fb, eb])
    if len(vt[0]):
        launch(
            truncate._vt_truncate,
            len(vt[0]),
            [v, dx, vb, fb, f, *(array(a, int) for a in vt), empty(0, int), len(vt[0]), GAMMA, fractions],
        )
    if len(ee[0]):
        launch(
            truncate._ee_truncate,
            len(ee[0]),
            [v, dx, eb, e, *(array(a, int) for a in ee), empty(0, int), len(ee[0]), GAMMA, fractions],
        )
    radius = QUERY_RADIUS * GAMMA / 2
    launch(
        truncate._apply_truncation,
        len(x),
        [array(ref, wp.vec3), v, dx, fractions, radius, y, radius * (1 - 1e-6), -1, refresh],
    )
    return fractions.numpy().astype("<f4"), y.numpy().astype("<f4"), int(bool(refresh.numpy()[0]))


def gen_resident_dat_fixtures(out_dir: Path) -> None:
    cases = []
    for kind in ("vertex-face", "crossing-edges", "parallel-edges", "degenerate-triangle", "point-edge"):
        for gap in (0.002, 0.0001, 1.3e-6):
            is_vt = kind in ("vertex-face", "degenerate-triangle")
            x = np.array(
                [[0, gap, 0], [-0.01, 0, -0.01], [0.01, 0, -0.01], [0, 0, 0.01]]
                if is_vt
                else [[-0.01, gap, 0], [0.01, gap, 0], [0, 0, -0.01], [0, 0, 0.01]],
                dtype=np.float32,
            )
            if kind == "parallel-edges":
                x[2:] = [[-0.01, 0, 0], [0.01, 0, 0]]
            if kind == "degenerate-triangle":
                x[1:] = [[-0.01, 0, 0], [0, 0, 0], [0.01, 0, 0]]
            if kind == "point-edge":
                x[:2] = [0, gap, 0]
            x += np.array([1.25, 0.12, -0.125], dtype=np.float32)
            y = x.copy()
            y[: 1 if is_vt else 2, 1] -= 2 * gap
            faces = np.array([[1, 2, 3]], dtype=np.int32)
            edges = np.array([[0, 1], [2, 3]], dtype=np.int32)
            vt = ([0], [0]) if is_vt else ([], [])
            ee = ([], []) if is_vt else ([0], [1])
            cases.append((f"{kind}_gap_{gap}", x, y, x.copy(), faces, edges, vt, ee))

    # Case 16: trust budget without contact pairs
    base = np.zeros((4, 3), dtype=np.float32)
    x = base.copy()
    x[0, 0] = 0.0029
    y = x.copy()
    y[0, 0] = 0.007
    y[1, 0] = -0.001
    cases.append((
        "budget_without_pairs",
        x, y, base,
        np.array([[1, 2, 3]], dtype=np.int32),
        np.array([[0, 1], [2, 3]], dtype=np.int32),
        ([], []),
        ([], []),
    ))

    manifest = []
    for name, x, y, ref, faces, edges, vt, ee in cases:
        fracs, pos, rf = _warp_dat_reference(x, y, ref, faces, edges, vt, ee)
        cdir = out_dir / "resident_dat" / name
        _save_npy(cdir / "x.npy", x.astype("<f4"))
        _save_npy(cdir / "y.npy", y.astype("<f4"))
        _save_npy(cdir / "ref.npy", ref.astype("<f4"))
        _save_npy(cdir / "faces.npy", faces.astype("<i4"))
        _save_npy(cdir / "edges.npy", edges.astype("<i4"))
        _save_npy(cdir / "vt_a.npy", np.asarray(vt[0], dtype="<i4"))
        _save_npy(cdir / "vt_b.npy", np.asarray(vt[1], dtype="<i4"))
        _save_npy(cdir / "ee_a.npy", np.asarray(ee[0], dtype="<i4"))
        _save_npy(cdir / "ee_b.npy", np.asarray(ee[1], dtype="<i4"))
        _save_npy(cdir / "expected_fractions.npy", fracs)
        _save_npy(cdir / "expected_positions.npy", pos)
        _save_npy(cdir / "expected_refresh.npy", np.asarray([rf], dtype="<i8"))
        manifest.append(name)

    (out_dir / "resident_dat" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


MARKER_FILE = ".nedo_blood_parity_fixtures"


def gen_two_layers_30step_fixture(out_dir: Path, data_dir: Path) -> None:
    rdir = out_dir / "two_layers_30step"
    run_two_layers(data_dir, rdir, iterations=5, steps=30)


def _replace_staged_dir(staged: Path, target: Path) -> None:
    """Safely replace `target` with `staged`, refusing to delete unverified non-empty dirs."""
    target = target.resolve()
    if target.exists():
        if not target.is_dir():
            raise RuntimeError(f"Refusing to overwrite non-directory path: {target}")
        is_empty = not any(target.iterdir())
        has_marker = (target / MARKER_FILE).is_file()
        if not is_empty and not has_marker:
            raise RuntimeError(
                f"Refusing to overwrite existing non-empty directory without {MARKER_FILE}: {target}"
            )
        backup = target.with_name(f".{target.name}.old_{staged.name}")
        target.rename(backup)
        try:
            staged.rename(target)
        except Exception:
            if not target.exists() and backup.exists():
                backup.rename(target)
            raise
        shutil.rmtree(backup)
    else:
        staged.rename(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "outputs" / "nedo-examples" / "two-layers",
        help="Path to verified two-layers scene directory",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "outputs" / "blood-parity-fixtures",
        help="Output directory for generated parity fixtures",
    )
    args = parser.parse_args()
    target = args.out.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not target.is_dir():
            raise SystemExit(f"Refusing to overwrite non-directory path: {target}")
        if any(target.iterdir()) and not (target / MARKER_FILE).is_file():
            raise SystemExit(
                f"Refusing to overwrite non-empty directory without {MARKER_FILE}: {target}"
            )

    with tempfile.TemporaryDirectory(prefix=".nedo_blood_parity_stage_", dir=target.parent) as stage_root:
        staged = Path(stage_root) / "fixtures"
        staged.mkdir()
        print("[1/7] Generating checkpoint 24-tensor SHA-256 fixture...", flush=True)
        gen_checkpoint_fixture(staged)
        print("[2/7] Generating hanging-cloth fixtures (30 step-1, 2x16 recurrent, 30-step rollout)...", flush=True)
        gen_hanging_fixtures(staged)
        print("[3/7] Generating garment FP16 fixtures (131 & 8,193 partial tiles + 5 real step-1)...", flush=True)
        gen_garment_network_fixtures(staged, args.data)
        print("[4/7] Generating independent Warp moving-body query fixtures...", flush=True)
        gen_body_query_fixtures(staged)
        print("[5/7] Generating real-scene initial VT/EE cloth-pairs fixture...", flush=True)
        gen_cloth_pairs_fixture(staged, args.data)
        print("[6/7] Generating 15-case + budget resident_dat Warp reference fixtures...", flush=True)
        gen_resident_dat_fixtures(staged)
        print("[7/7] Generating 30-step two-layers Python MetalSolver reference rollout...", flush=True)
        gen_two_layers_30step_fixture(staged, args.data)
        (staged / MARKER_FILE).write_text("generated by blood/scripts/generate_parity_fixtures.py\n")
        _replace_staged_dir(staged, target)
    print(f"Done. Fixtures written to {target}")


if __name__ == "__main__":
    main()
