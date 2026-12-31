//! Comprehensive native Rust + Metal test suite for NeDO-Metal.

use std::path::PathBuf;

use tempfile::TempDir;

use nedo_metal_rs::body_bvh::{MovingBodyBvh, contact_plane};
use nedo_metal_rs::gpu::GpuDevice;
use nedo_metal_rs::hanging_cloth::{
    GpuElastic, HANGING_BULK, HANGING_MU, HANGING_SLOPE, bending_energy, eval_hinge_angles_gpu,
    simulate_hanging_cloth, stretching_energy, validate_hanging_rollout,
};
use nedo_metal_rs::network::{Fp32Network, GarmentNetwork, GpuGraph, GpuHistory};
use nedo_metal_rs::npy::{StreamingNpyWriter, read_npy, write_npy};
use nedo_metal_rs::render::{render_hanging_cloth, render_two_layers};
use nedo_metal_rs::scene::{compute_rest_geometry, hanging_cloth, load_two_layers_sequence};
use nedo_metal_rs::two_layers::{
    DeviceForces, GAMMA, MetalPairs, QUERY_RADIUS, ResidentDat, eval_contact_boxes_overlap_gpu,
    run_two_layers,
};
use nedo_metal_rs::weights::{CheckpointWeights, EXPECTED_TENSORS, default_checkpoint_path};

fn lcg_next(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    bits * 2.0 - 1.0
}

#[test]
fn test_all_metal_shaders_compile_safe_math() {
    let mut gpu = GpuDevice::new().expect("Metal device required");
    gpu.compile_all_bundled_shaders().unwrap();
}

#[test]
fn test_checkpoint_loads_all_24_tensors() {
    let path = default_checkpoint_path().expect("checkpoint path");
    let weights = CheckpointWeights::load(&path).expect("load safetensors");
    assert_eq!(weights.tensors.len(), 24);
    for &(name, shape) in EXPECTED_TENSORS {
        let (actual_shape, vals) = &weights.tensors[name];
        assert_eq!(actual_shape.as_slice(), shape, "shape mismatch for {name}");
        assert_eq!(vals.len(), shape.iter().product::<usize>());
        assert!(vals.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn test_analytical_stretch_and_bend_gradients_vs_finite_differences() {
    let mut gpu = GpuDevice::new().unwrap();
    let scene = hanging_cloth(3).unwrap();
    let mut rng = 128u64;
    let mut x = scene.rest.clone();
    for v in &mut x {
        *v += 0.1 * lcg_next(&mut rng);
    }

    let mut elastic = GpuElastic::new(
        &mut gpu,
        scene.n_vertices,
        &scene.faces,
        &scene.geom.hinges,
        &scene.geom.dm_inv,
        &scene.geom.area,
        &scene.geom.bend_weights,
        &scene.geom.elastic_offsets,
        &scene.geom.elastic_corners,
        HANGING_MU,
        HANGING_BULK,
        HANGING_SLOPE,
    )
    .unwrap();

    let x_buf = gpu.buffer_from_slice(&x).unwrap();
    let zero_buf = gpu.alloc_zeroed::<f32>(x.len()).unwrap();
    let mut grad_buf = gpu.alloc_zeroed::<f32>(x.len()).unwrap();

    // Mode 1: Stretching only
    elastic.evaluate_sync(&gpu, &x_buf, &zero_buf, &mut grad_buf, 1).unwrap();
    let actual_stretch = grad_buf.read_vec();
    let eps = 0.001_f32;
    let mut max_stretch_err = 0.0_f64;
    for i in 0..x.len() {
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[i] += eps;
        xm[i] -= eps;
        let num = (stretching_energy(&xp, &scene, HANGING_MU, HANGING_BULK)
            - stretching_energy(&xm, &scene, HANGING_MU, HANGING_BULK))
            / (2.0 * eps as f64);
        let diff = (actual_stretch[i] as f64 - num).abs();
        max_stretch_err = max_stretch_err.max(diff);
        let tol = 8.0e-4 + 3.0e-3 * num.abs();
        assert!(
            diff <= tol,
            "Stretch grad mismatch at {i}: actual={} num={} diff={diff} tol={tol}",
            actual_stretch[i],
            num
        );
    }

    // Mode 2: Bending only
    elastic.evaluate_sync(&gpu, &x_buf, &zero_buf, &mut grad_buf, 2).unwrap();
    let actual_bend = grad_buf.read_vec();
    let mut max_bend_err = 0.0_f64;
    for i in 0..x.len() {
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[i] += eps;
        xm[i] -= eps;
        let num = (bending_energy(&xp, &scene) - bending_energy(&xm, &scene)) / (2.0 * eps as f64);
        let diff = (actual_bend[i] as f64 - num).abs();
        max_bend_err = max_bend_err.max(diff);
        let tol = 2.0e-6 + 3.0e-3 * num.abs();
        assert!(
            diff <= tol,
            "Bend grad mismatch at {i}: actual={} num={} diff={diff} tol={tol}",
            actual_bend[i],
            num
        );
    }
    println!("FD verified: stretch max_err={max_stretch_err:.3e}, bend max_err={max_bend_err:.3e}");
}

#[test]
fn test_device_hinge_angles_at_float_rounding_boundaries() {
    let mut gpu = GpuDevice::new().unwrap();

    let base: &[[f32; 2]] = &[
        [0.6375910043716431_f64 as f32, 0.6818650364875793_f64 as f32],
        [0.06539547443389893_f64 as f32, 0.19691675901412964_f64 as f32],
        [0.288526713848114_f64 as f32, 0.8513840436935425_f64 as f32],
        [0.3009945750236511_f64 as f32, 0.9015608429908752_f64 as f32],
        [0.0, 1.0],
        [-0.0, 1.0],
        [1.0, 1.0],
        [2.0_f32.powi(-22), -1.0],
    ];
    let mut pairs = Vec::new();
    for swap in [false, true] {
        for &(sy, sx) in &[(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            for &[a, b] in base {
                let (y, x) = if swap { (b * sy, a * sx) } else { (a * sy, b * sx) };
                pairs.push(y);
                pairs.push(x);
            }
        }
    }
    let count = pairs.len() / 2;
    let actual = eval_hinge_angles_gpu(&mut gpu, &pairs).unwrap();
    for i in 0..count {
        let y = pairs[2 * i];
        let x = pairs[2 * i + 1];
        let expected = y.atan2(x);
        assert_eq!(
            actual[i].to_bits(),
            expected.to_bits(),
            "hinge_angle({y:?}, {x:?}) mismatch: actual={:?} ({:#x}) expected={:?} ({:#x})",
            actual[i],
            actual[i].to_bits(),
            expected,
            expected.to_bits()
        );
    }
}

#[test]
fn test_hanging_cloth_fully_pinned_and_full_300_step_rollout() {
    let mut gpu = GpuDevice::new().unwrap();
    let weights = CheckpointWeights::load(&default_checkpoint_path().unwrap()).unwrap();

    // 1. Fully pinned 3x3 mesh stays identically at rest for 300 steps.
    let mut pinned_scene = hanging_cloth(3).unwrap();
    pinned_scene.pinned.fill(1);
    let (pinned_frames, _) =
        simulate_hanging_cloth(&mut gpu, &pinned_scene, &weights, 300, 30).unwrap();
    assert_eq!(pinned_frames.len(), 301);
    for frame in &pinned_frames {
        assert_eq!(frame, &pinned_scene.rest);
    }

    // 2. Total mass check on 5x5 sheet.
    let small = hanging_cloth(5).unwrap();
    let total_mass: f32 = small.geom.mass.iter().sum();
    assert!((total_mass - 0.2).abs() < 1e-6);

    // 3. Full 300-step 17x17 hanging cloth rollout (matches Python's lowest -0.854 m, final -0.287 m).
    let full = hanging_cloth(17).unwrap();
    let (frames, elapsed) = simulate_hanging_cloth(&mut gpu, &full, &weights, 300, 30).unwrap();
    let (drift, final_y, lowest_y) = validate_hanging_rollout(&frames, &full).unwrap();
    assert_eq!(drift, 0.0);
    assert!(
        (lowest_y - (-0.854)).abs() < 0.02,
        "unexpected lowest CoM y={lowest_y}"
    );
    assert!(
        (final_y - (-0.287)).abs() < 0.02,
        "unexpected final CoM y={final_y}"
    );
    println!(
        "300-step hanging cloth OK in {elapsed:.3}s: drift={drift}, lowest_y={lowest_y:.4} m, final_y={final_y:.4} m"
    );

    // Also smoke-test MP4 rendering on the generated frames.
    let tmp_mp4 = std::env::temp_dir().join("nedo_rs_test_hanging_cloth.mp4");
    render_hanging_cloth(&frames, &full.faces, &full.pinned, &tmp_mp4).unwrap();
    let meta = std::fs::metadata(&tmp_mp4).unwrap();
    assert!(meta.len() > 10_000, "rendered MP4 unexpectedly small: {} bytes", meta.len());
    let _ = std::fs::remove_file(&tmp_mp4);
}

#[test]
fn test_vt_and_ee_contact_search_ordering_exclusions_and_capacity_growth() {
    let mut gpu = GpuDevice::new().unwrap();

    // 1. VT capacity growth: 40 distinct faces close to vertex 0 exceed initial 32 slots.
    let tri = [
        -0.01_f32, 0.0, -0.01,
        0.02, 0.0, -0.01,
        -0.01, 0.0, 0.02,
    ];
    let mut vertices = vec![0.0_f32, 0.003, 0.0];
    for _ in 0..40 {
        vertices.extend_from_slice(&tri);
    }
    let faces: Vec<i32> = (1..=120).collect();
    let mut vt = MetalPairs::new(&mut gpu, &faces, 3, &vertices, true).unwrap();
    assert_eq!(vt.cap, 32);
    let x_buf = gpu.buffer_from_slice(&vertices).unwrap();
    let n_pairs = vt.update(&gpu, &x_buf, 0.008).unwrap();
    assert!(vt.cap >= 64, "expected cap to grow >= 64, got {}", vt.cap);
    assert!(n_pairs >= 40);

    let left = &vt.left.as_slice()[..n_pairs];
    let right = &vt.right.as_slice()[..n_pairs];
    let dst_for_v0: Vec<i32> = left
        .iter()
        .zip(right.iter())
        .filter(|&(&l, _)| l == 0)
        .map(|(_, &r)| r)
        .collect();
    let mut expected_order = vt.order.read_vec();
    expected_order.reverse();
    assert_eq!(dst_for_v0, expected_order, "VT reverse Morton order mismatch");

    // Verify no incident vertex-triangle pair was emitted.
    for (&v, &f) in left.iter().zip(right.iter()) {
        let fu = f as usize;
        assert!(
            faces[3 * fu] != v && faces[3 * fu + 1] != v && faces[3 * fu + 2] != v,
            "incident VT pair emitted: v={v}, f={f}"
        );
    }

    // 2. EE non-incident deduplication.
    let x_ee: Vec<f32> = vec![
        -0.1, 0.0, 0.0,
        0.1, 0.0, 0.0,
        0.0, 0.001, -0.1,
        0.0, 0.001, 0.1,
        0.1, 0.0, 0.1,
    ];
    let edges: Vec<i32> = vec![0, 1, 2, 3, 1, 4];
    let mut ee = MetalPairs::new(&mut gpu, &edges, 2, &x_ee, false).unwrap();
    let x_ee_buf = gpu.buffer_from_slice(&x_ee).unwrap();
    let n_ee = ee.update(&gpu, &x_ee_buf, 0.008).unwrap();
    assert_eq!(n_ee, 1);
    assert_eq!(ee.left.as_slice()[0], 0);
    assert_eq!(ee.right.as_slice()[0], 1);
}

#[test]
fn test_moving_body_signed_query_and_f64_fallback_after_refit() {
    let mut gpu = GpuDevice::new().unwrap();
    let tetra: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let faces_base: [[i32; 3]; 4] = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];

    let mut body = Vec::new();
    for v in &tetra {
        body.extend_from_slice(v);
    }
    for v in &tetra {
        body.extend_from_slice(&[v[0] + 2.0, v[1] + 2.0, v[2] + 2.0]);
    }
    let mut triangles = Vec::new();
    for f in &faces_base {
        triangles.extend_from_slice(f);
    }
    for f in &faces_base {
        triangles.extend_from_slice(&[f[0] + 4, f[1] + 4, f[2] + 4]);
    }

    let points: Vec<f32> = vec![
        0.2, 0.3, -0.04,
        0.2, 0.3, 0.04,
        0.5, -0.1, -0.1,
        0.2, 0.2, 0.2,
        0.0, 0.0, 0.0, // vertex hit -> triggers ambiguous ray / f64 fallback!
        2.1, 2.2, 2.05,
        4.0, 4.0, 4.0,
    ];
    let n_pts = points.len() / 3;

    let mut bvh = MovingBodyBvh::new(&mut gpu, &body, &triangles, &points).unwrap();
    let pts_buf = gpu.buffer_from_slice(&points).unwrap();

    for offset in [0.0_f32, 0.003, -0.002] {
        let mut moved = body.clone();
        for v in (1..8).step_by(2) {
            moved[3 * v] += offset;
        }
        bvh.prepare_body(&gpu, &pts_buf, &body, &moved).unwrap();
        let raw = bvh.last_results();
        assert!(
            (0..n_pts).any(|i| raw[4 * i] >= 0.0),
            "expected at least one certain Metal hit"
        );
        assert!(
            (0..n_pts).any(|i| raw[4 * i] < 0.0),
            "expected at least one uncertain hit exercising f64 fallback"
        );
        // Point 0 is outside (+1), point 1 is inside (-1).
        assert_eq!(raw[3], 1.0);
        assert_eq!(raw[4 + 3], -1.0);

        // Compare every assembled plane against direct CPU f64 reference query.
        let pts_out = bvh.points_buf.as_slice();
        let mot_out = bvh.motion_buf.as_slice();
        let nrm_out = bvh.normals_buf.as_slice();
        for i in 0..n_pts {
            let p = [points[3 * i], points[3 * i + 1], points[3 * i + 2]];
            let (f, u, v, sign) = bvh.query_cpu_reference(p, &moved, 1.0e8).unwrap();
            let (ep, em, ef, en) = contact_plane(p, &body, &moved, &triangles, f, u, v, sign);
            assert_eq!(bvh.hints()[i], ef);
            for c in 0..3 {
                assert!((pts_out[3 * i + c] - ep[c]).abs() <= 1e-6);
                assert!((mot_out[3 * i + c] - em[c]).abs() <= 1e-6);
                assert!((nrm_out[3 * i + c] - en[c]).abs() <= 1e-6);
            }
        }
        body = moved;
    }
}

#[test]
fn test_resident_dat_preserves_layer_order_and_trust_budget() {
    let mut gpu = GpuDevice::new().unwrap();

    // Two sheets stacked 1 mm apart; top sheet proposed to cross through bottom sheet.
    let corners: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.0, 0.0, 0.1],
        [0.1, 0.0, 0.1],
    ];
    let mut rest = Vec::new();
    for c in &corners {
        rest.extend_from_slice(c);
    }
    for c in &corners {
        rest.extend_from_slice(&[c[0], c[1] + 0.001, c[2]]);
    }
    let faces = vec![0i32, 2, 1, 1, 2, 3, 4, 6, 5, 5, 6, 7];
    let geom = compute_rest_geometry(&rest, &faces, 0.25, 0.0005, true, false).unwrap();
    let edges_flat: Vec<i32> = geom.edges.iter().flat_map(|e| e.iter().copied()).collect();

    let mut vt = MetalPairs::new(&mut gpu, &faces, 3, &rest, true).unwrap();
    let mut ee = MetalPairs::new(&mut gpu, &edges_flat, 2, &rest, false).unwrap();
    let rest_buf = gpu.buffer_from_slice(&rest).unwrap();
    let (nvt, nee) = MetalPairs::update_pair(&gpu, &mut vt, &mut ee, &rest_buf, QUERY_RADIUS + 2e-6).unwrap();
    assert!(nvt > 0 && nee > 0);

    let mut target = rest.clone();
    for v in 4..8 {
        target[3 * v + 1] -= 0.002;
    }
    let target_buf = gpu.buffer_from_slice(&target).unwrap();
    let mut out_buf = gpu.alloc_zeroed::<f32>(rest.len()).unwrap();
    let mut dat = ResidentDat::new(&mut gpu, 8, 4, geom.edges.len()).unwrap();
    dat.project_sync(
        &gpu,
        &rest_buf,
        &target_buf,
        &rest_buf,
        &vt.ids,
        &ee.ids,
        &vt.left,
        &vt.right,
        nvt,
        &ee.left,
        &ee.right,
        nee,
        &mut out_buf,
        GAMMA * QUERY_RADIUS * 0.5,
        GAMMA,
    )
    .unwrap();
    let actual = out_buf.as_slice();
    let top_min_y = (4..8).map(|v| actual[3 * v + 1]).fold(f32::INFINITY, f32::min);
    let bot_max_y = (0..4).map(|v| actual[3 * v + 1]).fold(f32::NEG_INFINITY, f32::max);
    let top_mean_y: f32 = (4..8).map(|v| actual[3 * v + 1]).sum::<f32>() / 4.0;
    assert!(top_min_y > bot_max_y, "layer order violated: top_min={top_min_y} bot_max={bot_max_y}");
    assert!(top_mean_y < 0.001, "expected top sheet to advance toward bottom");

    // Trust-region budget without pairs (matches tests/test_resident_dat.py::test_budget_without_pairs).
    let base = vec![0.0_f32; 12];
    let mut x = base.clone();
    x[0] = 0.0029;
    let mut y = x.clone();
    y[0] = 0.007;
    y[3] = -0.001;
    let f = vec![1i32, 2, 3];
    let e = vec![0i32, 1, 2, 3];
    let mut dat2 = ResidentDat::new(&mut gpu, 4, 1, 2).unwrap();
    let ref_b = gpu.buffer_from_slice(&base).unwrap();
    let x_b = gpu.buffer_from_slice(&x).unwrap();
    let y_b = gpu.buffer_from_slice(&y).unwrap();
    let f_b = gpu.buffer_from_slice(&f).unwrap();
    let e_b = gpu.buffer_from_slice(&e).unwrap();
    let empty_i = gpu.alloc_zeroed::<i32>(1).unwrap();
    let mut out2 = gpu.alloc_zeroed::<f32>(12).unwrap();
    let radius = GAMMA * QUERY_RADIUS * 0.5;
    dat2.project_sync(
        &gpu, &x_b, &y_b, &ref_b, &f_b, &e_b, &empty_i, &empty_i, 0, &empty_i, &empty_i, 0,
        &mut out2, radius, GAMMA,
    )
    .unwrap();
    let res = out2.as_slice();
    assert!((res[0] - radius).abs() < 1e-6, "vertex 0 should clamp to trust radius");
    assert!((res[3] - (-0.001)).abs() < 1e-7, "vertex 1 within budget");
    assert!(dat2.needs_refresh(), "clamped vertex must trigger refresh");
}

#[test]
fn test_force_culling_guard_and_npy_roundtrip() {
    let mut gpu = GpuDevice::new().unwrap();
    let keep = eval_contact_boxes_overlap_gpu(&mut gpu, &[0.0_f32, 128.0_f32]).unwrap();
    assert_eq!(keep, vec![0u8, 1u8]);

    // NPY write/read roundtrip & StreamingNpyWriter preallocation check
    let tmp_dir = TempDir::new().unwrap();
    let tmp = tmp_dir.path().join("roundtrip.npy");
    let data = vec![1.0_f32, -2.5, 3.25, 4.0, 5.0, 6.0];
    write_npy(&tmp, "<f4", &[2, 3], &data).unwrap();
    let (shape, back) = read_npy(&tmp).unwrap().into_f32().unwrap();
    assert_eq!(shape, vec![2, 3]);
    assert_eq!(back, data);

    // Preallocated StreamingNpyWriter remains loadable even after writing only 1 of 3 frames!
    let prealloc_path = tmp_dir.path().join("prealloc.npy");
    {
        let mut w = StreamingNpyWriter::create(&prealloc_path, "<f4", &[3, 2, 3]).unwrap();
        w.write_frame(&data).unwrap();
        w.flush().unwrap();
    }
    let (pshape, pvals) = read_npy(&prealloc_path).unwrap().into_f32().unwrap();
    assert_eq!(pshape, vec![3, 2, 3]);
    assert_eq!(&pvals[..6], data.as_slice());
    assert!(pvals[6..].iter().all(|&v| v == 0.0));
}

#[test]
fn test_gpu_graph_and_network_input_validation_rejects_bad_inputs() {
    let mut gpu = GpuDevice::new().unwrap();
    let weights = CheckpointWeights::load(&default_checkpoint_path().unwrap()).unwrap();

    // Out-of-bounds neighbor index (e.g. 1_000_000_000) must be rejected.
    assert!(GpuGraph::from_raw(&gpu, &[0, 1_000_000_000, 1, 2], &[2, 1], 2, 2).is_err());
    // Negative neighbor index must be rejected.
    assert!(GpuGraph::from_raw(&gpu, &[-1, 2, 1, 2], &[1, 1], 2, 2).is_err());
    // Degree 0 or > max_deg must be rejected.
    assert!(GpuGraph::from_raw(&gpu, &[2, 2, 1, 2], &[0, 1], 2, 2).is_err());
    assert!(GpuGraph::from_raw(&gpu, &[0, 1, 1, 0], &[3, 1], 2, 2).is_err());
    // Invalid padding slot (not equal to n_vertices sentinel) must be rejected.
    assert!(GpuGraph::from_raw(&gpu, &[0, 0, 1, 2], &[1, 1], 2, 2).is_err());
    // Valid graph succeeds.
    let graph = GpuGraph::from_raw(&gpu, &[0, 2, 1, 2], &[1, 1], 2, 2).unwrap();

    // Undersized output buffers must be rejected by Fp32Network & GarmentNetwork.
    let mut net32 = Fp32Network::new(&mut gpu, &weights, 2).unwrap();
    let mut net16 = GarmentNetwork::new(&mut gpu, &weights, 2).unwrap();
    let hist = GpuHistory::initial(&gpu, 2).unwrap();
    let grad = gpu.alloc_zeroed::<f32>(6).unwrap();
    let pinned = gpu.alloc_zeroed::<u8>(2).unwrap();
    let mut bad_u = gpu.alloc_zeroed::<f32>(3).unwrap(); // too small (needs 6)
    let mut good_u = gpu.alloc_zeroed::<f32>(6).unwrap();
    let mut raw = gpu.alloc_zeroed::<f32>(6).unwrap();
    let mut ls = gpu.alloc_zeroed::<f32>(3).unwrap();
    let mut bad_ls = gpu.alloc_zeroed::<f32>(2).unwrap(); // too small (needs 3)

    assert!(net32
        .forward_sync(
            &gpu, &grad, &hist.prev_grad, &hist.prev_update, &hist.log_scale,
            &pinned, &graph, &mut bad_u, &mut raw, &mut ls,
        )
        .is_err());
    assert!(net16
        .forward_sync(
            &gpu, &grad, &hist.prev_grad, &hist.prev_update, &hist.log_scale,
            &pinned, &graph, &mut good_u, &mut raw, &mut bad_ls,
        )
        .is_err());
}

#[test]
fn test_garment_network_partial_tiles_finite_and_consistent() {
    let mut gpu = GpuDevice::new().unwrap();
    let weights = CheckpointWeights::load(&default_checkpoint_path().unwrap()).unwrap();

    for count in [131usize, 8193usize] {
        let mut rng = count as u64;
        let max_deg = 12usize;
        let mut degree = vec![0i32; count];
        let mut indices = vec![count as i32; count * max_deg];
        for v in 0..count {
            let d = (1 + ((rng.wrapping_mul(6364136223846793005) >> 58) as usize % 12)) as i32;
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            degree[v] = d;
            for k in 0..(d as usize) {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                indices[v * max_deg + k] = ((rng >> 32) as usize % count) as i32;
            }
        }
        let mut grad = vec![0.0_f32; count * 3];
        for g in &mut grad {
            *g = lcg_next(&mut rng);
        }
        let prev_grad: Vec<f32> = grad.iter().map(|&g| g * 0.9).collect();
        let prev_upd: Vec<f32> = grad.iter().map(|&g| g * 1e-5).collect();

        let graph = GpuGraph::from_raw(&gpu, &indices, &degree, count, max_deg).unwrap();
        let pinned = gpu.alloc_zeroed::<u8>(count).unwrap();
        let hist = GpuHistory::initial(&gpu, count).unwrap();
        let grad_b = gpu.buffer_from_slice(&grad).unwrap();
        let pg_b = gpu.buffer_from_slice(&prev_grad).unwrap();
        let pu_b = gpu.buffer_from_slice(&prev_upd).unwrap();

        let mut net_f16 = GarmentNetwork::new(&mut gpu, &weights, count).unwrap();
        let mut net_f32 = Fp32Network::new(&mut gpu, &weights, count).unwrap();

        let mut u16 = gpu.alloc_zeroed::<f32>(count * 3).unwrap();
        let mut r16 = gpu.alloc_zeroed::<f32>(count * 3).unwrap();
        let mut ls16 = gpu.alloc_zeroed::<f32>(3).unwrap();
        net_f16
            .forward_sync(&gpu, &grad_b, &pg_b, &pu_b, &hist.log_scale, &pinned, &graph, &mut u16, &mut r16, &mut ls16)
            .unwrap();

        let mut u32_b = gpu.alloc_zeroed::<f32>(count * 3).unwrap();
        let mut r32_b = gpu.alloc_zeroed::<f32>(count * 3).unwrap();
        let mut ls32_b = gpu.alloc_zeroed::<f32>(3).unwrap();
        net_f32
            .forward_sync(&gpu, &grad_b, &pg_b, &pu_b, &hist.log_scale, &pinned, &graph, &mut u32_b, &mut r32_b, &mut ls32_b)
            .unwrap();

        assert!(u16.as_slice().iter().all(|v| v.is_finite()));
        assert!(ls16.as_slice().iter().all(|v| v.is_finite()));
        // FP16 vs FP32 network should closely agree on the same inputs.
        let max_diff = u16
            .as_slice()
            .iter()
            .zip(u32_b.as_slice().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 5e-5,
            "count={count}: FP16 vs FP32 max_diff={max_diff:.3e}"
        );
        println!("Partial tile count={count}: FP16 vs FP32 max_diff={max_diff:.3e}");
    }
}

#[test]
fn test_device_forces_18_overlapping_contacts_finite_and_ordered() {
    let mut gpu = GpuDevice::new().unwrap();
    let ncontacts = 18usize;
    let corners: [[f32; 3]; 4] = [
        [-0.02, 0.0, -0.02],
        [0.02, 0.0, -0.02],
        [-0.02, 0.0, 0.02],
        [0.02, 0.0, 0.02],
    ];
    let mut rest = Vec::new();
    for c in &corners {
        rest.extend_from_slice(&[c[0] + 0.016, c[1] + 0.0014, c[2] + 0.024]);
    }
    for layer in 0..ncontacts {
        for c in &corners {
            rest.extend_from_slice(&[c[0], c[1] + (layer as f32) * 0.00002, c[2]]);
        }
    }
    let mut faces = Vec::new();
    for i in 0..=(ncontacts as i32) {
        let base = 4 * i;
        faces.extend_from_slice(&[base, base + 2, base + 3, base + 3, base + 1, base]);
    }
    let n_verts = rest.len() / 3;
    let geom = compute_rest_geometry(&rest, &faces, 0.25, 0.0005, true, false).unwrap();
    let mut x = rest.clone();
    x[3] += 0.0004;
    x[4] += 0.0003;
    x[5] -= 0.0005;
    for v in (6..n_verts).step_by(4) {
        x[3 * v + 1] += 0.00004;
    }
    let mut inertial = x.clone();
    for v in 0..n_verts {
        inertial[3 * v] += 0.00001;
        inertial[3 * v + 1] -= 0.00001;
        inertial[3 * v + 2] += 0.00001;
    }
    let mut prev = x.clone();
    for v in 0..4 {
        prev[3 * v] -= 0.000025;
        prev[3 * v + 2] += 0.000006;
    }
    let mut points = x.clone();
    for v in 0..n_verts {
        points[3 * v + 1] = -0.002;
    }
    let mut motion = vec![0.0_f32; n_verts * 3];
    for v in 0..n_verts {
        motion[3 * v] = 0.00008;
    }
    let mut normals = vec![0.0_f32; n_verts * 3];
    for v in 0..n_verts {
        normals[3 * v + 1] = 1.0;
    }

    let vt_a = vec![0i32; ncontacts];
    let vt_b: Vec<i32> = (2..(faces.len() as i32 / 3)).step_by(2).collect();
    let e0 = geom.edges.iter().position(|&e| e == [0, 1]).unwrap() as i32;
    let e1 = geom.edges.iter().position(|&e| e == [5, 7]).unwrap() as i32;

    let mut df = DeviceForces::new(&mut gpu, n_verts, &faces, &geom).unwrap();
    df.ensure_pair_capacity(&gpu, vt_a.len() + 1).unwrap();

    let xb = gpu.buffer_from_slice(&x).unwrap();
    let ib = gpu.buffer_from_slice(&inertial).unwrap();
    let pb = gpu.buffer_from_slice(&prev).unwrap();
    let ptb = gpu.buffer_from_slice(&points).unwrap();
    let mob = gpu.buffer_from_slice(&motion).unwrap();
    let nrb = gpu.buffer_from_slice(&normals).unwrap();
    let vta_b = gpu.buffer_from_slice(&vt_a).unwrap();
    let vtb_b = gpu.buffer_from_slice(&vt_b).unwrap();
    let eea_b = gpu.buffer_from_slice(&[e0]).unwrap();
    let eeb_b = gpu.buffer_from_slice(&[e1]).unwrap();
    let mut grad_out = gpu.alloc_zeroed::<f32>(n_verts * 3).unwrap();

    df.evaluate_sync(
        &gpu,
        &xb,
        &ib,
        &pb,
        &ptb,
        &mob,
        &nrb,
        &vta_b,
        &vtb_b,
        vt_a.len(),
        &eea_b,
        &eeb_b,
        1,
        &mut grad_out,
    )
    .unwrap();

    let g = grad_out.as_slice();
    assert!(g.iter().all(|v| v.is_finite()));
    // Vertex 0 must feel substantial upward repulsion (negative energy gradient in y).
    assert!(g[1] < -0.5, "expected strong contact gradient on vertex 0, got {}", g[1]);
}

#[test]
fn test_two_layers_30_step_end_to_end_smoke_and_mp4() {
    let data_candidates = [
        PathBuf::from("../outputs/nedo-examples/two-layers"),
        PathBuf::from("outputs/nedo-examples/two-layers"),
    ];
    let Some(data_dir) = data_candidates.into_iter().find(|p| p.join("garment.npz").is_file()) else {
        if std::env::var_os("NEDO_ALLOW_MISSING_DATASET").is_some() {
            eprintln!("Skipping two-layers smoke test (NEDO_ALLOW_MISSING_DATASET set)");
            return;
        }
        panic!(
            "Two-layers dataset missing under outputs/nedo-examples/two-layers \
             (fetch it first or set NEDO_ALLOW_MISSING_DATASET=1 to skip)"
        );
    };

    let scene = load_two_layers_sequence(&data_dir).unwrap();
    let weights = CheckpointWeights::load(&default_checkpoint_path().unwrap()).unwrap();
    let mut gpu = GpuDevice::new().unwrap();

    let tmp_root = TempDir::new().unwrap();
    let rollout_dir = tmp_root.path().join("rollout");
    let mp4_path = tmp_root.path().join("smoke.mp4");

    let report =
        run_two_layers(&mut gpu, &scene, &weights, Some(&rollout_dir), 5, Some(30), false, false)
            .unwrap();
    assert_eq!(report.steps, 30);
    assert_eq!(report.vertices, 23_059);
    assert_eq!(report.triangles, 45_411);
    assert_eq!(report.body_triangles, 13_776);
    assert!(report.simulation_seconds > 0.0 && report.effective_fps > 0.0);

    // Reject reusing an existing rollout directory unless overwrite=true.
    let dup = run_two_layers(&mut gpu, &scene, &weights, Some(&rollout_dir), 5, Some(1), false, false);
    assert!(dup.is_err(), "expected run_two_layers to reject existing rollout dir");

    // Verify compatible output artifacts: positions.npy, steps.npy, progress.json, result.json.
    let (pos_shape, pos_data) = read_npy(&rollout_dir.join("positions.npy")).unwrap().into_f32().unwrap();
    let (steps_shape, steps_data) = read_npy(&rollout_dir.join("steps.npy")).unwrap().into_i64().unwrap();
    assert_eq!(pos_shape, vec![4, 23_059, 3]);
    assert_eq!(steps_shape, vec![4]);
    assert_eq!(steps_data, vec![0, 10, 20, 30]);
    assert!(pos_data.iter().all(|v| v.is_finite()));
    assert!(rollout_dir.join("progress.json").is_file());
    assert!(rollout_dir.join("result.json").is_file());

    // Render MP4 via native Rust software rasterizer -> ffmpeg.
    render_two_layers(&scene, &rollout_dir, &mp4_path).unwrap();
    let meta = std::fs::metadata(&mp4_path).unwrap();
    assert!(meta.len() > 10_000, "rendered two-layers MP4 too small: {} bytes", meta.len());

    // Overwrite mode must replace stale result.json & progress.json cleanly with new 1-step rollout.
    let stale_marker = r#"{"stale":true,"steps":9999}"#;
    std::fs::write(rollout_dir.join("result.json"), stale_marker).unwrap();
    std::fs::write(rollout_dir.join("progress.json"), stale_marker).unwrap();
    let report_ov =
        run_two_layers(&mut gpu, &scene, &weights, Some(&rollout_dir), 5, Some(1), false, true)
            .unwrap();
    assert_eq!(report_ov.steps, 1);
    let new_res = std::fs::read_to_string(rollout_dir.join("result.json")).unwrap();
    let new_prog = std::fs::read_to_string(rollout_dir.join("progress.json")).unwrap();
    assert!(!new_res.contains("9999") && new_res.contains("\"steps\": 1"));
    assert!(!new_prog.contains("9999") && new_prog.contains("\"total_steps\":1"));
}
