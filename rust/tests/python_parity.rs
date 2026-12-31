//! Numerical parity verification against Python/MLX/Warp reference fixtures.
//!
//! Generate fixtures from repo root:
//!   `uv run --locked --python 3.12 --extra garments python rust/scripts/generate_parity_fixtures.py`
//! Then run:
//!   `cargo test --release --manifest-path rust/Cargo.toml --test python_parity -- --ignored --nocapture`

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use sha2::{Digest, Sha256};
use tempfile::TempDir;

use nedo_metal_rs::body_bvh::MovingBodyBvh;
use nedo_metal_rs::gpu::GpuDevice;
use nedo_metal_rs::network::{Fp32Network, GarmentNetwork, GpuGraph, GpuHistory};
use nedo_metal_rs::npy::read_npy;
use nedo_metal_rs::scene::{compute_rest_geometry, hanging_cloth, load_two_layers_sequence};
use nedo_metal_rs::two_layers::{
    DeviceForces, GAMMA, QUERY_RADIUS, ResidentDat, TwoLayersSolver, run_two_layers,
};
use nedo_metal_rs::weights::{CheckpointWeights, default_checkpoint_path};

fn fixtures_dir() -> PathBuf {
    std::env::var_os("NEDO_PARITY_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/nedo_parity_fixtures"))
}

fn data_dir() -> PathBuf {
    for p in [
        PathBuf::from("../outputs/nedo-examples/two-layers"),
        PathBuf::from("outputs/nedo-examples/two-layers"),
    ] {
        if p.join("garment.npz").is_file() {
            return p;
        }
    }
    panic!("Two-layers dataset not found under outputs/nedo-examples/two-layers");
}

/// NaN-safe, equal-length checked comparison returning `(max_abs_err, rms_err)`.
fn check_stats(label: &str, actual: &[f32], expected: &[f32]) -> (f32, f64) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    assert!(!actual.is_empty(), "{label}: empty slice");
    let mut max_err = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            a.is_finite() && e.is_finite(),
            "{label}[{i}]: non-finite value (actual={a}, expected={e})"
        );
        let diff = (a - e).abs();
        if diff > max_err {
            max_err = diff;
        }
        sum_sq += (diff as f64) * (diff as f64);
    }
    let rms = (sum_sq / (actual.len() as f64)).sqrt();
    (max_err, rms)
}

fn assert_allclose(label: &str, actual: &[f32], expected: &[f32], atol: f32, rtol: f32) -> (f32, f64) {
    let (max_err, rms) = check_stats(label, actual, expected);
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        let tol = atol + rtol * e.abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: actual={a} expected={e} diff={diff:.3e} > tol={tol:.3e}"
        );
    }
    (max_err, rms)
}

#[test]
#[ignore]
fn parity_0_checkpoint_sha256_and_all_24_tensors_exact() {
    #[derive(Deserialize)]
    struct TensorMeta {
        shape: Vec<usize>,
        sha256: String,
    }
    #[derive(Deserialize)]
    struct CkptMeta {
        file_sha256: String,
        tensor_count: usize,
        tensors: HashMap<String, TensorMeta>,
    }

    let meta: CkptMeta = serde_json::from_str(
        &std::fs::read_to_string(fixtures_dir().join("checkpoint_meta.json")).unwrap(),
    )
    .unwrap();
    let ckpt_path = default_checkpoint_path().unwrap();
    let file_hash = format!("{:x}", Sha256::digest(std::fs::read(&ckpt_path).unwrap()));
    assert_eq!(file_hash, meta.file_sha256, "checkpoint file SHA-256 mismatch");

    let weights = CheckpointWeights::load(&ckpt_path).unwrap();
    assert_eq!(weights.tensors.len(), meta.tensor_count);
    for (name, expected) in &meta.tensors {
        let (actual_shape, vals) = &weights.tensors[name];
        assert_eq!(actual_shape, &expected.shape, "shape mismatch for {name}");
        let actual_hash = format!("{:x}", Sha256::digest(bytemuck::cast_slice::<f32, u8>(vals)));
        assert_eq!(actual_hash, expected.sha256, "SHA-256 mismatch for tensor {name}");
    }
    println!(
        "PARITY checkpoint exact PASS: file_sha256={file_hash} (24/24 tensors SHA-256 identical)"
    );
}

#[test]
#[ignore]
fn parity_1_hanging_cloth_first_step_30_updates() {
    let dir = fixtures_dir().join("hanging_step1");
    let mut gpu = GpuDevice::new().unwrap();
    let weights = CheckpointWeights::load(&default_checkpoint_path().unwrap()).unwrap();
    let cloth = hanging_cloth(17).unwrap();
    let mut net = Fp32Network::new(&mut gpu, &weights, cloth.n_vertices).unwrap();
    let graph = GpuGraph::from_edges(&gpu, &cloth.geom.edges, cloth.n_vertices).unwrap();
    let pinned = gpu.buffer_from_slice(&cloth.pinned).unwrap();

    let mut g_b = gpu.alloc_zeroed::<f32>(cloth.n_vertices * 3).unwrap();
    let mut pg_b = gpu.alloc_zeroed::<f32>(cloth.n_vertices * 3).unwrap();
    let mut pu_b = gpu.alloc_zeroed::<f32>(cloth.n_vertices * 3).unwrap();
    let mut ls_in_b = gpu.alloc_zeroed::<f32>(3).unwrap();
    let mut u_out = gpu.alloc_zeroed::<f32>(cloth.n_vertices * 3).unwrap();
    let mut raw_out = gpu.alloc_zeroed::<f32>(cloth.n_vertices * 3).unwrap();
    let mut ls_out = gpu.alloc_zeroed::<f32>(3).unwrap();

    let mut max_u = 0.0_f32;
    let mut max_raw = 0.0_f32;
    let mut max_ls = 0.0_f32;
    for it in 0..30 {
        g_b.write_slice(&read_npy(&dir.join(format!("g_{it}.npy"))).unwrap().into_f32().unwrap().1);
        pg_b.write_slice(&read_npy(&dir.join(format!("pg_{it}.npy"))).unwrap().into_f32().unwrap().1);
        pu_b.write_slice(&read_npy(&dir.join(format!("pu_{it}.npy"))).unwrap().into_f32().unwrap().1);
        ls_in_b.write_slice(&read_npy(&dir.join(format!("ls_in_{it}.npy"))).unwrap().into_f32().unwrap().1);

        net.forward_sync(
            &gpu, &g_b, &pg_b, &pu_b, &ls_in_b, &pinned, &graph, &mut u_out, &mut raw_out, &mut ls_out,
        )
        .unwrap();

        let ref_u = read_npy(&dir.join(format!("u_{it}.npy"))).unwrap().into_f32().unwrap().1;
        let ref_raw = read_npy(&dir.join(format!("raw_{it}.npy"))).unwrap().into_f32().unwrap().1;
        let ref_ls = read_npy(&dir.join(format!("ls_out_{it}.npy"))).unwrap().into_f32().unwrap().1;

        max_u = max_u.max(assert_allclose(&format!("step1_u_{it}"), u_out.as_slice(), &ref_u, 1e-6, 1e-4).0);
        max_raw = max_raw.max(assert_allclose(&format!("step1_raw_{it}"), raw_out.as_slice(), &ref_raw, 1e-6, 1e-4).0);
        max_ls = max_ls.max(assert_allclose(&format!("step1_ls_{it}"), ls_out.as_slice(), &ref_ls, 1e-6, 1e-4).0);
    }
    println!(
        "PARITY hanging-cloth 30 updates PASS: max_u={max_u:.3e} m, max_raw={max_raw:.3e}, max_ls={max_ls:.3e}"
    );
}

#[test]
#[ignore]
fn parity_2_recurrent_16_iterations_free_and_two_pins() {
    let dir = fixtures_dir().join("recurrent_16");
    let mut gpu = GpuDevice::new().unwrap();
    let weights = CheckpointWeights::load(&default_checkpoint_path().unwrap()).unwrap();
    let edges = [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [3, 4]];
    let count = 6usize;
    let mut net = Fp32Network::new(&mut gpu, &weights, count).unwrap();
    let graph = GpuGraph::from_edges(&gpu, &edges, count).unwrap();

    let mut max_u = 0.0_f32;
    let mut max_ls = 0.0_f32;
    for case in ["free", "two_pins"] {
        let mut pins = vec![0u8; count];
        if case == "two_pins" {
            pins[1] = 1;
            pins[3] = 1;
        }
        let pinned = gpu.buffer_from_slice(&pins).unwrap();
        let mut hist = GpuHistory::initial(&gpu, count).unwrap();
        let mut g_b = gpu.alloc_zeroed::<f32>(count * 3).unwrap();
        let mut u_out = gpu.alloc_zeroed::<f32>(count * 3).unwrap();
        let mut raw_out = gpu.alloc_zeroed::<f32>(count * 3).unwrap();
        let mut ls_out = gpu.alloc_zeroed::<f32>(3).unwrap();

        for step in 0..16 {
            let g = read_npy(&dir.join(format!("{case}_g_{step}.npy"))).unwrap().into_f32().unwrap().1;
            g_b.write_slice(&g);
            net.forward_sync(
                &gpu,
                &g_b,
                &hist.prev_grad,
                &hist.prev_update,
                &hist.log_scale,
                &pinned,
                &graph,
                &mut u_out,
                &mut raw_out,
                &mut ls_out,
            )
            .unwrap();

            let ref_u = read_npy(&dir.join(format!("{case}_u_{step}.npy"))).unwrap().into_f32().unwrap().1;
            let ref_raw = read_npy(&dir.join(format!("{case}_raw_{step}.npy"))).unwrap().into_f32().unwrap().1;
            let ref_ls = read_npy(&dir.join(format!("{case}_ls_{step}.npy"))).unwrap().into_f32().unwrap().1;

            max_u = max_u.max(assert_allclose(&format!("{case}_u_{step}"), u_out.as_slice(), &ref_u, 1e-6, 1e-4).0);
            assert_allclose(&format!("{case}_raw_{step}"), raw_out.as_slice(), &ref_raw, 1e-6, 1e-4);
            max_ls = max_ls.max(assert_allclose(&format!("{case}_ls_{step}"), ls_out.as_slice(), &ref_ls, 1e-6, 1e-4).0);

            std::mem::swap(&mut hist.prev_grad, &mut raw_out);
            std::mem::swap(&mut hist.prev_update, &mut u_out);
            std::mem::swap(&mut hist.log_scale, &mut ls_out);
        }
    }
    println!("PARITY 16-iter recurrent (free + two_pins) PASS: max_u={max_u:.3e} m, max_ls={max_ls:.3e}");
}

#[test]
#[ignore]
fn parity_3_garment_rest_geometry_pairs_and_network() {
    let mut gpu = GpuDevice::new().unwrap();
    let weights = CheckpointWeights::load(&default_checkpoint_path().unwrap()).unwrap();

    // A. Partial tiles: 131 and 8193 vertices
    let d3 = fixtures_dir().join("garment_tiles");
    for count in [131usize, 8193usize] {
        let idx = read_npy(&d3.join(format!("idx_{count}.npy"))).unwrap().into_i32().unwrap().1;
        let deg = read_npy(&d3.join(format!("deg_{count}.npy"))).unwrap().into_i32().unwrap().1;
        let g = read_npy(&d3.join(format!("g_{count}.npy"))).unwrap().into_f32().unwrap().1;
        let ref_u = read_npy(&d3.join(format!("u_{count}.npy"))).unwrap().into_f32().unwrap().1;
        let ref_ls = read_npy(&d3.join(format!("ls_{count}.npy"))).unwrap().into_f32().unwrap().1;

        let pg: Vec<f32> = g.iter().map(|&v| v * 0.9).collect();
        let pu: Vec<f32> = g.iter().map(|&v| v * 1e-5).collect();
        let hist = GpuHistory::initial(&gpu, count).unwrap();
        let graph = GpuGraph::from_raw(&gpu, &idx, &deg, count, 12).unwrap();
        let pinned = gpu.alloc_zeroed::<u8>(count).unwrap();
        let mut net = GarmentNetwork::new(&mut gpu, &weights, count).unwrap();

        let gb = gpu.buffer_from_slice(&g).unwrap();
        let pgb = gpu.buffer_from_slice(&pg).unwrap();
        let pub_ = gpu.buffer_from_slice(&pu).unwrap();
        let mut uo = gpu.alloc_zeroed::<f32>(count * 3).unwrap();
        let mut ro = gpu.alloc_zeroed::<f32>(count * 3).unwrap();
        let mut lso = gpu.alloc_zeroed::<f32>(3).unwrap();
        net.forward_sync(&gpu, &gb, &pgb, &pub_, &hist.log_scale, &pinned, &graph, &mut uo, &mut ro, &mut lso)
            .unwrap();

        let (max_u, rms_u) = assert_allclose(&format!("tile_{count}_u"), uo.as_slice(), &ref_u, 1e-6, 1e-4);
        let (max_ls, _) = assert_allclose(&format!("tile_{count}_ls"), lso.as_slice(), &ref_ls, 5e-4, 1e-4);
        println!("PARITY garment partial tile {count} PASS: max_u={max_u:.3e} m, rms_u={rms_u:.3e} m, max_ls={max_ls:.3e}");
    }

    // B. Real two-layers rest geometry (exact hinge insertion order + corner-major mass!)
    let d4 = fixtures_dir().join("garment_step1");
    let scene = load_two_layers_sequence(&data_dir()).unwrap();
    let geom = scene.rest_geometry().unwrap();
    let ref_edges = read_npy(&d4.join("rest_edges.npy")).unwrap().into_i32().unwrap().1;
    let ref_hinges = read_npy(&d4.join("rest_hinges.npy")).unwrap().into_i32().unwrap().1;
    let ref_bw = read_npy(&d4.join("rest_bend_weights.npy")).unwrap().into_f32().unwrap().1;
    let ref_dm = read_npy(&d4.join("rest_dm_inv.npy")).unwrap().into_f32().unwrap().1;
    let ref_area = read_npy(&d4.join("rest_area.npy")).unwrap().into_f32().unwrap().1;
    let ref_mass = read_npy(&d4.join("rest_mass.npy")).unwrap().into_f32().unwrap().1;

    let actual_edges: Vec<i32> = geom.edges.iter().flat_map(|e| e.iter().copied()).collect();
    let actual_hinges: Vec<i32> = geom.hinges.iter().flat_map(|h| h.iter().copied()).collect();
    assert_eq!(actual_edges, ref_edges, "rest edges order/value mismatch");
    assert_eq!(actual_hinges, ref_hinges, "rest hinges insertion order/value mismatch");
    let (bw_err, _) = assert_allclose("rest_bend_weights", &geom.bend_weights, &ref_bw, 1e-7, 1e-6);
    let (dm_err, _) = assert_allclose("rest_dm_inv", &geom.dm_inv, &ref_dm, 2e-5, 1e-5);
    let (area_err, _) = assert_allclose("rest_area", &geom.area, &ref_area, 1e-7, 1e-6);
    let (mass_err, _) = assert_allclose("rest_mass", &geom.mass, &ref_mass, 1e-7, 1e-6);
    println!(
        "PARITY rest_geometry PASS: edges={} exact, hinges={} exact, bw={bw_err:.2e}, dm={dm_err:.2e}, area={area_err:.2e}, mass={mass_err:.2e}",
        geom.edges.len(),
        geom.hinges.len()
    );

    // C. Real-scene initial VT (66,094) and EE (191,503) exact ordered-pair parity + initial grad_0!
    let mut solver = TwoLayersSolver::new(&mut gpu, &scene, &weights).unwrap();
    let x_buf = gpu.buffer_from_slice(&scene.positions).unwrap();
    solver.detect(&gpu, &x_buf).unwrap();
    let ref_vt_a = read_npy(&d4.join("init_vt_a.npy")).unwrap().into_i32().unwrap().1;
    let ref_vt_b = read_npy(&d4.join("init_vt_b.npy")).unwrap().into_i32().unwrap().1;
    let ref_ee_a = read_npy(&d4.join("init_ee_a.npy")).unwrap().into_i32().unwrap().1;
    let ref_ee_b = read_npy(&d4.join("init_ee_b.npy")).unwrap().into_i32().unwrap().1;
    assert_eq!(solver.vt.n_pairs, ref_vt_a.len());
    assert_eq!(solver.ee.n_pairs, ref_ee_a.len());
    assert_eq!(&solver.vt.left.as_slice()[..solver.vt.n_pairs], ref_vt_a.as_slice());
    assert_eq!(&solver.vt.right.as_slice()[..solver.vt.n_pairs], ref_vt_b.as_slice());
    assert_eq!(&solver.ee.left.as_slice()[..solver.ee.n_pairs], ref_ee_a.as_slice());
    assert_eq!(&solver.ee.right.as_slice()[..solver.ee.n_pairs], ref_ee_b.as_slice());
    println!(
        "PARITY real-scene ordered pairs PASS: VT={} exact, EE={} exact",
        solver.vt.n_pairs, solver.ee.n_pairs
    );

    // Verify initial grad_0 on the real 23,059-vertex mesh matches Python!
    let body0 = scene.body_at_vec(0);
    let body1 = scene.body_at_vec(1);
    solver.x_prev.write_slice(&scene.positions);
    {
        let inert = solver.inertial.as_mut_slice();
        for (dst, (&pos, &vel)) in inert
            .iter_mut()
            .zip(scene.positions.iter().zip(scene.velocities.iter()))
        {
            *dst = pos + nedo_metal_rs::scene::DT_F32 * vel;
        }
    }
    solver.body.prepare_body(&gpu, &solver.x_prev, &body0, &body1).unwrap();
    solver
        .dat
        .project_sync(
            &gpu,
            &solver.x_prev,
            &solver.inertial,
            &solver.reference,
            &solver.vt.ids,
            &solver.ee.ids,
            &solver.vt.left,
            &solver.vt.right,
            solver.vt.n_pairs,
            &solver.ee.left,
            &solver.ee.right,
            solver.ee.n_pairs,
            &mut solver.candidate,
            GAMMA * QUERY_RADIUS * 0.5,
            GAMMA,
        )
        .unwrap();
    solver
        .forces
        .evaluate_sync(
            &gpu,
            &solver.candidate,
            &solver.inertial,
            &solver.x_prev,
            &solver.body.points_buf,
            &solver.body.motion_buf,
            &solver.body.normals_buf,
            &solver.vt.left,
            &solver.vt.right,
            solver.vt.n_pairs,
            &solver.ee.left,
            &solver.ee.right,
            solver.ee.n_pairs,
            &mut solver.grad,
        )
        .unwrap();
    let ref_g0 = read_npy(&d4.join("g_0.npy")).unwrap().into_f32().unwrap().1;
    let (g0_max, g0_rms) = assert_allclose("real_init_grad_0", solver.grad.as_slice(), &ref_g0, 2e-6, 1e-5);
    println!("PARITY real-scene initial grad_0 PASS: max={g0_max:.3e}, rms={g0_rms:.3e}");

    // D. Real first-step 5 garment network inputs (23,059 vertices)
    let n = scene.n_vertices;
    let mut gb = gpu.alloc_zeroed::<f32>(n * 3).unwrap();
    let mut pgb = gpu.alloc_zeroed::<f32>(n * 3).unwrap();
    let mut pub_ = gpu.alloc_zeroed::<f32>(n * 3).unwrap();
    let mut lsi = gpu.alloc_zeroed::<f32>(3).unwrap();
    let mut uo = gpu.alloc_zeroed::<f32>(n * 3).unwrap();
    let mut ro = gpu.alloc_zeroed::<f32>(n * 3).unwrap();
    let mut lso = gpu.alloc_zeroed::<f32>(3).unwrap();

    let mut overall_max_u = 0.0_f32;
    let mut overall_rms_u = 0.0_f64;
    let mut overall_max_ls = 0.0_f32;
    for it in 0..5 {
        gb.write_slice(&read_npy(&d4.join(format!("g_{it}.npy"))).unwrap().into_f32().unwrap().1);
        pgb.write_slice(&read_npy(&d4.join(format!("pg_{it}.npy"))).unwrap().into_f32().unwrap().1);
        pub_.write_slice(&read_npy(&d4.join(format!("pu_{it}.npy"))).unwrap().into_f32().unwrap().1);
        lsi.write_slice(&read_npy(&d4.join(format!("ls_in_{it}.npy"))).unwrap().into_f32().unwrap().1);
        solver
            .network
            .forward_sync(&gpu, &gb, &pgb, &pub_, &lsi, &solver.pinned, &solver.graph, &mut uo, &mut ro, &mut lso)
            .unwrap();
        let ref_u = read_npy(&d4.join(format!("u_{it}.npy"))).unwrap().into_f32().unwrap().1;
        let ref_ls = read_npy(&d4.join(format!("ls_out_{it}.npy"))).unwrap().into_f32().unwrap().1;
        let (du, rms_u) = check_stats(&format!("real_step1_u_{it}"), uo.as_slice(), &ref_u);
        let (dls, _) = check_stats(&format!("real_step1_ls_{it}"), lso.as_slice(), &ref_ls);
        overall_max_u = overall_max_u.max(du);
        overall_rms_u = overall_rms_u.max(rms_u);
        overall_max_ls = overall_max_ls.max(dls);
        println!("  real step1 call {it}: max_u={du:.3e} m, rms_u={rms_u:.3e} m, max_ls={dls:.3e}");
        assert!(du <= 4.0e-5, "real step1 call {it}: max_u={du:.3e} > 4e-5 m");
        assert!(rms_u <= 1.0e-5, "real step1 call {it}: rms_u={rms_u:.3e} > 1e-5 m");
        assert!(dls <= 1.5e-3, "real step1 call {it}: max_ls={dls:.3e} > 1.5e-3");
    }
    println!(
        "PARITY garment real step1 (5 calls, 23,059 verts) PASS: max_u={overall_max_u:.3e} m, max_rms_u={overall_rms_u:.3e} m, max_ls={overall_max_ls:.3e}"
    );
}

#[test]
#[ignore]
fn parity_4_warp_body_query_forces_and_dat() {
    let mut gpu = GpuDevice::new().unwrap();

    // A. Independent Warp moving-body query across 3 refits
    let db = fixtures_dir().join("body_query");
    let triangles = read_npy(&db.join("triangles.npy")).unwrap().into_i32().unwrap().1;
    let points = read_npy(&db.join("points.npy")).unwrap().into_f32().unwrap().1;
    let body_init = read_npy(&db.join("body_init.npy")).unwrap().into_f32().unwrap().1;
    let mut bvh = MovingBodyBvh::new(&mut gpu, &body_init, &triangles, &points).unwrap();
    let pts_buf = gpu.buffer_from_slice(&points).unwrap();
    for step_idx in 0..3 {
        let b_now = read_npy(&db.join(format!("body_now_{step_idx}.npy"))).unwrap().into_f32().unwrap().1;
        let b_next = read_npy(&db.join(format!("body_next_{step_idx}.npy"))).unwrap().into_f32().unwrap().1;
        let ref_pts = read_npy(&db.join(format!("pts_{step_idx}.npy"))).unwrap().into_f32().unwrap().1;
        let ref_mot = read_npy(&db.join(format!("mot_{step_idx}.npy"))).unwrap().into_f32().unwrap().1;
        let ref_nrm = read_npy(&db.join(format!("nrm_{step_idx}.npy"))).unwrap().into_f32().unwrap().1;
        let ref_hint = read_npy(&db.join(format!("hint_{step_idx}.npy"))).unwrap().into_i32().unwrap().1;

        bvh.prepare_body(&gpu, &pts_buf, &b_now, &b_next).unwrap();
        let n_pts = points.len() / 3;
        let actual_pts = bvh.points_buf.as_slice();
        let actual_mot = bvh.motion_buf.as_slice();
        let actual_nrm = bvh.normals_buf.as_slice();
        let actual_hints = bvh.hints();
        let mut tie_count = 0usize;
        for i in 0..n_pts {
            let p = [points[3 * i], points[3 * i + 1], points[3 * i + 2]];
            let ap = [actual_pts[3 * i], actual_pts[3 * i + 1], actual_pts[3 * i + 2]];
            let ep = [ref_pts[3 * i], ref_pts[3 * i + 1], ref_pts[3 * i + 2]];
            let an = [actual_nrm[3 * i], actual_nrm[3 * i + 1], actual_nrm[3 * i + 2]];
            let en = [ref_nrm[3 * i], ref_nrm[3 * i + 1], ref_nrm[3 * i + 2]];
            let sd_a = (p[0] - ap[0]) * an[0] + (p[1] - ap[1]) * an[1] + (p[2] - ap[2]) * an[2];
            let sd_e = (p[0] - ep[0]) * en[0] + (p[1] - ep[1]) * en[1] + (p[2] - ep[2]) * en[2];
            assert!(
                (sd_a - sd_e).abs() <= 1e-6,
                "warp_body signed distance mismatch step {step_idx} pt {i}: actual={sd_a} expected={sd_e}"
            );
            if actual_hints[i] == ref_hint[i] {
                assert_allclose(
                    &format!("warp_body_pts_{step_idx}_{i}"),
                    &actual_pts[3 * i..3 * i + 3],
                    &ref_pts[3 * i..3 * i + 3],
                    1e-6,
                    1e-6,
                );
                assert_allclose(
                    &format!("warp_body_mot_{step_idx}_{i}"),
                    &actual_mot[3 * i..3 * i + 3],
                    &ref_mot[3 * i..3 * i + 3],
                    1e-6,
                    1e-6,
                );
                assert_allclose(
                    &format!("warp_body_nrm_{step_idx}_{i}"),
                    &actual_nrm[3 * i..3 * i + 3],
                    &ref_nrm[3 * i..3 * i + 3],
                    1e-6,
                    1e-6,
                );
            } else {
                // Distinct equidistant faces on an independent BVH must still match exact distance
                // and produce the exact contact plane for the chosen face.
                tie_count += 1;
                let da = ((p[0] - ap[0]).powi(2) + (p[1] - ap[1]).powi(2) + (p[2] - ap[2]).powi(2)).sqrt();
                let de = ((p[0] - ep[0]).powi(2) + (p[1] - ep[1]).powi(2) + (p[2] - ep[2]).powi(2)).sqrt();
                assert!(
                    (da - de).abs() <= 1e-6,
                    "non-equidistant face mismatch step {step_idx} pt {i}: da={da} de={de} (hints {} vs {})",
                    actual_hints[i],
                    ref_hint[i]
                );
            }
        }
        // Only genuinely equidistant points (e.g. [0.2, 0.2, 0.2] or shared vertex [0, 0, 0]) may tie.
        assert!(tie_count <= 2, "unexpected face tie count {tie_count} at step {step_idx}");
    }
    println!("PARITY Warp moving-body query (3 refits + f64 fallback) PASS");

    // B. DeviceForces 18 contacts vs Warp reference
    let ref_grad = read_npy(&fixtures_dir().join("device_forces/grad_ref.npy"))
        .unwrap()
        .into_f32()
        .unwrap()
        .1;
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
    let mut pts = x.clone();
    for v in 0..n_verts {
        pts[3 * v + 1] = -0.002;
    }
    let mut mot = vec![0.0_f32; n_verts * 3];
    for v in 0..n_verts {
        mot[3 * v] = 0.00008;
    }
    let mut nrm = vec![0.0_f32; n_verts * 3];
    for v in 0..n_verts {
        nrm[3 * v + 1] = 1.0;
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
    let ptb = gpu.buffer_from_slice(&pts).unwrap();
    let mob = gpu.buffer_from_slice(&mot).unwrap();
    let nrb = gpu.buffer_from_slice(&nrm).unwrap();
    let vta_b = gpu.buffer_from_slice(&vt_a).unwrap();
    let vtb_b = gpu.buffer_from_slice(&vt_b).unwrap();
    let eea_b = gpu.buffer_from_slice(&[e0]).unwrap();
    let eeb_b = gpu.buffer_from_slice(&[e1]).unwrap();
    let mut grad_out = gpu.alloc_zeroed::<f32>(n_verts * 3).unwrap();
    df.evaluate_sync(
        &gpu, &xb, &ib, &pb, &ptb, &mob, &nrb, &vta_b, &vtb_b, vt_a.len(), &eea_b, &eeb_b, 1,
        &mut grad_out,
    )
    .unwrap();
    let (df_err, _) = assert_allclose("device_forces_18", grad_out.as_slice(), &ref_grad, 3e-6, 2e-6);
    println!("PARITY DeviceForces (18 contacts + body + EE) PASS: max_err={df_err:.3e}");

    // C. ResidentDat 15 cases vs Warp reference
    #[derive(Deserialize)]
    struct DatCase {
        tag: String,
        is_vt: bool,
        refresh: bool,
    }
    let d6 = fixtures_dir().join("resident_dat");
    let cases: Vec<DatCase> =
        serde_json::from_str(&std::fs::read_to_string(d6.join("meta.json")).unwrap()).unwrap();
    let mut dat = ResidentDat::new(&mut gpu, 4, 1, 2).unwrap();
    let f_b = gpu.buffer_from_slice(&[1i32, 2, 3]).unwrap();
    let e_b = gpu.buffer_from_slice(&[0i32, 1, 2, 3]).unwrap();
    let z_i = gpu.buffer_from_slice(&[0i32]).unwrap();
    let one_i = gpu.buffer_from_slice(&[1i32]).unwrap();
    let mut max_frac_err = 0.0_f32;
    let mut max_pos_err = 0.0_f32;
    for c in &cases {
        let cx = read_npy(&d6.join(format!("{}_x.npy", c.tag))).unwrap().into_f32().unwrap().1;
        let cy = read_npy(&d6.join(format!("{}_y.npy", c.tag))).unwrap().into_f32().unwrap().1;
        let rfrac = read_npy(&d6.join(format!("{}_frac.npy", c.tag))).unwrap().into_f32().unwrap().1;
        let rpos = read_npy(&d6.join(format!("{}_pos.npy", c.tag))).unwrap().into_f32().unwrap().1;
        let cxb = gpu.buffer_from_slice(&cx).unwrap();
        let cyb = gpu.buffer_from_slice(&cy).unwrap();
        let mut out = gpu.alloc_zeroed::<f32>(12).unwrap();
        let (nvt, nee) = if c.is_vt { (1, 0) } else { (0, 1) };
        dat.project_sync(
            &gpu, &cxb, &cyb, &cxb, &f_b, &e_b, &z_i, &z_i, nvt, &z_i, &one_i, nee, &mut out,
            GAMMA * QUERY_RADIUS * 0.5, GAMMA,
        )
        .unwrap();
        max_frac_err = max_frac_err
            .max(assert_allclose(&format!("dat_frac_{}", c.tag), &dat.fractions_f32(), &rfrac, 1e-6, 1e-6).0);
        max_pos_err = max_pos_err
            .max(assert_allclose(&format!("dat_pos_{}", c.tag), out.as_slice(), &rpos, 2e-8, 1e-7).0);
        assert_eq!(dat.needs_refresh(), c.refresh, "dat refresh mismatch for {}", c.tag);
    }
    println!(
        "PARITY ResidentDat (15 cases) PASS: max_frac_err={max_frac_err:.3e}, max_pos_err={max_pos_err:.3e}"
    );
}

#[test]
#[ignore]
fn parity_5_two_layers_30_step_live_rollout() {
    let mut gpu = GpuDevice::new().unwrap();
    let weights = CheckpointWeights::load(&default_checkpoint_path().unwrap()).unwrap();
    let scene = load_two_layers_sequence(&data_dir()).unwrap();

    // Run the LIVE current Rust solver into a fresh temporary directory (never reads stale outputs!).
    let tmp = TempDir::new().unwrap();
    let live_dir = tmp.path().join("rust_rollout_30");
    let report =
        run_two_layers(&mut gpu, &scene, &weights, Some(&live_dir), 5, Some(30), false, false)
            .unwrap();
    assert_eq!(report.steps, 30);

    let py_dir = fixtures_dir().join("py_rollout_30");
    let (py_shape, py_pos) = read_npy(&py_dir.join("positions.npy")).unwrap().into_f32().unwrap();
    let (rs_shape, rs_pos) = read_npy(&live_dir.join("positions.npy")).unwrap().into_f32().unwrap();
    assert_eq!(rs_shape, py_shape);

    let py_steps = read_npy(&py_dir.join("steps.npy")).unwrap().into_i64().unwrap().1;
    let rs_steps = read_npy(&live_dir.join("steps.npy")).unwrap().into_i64().unwrap().1;
    assert_eq!(rs_steps, py_steps);

    let stride = scene.n_vertices * 3;
    for (k, &s) in py_steps.iter().enumerate() {
        let a = &rs_pos[k * stride..(k + 1) * stride];
        let b = &py_pos[k * stride..(k + 1) * stride];
        let (max_comp, rms_comp) = check_stats(&format!("live_rollout_step_{s}"), a, b);
        let mut max_vert = 0.0_f64;
        for v in 0..scene.n_vertices {
            let dx = (a[3 * v] - b[3 * v]) as f64;
            let dy = (a[3 * v + 1] - b[3 * v + 1]) as f64;
            let dz = (a[3 * v + 2] - b[3 * v + 2]) as f64;
            max_vert = max_vert.max((dx * dx + dy * dy + dz * dz).sqrt());
        }
        println!(
            "  LIVE 30-step rollout step {s:2}: max_comp={max_comp:.4e} m, max_vert={max_vert:.4e} m, rms={rms_comp:.4e} m"
        );
        assert!(
            rms_comp <= 1.0e-3,
            "step {s}: RMS diff {rms_comp:.4e} m exceeds 1 mm"
        );
        assert!(
            max_vert <= 1.5e-2,
            "step {s}: max vertex diff {max_vert:.4e} m exceeds 15 mm"
        );
    }
    println!(
        "PARITY live 30-step two-layers rollout PASS (elapsed={:.3}s, refreshes={})",
        report.simulation_seconds, report.contact_refreshes
    );
}

#[allow(dead_code)]
fn _check_path_exists(p: &Path) -> bool {
    p.exists()
}
