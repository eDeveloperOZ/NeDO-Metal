//! Numerical parity verification against Python/MLX/Warp reference fixtures.
//! Run with: `cargo test --release --test python_parity -- --ignored --nocapture`
//! after generating fixtures under `/tmp/nedo_parity_fixtures`.

use std::path::Path;

use serde::Deserialize;

use nedo_metal_rs::gpu::{GpuDevice, submit_sync};
use nedo_metal_rs::network::{Fp32Network, GarmentNetwork, GpuGraph, GpuHistory};
use nedo_metal_rs::npy::read_npy;
use nedo_metal_rs::scene::{compute_rest_geometry, hanging_cloth, load_two_layers_sequence};
use nedo_metal_rs::two_layers::{DeviceForces, GAMMA, QUERY_RADIUS, ResidentDat};
use nedo_metal_rs::weights::{CheckpointWeights, default_checkpoint_path};

fn assert_allclose(label: &str, actual: &[f32], expected: &[f32], atol: f32, rtol: f32) -> f32 {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let mut max_err = 0.0_f32;
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(a.is_finite() && e.is_finite(), "{label}[{i}]: non-finite ({a}, {e})");
        let diff = (a - e).abs();
        if diff > max_err {
            max_err = diff;
        }
        let tol = atol + rtol * e.abs();
        assert!(
            diff <= tol,
            "{label}[{i}]: actual={a} expected={e} diff={diff:.3e} > tol={tol:.3e}"
        );
    }
    max_err
}

#[test]
#[ignore]
fn parity_1_hanging_cloth_first_step_30_updates() {
    let dir = Path::new("/tmp/nedo_parity_fixtures/hanging_step1");
    let mut gpu = GpuDevice::new().unwrap();
    let weights = CheckpointWeights::load(&default_checkpoint_path().unwrap()).unwrap();
    let cloth = hanging_cloth(17).unwrap();
    let net = Fp32Network::new(&mut gpu, &weights, cloth.n_vertices).unwrap();
    let graph = GpuGraph::from_edges(&gpu, &cloth.geom.edges, cloth.n_vertices).unwrap();
    let pinned = gpu.buffer_from_slice(&cloth.pinned).unwrap();

    let mut g_b = gpu.alloc_zeroed::<f32>(cloth.n_vertices * 3).unwrap();
    let mut pg_b = gpu.alloc_zeroed::<f32>(cloth.n_vertices * 3).unwrap();
    let mut pu_b = gpu.alloc_zeroed::<f32>(cloth.n_vertices * 3).unwrap();
    let mut ls_in_b = gpu.alloc_zeroed::<f32>(3).unwrap();
    let u_out = gpu.alloc_zeroed::<f32>(cloth.n_vertices * 3).unwrap();
    let raw_out = gpu.alloc_zeroed::<f32>(cloth.n_vertices * 3).unwrap();
    let ls_out = gpu.alloc_zeroed::<f32>(3).unwrap();

    let mut max_u = 0.0_f32;
    let mut max_raw = 0.0_f32;
    let mut max_ls = 0.0_f32;
    for it in 0..30 {
        g_b.write_slice(&read_npy(&dir.join(format!("g_{it}.npy"))).unwrap().into_f32().unwrap().1);
        pg_b.write_slice(&read_npy(&dir.join(format!("pg_{it}.npy"))).unwrap().into_f32().unwrap().1);
        pu_b.write_slice(&read_npy(&dir.join(format!("pu_{it}.npy"))).unwrap().into_f32().unwrap().1);
        ls_in_b.write_slice(&read_npy(&dir.join(format!("ls_in_{it}.npy"))).unwrap().into_f32().unwrap().1);

        net.forward_sync(
            &gpu, &g_b, &pg_b, &pu_b, &ls_in_b, &pinned, &graph, &u_out, &raw_out, &ls_out,
        )
        .unwrap();

        let ref_u = read_npy(&dir.join(format!("u_{it}.npy"))).unwrap().into_f32().unwrap().1;
        let ref_raw = read_npy(&dir.join(format!("raw_{it}.npy"))).unwrap().into_f32().unwrap().1;
        let ref_ls = read_npy(&dir.join(format!("ls_out_{it}.npy"))).unwrap().into_f32().unwrap().1;

        max_u = max_u.max(assert_allclose(&format!("step1_u_{it}"), u_out.as_slice(), &ref_u, 1e-6, 1e-4));
        max_raw = max_raw.max(assert_allclose(&format!("step1_raw_{it}"), raw_out.as_slice(), &ref_raw, 1e-6, 1e-4));
        max_ls = max_ls.max(assert_allclose(&format!("step1_ls_{it}"), ls_out.as_slice(), &ref_ls, 1e-6, 1e-4));
    }
    println!(
        "PARITY hanging-cloth 30 updates PASS: max_u={max_u:.3e} m, max_raw={max_raw:.3e}, max_ls={max_ls:.3e}"
    );
}

#[test]
#[ignore]
fn parity_2_recurrent_16_iterations_free_and_two_pins() {
    let dir = Path::new("/tmp/nedo_parity_fixtures/recurrent_16");
    let mut gpu = GpuDevice::new().unwrap();
    let weights = CheckpointWeights::load(&default_checkpoint_path().unwrap()).unwrap();
    let edges = [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [3, 4]];
    let count = 6usize;
    let net = Fp32Network::new(&mut gpu, &weights, count).unwrap();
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
                &u_out,
                &raw_out,
                &ls_out,
            )
            .unwrap();

            let ref_u = read_npy(&dir.join(format!("{case}_u_{step}.npy"))).unwrap().into_f32().unwrap().1;
            let ref_raw = read_npy(&dir.join(format!("{case}_raw_{step}.npy"))).unwrap().into_f32().unwrap().1;
            let ref_ls = read_npy(&dir.join(format!("{case}_ls_{step}.npy"))).unwrap().into_f32().unwrap().1;

            max_u = max_u.max(assert_allclose(&format!("{case}_u_{step}"), u_out.as_slice(), &ref_u, 1e-6, 1e-4));
            assert_allclose(&format!("{case}_raw_{step}"), raw_out.as_slice(), &ref_raw, 1e-6, 1e-4);
            max_ls = max_ls.max(assert_allclose(&format!("{case}_ls_{step}"), ls_out.as_slice(), &ref_ls, 1e-6, 1e-4));

            std::mem::swap(&mut hist.prev_grad, &mut raw_out);
            std::mem::swap(&mut hist.prev_update, &mut u_out);
            std::mem::swap(&mut hist.log_scale, &mut ls_out);
        }
    }
    println!("PARITY 16-iter recurrent (free + two_pins) PASS: max_u={max_u:.3e} m, max_ls={max_ls:.3e}");
}

#[test]
#[ignore]
fn parity_3_garment_network_partial_tiles_and_real_step1() {
    let mut gpu = GpuDevice::new().unwrap();
    let weights = CheckpointWeights::load(&default_checkpoint_path().unwrap()).unwrap();

    // A. Partial tiles: 131 and 8193 vertices
    let d3 = Path::new("/tmp/nedo_parity_fixtures/garment_tiles");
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
        let net = GarmentNetwork::new(&mut gpu, &weights, count).unwrap();

        let gb = gpu.buffer_from_slice(&g).unwrap();
        let pgb = gpu.buffer_from_slice(&pg).unwrap();
        let pub_ = gpu.buffer_from_slice(&pu).unwrap();
        let uo = gpu.alloc_zeroed::<f32>(count * 3).unwrap();
        let ro = gpu.alloc_zeroed::<f32>(count * 3).unwrap();
        let lso = gpu.alloc_zeroed::<f32>(3).unwrap();
        net.forward_sync(&gpu, &gb, &pgb, &pub_, &hist.log_scale, &pinned, &graph, &uo, &ro, &lso)
            .unwrap();

        let max_u = assert_allclose(&format!("tile_{count}_u"), uo.as_slice(), &ref_u, 4e-5, 1e-2);
        let max_ls = assert_allclose(&format!("tile_{count}_ls"), lso.as_slice(), &ref_ls, 1e-3, 1e-3);
        println!("PARITY garment partial tile {count} PASS: max_u={max_u:.3e} m, max_ls={max_ls:.3e}");
    }

    // B. Real first-step 5 garment inputs (23,059 vertices)
    let d4 = Path::new("/tmp/nedo_parity_fixtures/garment_step1");
    let scene = load_two_layers_sequence(Path::new("../outputs/nedo-examples/two-layers")).unwrap();
    let geom = scene.rest_geometry().unwrap();
    let n = scene.n_vertices;
    let net = GarmentNetwork::new(&mut gpu, &weights, n).unwrap();
    let graph = GpuGraph::from_edges(&gpu, &geom.edges, n).unwrap();
    let pinned = gpu.alloc_zeroed::<u8>(n).unwrap();

    let mut gb = gpu.alloc_zeroed::<f32>(n * 3).unwrap();
    let mut pgb = gpu.alloc_zeroed::<f32>(n * 3).unwrap();
    let mut pub_ = gpu.alloc_zeroed::<f32>(n * 3).unwrap();
    let mut lsi = gpu.alloc_zeroed::<f32>(3).unwrap();
    let uo = gpu.alloc_zeroed::<f32>(n * 3).unwrap();
    let ro = gpu.alloc_zeroed::<f32>(n * 3).unwrap();
    let lso = gpu.alloc_zeroed::<f32>(3).unwrap();

    let mut overall_max_u = 0.0_f32;
    let mut overall_max_ls = 0.0_f32;
    for it in 0..5 {
        gb.write_slice(&read_npy(&d4.join(format!("g_{it}.npy"))).unwrap().into_f32().unwrap().1);
        pgb.write_slice(&read_npy(&d4.join(format!("pg_{it}.npy"))).unwrap().into_f32().unwrap().1);
        pub_.write_slice(&read_npy(&d4.join(format!("pu_{it}.npy"))).unwrap().into_f32().unwrap().1);
        lsi.write_slice(&read_npy(&d4.join(format!("ls_in_{it}.npy"))).unwrap().into_f32().unwrap().1);
        net.forward_sync(&gpu, &gb, &pgb, &pub_, &lsi, &pinned, &graph, &uo, &ro, &lso)
            .unwrap();
        let ref_u = read_npy(&d4.join(format!("u_{it}.npy"))).unwrap().into_f32().unwrap().1;
        let ref_ls = read_npy(&d4.join(format!("ls_out_{it}.npy"))).unwrap().into_f32().unwrap().1;
        let du = uo.as_slice().iter().zip(ref_u.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        let dls = lso.as_slice().iter().zip(ref_ls.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        overall_max_u = overall_max_u.max(du);
        overall_max_ls = overall_max_ls.max(dls);
        println!("  real step1 call {it}: max_u_err={du:.3e} m, max_ls_err={dls:.3e}");
        assert!(du <= 4.0e-5, "real step1 call {it}: max_u_err={du:.3e} > 4e-5 m");
    }
    println!(
        "PARITY garment real step1 (5 calls, 23,059 verts) PASS: max_u={overall_max_u:.3e} m, max_ls={overall_max_ls:.3e}"
    );
}

#[test]
#[ignore]
fn parity_4_device_forces_and_resident_dat_and_30_step_rollout() {
    let mut gpu = GpuDevice::new().unwrap();

    // A. DeviceForces 18 contacts vs Warp reference
    let ref_grad = read_npy(Path::new("/tmp/nedo_parity_fixtures/device_forces/grad_ref.npy"))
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
    let geom = compute_rest_geometry(&rest, &faces, 0.25, 0.0005, true).unwrap();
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
    let grad_out = gpu.alloc_zeroed::<f32>(n_verts * 3).unwrap();
    submit_sync(&gpu, |batch| {
        df.encode_evaluate(
            batch, &xb, &ib, &pb, &ptb, &mob, &nrb, &vta_b, &vtb_b, vt_a.len(), &eea_b, &eeb_b, 1,
            &grad_out,
        );
        Ok(())
    })
    .unwrap();
    let df_err = assert_allclose("device_forces_18", grad_out.as_slice(), &ref_grad, 3e-6, 2e-6);
    println!("PARITY DeviceForces (18 contacts + body + EE) PASS: max_err={df_err:.3e}");

    // B. ResidentDat 15 cases vs Warp reference
    #[derive(Deserialize)]
    struct DatCase {
        tag: String,
        is_vt: bool,
        refresh: bool,
    }
    let d6 = Path::new("/tmp/nedo_parity_fixtures/resident_dat");
    let cases: Vec<DatCase> =
        serde_json::from_str(&std::fs::read_to_string(d6.join("meta.json")).unwrap()).unwrap();
    let dat = ResidentDat::new(&mut gpu, 4, 1, 2).unwrap();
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
        let out = gpu.alloc_zeroed::<f32>(12).unwrap();
        let (nvt, nee) = if c.is_vt { (1, 0) } else { (0, 1) };
        submit_sync(&gpu, |batch| {
            dat.encode_project(
                batch, &cxb, &cyb, &cxb, &f_b, &e_b, &z_i, &z_i, nvt, &z_i, &one_i, nee, &out,
                GAMMA * QUERY_RADIUS * 0.5, GAMMA,
            );
            Ok(())
        })
        .unwrap();
        max_frac_err = max_frac_err.max(assert_allclose(&format!("dat_frac_{}", c.tag), &dat.fractions_f32(), &rfrac, 1e-6, 1e-6));
        max_pos_err = max_pos_err.max(assert_allclose(&format!("dat_pos_{}", c.tag), out.as_slice(), &rpos, 2e-8, 1e-7));
        assert_eq!(dat.needs_refresh(), c.refresh, "dat refresh mismatch for {}", c.tag);
    }
    println!(
        "PARITY ResidentDat (15 cases) PASS: max_frac_err={max_frac_err:.3e}, max_pos_err={max_pos_err:.3e}"
    );

    // C. Two-layers 30-step rollout comparison
    let py_pos = read_npy(Path::new("/tmp/nedo_parity_fixtures/py_rollout_30/positions.npy"))
        .unwrap()
        .into_f32()
        .unwrap()
        .1;
    let rs_pos = read_npy(Path::new("../outputs/rust-smoke-30/positions.npy"))
        .unwrap()
        .into_f32()
        .unwrap()
        .1;
    let py_steps = read_npy(Path::new("/tmp/nedo_parity_fixtures/py_rollout_30/steps.npy"))
        .unwrap()
        .into_i64()
        .unwrap()
        .1;
    let rs_steps = read_npy(Path::new("../outputs/rust-smoke-30/steps.npy"))
        .unwrap()
        .into_i64()
        .unwrap()
        .1;
    assert_eq!(py_steps, rs_steps);
    let stride = 23059 * 3;
    for (k, &s) in py_steps.iter().enumerate() {
        let a = &rs_pos[k * stride..(k + 1) * stride];
        let b = &py_pos[k * stride..(k + 1) * stride];
        let max_d = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max);
        let rms = (a.iter().zip(b.iter()).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>()
            / (stride as f64))
            .sqrt();
        println!("  30-step rollout step {s:2}: max_pos_diff={max_d:.4e} m, rms_pos_diff={rms:.4e} m");
    }
}
