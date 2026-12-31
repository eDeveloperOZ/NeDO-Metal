//! Contact-free hanging-cloth Metal solver and analytical elastic energy/gradient evaluators.

use std::time::Instant;

use anyhow::{Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
use serde::Serialize;

use crate::gpu::{Buffer, CommandBatch, GpuDevice, Pipeline, submit_sync};
use crate::network::{Fp32Network, GpuGraph, GpuHistory, NETWORK_FP32_SHADER};
use crate::scene::{DT_F32, GRAVITY, HangingClothScene};
use crate::weights::CheckpointWeights;

pub const ELASTIC_SHADER: &str = include_str!("../shaders/elastic.metal");

pub const HANGING_MU: f32 = 10.0;
pub const HANGING_BULK: f32 = 30.0;
pub const HANGING_SLOPE: f32 = (HANGING_BULK * (1.0e-10 - 1.0) - HANGING_MU) / 2.0e-10;

pub const GARMENT_MU: f32 = 15.0;
pub const GARMENT_BULK: f32 = 40.0;
pub const GARMENT_SLOPE: f32 = -2.75e11;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ElasticParams {
    pub n_faces: u32,
    pub n_hinges: u32,
    pub mu: f32,
    pub bulk: f32,
    pub slope: f32,
    pub mode: u32, // 0: both, 1: stretch only, 2: bend only
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HangingVertexParams {
    n_vertices: u32,
    dt: f32,
    gravity: f32,
}

/// Reusable GPU elastic gradient evaluator (parameterized by mu, bulk, slope).
pub struct GpuElastic {
    pub n_vertices: usize,
    pub n_faces: usize,
    pub n_hinges: usize,
    pub rows: usize,
    pub mu: f32,
    pub bulk: f32,
    pub slope: f32,
    p_primitives: Pipeline,
    p_gather: Pipeline,
    pub faces: Buffer<i32>,
    pub hinges: Buffer<i32>,
    pub dm_inv: Buffer<f32>,
    pub area: Buffer<f32>,
    pub bend_weights: Buffer<f32>,
    pub offsets: Buffer<i32>,
    pub corners: Buffer<i32>,
    pub terms: Buffer<f32>,
}

impl GpuElastic {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: &mut GpuDevice,
        n_vertices: usize,
        faces: &[i32],
        hinges: &[[i32; 4]],
        dm_inv: &[f32],
        area: &[f32],
        bend_weights: &[f32],
        offsets: &[i32],
        corners: &[i32],
        mu: f32,
        bulk: f32,
        slope: f32,
    ) -> Result<Self> {
        gpu.compile_library("elastic", ELASTIC_SHADER)?;
        let n_faces = faces.len() / 3;
        let n_hinges = hinges.len();
        let rows = n_faces.max(n_hinges);
        ensure!(
            n_vertices <= (i32::MAX as usize) / 3
                && rows.checked_mul(21).is_some_and(|v| v <= i32::MAX as usize),
            "Mesh size (n_vertices={n_vertices}, rows={rows}) exceeds 32-bit shader indexing limits"
        );
        let hinges_flat: Vec<i32> = hinges.iter().flat_map(|h| h.iter().copied()).collect();
        Ok(Self {
            n_vertices,
            n_faces,
            n_hinges,
            rows,
            mu,
            bulk,
            slope,
            p_primitives: gpu.pipeline("elastic", "elastic_primitives")?,
            p_gather: gpu.pipeline("elastic", "gather_elastic_gradient")?,
            faces: gpu.buffer_from_slice(faces)?,
            hinges: gpu.buffer_from_slice(&hinges_flat)?,
            dm_inv: gpu.buffer_from_slice(dm_inv)?,
            area: gpu.buffer_from_slice(area)?,
            bend_weights: gpu.buffer_from_slice(bend_weights)?,
            offsets: gpu.buffer_from_slice(offsets)?,
            corners: gpu.buffer_from_slice(corners)?,
            terms: gpu.alloc_zeroed(rows * 7 * 3)?,
        })
    }

    pub(crate) fn encode_add(
        &mut self,
        batch: &mut CommandBatch,
        x: &Buffer<f32>,
        base: &Buffer<f32>,
        gradient_out: &mut Buffer<f32>,
        mode: u32,
    ) {
        let ep = ElasticParams {
            n_faces: self.n_faces as u32,
            n_hinges: self.n_hinges as u32,
            mu: self.mu,
            bulk: self.bulk,
            slope: self.slope,
            mode,
        };
        batch.set_pipeline(&self.p_primitives);
        batch.set_buffer_read(0, x);
        batch.set_buffer_read(1, &self.faces);
        batch.set_buffer_read(2, &self.hinges);
        batch.set_buffer_read(3, &self.dm_inv);
        batch.set_buffer_read(4, &self.area);
        batch.set_buffer_read(5, &self.bend_weights);
        batch.set_buffer_write(6, &mut self.terms);
        batch.set_bytes(7, &ep);
        batch.dispatch_1d(self.rows, 128);

        let nv = self.n_vertices as u32;
        batch.set_pipeline(&self.p_gather);
        batch.set_buffer_read(0, base);
        batch.set_buffer_read(1, &self.terms);
        batch.set_buffer_read(2, &self.offsets);
        batch.set_buffer_read(3, &self.corners);
        batch.set_buffer_write(4, gradient_out);
        batch.set_bytes(5, &nv);
        batch.dispatch_1d(self.n_vertices, 128);
    }

    /// Synchronous evaluation of elastic gradient added onto `base` (mode: 0=both, 1=stretch, 2=bend).
    pub fn evaluate_sync(
        &mut self,
        gpu: &GpuDevice,
        x: &Buffer<f32>,
        base: &Buffer<f32>,
        out: &mut Buffer<f32>,
        mode: u32,
    ) -> Result<()> {
        let n3 = self.n_vertices * 3;
        ensure!(x.len() == n3, "x len {} != {n3}", x.len());
        ensure!(base.len() == n3, "base len {} != {n3}", base.len());
        ensure!(out.len() == n3, "out len {} != {n3}", out.len());
        ensure!(mode <= 2, "invalid elastic mode {mode}");
        submit_sync(gpu, |batch| {
            self.encode_add(batch, x, base, out, mode);
            Ok(())
        })
    }
}

/// Evaluate the device binary64-rounded `hinge_angle(y, x)` kernel on a list of `(y, x)` pairs.
pub fn eval_hinge_angles_gpu(gpu: &mut GpuDevice, pairs_yx: &[f32]) -> Result<Vec<f32>> {
    ensure!(pairs_yx.len().is_multiple_of(2), "pairs_yx length must be even");
    let count = pairs_yx.len() / 2;
    ensure!(count <= i32::MAX as usize, "pairs count exceeds 32-bit limit");
    gpu.compile_library("elastic", ELASTIC_SHADER)?;
    let p_probe = gpu.pipeline("elastic", "test_hinge_angles")?;
    let op_buf = gpu.buffer_from_slice(pairs_yx)?;
    let mut out_buf = gpu.alloc_zeroed::<f32>(count)?;
    let c_u32 = count as u32;
    submit_sync(gpu, |batch| {
        batch.set_pipeline(&p_probe);
        batch.set_buffer_read(0, &op_buf);
        batch.set_buffer_write(1, &mut out_buf);
        batch.set_bytes(2, &c_u32);
        batch.dispatch_1d(count, 64);
        Ok(())
    })?;
    Ok(out_buf.read_vec())
}

/// Scalar stretching potential on CPU (used for finite-difference gradient verification).
pub fn stretching_energy(x: &[f32], scene: &HangingClothScene, mu: f32, bulk: f32) -> f64 {
    let slope = (bulk * (1.0e-10 - 1.0) - mu) / 2.0e-10;
    let mut total = 0.0_f64;
    let n_faces = scene.faces.len() / 3;
    for r in 0..n_faces {
        let i0 = scene.faces[3 * r] as usize;
        let i1 = scene.faces[3 * r + 1] as usize;
        let i2 = scene.faces[3 * r + 2] as usize;
        let p = [x[3 * i0], x[3 * i0 + 1], x[3 * i0 + 2]];
        let a = [x[3 * i1] - p[0], x[3 * i1 + 1] - p[1], x[3 * i1 + 2] - p[2]];
        let b = [x[3 * i2] - p[0], x[3 * i2 + 1] - p[1], x[3 * i2 + 2] - p[2]];
        let dm00 = scene.geom.dm_inv[4 * r];
        let dm01 = scene.geom.dm_inv[4 * r + 1];
        let dm10 = scene.geom.dm_inv[4 * r + 2];
        let dm11 = scene.geom.dm_inv[4 * r + 3];
        let f0 = [
            a[0] * dm00 + b[0] * dm10,
            a[1] * dm00 + b[1] * dm10,
            a[2] * dm00 + b[2] * dm10,
        ];
        let f1 = [
            a[0] * dm01 + b[0] * dm11,
            a[1] * dm01 + b[1] * dm11,
            a[2] * dm01 + b[2] * dm11,
        ];
        let normal = [
            f0[1] * f1[2] - f0[2] * f1[1],
            f0[2] * f1[0] - f0[0] * f1[2],
            f0[0] * f1[1] - f0[1] * f1[0],
        ];
        let det = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
        let ratio = det.max(1.0e-20).sqrt();
        let inv = f0[0] * f0[0] + f0[1] * f0[1] + f0[2] * f0[2]
            + f1[0] * f1[0] + f1[1] * f1[1] + f1[2] * f1[2];
        let mut dens = 0.5 * mu * (inv - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0) * (ratio - 1.0);
        if det < 1.0e-20 {
            dens += (det - 1.0e-20) * slope;
        }
        total += (scene.geom.area[r] * dens) as f64;
    }
    total
}

/// Scalar signed-dihedral bending potential on CPU (used for finite-difference verification).
pub fn bending_energy(x: &[f32], scene: &HangingClothScene) -> f64 {
    let mut total = 0.0_f64;
    for (r, h) in scene.geom.hinges.iter().enumerate() {
        let p = |id: i32| {
            let i = id as usize;
            [x[3 * i], x[3 * i + 1], x[3 * i + 2]]
        };
        let (x0, x1, x2, x3) = (p(h[0]), p(h[1]), p(h[2]), p(h[3]));
        let sub = |u: [f32; 3], v: [f32; 3]| [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
        let cross = |u: [f32; 3], v: [f32; 3]| [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];

        let first = cross(sub(x2, x0), sub(x3, x0));
        let second = cross(sub(x3, x1), sub(x2, x1));
        let edge = sub(x3, x2);
        let l1 = dot(first, first);
        let l2 = dot(second, second);
        let le = dot(edge, edge);
        if l1 >= 1.0e-12 && l2 >= 1.0e-12 && le >= 1.0e-12 {
            let inv1 = l1.sqrt().recip();
            let inv2 = l2.sqrt().recip();
            let inve = le.sqrt().recip();
            let n1 = [first[0] * inv1, first[1] * inv1, first[2] * inv1];
            let n2 = [second[0] * inv2, second[1] * inv2, second[2] * inv2];
            let t = [edge[0] * inve, edge[1] * inve, edge[2] * inve];
            let sine = dot(t, cross(n1, n2));
            let cosine = dot(n1, n2);
            let angle = sine.atan2(cosine);
            total += (0.5 * scene.geom.bend_weights[r] * angle * angle) as f64;
        }
    }
    total
}

#[derive(Clone, Debug, Serialize)]
pub struct HangingClothMetrics {
    pub device: String,
    pub vertices: usize,
    pub steps: usize,
    pub dt: f64,
    pub iterations_per_step: usize,
    pub simulation_seconds: f64,
    pub max_pin_drift_m: f64,
    pub final_center_of_mass_y_m: f64,
    pub lowest_center_of_mass_y_m: f64,
}

/// Validate hanging-cloth rollout: finite coordinates, exact zero pin drift, falling CoM.
pub fn validate_hanging_rollout(
    frames: &[Vec<f32>],
    scene: &HangingClothScene,
) -> Result<(f64, f64, f64)> {
    let n = scene.n_vertices;
    for (s, frame) in frames.iter().enumerate() {
        if frame.iter().any(|v| !v.is_finite()) {
            bail!("Non-finite coordinates in hanging-cloth rollout at step {s}");
        }
    }
    let mut max_drift = 0.0_f64;
    for frame in frames {
        for v in 0..n {
            if scene.pinned[v] != 0 {
                for c in 0..3 {
                    let d = (frame[3 * v + c] - frames[0][3 * v + c]).abs() as f64;
                    if d > max_drift {
                        max_drift = d;
                    }
                }
            }
        }
    }
    if max_drift != 0.0 {
        bail!("Pinned vertex moved by {max_drift} m");
    }
    let total_mass: f64 = scene.geom.mass.iter().map(|&m| m as f64).sum();
    let com_y: Vec<f64> = frames
        .iter()
        .map(|frame| {
            let num: f64 = (0..n)
                .map(|v| (scene.geom.mass[v] as f64) * (frame[3 * v + 1] as f64))
                .sum();
            num / total_mass
        })
        .collect();
    if com_y.len() >= 2 && (com_y[1] >= com_y[0] || com_y[com_y.len() - 1] >= com_y[0]) {
        bail!(
            "Expected center of mass to fall after release (y0={}, y1={}, y_end={})",
            com_y[0],
            com_y[1],
            com_y[com_y.len() - 1]
        );
    }
    let lowest = com_y.iter().copied().fold(f64::INFINITY, f64::min);
    Ok((max_drift, *com_y.last().unwrap(), lowest))
}

/// Run the hanging-cloth implicit Euler simulation on Metal with the FP32 learned optimizer.
pub fn simulate_hanging_cloth(
    gpu: &mut GpuDevice,
    scene: &HangingClothScene,
    weights: &CheckpointWeights,
    steps: usize,
    iterations: usize,
) -> Result<(Vec<Vec<f32>>, f64)> {
    let n = scene.n_vertices;
    if scene.pinned.iter().all(|&p| p != 0) {
        let started = Instant::now();
        let frames = vec![scene.rest.clone(); steps + 1];
        return Ok((frames, started.elapsed().as_secs_f64()));
    }

    gpu.compile_library("elastic", ELASTIC_SHADER)?;
    gpu.compile_library("network_fp32", NETWORK_FP32_SHADER)?;

    let p_vertex = gpu.pipeline("elastic", "hanging_vertex_gradient")?;
    let p_step = gpu.pipeline("network_fp32", "fp32_step_candidate")?;

    let mut elastic = GpuElastic::new(
        gpu,
        n,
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
    )?;

    let mut net = Fp32Network::new(gpu, weights, n)?;
    let graph = GpuGraph::from_edges(gpu, &scene.geom.edges, n)?;

    let rest_buf = gpu.buffer_from_slice(&scene.rest)?;
    let mass_buf = gpu.buffer_from_slice(&scene.geom.mass)?;
    let pinned_buf = gpu.buffer_from_slice(&scene.pinned)?;

    let mut x_host = scene.rest.clone();
    let mut vel_host = vec![0.0_f32; n * 3];

    let mut x_buf = gpu.buffer_from_slice(&x_host)?;
    let mut next_x_buf = gpu.alloc_zeroed::<f32>(n * 3)?;
    let mut inertial_buf = gpu.alloc_zeroed::<f32>(n * 3)?;
    let mut base_grad_buf = gpu.alloc_zeroed::<f32>(n * 3)?;
    let mut grad_buf = gpu.alloc_zeroed::<f32>(n * 3)?;
    let mut update_buf = gpu.alloc_zeroed::<f32>(n * 3)?;

    let mut hist = GpuHistory::initial(gpu, n)?;
    let mut next_prev_grad = gpu.alloc_zeroed::<f32>(n * 3)?;
    let mut next_prev_update = gpu.alloc_zeroed::<f32>(n * 3)?;
    let mut next_log_scale = gpu.alloc_zeroed::<f32>(3)?;

    let vp = HangingVertexParams {
        n_vertices: n as u32,
        dt: DT_F32,
        gravity: GRAVITY,
    };
    let n_u32 = n as u32;

    let started = Instant::now();
    let mut frames = Vec::with_capacity(steps + 1);
    frames.push(x_host.clone());

    let mut inertial_host = vec![0.0_f32; n * 3];
    for _step in 0..steps {
        for v in 0..n {
            if scene.pinned[v] != 0 {
                for c in 0..3 {
                    inertial_host[3 * v + c] = scene.rest[3 * v + c];
                }
            } else {
                for c in 0..3 {
                    inertial_host[3 * v + c] = x_host[3 * v + c] + DT_F32 * vel_host[3 * v + c];
                }
            }
        }
        inertial_buf.write_slice(&inertial_host);
        x_buf.write_slice(&inertial_host);

        // Batch all `iterations` NeDO updates for this step into ONE command buffer!
        submit_sync(gpu, |batch| {
            for _iter in 0..iterations {
                // 1. Base inertia + gravity gradient
                batch.set_pipeline(&p_vertex);
                batch.set_buffer_read(0, &x_buf);
                batch.set_buffer_read(1, &inertial_buf);
                batch.set_buffer_read(2, &mass_buf);
                batch.set_buffer_write(3, &mut base_grad_buf);
                batch.set_bytes(4, &vp);
                batch.dispatch_1d(n, 128);

                // 2. Analytical stretching + bending gradient
                elastic.encode_add(batch, &x_buf, &base_grad_buf, &mut grad_buf, 0);

                // 3. FP32 neural optimizer forward pass
                net.encode_forward(
                    batch,
                    &grad_buf,
                    &hist.prev_grad,
                    &hist.prev_update,
                    &hist.log_scale,
                    &pinned_buf,
                    &graph,
                    &mut update_buf,
                    &mut next_prev_grad,
                    &mut next_log_scale,
                );

                // 4. Apply update with pin restoration and record accepted displacement
                batch.set_pipeline(&p_step);
                batch.set_buffer_read(0, &x_buf);
                batch.set_buffer_read(1, &rest_buf);
                batch.set_buffer_read(2, &update_buf);
                batch.set_buffer_read(3, &pinned_buf);
                batch.set_buffer_write(4, &mut next_x_buf);
                batch.set_buffer_write(5, &mut next_prev_update);
                batch.set_bytes(6, &n_u32);
                batch.dispatch_1d(n, 128);

                std::mem::swap(&mut x_buf, &mut next_x_buf);
                std::mem::swap(&mut hist.prev_grad, &mut next_prev_grad);
                std::mem::swap(&mut hist.prev_update, &mut next_prev_update);
                std::mem::swap(&mut hist.log_scale, &mut next_log_scale);
            }
            Ok(())
        })?;

        let candidate = x_buf.as_slice();
        for i in 0..(n * 3) {
            vel_host[i] = (candidate[i] - x_host[i]) / DT_F32;
            x_host[i] = candidate[i];
        }
        frames.push(x_host.clone());
    }

    let elapsed = started.elapsed().as_secs_f64();
    Ok((frames, elapsed))
}
