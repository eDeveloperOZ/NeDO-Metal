//! Native Metal neural optimizer implementations:
//! - `Fp32Network`: full FP32 optimizer for hanging cloth (with pinned-vertex masking).
//! - `GarmentNetwork`: FP16 hidden layers & direction head (FP32 GEMM accumulation) +
//!   FP32 physical state, global pooling, and scale controller for two-layers garment.

use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use half::f16;

use crate::gpu::{Buffer, CommandBatch, GpuDevice, Pipeline, submit_sync};
use crate::weights::CheckpointWeights;

pub const NETWORK_FP32_SHADER: &str = include_str!("../shaders/network_fp32.metal");
pub const NETWORK_FP16_SHADER: &str = include_str!("../shaders/network_fp16.metal");

pub const WIDTH: usize = 96;
pub const MLP_WIDTH: usize = 384;
pub const INIT_LOG_SCALE: f32 = -9.210_340_5; // ln(1e-4)

/// Build padded incoming neighbor indices and per-vertex degree in exact upstream order,
/// including each self-loop at the end of its row.
pub fn graph_neighbors(edges: &[[i32; 2]], n_vertices: usize) -> (Vec<i32>, Vec<i32>, usize) {
    let mut rows: Vec<Vec<i32>> = vec![Vec::new(); n_vertices];
    for &[src, dst] in edges {
        rows[dst as usize].push(src);
    }
    for &[src, dst] in edges {
        rows[src as usize].push(dst);
    }
    for (i, row) in rows.iter_mut().enumerate() {
        row.push(i as i32);
    }
    let degree: Vec<i32> = rows.iter().map(|r| r.len() as i32).collect();
    let max_deg = degree.iter().copied().max().unwrap_or(1) as usize;
    let mut indices = vec![n_vertices as i32; n_vertices * max_deg];
    for (i, row) in rows.iter().enumerate() {
        for (k, &nb) in row.iter().enumerate() {
            indices[i * max_deg + k] = nb;
        }
    }
    (indices, degree, max_deg)
}

/// GPU-resident mesh graph representation for neighbor aggregation.
pub struct GpuGraph {
    pub indices: Buffer<i32>,
    pub degree: Buffer<i32>,
    pub n_vertices: usize,
    pub max_deg: usize,
}

impl GpuGraph {
    pub fn from_edges(gpu: &GpuDevice, edges: &[[i32; 2]], n_vertices: usize) -> Result<Self> {
        let (indices, degree, max_deg) = graph_neighbors(edges, n_vertices);
        Self::from_raw(gpu, &indices, &degree, n_vertices, max_deg)
    }

    pub fn from_raw(
        gpu: &GpuDevice,
        indices: &[i32],
        degree: &[i32],
        n_vertices: usize,
        max_deg: usize,
    ) -> Result<Self> {
        ensure!(n_vertices > 0 && n_vertices <= i32::MAX as usize, "Invalid vertex count {n_vertices}");
        ensure!(max_deg > 0 && max_deg <= i32::MAX as usize, "Invalid max_deg {max_deg}");
        let expected_idx_len = n_vertices
            .checked_mul(max_deg)
            .ok_or_else(|| anyhow::anyhow!("Graph index buffer size overflow"))?;
        ensure!(
            expected_idx_len <= i32::MAX as usize,
            "Graph index buffer length {expected_idx_len} exceeds 32-bit shader indexing limit"
        );
        ensure!(
            degree.len() == n_vertices,
            "Graph degree length {} != n_vertices {n_vertices}",
            degree.len()
        );
        ensure!(
            indices.len() == expected_idx_len,
            "Graph indices length {} != n_vertices * max_deg ({expected_idx_len})",
            indices.len()
        );
        let nv_i32 = n_vertices as i32;
        let max_deg_i32 = max_deg as i32;
        for (v, &deg) in degree.iter().enumerate() {
            ensure!(
                deg >= 1 && deg <= max_deg_i32,
                "Vertex {v} degree {deg} out of valid range 1..={max_deg_i32}"
            );
            let row = &indices[v * max_deg..(v + 1) * max_deg];
            for (k, &nb) in row.iter().enumerate() {
                if (k as i32) < deg {
                    ensure!(
                        nb >= 0 && nb < nv_i32,
                        "Vertex {v} neighbor[{k}]={nb} out of bounds 0..{nv_i32}"
                    );
                } else {
                    ensure!(
                        nb == nv_i32,
                        "Vertex {v} padding slot[{k}]={nb} must equal sentinel {nv_i32}"
                    );
                }
            }
        }
        Ok(Self {
            indices: gpu.buffer_from_slice(indices)?,
            degree: gpu.buffer_from_slice(degree)?,
            n_vertices,
            max_deg,
        })
    }
}

/// GPU-resident recurrent optimizer history `(prev_grad, prev_update, log_scale)`.
pub struct GpuHistory {
    pub prev_grad: Buffer<f32>,
    pub prev_update: Buffer<f32>,
    pub log_scale: Buffer<f32>,
}

impl GpuHistory {
    pub fn initial(gpu: &GpuDevice, n_vertices: usize) -> Result<Self> {
        let init_ls = (1.0e-4_f64).ln() as f32;
        Ok(Self {
            prev_grad: gpu.alloc_zeroed(n_vertices * 3)?,
            prev_update: gpu.alloc_zeroed(n_vertices * 3)?,
            log_scale: gpu.buffer_from_slice(&[init_ls, init_ls, init_ls])?,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RmsParams {
    n_vertices: u32,
    n_groups: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LinearParams {
    m: u32,
    k: u32,
    n: u32,
    act: u32,
    add_skip: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NeighborParams {
    n_vertices: u32,
    max_deg: u32,
    width: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GemmF16Params {
    m: u32,
    k: u32,
    n: u32,
    act: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormParams {
    n_vertices: u32,
    add_skip: u32,
    save_residual: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GarmentNeighborParams {
    n_vertices: u32,
    max_deg: u32,
}

/// Full FP32 NeDO neural optimizer on Metal (used for hanging cloth and exact FP32 parity tests).
pub struct Fp32Network {
    n_vertices: usize,
    rms_groups: usize,
    // Pipelines
    p_rms_peak: Pipeline,
    p_rms_peak_fin: Pipeline,
    p_rms_sumsq: Pipeline,
    p_rms_fin: Pipeline,
    p_build_feat: Pipeline,
    p_linear: Pipeline,
    p_layernorm: Pipeline,
    p_neighbor: Pipeline,
    p_pool: Pipeline,
    p_scale_head: Pipeline,
    p_apply_scale: Pipeline,
    // Weights (FP32)
    in0_w: Buffer<f32>,
    in0_b: Buffer<f32>,
    in2_w: Buffer<f32>,
    in2_b: Buffer<f32>,
    norm1_w: Buffer<f32>,
    norm1_b: Buffer<f32>,
    proj_w: Buffer<f32>,
    proj_b: Buffer<f32>,
    norm2_w: Buffer<f32>,
    norm2_b: Buffer<f32>,
    mlp0_w: Buffer<f32>,
    mlp0_b: Buffer<f32>,
    mlp2_w: Buffer<f32>,
    mlp2_b: Buffer<f32>,
    out_norm_w: Buffer<f32>,
    out_norm_b: Buffer<f32>,
    dir0_w: Buffer<f32>,
    dir0_b: Buffer<f32>,
    dir2_w: Buffer<f32>,
    dir2_b: Buffer<f32>,
    scale0_w: Buffer<f32>,
    scale0_b: Buffer<f32>,
    scale2_w: Buffer<f32>,
    scale2_b: Buffer<f32>,
    // Persistent scratch buffers
    group_peak: Buffer<f32>,
    group_free: Buffer<u32>,
    group_sum: Buffer<f32>,
    stats: Buffer<f32>,
    features: Buffer<f32>,
    buf_a: Buffer<f32>,
    buf_b: Buffer<f32>,
    buf_c: Buffer<f32>,
    mlp_hidden: Buffer<f32>,
    direction: Buffer<f32>,
    pooled: Buffer<f32>,
    dummy_skip: Buffer<f32>,
}

impl Fp32Network {
    pub fn new(gpu: &mut GpuDevice, weights: &CheckpointWeights, n_vertices: usize) -> Result<Self> {
        ensure!(
            n_vertices > 0 && n_vertices.checked_mul(MLP_WIDTH).is_some_and(|v| v <= i32::MAX as usize),
            "Vertex count {n_vertices} exceeds 32-bit shader indexing limits"
        );
        gpu.compile_library("network_fp32", NETWORK_FP32_SHADER)?;
        let rms_groups = n_vertices.div_ceil(256).clamp(1, 256);

        Ok(Self {
            n_vertices,
            rms_groups,
            p_rms_peak: gpu.pipeline("network_fp32", "fp32_rms_peak")?,
            p_rms_peak_fin: gpu.pipeline("network_fp32", "fp32_rms_peak_finalize")?,
            p_rms_sumsq: gpu.pipeline("network_fp32", "fp32_rms_sumsq")?,
            p_rms_fin: gpu.pipeline("network_fp32", "fp32_rms_finalize")?,
            p_build_feat: gpu.pipeline("network_fp32", "fp32_build_features")?,
            p_linear: gpu.pipeline("network_fp32", "fp32_linear")?,
            p_layernorm: gpu.pipeline("network_fp32", "fp32_layernorm_96")?,
            p_neighbor: gpu.pipeline("network_fp32", "fp32_neighbor_mean")?,
            p_pool: gpu.pipeline("network_fp32", "fp32_pool_mean_96")?,
            p_scale_head: gpu.pipeline("network_fp32", "fp32_scale_head")?,
            p_apply_scale: gpu.pipeline("network_fp32", "fp32_apply_scale")?,
            in0_w: gpu.buffer_from_slice(weights.get_f32("input_encoder.0.weight")?)?,
            in0_b: gpu.buffer_from_slice(weights.get_f32("input_encoder.0.bias")?)?,
            in2_w: gpu.buffer_from_slice(weights.get_f32("input_encoder.2.weight")?)?,
            in2_b: gpu.buffer_from_slice(weights.get_f32("input_encoder.2.bias")?)?,
            norm1_w: gpu.buffer_from_slice(weights.get_f32("blocks.0.norm1.weight")?)?,
            norm1_b: gpu.buffer_from_slice(weights.get_f32("blocks.0.norm1.bias")?)?,
            proj_w: gpu.buffer_from_slice(weights.get_f32("blocks.0.projection.weight")?)?,
            proj_b: gpu.buffer_from_slice(weights.get_f32("blocks.0.projection.bias")?)?,
            norm2_w: gpu.buffer_from_slice(weights.get_f32("blocks.0.norm2.weight")?)?,
            norm2_b: gpu.buffer_from_slice(weights.get_f32("blocks.0.norm2.bias")?)?,
            mlp0_w: gpu.buffer_from_slice(weights.get_f32("blocks.0.mlp.0.weight")?)?,
            mlp0_b: gpu.buffer_from_slice(weights.get_f32("blocks.0.mlp.0.bias")?)?,
            mlp2_w: gpu.buffer_from_slice(weights.get_f32("blocks.0.mlp.2.weight")?)?,
            mlp2_b: gpu.buffer_from_slice(weights.get_f32("blocks.0.mlp.2.bias")?)?,
            out_norm_w: gpu.buffer_from_slice(weights.get_f32("output_norm.weight")?)?,
            out_norm_b: gpu.buffer_from_slice(weights.get_f32("output_norm.bias")?)?,
            dir0_w: gpu.buffer_from_slice(weights.get_f32("direction_head.0.weight")?)?,
            dir0_b: gpu.buffer_from_slice(weights.get_f32("direction_head.0.bias")?)?,
            dir2_w: gpu.buffer_from_slice(weights.get_f32("direction_head.2.weight")?)?,
            dir2_b: gpu.buffer_from_slice(weights.get_f32("direction_head.2.bias")?)?,
            scale0_w: gpu.buffer_from_slice(weights.get_f32("scale_head.0.weight")?)?,
            scale0_b: gpu.buffer_from_slice(weights.get_f32("scale_head.0.bias")?)?,
            scale2_w: gpu.buffer_from_slice(weights.get_f32("scale_head.2.weight")?)?,
            scale2_b: gpu.buffer_from_slice(weights.get_f32("scale_head.2.bias")?)?,
            group_peak: gpu.alloc_zeroed(rms_groups)?,
            group_free: gpu.alloc_zeroed(rms_groups)?,
            group_sum: gpu.alloc_zeroed(rms_groups)?,
            stats: gpu.alloc_zeroed(4)?,
            features: gpu.alloc_zeroed(n_vertices * 9)?,
            buf_a: gpu.alloc_zeroed(n_vertices * WIDTH)?,
            buf_b: gpu.alloc_zeroed(n_vertices * WIDTH)?,
            buf_c: gpu.alloc_zeroed(n_vertices * WIDTH)?,
            mlp_hidden: gpu.alloc_zeroed(n_vertices * MLP_WIDTH)?,
            direction: gpu.alloc_zeroed(n_vertices * 3)?,
            pooled: gpu.alloc_zeroed(WIDTH)?,
            dummy_skip: gpu.alloc_zeroed(4)?,
        })
    }

    /// Encode one complete FP32 optimizer forward pass into `batch`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_forward(
        &mut self,
        batch: &mut CommandBatch,
        gradient: &Buffer<f32>,
        prev_grad: &Buffer<f32>,
        prev_update: &Buffer<f32>,
        log_scale_in: &Buffer<f32>,
        pinned: &Buffer<u8>,
        graph: &GpuGraph,
        update_out: &mut Buffer<f32>,
        raw_out: &mut Buffer<f32>,
        log_scale_out: &mut Buffer<f32>,
    ) {
        let n = self.n_vertices;
        let rms_p = RmsParams {
            n_vertices: n as u32,
            n_groups: self.rms_groups as u32,
        };

        // 1. RMS peak + raw masking
        batch.set_pipeline(&self.p_rms_peak);
        batch.set_buffer_read(0, gradient);
        batch.set_buffer_read(1, pinned);
        batch.set_buffer_write(2, raw_out);
        batch.set_buffer_write(3, &mut self.group_peak);
        batch.set_buffer_write(4, &mut self.group_free);
        batch.set_bytes(5, &rms_p);
        batch.dispatch_threadgroups((self.rms_groups, 1, 1), (256, 1, 1));

        batch.set_pipeline(&self.p_rms_peak_fin);
        batch.set_buffer_read(0, &self.group_peak);
        batch.set_buffer_read(1, &self.group_free);
        batch.set_buffer_write(2, &mut self.stats);
        batch.set_bytes(3, &rms_p);
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1));

        // 2. RMS sum of squares
        batch.set_pipeline(&self.p_rms_sumsq);
        batch.set_buffer_read(0, raw_out);
        batch.set_buffer_read(1, &self.stats);
        batch.set_buffer_write(2, &mut self.group_sum);
        batch.set_bytes(3, &rms_p);
        batch.dispatch_threadgroups((self.rms_groups, 1, 1), (256, 1, 1));

        batch.set_pipeline(&self.p_rms_fin);
        batch.set_buffer_read(0, &self.group_sum);
        batch.set_buffer_write(1, &mut self.stats);
        batch.set_bytes(2, &rms_p);
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1));

        // 3. Build 9-channel features
        let n_u32 = n as u32;
        batch.set_pipeline(&self.p_build_feat);
        batch.set_buffer_read(0, raw_out);
        batch.set_buffer_read(1, prev_grad);
        batch.set_buffer_read(2, prev_update);
        batch.set_buffer_read(3, log_scale_in);
        batch.set_buffer_read(4, pinned);
        batch.set_buffer_read(5, &self.stats);
        batch.set_buffer_write(6, &mut self.features);
        batch.set_bytes(7, &n_u32);
        batch.dispatch_1d(n, 128);

        // 4. Input encoder: 9 -> 96 (SiLU) -> 96
        encode_linear_fp32(
            &self.p_linear,
            n,
            batch,
            &self.features,
            &self.in0_w,
            &self.in0_b,
            &self.dummy_skip,
            &mut self.buf_a,
            9,
            WIDTH,
            1,
            0,
        );
        encode_linear_fp32(
            &self.p_linear,
            n,
            batch,
            &self.buf_a,
            &self.in2_w,
            &self.in2_b,
            &self.dummy_skip,
            &mut self.buf_b, // x
            WIDTH,
            WIDTH,
            0,
            0,
        );

        // 5. Block 0: norm1 -> neighbor_mean -> projection + x
        batch.set_pipeline(&self.p_layernorm);
        batch.set_buffer_read(0, &self.buf_b);
        batch.set_buffer_read(1, &self.norm1_w);
        batch.set_buffer_read(2, &self.norm1_b);
        batch.set_buffer_write(3, &mut self.buf_a);
        batch.set_bytes(4, &n_u32);
        batch.dispatch_1d(n * 32, 256);

        let nb_p = NeighborParams {
            n_vertices: n as u32,
            max_deg: graph.max_deg as u32,
            width: WIDTH as u32,
        };
        batch.set_pipeline(&self.p_neighbor);
        batch.set_buffer_read(0, &self.buf_a);
        batch.set_buffer_read(1, &graph.indices);
        batch.set_buffer_read(2, &graph.degree);
        batch.set_buffer_write(3, &mut self.buf_c);
        batch.set_bytes(4, &nb_p);
        batch.dispatch_1d(n * WIDTH, 128);

        // buf_a = x + projection(mean)
        encode_linear_fp32(
            &self.p_linear,
            n,
            batch,
            &self.buf_c,
            &self.proj_w,
            &self.proj_b,
            &self.buf_b,
            &mut self.buf_a,
            WIDTH,
            WIDTH,
            0,
            1,
        );

        // 6. Block 0 MLP: norm2 -> 96->384 (GELU) -> 384->96 + residual(buf_a)
        batch.set_pipeline(&self.p_layernorm);
        batch.set_buffer_read(0, &self.buf_a);
        batch.set_buffer_read(1, &self.norm2_w);
        batch.set_buffer_read(2, &self.norm2_b);
        batch.set_buffer_write(3, &mut self.buf_b);
        batch.set_bytes(4, &n_u32);
        batch.dispatch_1d(n * 32, 256);

        encode_linear_fp32(
            &self.p_linear,
            n,
            batch,
            &self.buf_b,
            &self.mlp0_w,
            &self.mlp0_b,
            &self.dummy_skip,
            &mut self.mlp_hidden,
            WIDTH,
            MLP_WIDTH,
            2,
            0,
        );

        encode_linear_fp32(
            &self.p_linear,
            n,
            batch,
            &self.mlp_hidden,
            &self.mlp2_w,
            &self.mlp2_b,
            &self.buf_a,
            &mut self.buf_b,
            MLP_WIDTH,
            WIDTH,
            0,
            1,
        );

        // 7. output_norm -> hidden (buf_a)
        batch.set_pipeline(&self.p_layernorm);
        batch.set_buffer_read(0, &self.buf_b);
        batch.set_buffer_read(1, &self.out_norm_w);
        batch.set_buffer_read(2, &self.out_norm_b);
        batch.set_buffer_write(3, &mut self.buf_a);
        batch.set_bytes(4, &n_u32);
        batch.dispatch_1d(n * 32, 256);

        // 8. Direction head: 96 -> 96 (SiLU) -> 3 (tanh)
        encode_linear_fp32(
            &self.p_linear,
            n,
            batch,
            &self.buf_a,
            &self.dir0_w,
            &self.dir0_b,
            &self.dummy_skip,
            &mut self.buf_b,
            WIDTH,
            WIDTH,
            1,
            0,
        );
        encode_linear_fp32(
            &self.p_linear,
            n,
            batch,
            &self.buf_b,
            &self.dir2_w,
            &self.dir2_b,
            &self.dummy_skip,
            &mut self.direction,
            WIDTH,
            3,
            3,
            0,
        );

        // 9. Pool mean -> scale_head -> log_scale_out
        batch.set_pipeline(&self.p_pool);
        batch.set_buffer_read(0, &self.buf_a);
        batch.set_buffer_write(1, &mut self.pooled);
        batch.set_bytes(2, &n_u32);
        batch.dispatch_1d(WIDTH, 96);

        batch.set_pipeline(&self.p_scale_head);
        batch.set_buffer_read(0, &self.pooled);
        batch.set_buffer_read(1, &self.scale0_w);
        batch.set_buffer_read(2, &self.scale0_b);
        batch.set_buffer_read(3, &self.scale2_w);
        batch.set_buffer_read(4, &self.scale2_b);
        batch.set_buffer_read(5, log_scale_in);
        batch.set_buffer_write(6, log_scale_out);
        batch.dispatch_threadgroups((1, 1, 1), (96, 1, 1));

        // 10. update = exp(log_scale_out) * direction
        batch.set_pipeline(&self.p_apply_scale);
        batch.set_buffer_read(0, &self.direction);
        batch.set_buffer_read(1, log_scale_out);
        batch.set_buffer_write(2, update_out);
        batch.set_bytes(3, &n_u32);
        batch.dispatch_1d(n, 128);
    }

    /// Synchronous convenience wrapper for tests and external callers (validates all buffer lengths).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_sync(
        &mut self,
        gpu: &GpuDevice,
        gradient: &Buffer<f32>,
        prev_grad: &Buffer<f32>,
        prev_update: &Buffer<f32>,
        log_scale_in: &Buffer<f32>,
        pinned: &Buffer<u8>,
        graph: &GpuGraph,
        update_out: &mut Buffer<f32>,
        raw_out: &mut Buffer<f32>,
        log_scale_out: &mut Buffer<f32>,
    ) -> Result<()> {
        validate_network_io(
            self.n_vertices,
            gradient,
            prev_grad,
            prev_update,
            log_scale_in,
            pinned,
            graph,
            update_out,
            raw_out,
            log_scale_out,
        )?;
        submit_sync(gpu, |batch| {
            self.encode_forward(
                batch,
                gradient,
                prev_grad,
                prev_update,
                log_scale_in,
                pinned,
                graph,
                update_out,
                raw_out,
                log_scale_out,
            );
            Ok(())
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_network_io(
    n: usize,
    gradient: &Buffer<f32>,
    prev_grad: &Buffer<f32>,
    prev_update: &Buffer<f32>,
    log_scale_in: &Buffer<f32>,
    pinned: &Buffer<u8>,
    graph: &GpuGraph,
    update_out: &Buffer<f32>,
    raw_out: &Buffer<f32>,
    log_scale_out: &Buffer<f32>,
) -> Result<()> {
    let n3 = n * 3;
    ensure!(gradient.len() == n3, "gradient len {} != {n3}", gradient.len());
    ensure!(prev_grad.len() == n3, "prev_grad len {} != {n3}", prev_grad.len());
    ensure!(prev_update.len() == n3, "prev_update len {} != {n3}", prev_update.len());
    ensure!(log_scale_in.len() == 3, "log_scale_in len {} != 3", log_scale_in.len());
    ensure!(pinned.len() == n, "pinned len {} != {n}", pinned.len());
    ensure!(graph.n_vertices == n, "graph vertices {} != {n}", graph.n_vertices);
    ensure!(update_out.len() == n3, "update_out len {} != {n3}", update_out.len());
    ensure!(raw_out.len() == n3, "raw_out len {} != {n3}", raw_out.len());
    ensure!(log_scale_out.len() == 3, "log_scale_out len {} != 3", log_scale_out.len());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_linear_fp32(
    p_linear: &Pipeline,
    n_vertices: usize,
    batch: &mut CommandBatch,
    x: &Buffer<f32>,
    w: &Buffer<f32>,
    b: &Buffer<f32>,
    skip: &Buffer<f32>,
    out: &mut Buffer<f32>,
    k: usize,
    n: usize,
    act: u32,
    add_skip: u32,
) {
    let lp = LinearParams {
        m: n_vertices as u32,
        k: k as u32,
        n: n as u32,
        act,
        add_skip,
    };
    batch.set_pipeline(p_linear);
    batch.set_buffer_read(0, x);
    batch.set_buffer_read(1, w);
    batch.set_buffer_read(2, b);
    batch.set_buffer_read(3, skip);
    batch.set_buffer_write(4, out);
    batch.set_bytes(5, &lp);
    batch.dispatch_1d(n_vertices * n, 128);
}

/// FP16-hidden / FP32-accumulate / FP32-state NeDO garment optimizer for Two layers.
pub struct GarmentNetwork {
    n_vertices: usize,
    rms_groups: usize,
    // Pipelines (RMS + scale head shared from network_fp32)
    p_rms_peak: Pipeline,
    p_rms_peak_fin: Pipeline,
    p_rms_sumsq: Pipeline,
    p_rms_fin: Pipeline,
    p_scale_head: Pipeline,
    // FP16 garment pipelines
    p_build_feat_f16: Pipeline,
    p_lin_9_96_silu: Pipeline,
    p_lin_96_3_tanh: Pipeline,
    p_gemm_f16: Pipeline,
    p_normalize: Pipeline,
    p_neighbor_mean: Pipeline,
    p_pool_rows: Pipeline,
    p_pool_blocks: Pipeline,
    p_pool_fin: Pipeline,
    p_pool_small: Pipeline,
    // FP16 weights (pre-transposed [K, N] for simdgroup GEMM layers)
    in0_w: Buffer<f16>,     // [96, 9]
    in0_b: Buffer<f16>,     // [96]
    in2_wt: Buffer<f16>,    // [96, 96] transposed
    in2_b: Buffer<f16>,     // [96]
    norm1_w: Buffer<f16>,   // [96]
    norm1_b: Buffer<f16>,   // [96]
    proj_wt: Buffer<f16>,   // [96, 96] transposed
    proj_b: Buffer<f16>,    // [96]
    norm2_w: Buffer<f16>,   // [96]
    norm2_b: Buffer<f16>,   // [96]
    mlp0_wt: Buffer<f16>,   // [96, 384] transposed
    mlp0_b: Buffer<f16>,    // [384]
    mlp2_wt: Buffer<f16>,   // [384, 96] transposed
    mlp2_b: Buffer<f16>,    // [96]
    out_norm_w: Buffer<f16>,
    out_norm_b: Buffer<f16>,
    dir0_wt: Buffer<f16>,   // [96, 96] transposed
    dir0_b: Buffer<f16>,    // [96]
    dir2_w: Buffer<f16>,    // [3, 96]
    dir2_b: Buffer<f16>,    // [3]
    // FP32 scale head weights
    scale0_w: Buffer<f32>,
    scale0_b: Buffer<f32>,
    scale2_w: Buffer<f32>,
    scale2_b: Buffer<f32>,
    // Persistent scratch buffers
    group_peak: Buffer<f32>,
    group_free: Buffer<u32>,
    group_sum: Buffer<f32>,
    stats: Buffer<f32>,
    features_f16: Buffer<f16>,
    buf_a: Buffer<f16>,
    buf_b: Buffer<f16>,
    buf_c: Buffer<f16>,
    residual: Buffer<f16>,
    mlp_hidden: Buffer<f16>,
    pool_partial: Buffer<f32>,
    pool_sums: Buffer<f32>,
    pooled: Buffer<f32>,
    dummy_f16: Buffer<f16>,
}

impl GarmentNetwork {
    pub fn new(gpu: &mut GpuDevice, weights: &CheckpointWeights, n_vertices: usize) -> Result<Self> {
        ensure!(
            n_vertices > 0 && n_vertices.checked_mul(MLP_WIDTH).is_some_and(|v| v <= i32::MAX as usize),
            "Vertex count {n_vertices} exceeds 32-bit shader indexing limits"
        );
        gpu.compile_library("network_fp32", NETWORK_FP32_SHADER)?;
        gpu.compile_library("network_fp16", NETWORK_FP16_SHADER)?;
        let rms_groups = n_vertices.div_ceil(256).clamp(1, 256);

        Ok(Self {
            n_vertices,
            rms_groups,
            p_rms_peak: gpu.pipeline("network_fp32", "fp32_rms_peak")?,
            p_rms_peak_fin: gpu.pipeline("network_fp32", "fp32_rms_peak_finalize")?,
            p_rms_sumsq: gpu.pipeline("network_fp32", "fp32_rms_sumsq")?,
            p_rms_fin: gpu.pipeline("network_fp32", "fp32_rms_finalize")?,
            p_scale_head: gpu.pipeline("network_fp32", "fp32_scale_head")?,
            p_build_feat_f16: gpu.pipeline("network_fp16", "garment_build_features_f16")?,
            p_lin_9_96_silu: gpu.pipeline("network_fp16", "garment_linear_9_to_96_silu")?,
            p_lin_96_3_tanh: gpu.pipeline("network_fp16", "garment_linear_96_to_3_tanh")?,
            p_gemm_f16: gpu.pipeline("network_fp16", "garment_gemm_f16_acc_f32")?,
            p_normalize: gpu.pipeline("network_fp16", "garment_normalize")?,
            p_neighbor_mean: gpu.pipeline("network_fp16", "garment_neighbor_mean")?,
            p_pool_rows: gpu.pipeline("network_fp16", "garment_pool_rows")?,
            p_pool_blocks: gpu.pipeline("network_fp16", "garment_pool_blocks")?,
            p_pool_fin: gpu.pipeline("network_fp16", "garment_pool_finalize")?,
            p_pool_small: gpu.pipeline("network_fp16", "garment_pool_small")?,
            in0_w: gpu.buffer_from_slice(&weights.get_f16("input_encoder.0.weight")?)?,
            in0_b: gpu.buffer_from_slice(&weights.get_f16("input_encoder.0.bias")?)?,
            in2_wt: gpu.buffer_from_slice(&weights.get_f16_transposed(
                "input_encoder.2.weight",
                WIDTH,
                WIDTH,
            )?)?,
            in2_b: gpu.buffer_from_slice(&weights.get_f16("input_encoder.2.bias")?)?,
            norm1_w: gpu.buffer_from_slice(&weights.get_f16("blocks.0.norm1.weight")?)?,
            norm1_b: gpu.buffer_from_slice(&weights.get_f16("blocks.0.norm1.bias")?)?,
            proj_wt: gpu.buffer_from_slice(&weights.get_f16_transposed(
                "blocks.0.projection.weight",
                WIDTH,
                WIDTH,
            )?)?,
            proj_b: gpu.buffer_from_slice(&weights.get_f16("blocks.0.projection.bias")?)?,
            norm2_w: gpu.buffer_from_slice(&weights.get_f16("blocks.0.norm2.weight")?)?,
            norm2_b: gpu.buffer_from_slice(&weights.get_f16("blocks.0.norm2.bias")?)?,
            mlp0_wt: gpu.buffer_from_slice(&weights.get_f16_transposed(
                "blocks.0.mlp.0.weight",
                MLP_WIDTH,
                WIDTH,
            )?)?,
            mlp0_b: gpu.buffer_from_slice(&weights.get_f16("blocks.0.mlp.0.bias")?)?,
            mlp2_wt: gpu.buffer_from_slice(&weights.get_f16_transposed(
                "blocks.0.mlp.2.weight",
                WIDTH,
                MLP_WIDTH,
            )?)?,
            mlp2_b: gpu.buffer_from_slice(&weights.get_f16("blocks.0.mlp.2.bias")?)?,
            out_norm_w: gpu.buffer_from_slice(&weights.get_f16("output_norm.weight")?)?,
            out_norm_b: gpu.buffer_from_slice(&weights.get_f16("output_norm.bias")?)?,
            dir0_wt: gpu.buffer_from_slice(&weights.get_f16_transposed(
                "direction_head.0.weight",
                WIDTH,
                WIDTH,
            )?)?,
            dir0_b: gpu.buffer_from_slice(&weights.get_f16("direction_head.0.bias")?)?,
            dir2_w: gpu.buffer_from_slice(&weights.get_f16("direction_head.2.weight")?)?,
            dir2_b: gpu.buffer_from_slice(&weights.get_f16("direction_head.2.bias")?)?,
            scale0_w: gpu.buffer_from_slice(weights.get_f32("scale_head.0.weight")?)?,
            scale0_b: gpu.buffer_from_slice(weights.get_f32("scale_head.0.bias")?)?,
            scale2_w: gpu.buffer_from_slice(weights.get_f32("scale_head.2.weight")?)?,
            scale2_b: gpu.buffer_from_slice(weights.get_f32("scale_head.2.bias")?)?,
            group_peak: gpu.alloc_zeroed(rms_groups)?,
            group_free: gpu.alloc_zeroed(rms_groups)?,
            group_sum: gpu.alloc_zeroed(rms_groups)?,
            stats: gpu.alloc_zeroed(4)?,
            features_f16: gpu.alloc_zeroed(n_vertices * 9)?,
            buf_a: gpu.alloc_zeroed(n_vertices * WIDTH)?,
            buf_b: gpu.alloc_zeroed(n_vertices * WIDTH)?,
            buf_c: gpu.alloc_zeroed(n_vertices * WIDTH)?,
            residual: gpu.alloc_zeroed(n_vertices * WIDTH)?,
            mlp_hidden: gpu.alloc_zeroed(n_vertices * MLP_WIDTH)?,
            pool_partial: gpu.alloc_zeroed(1024 * WIDTH)?,
            pool_sums: gpu.alloc_zeroed(32 * WIDTH)?,
            pooled: gpu.alloc_zeroed(WIDTH)?,
            dummy_f16: gpu.alloc_zeroed(4)?,
        })
    }

    /// Encode one complete FP16 garment optimizer forward pass into `batch`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_forward(
        &mut self,
        batch: &mut CommandBatch,
        gradient: &Buffer<f32>,
        prev_grad: &Buffer<f32>,
        prev_update: &Buffer<f32>,
        log_scale_in: &Buffer<f32>,
        pinned: &Buffer<u8>,
        graph: &GpuGraph,
        update_out: &mut Buffer<f32>,
        raw_out: &mut Buffer<f32>,
        log_scale_out: &mut Buffer<f32>,
    ) {
        let n = self.n_vertices;
        let n_u32 = n as u32;
        let rms_p = RmsParams {
            n_vertices: n_u32,
            n_groups: self.rms_groups as u32,
        };

        // 1. FP32 RMS peak, sumsq, finalize
        batch.set_pipeline(&self.p_rms_peak);
        batch.set_buffer_read(0, gradient);
        batch.set_buffer_read(1, pinned);
        batch.set_buffer_write(2, raw_out);
        batch.set_buffer_write(3, &mut self.group_peak);
        batch.set_buffer_write(4, &mut self.group_free);
        batch.set_bytes(5, &rms_p);
        batch.dispatch_threadgroups((self.rms_groups, 1, 1), (256, 1, 1));

        batch.set_pipeline(&self.p_rms_peak_fin);
        batch.set_buffer_read(0, &self.group_peak);
        batch.set_buffer_read(1, &self.group_free);
        batch.set_buffer_write(2, &mut self.stats);
        batch.set_bytes(3, &rms_p);
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1));

        batch.set_pipeline(&self.p_rms_sumsq);
        batch.set_buffer_read(0, raw_out);
        batch.set_buffer_read(1, &self.stats);
        batch.set_buffer_write(2, &mut self.group_sum);
        batch.set_bytes(3, &rms_p);
        batch.dispatch_threadgroups((self.rms_groups, 1, 1), (256, 1, 1));

        batch.set_pipeline(&self.p_rms_fin);
        batch.set_buffer_read(0, &self.group_sum);
        batch.set_buffer_write(1, &mut self.stats);
        batch.set_bytes(2, &rms_p);
        batch.dispatch_threadgroups((1, 1, 1), (256, 1, 1));

        // 2. Build FP16 features
        batch.set_pipeline(&self.p_build_feat_f16);
        batch.set_buffer_read(0, raw_out);
        batch.set_buffer_read(1, prev_grad);
        batch.set_buffer_read(2, prev_update);
        batch.set_buffer_read(3, log_scale_in);
        batch.set_buffer_read(4, pinned);
        batch.set_buffer_read(5, &self.stats);
        batch.set_buffer_write(6, &mut self.features_f16);
        batch.set_bytes(7, &n_u32);
        batch.dispatch_1d(n, 128);

        // 3. Input encoder: 9 -> 96 (SiLU) -> 96 => buf_b (x)
        batch.set_pipeline(&self.p_lin_9_96_silu);
        batch.set_buffer_read(0, &self.features_f16);
        batch.set_buffer_read(1, &self.in0_w);
        batch.set_buffer_read(2, &self.in0_b);
        batch.set_buffer_write(3, &mut self.buf_a);
        batch.set_bytes(4, &n_u32);
        batch.dispatch_1d(n * WIDTH, 128);

        encode_gemm_f16(
            &self.p_gemm_f16,
            n,
            batch,
            &self.buf_a,
            &self.in2_wt,
            &self.in2_b,
            &mut self.buf_b, // x
            WIDTH,
            WIDTH,
            0,
        );

        // 4. norm1(x) -> buf_a, then neighbor_mean(buf_a) -> buf_c
        encode_norm_f16(
            &self.p_normalize,
            n,
            batch,
            &self.buf_b,
            &self.buf_b,
            &self.norm1_w,
            &self.norm1_b,
            &mut self.buf_a,
            &mut self.dummy_f16,
            false,
            false,
        );

        let nb_p = GarmentNeighborParams {
            n_vertices: n_u32,
            max_deg: graph.max_deg as u32,
        };
        batch.set_pipeline(&self.p_neighbor_mean);
        batch.set_buffer_read(0, &self.buf_a);
        batch.set_buffer_read(1, &graph.indices);
        batch.set_buffer_read(2, &graph.degree);
        batch.set_buffer_write(3, &mut self.buf_c);
        batch.set_bytes(4, &nb_p);
        batch.dispatch_1d(n * 24, 128);

        // 5. projection(neighbors) -> buf_a; fused norm2(buf_a + x) -> buf_c, save residual
        encode_gemm_f16(
            &self.p_gemm_f16,
            n,
            batch,
            &self.buf_c,
            &self.proj_wt,
            &self.proj_b,
            &mut self.buf_a,
            WIDTH,
            WIDTH,
            0,
        );

        encode_norm_f16(
            &self.p_normalize,
            n,
            batch,
            &self.buf_a,
            &self.buf_b,
            &self.norm2_w,
            &self.norm2_b,
            &mut self.buf_c,
            &mut self.residual,
            true,
            true,
        );

        // 6. MLP: 96 -> 384 (GELU) -> 96; fused output_norm(mlp2 + residual) -> buf_a (hidden)
        encode_gemm_f16(
            &self.p_gemm_f16,
            n,
            batch,
            &self.buf_c,
            &self.mlp0_wt,
            &self.mlp0_b,
            &mut self.mlp_hidden,
            WIDTH,
            MLP_WIDTH,
            2,
        );
        encode_gemm_f16(
            &self.p_gemm_f16,
            n,
            batch,
            &self.mlp_hidden,
            &self.mlp2_wt,
            &self.mlp2_b,
            &mut self.buf_b,
            MLP_WIDTH,
            WIDTH,
            0,
        );
        encode_norm_f16(
            &self.p_normalize,
            n,
            batch,
            &self.buf_b,
            &self.residual,
            &self.out_norm_w,
            &self.out_norm_b,
            &mut self.buf_a, // hidden
            &mut self.dummy_f16,
            true,
            false,
        );

        // 7. FP32 global pooling -> pooled[96] -> FP32 scale_head -> log_scale_out
        if n >= 8192 {
            batch.set_pipeline(&self.p_pool_rows);
            batch.set_buffer_read(0, &self.buf_a);
            batch.set_buffer_write(1, &mut self.pool_partial);
            batch.set_bytes(2, &n_u32);
            batch.dispatch_1d(1024 * 24, 128);

            batch.set_pipeline(&self.p_pool_blocks);
            batch.set_buffer_read(0, &self.pool_partial);
            batch.set_buffer_write(1, &mut self.pool_sums);
            batch.dispatch_1d(32 * WIDTH * 32, 128);

            batch.set_pipeline(&self.p_pool_fin);
            batch.set_buffer_read(0, &self.pool_sums);
            batch.set_buffer_write(1, &mut self.pooled);
            batch.set_bytes(2, &n_u32);
            batch.dispatch_1d(WIDTH, 96);
        } else {
            batch.set_pipeline(&self.p_pool_small);
            batch.set_buffer_read(0, &self.buf_a);
            batch.set_buffer_write(1, &mut self.pooled);
            batch.set_bytes(2, &n_u32);
            batch.dispatch_1d(WIDTH, 96);
        }

        batch.set_pipeline(&self.p_scale_head);
        batch.set_buffer_read(0, &self.pooled);
        batch.set_buffer_read(1, &self.scale0_w);
        batch.set_buffer_read(2, &self.scale0_b);
        batch.set_buffer_read(3, &self.scale2_w);
        batch.set_buffer_read(4, &self.scale2_b);
        batch.set_buffer_read(5, log_scale_in);
        batch.set_buffer_write(6, log_scale_out);
        batch.dispatch_threadgroups((1, 1, 1), (96, 1, 1));

        // 8. Direction head: 96 -> 96 (SiLU) -> 3 (tanh) * exp(log_scale_out) -> update_out
        encode_gemm_f16(
            &self.p_gemm_f16,
            n,
            batch,
            &self.buf_a,
            &self.dir0_wt,
            &self.dir0_b,
            &mut self.buf_b,
            WIDTH,
            WIDTH,
            1,
        );

        batch.set_pipeline(&self.p_lin_96_3_tanh);
        batch.set_buffer_read(0, &self.buf_b);
        batch.set_buffer_read(1, &self.dir2_w);
        batch.set_buffer_read(2, &self.dir2_b);
        batch.set_buffer_read(3, log_scale_out);
        batch.set_buffer_write(4, update_out);
        batch.set_bytes(5, &n_u32);
        batch.dispatch_1d(n * 32, 256);
    }

    /// Synchronous convenience wrapper for tests and isolated network benchmarking (validates all buffer lengths).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_sync(
        &mut self,
        gpu: &GpuDevice,
        gradient: &Buffer<f32>,
        prev_grad: &Buffer<f32>,
        prev_update: &Buffer<f32>,
        log_scale_in: &Buffer<f32>,
        pinned: &Buffer<u8>,
        graph: &GpuGraph,
        update_out: &mut Buffer<f32>,
        raw_out: &mut Buffer<f32>,
        log_scale_out: &mut Buffer<f32>,
    ) -> Result<()> {
        validate_network_io(
            self.n_vertices,
            gradient,
            prev_grad,
            prev_update,
            log_scale_in,
            pinned,
            graph,
            update_out,
            raw_out,
            log_scale_out,
        )?;
        submit_sync(gpu, |batch| {
            self.encode_forward(
                batch,
                gradient,
                prev_grad,
                prev_update,
                log_scale_in,
                pinned,
                graph,
                update_out,
                raw_out,
                log_scale_out,
            );
            Ok(())
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_gemm_f16(
    p_gemm_f16: &Pipeline,
    n_vertices: usize,
    batch: &mut CommandBatch,
    a: &Buffer<f16>,
    b: &Buffer<f16>,
    bias: &Buffer<f16>,
    c: &mut Buffer<f16>,
    k: usize,
    n: usize,
    act: u32,
) {
    let gp = GemmF16Params {
        m: n_vertices as u32,
        k: k as u32,
        n: n as u32,
        act,
    };
    batch.set_pipeline(p_gemm_f16);
    batch.set_buffer_read(0, a);
    batch.set_buffer_read(1, b);
    batch.set_buffer_read(2, bias);
    batch.set_buffer_write(3, c);
    batch.set_bytes(4, &gp);
    let gx = n.div_ceil(32);
    let gy = n_vertices.div_ceil(32);
    batch.dispatch_threadgroups((gx, gy, 1), (128, 1, 1));
}

#[allow(clippy::too_many_arguments)]
fn encode_norm_f16(
    p_normalize: &Pipeline,
    n_vertices: usize,
    batch: &mut CommandBatch,
    x: &Buffer<f16>,
    skip: &Buffer<f16>,
    weight: &Buffer<f16>,
    bias: &Buffer<f16>,
    out: &mut Buffer<f16>,
    residual: &mut Buffer<f16>,
    add_skip: bool,
    save_residual: bool,
) {
    let np = NormParams {
        n_vertices: n_vertices as u32,
        add_skip: u32::from(add_skip),
        save_residual: u32::from(save_residual),
        eps: 1.0e-5,
    };
    batch.set_pipeline(p_normalize);
    batch.set_buffer_read(0, x);
    batch.set_buffer_read(1, skip);
    batch.set_buffer_read(2, weight);
    batch.set_buffer_read(3, bias);
    batch.set_buffer_write(4, out);
    batch.set_buffer_write(5, residual);
    batch.set_bytes(6, &np);
    batch.dispatch_1d(n_vertices * 32, 256);
}
