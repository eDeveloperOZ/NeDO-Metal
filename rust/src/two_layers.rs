//! Two-layers native Metal cloth solver:
//! - Metal Morton BVH + stackless right-first VT/EE contact search (`MetalPairs`)
//! - Metal elastic + moving-body + cloth contact forces (`DeviceForces`)
//! - Metal Divide-and-Truncate projection (`ResidentDat`)
//! - Full persistent-buffer solver (`TwoLayersSolver`) + rollout runner (`run_two_layers`).

use std::path::Path;
use std::time::Instant;

use anyhow::{Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
use serde::Serialize;

use crate::body_bvh::{MovingBodyBvh, morton_order};
use crate::gpu::{Buffer, CommandBatch, GpuDevice, Pipeline, submit_sync};
use crate::hanging_cloth::{GARMENT_BULK, GARMENT_MU, GARMENT_SLOPE, GpuElastic};
use crate::network::{GarmentNetwork, GpuGraph, GpuHistory};
use crate::npy::{StreamingNpyWriter, write_npy};
use crate::scene::{DT, DT_F32, RestGeometry, TwoLayersSequence};
use crate::weights::CheckpointWeights;

pub const SEARCH_SHADER: &str = include_str!("../shaders/search.metal");
pub const GPU_FORCES_SHADER: &str = include_str!("../shaders/gpu_forces.metal");
pub const RESIDENT_DAT_SHADER: &str = include_str!("../shaders/resident_dat.metal");

pub const QUERY_RADIUS: f32 = 0.007;
pub const QUERY_MARGIN: f32 = 2.0e-6;
pub const GAMMA: f32 = 0.85;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BvhLeafParams {
    n_prims: u32,
    leaves: u32,
    k_arity: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PairQueryParams {
    n_queries: u32,
    n_prims: u32,
    leaves: u32,
    cap: u32,
    k_arity: u32,
    vt: u32,
    radius: f32,
}

/// GPU Morton-ordered BVH refit and stackless right-first VT/EE contact candidate search.
pub struct MetalPairs {
    pub vt: bool,
    pub n_queries: usize,
    pub n_prims: usize,
    pub k_arity: usize,
    pub leaves: usize,
    pub cap: usize,
    pub n_pairs: usize,
    p_leaf: Pipeline,
    p_reduce: Pipeline,
    p_query: Pipeline,
    p_pack: Pipeline,
    pub ids: Buffer<i32>,
    pub order: Buffer<i32>,
    pub queries: Buffer<i32>,
    pub lo: Buffer<f32>,
    pub hi: Buffer<f32>,
    pub counts: Buffer<i32>,
    pub offset: Buffer<i32>,
    pub hits: Buffer<i32>,
    pub left: Buffer<i32>,
    pub right: Buffer<i32>,
}

impl MetalPairs {
    pub fn new(
        gpu: &mut GpuDevice,
        ids_flat: &[i32],
        k_arity: usize,
        initial_positions: &[f32],
        vt: bool,
    ) -> Result<Self> {
        gpu.compile_library("search", SEARCH_SHADER)?;
        let n_verts = initial_positions.len() / 3;
        let n_prims = ids_flat.len() / k_arity;
        let n_queries = if vt { n_verts } else { n_prims };
        let leaves = n_prims.next_power_of_two().max(1);
        let cap = 32usize;
        ensure!(
            n_verts <= (i32::MAX as usize) / 3
                && n_prims <= (i32::MAX as usize) / k_arity.max(1)
                && leaves.checked_mul(6).is_some_and(|v| v <= i32::MAX as usize)
                && cap.checked_mul(n_queries).is_some_and(|v| v <= i32::MAX as usize),
            "Contact search dimensions (n_queries={n_queries}, n_prims={n_prims}, leaves={leaves}) exceed 32-bit shader indexing limits"
        );

        // Compute primitive centers for Morton ordering.
        let mut centers = Vec::with_capacity(n_prims * 3);
        let inv_k = 1.0 / (k_arity as f32);
        for p in 0..n_prims {
            let mut sum = [0.0_f32; 3];
            for c in 0..k_arity {
                let vid = ids_flat[p * k_arity + c] as usize;
                sum[0] += initial_positions[3 * vid];
                sum[1] += initial_positions[3 * vid + 1];
                sum[2] += initial_positions[3 * vid + 2];
            }
            centers.push(sum[0] * inv_k);
            centers.push(sum[1] * inv_k);
            centers.push(sum[2] * inv_k);
        }
        let order = morton_order(&centers);
        let queries = if vt {
            morton_order(initial_positions)
        } else {
            order.clone()
        };

        Ok(Self {
            vt,
            n_queries,
            n_prims,
            k_arity,
            leaves,
            cap,
            n_pairs: 0,
            p_leaf: gpu.pipeline("search", "bvh_leaf_bounds")?,
            p_reduce: gpu.pipeline("search", "bvh_reduce_level")?,
            p_query: gpu.pipeline("search", "bvh_pairs_query")?,
            p_pack: gpu.pipeline("search", "pack_pairs")?,
            ids: gpu.buffer_from_slice(ids_flat)?,
            order: gpu.buffer_from_slice(&order)?,
            queries: gpu.buffer_from_slice(&queries)?,
            lo: gpu.alloc_zeroed(2 * leaves * 3)?,
            hi: gpu.alloc_zeroed(2 * leaves * 3)?,
            counts: gpu.alloc_zeroed(n_queries)?,
            offset: gpu.alloc_zeroed(n_queries)?,
            hits: gpu.alloc_zeroed(cap * n_queries)?,
            left: gpu.alloc_zeroed(1024)?,
            right: gpu.alloc_zeroed(1024)?,
        })
    }

    pub(crate) fn encode_build_and_query(
        &mut self,
        batch: &mut CommandBatch,
        x: &Buffer<f32>,
        radius: f32,
    ) {
        let lp = BvhLeafParams {
            n_prims: self.n_prims as u32,
            leaves: self.leaves as u32,
            k_arity: self.k_arity as u32,
        };
        batch.set_pipeline(&self.p_leaf);
        batch.set_buffer_read(0, x);
        batch.set_buffer_read(1, &self.ids);
        batch.set_buffer_read(2, &self.order);
        batch.set_buffer_write(3, &mut self.lo);
        batch.set_buffer_write(4, &mut self.hi);
        batch.set_bytes(5, &lp);
        batch.dispatch_1d(self.leaves, 128);

        let mut level = self.leaves >> 1;
        while level >= 1 {
            let ls = level as u32;
            batch.set_pipeline(&self.p_reduce);
            batch.set_buffer_write(0, &mut self.lo);
            batch.set_buffer_write(1, &mut self.hi);
            batch.set_bytes(2, &ls);
            batch.dispatch_1d(level, 128);
            level >>= 1;
        }

        self.encode_query_only(batch, x, radius);
    }

    fn encode_query_only(&mut self, batch: &mut CommandBatch, x: &Buffer<f32>, radius: f32) {
        let qp = PairQueryParams {
            n_queries: self.n_queries as u32,
            n_prims: self.n_prims as u32,
            leaves: self.leaves as u32,
            cap: self.cap as u32,
            k_arity: self.k_arity as u32,
            vt: u32::from(self.vt),
            radius,
        };
        batch.set_pipeline(&self.p_query);
        batch.set_buffer_read(0, x);
        batch.set_buffer_read(1, &self.ids);
        batch.set_buffer_read(2, &self.order);
        batch.set_buffer_read(3, &self.queries);
        batch.set_buffer_read(4, &self.lo);
        batch.set_buffer_read(5, &self.hi);
        batch.set_buffer_write(6, &mut self.counts);
        batch.set_buffer_write(7, &mut self.hits);
        batch.set_bytes(8, &qp);
        batch.dispatch_1d(self.n_queries, 64);
    }

    fn encode_pack(&mut self, batch: &mut CommandBatch) {
        let nq = self.n_queries as u32;
        batch.set_pipeline(&self.p_pack);
        batch.set_buffer_read(0, &self.counts);
        batch.set_buffer_read(1, &self.offset);
        batch.set_buffer_read(2, &self.hits);
        batch.set_buffer_write(3, &mut self.left);
        batch.set_buffer_write(4, &mut self.right);
        batch.set_bytes(5, &nq);
        batch.dispatch_1d(self.n_queries, 128);
    }

    /// Scan `counts` on CPU (unified memory), returning `(max_count, total_pairs)` and writing inclusive offsets.
    fn scan_counts(&mut self) -> (usize, usize) {
        let counts = self.counts.as_slice();
        let offsets = self.offset.as_mut_slice();
        let mut running = 0i32;
        let mut max_c = 0i32;
        for (i, &c) in counts.iter().enumerate() {
            running += c;
            offsets[i] = running;
            if c > max_c {
                max_c = c;
            }
        }
        (max_c as usize, running as usize)
    }

    /// Standalone search update for a single `MetalPairs` instance (used in tests).
    pub fn update(&mut self, gpu: &GpuDevice, x: &Buffer<f32>, radius: f32) -> Result<usize> {
        submit_sync(gpu, |batch| {
            self.encode_build_and_query(batch, x, radius);
            Ok(())
        })?;
        loop {
            let (max_c, total) = self.scan_counts();
            if max_c <= self.cap {
                self.n_pairs = total;
                if total > 0 {
                    self.left.ensure_len(gpu, total)?;
                    self.right.ensure_len(gpu, total)?;
                    submit_sync(gpu, |batch| {
                        self.encode_pack(batch);
                        Ok(())
                    })?;
                }
                return Ok(total);
            }
            let new_cap = max_c
                .checked_next_power_of_two()
                .ok_or_else(|| anyhow::anyhow!("Pair capacity overflow (max_c={max_c})"))?;
            let new_hits_len = new_cap
                .checked_mul(self.n_queries)
                .ok_or_else(|| anyhow::anyhow!("Pair hits buffer size overflow"))?;
            ensure!(
                new_hits_len <= i32::MAX as usize,
                "Pair hits buffer length {new_hits_len} exceeds 32-bit shader indexing limit"
            );
            let new_hits = gpu.alloc_zeroed(new_hits_len)?;
            self.hits = new_hits;
            self.cap = new_cap;
            submit_sync(gpu, |batch| {
                self.encode_query_only(batch, x, radius);
                Ok(())
            })?;
        }
    }

    /// Batched update for both VT and EE pair tables together (cuts GPU waits in half).
    pub fn update_pair(
        gpu: &GpuDevice,
        vt: &mut Self,
        ee: &mut Self,
        x: &Buffer<f32>,
        radius: f32,
    ) -> Result<(usize, usize)> {
        submit_sync(gpu, |batch| {
            vt.encode_build_and_query(batch, x, radius);
            ee.encode_build_and_query(batch, x, radius);
            Ok(())
        })?;

        loop {
            let (vt_max, vt_tot) = vt.scan_counts();
            let (ee_max, ee_tot) = ee.scan_counts();
            let vt_retry = vt_max > vt.cap;
            let ee_retry = ee_max > ee.cap;
            if !vt_retry && !ee_retry {
                vt.n_pairs = vt_tot;
                ee.n_pairs = ee_tot;
                if vt_tot > 0 {
                    vt.left.ensure_len(gpu, vt_tot)?;
                    vt.right.ensure_len(gpu, vt_tot)?;
                }
                if ee_tot > 0 {
                    ee.left.ensure_len(gpu, ee_tot)?;
                    ee.right.ensure_len(gpu, ee_tot)?;
                }
                if vt_tot > 0 || ee_tot > 0 {
                    submit_sync(gpu, |batch| {
                        if vt_tot > 0 {
                            vt.encode_pack(batch);
                        }
                        if ee_tot > 0 {
                            ee.encode_pack(batch);
                        }
                        Ok(())
                    })?;
                }
                return Ok((vt_tot, ee_tot));
            }
            if vt_retry {
                let new_cap = vt_max
                    .checked_next_power_of_two()
                    .ok_or_else(|| anyhow::anyhow!("VT pair capacity overflow"))?;
                let new_len = new_cap
                    .checked_mul(vt.n_queries)
                    .ok_or_else(|| anyhow::anyhow!("VT hits buffer size overflow"))?;
                ensure!(
                    new_len <= i32::MAX as usize,
                    "VT hits buffer length {new_len} exceeds 32-bit shader indexing limit"
                );
                let new_hits = gpu.alloc_zeroed(new_len)?;
                vt.hits = new_hits;
                vt.cap = new_cap;
            }
            if ee_retry {
                let new_cap = ee_max
                    .checked_next_power_of_two()
                    .ok_or_else(|| anyhow::anyhow!("EE pair capacity overflow"))?;
                let new_len = new_cap
                    .checked_mul(ee.n_queries)
                    .ok_or_else(|| anyhow::anyhow!("EE hits buffer size overflow"))?;
                ensure!(
                    new_len <= i32::MAX as usize,
                    "EE hits buffer length {new_len} exceeds 32-bit shader indexing limit"
                );
                let new_hits = gpu.alloc_zeroed(new_len)?;
                ee.hits = new_hits;
                ee.cap = new_cap;
            }
            submit_sync(gpu, |batch| {
                if vt_retry {
                    vt.encode_query_only(batch, x, radius);
                }
                if ee_retry {
                    ee.encode_query_only(batch, x, radius);
                }
                Ok(())
            })?;
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ContactPairsParams {
    n_vt: u32,
    n_ee: u32,
}

/// GPU-resident force evaluator: inertia + gravity + moving-body + elastic + VT/EE cloth contact.
pub struct DeviceForces {
    pub n_vertices: usize,
    pub elastic: GpuElastic,
    p_zero_i32: Pipeline,
    p_vertex: Pipeline,
    p_pairs: Pipeline,
    p_accum: Pipeline,
    pub edges: Buffer<i32>,
    pub mass: Buffer<f32>,
    base_grad: Buffer<f32>,
    elastic_grad: Buffer<f32>,
    head: Buffer<i32>,
    links: Buffer<i32>,
    term: Buffer<i32>,
}

impl DeviceForces {
    pub fn new(
        gpu: &mut GpuDevice,
        n_vertices: usize,
        faces: &[i32],
        geom: &RestGeometry,
    ) -> Result<Self> {
        gpu.compile_library("gpu_forces", GPU_FORCES_SHADER)?;
        let elastic = GpuElastic::new(
            gpu,
            n_vertices,
            faces,
            &geom.hinges,
            &geom.dm_inv,
            &geom.area,
            &geom.bend_weights,
            &geom.elastic_offsets,
            &geom.elastic_corners,
            GARMENT_MU,
            GARMENT_BULK,
            GARMENT_SLOPE,
        )?;
        let edges_flat: Vec<i32> = geom.edges.iter().flat_map(|e| e.iter().copied()).collect();
        let init_rows = 4096usize;
        Ok(Self {
            n_vertices,
            elastic,
            p_zero_i32: gpu.pipeline("gpu_forces", "zero_i32_buffer")?,
            p_vertex: gpu.pipeline("gpu_forces", "vertex_body_gradient")?,
            p_pairs: gpu.pipeline("gpu_forces", "active_contact_terms")?,
            p_accum: gpu.pipeline("gpu_forces", "accumulate_contacts")?,
            edges: gpu.buffer_from_slice(&edges_flat)?,
            mass: gpu.buffer_from_slice(&geom.mass)?,
            base_grad: gpu.alloc_zeroed(n_vertices * 3)?,
            elastic_grad: gpu.alloc_zeroed(n_vertices * 3)?,
            head: gpu.alloc_zeroed(n_vertices)?,
            links: gpu.alloc_zeroed(init_rows * 4)?,
            term: gpu.alloc_zeroed(init_rows * 7)?,
        })
    }

    pub fn ensure_pair_capacity(&mut self, gpu: &GpuDevice, total_pairs: usize) -> Result<()> {
        let needed_links = total_pairs
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("Contact pair count overflow ({total_pairs})"))?;
        if needed_links > self.links.capacity() {
            let new_rows = total_pairs
                .checked_next_power_of_two()
                .ok_or_else(|| anyhow::anyhow!("Contact pair capacity overflow ({total_pairs})"))?
                .max(4096);
            let links_len = new_rows
                .checked_mul(4)
                .ok_or_else(|| anyhow::anyhow!("Contact links buffer overflow"))?;
            let term_len = new_rows
                .checked_mul(7)
                .ok_or_else(|| anyhow::anyhow!("Contact term buffer overflow"))?;
            ensure!(
                term_len <= i32::MAX as usize,
                "Contact term buffer length {term_len} exceeds 32-bit shader indexing limit"
            );
            // Allocate both replacement buffers before swapping so capacity stays atomic on error.
            let new_links = gpu.alloc_zeroed(links_len)?;
            let new_term = gpu.alloc_zeroed(term_len)?;
            self.links = new_links;
            self.term = new_term;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_evaluate(
        &mut self,
        batch: &mut CommandBatch,
        x: &Buffer<f32>,
        inertial: &Buffer<f32>,
        prev: &Buffer<f32>,
        points: &Buffer<f32>,
        motion: &Buffer<f32>,
        normals: &Buffer<f32>,
        vt_a: &Buffer<i32>,
        vt_b: &Buffer<i32>,
        n_vt: usize,
        ee_a: &Buffer<i32>,
        ee_b: &Buffer<i32>,
        n_ee: usize,
        grad_out: &mut Buffer<f32>,
    ) {
        let nv = self.n_vertices as u32;
        batch.set_pipeline(&self.p_vertex);
        batch.set_buffer_read(0, x);
        batch.set_buffer_read(1, inertial);
        batch.set_buffer_read(2, prev);
        batch.set_buffer_read(3, points);
        batch.set_buffer_read(4, motion);
        batch.set_buffer_read(5, normals);
        batch.set_buffer_read(6, &self.mass);
        batch.set_buffer_write(7, &mut self.base_grad);
        batch.set_bytes(8, &nv);
        batch.dispatch_1d(self.n_vertices, 128);

        let rows = n_vt + n_ee;
        if rows == 0 {
            self.elastic
                .encode_add(batch, x, &self.base_grad, grad_out, 0);
            return;
        }

        self.elastic
            .encode_add(batch, x, &self.base_grad, &mut self.elastic_grad, 0);

        // Zero head linked-list pointers on GPU.
        batch.set_pipeline(&self.p_zero_i32);
        batch.set_buffer_write(0, &mut self.head);
        batch.set_bytes(1, &nv);
        batch.dispatch_1d(self.n_vertices, 128);

        let cp = ContactPairsParams {
            n_vt: n_vt as u32,
            n_ee: n_ee as u32,
        };
        batch.set_pipeline(&self.p_pairs);
        batch.set_buffer_read(0, x);
        batch.set_buffer_read(1, prev);
        batch.set_buffer_read(2, &self.elastic.faces);
        batch.set_buffer_read(3, &self.edges);
        batch.set_buffer_read(4, vt_a);
        batch.set_buffer_read(5, vt_b);
        batch.set_buffer_read(6, ee_a);
        batch.set_buffer_read(7, ee_b);
        batch.set_buffer_write(8, &mut self.head);
        batch.set_buffer_write(9, &mut self.links);
        batch.set_buffer_write(10, &mut self.term);
        batch.set_bytes(11, &cp);
        batch.dispatch_1d(rows, 128);

        batch.set_pipeline(&self.p_accum);
        batch.set_buffer_read(0, &self.elastic_grad);
        batch.set_buffer_read(1, &self.head);
        batch.set_buffer_read(2, &self.links);
        batch.set_buffer_read(3, &self.term);
        batch.set_buffer_write(4, grad_out);
        batch.set_bytes(5, &nv);
        batch.dispatch_1d(self.n_vertices, 128);
    }

    /// Safe public synchronous evaluation of all force gradients (validates buffer lengths).
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_sync(
        &mut self,
        gpu: &GpuDevice,
        x: &Buffer<f32>,
        inertial: &Buffer<f32>,
        prev: &Buffer<f32>,
        points: &Buffer<f32>,
        motion: &Buffer<f32>,
        normals: &Buffer<f32>,
        vt_a: &Buffer<i32>,
        vt_b: &Buffer<i32>,
        n_vt: usize,
        ee_a: &Buffer<i32>,
        ee_b: &Buffer<i32>,
        n_ee: usize,
        grad_out: &mut Buffer<f32>,
    ) -> Result<()> {
        let n3 = self.n_vertices * 3;
        ensure!(x.len() == n3 && inertial.len() == n3 && prev.len() == n3, "cloth state len != {n3}");
        ensure!(points.len() == n3 && motion.len() == n3 && normals.len() == n3, "body plane len != {n3}");
        ensure!(grad_out.len() == n3, "grad_out len {} != {n3}", grad_out.len());
        ensure!(n_vt <= vt_a.len() && n_vt <= vt_b.len(), "n_vt {n_vt} exceeds VT pair buffers");
        ensure!(n_ee <= ee_a.len() && n_ee <= ee_b.len(), "n_ee {n_ee} exceeds EE pair buffers");
        self.ensure_pair_capacity(gpu, n_vt + n_ee)?;
        submit_sync(gpu, |batch| {
            self.encode_evaluate(
                batch, x, inertial, prev, points, motion, normals, vt_a, vt_b, n_vt, ee_a, ee_b,
                n_ee, grad_out,
            );
            Ok(())
        })
    }
}

/// Evaluate the contact AABB overlap guard kernel on a slice of world-space X translations.
pub fn eval_contact_boxes_overlap_gpu(gpu: &mut GpuDevice, translations: &[f32]) -> Result<Vec<u8>> {
    ensure!(translations.len() <= i32::MAX as usize, "translations len exceeds 32-bit limit");
    gpu.compile_library("gpu_forces", GPU_FORCES_SHADER)?;
    let p_guard = gpu.pipeline("gpu_forces", "test_contact_boxes_overlap")?;
    let trans = gpu.buffer_from_slice(translations)?;
    let mut keep = gpu.alloc_zeroed::<u8>(translations.len())?;
    let count = translations.len() as u32;
    submit_sync(gpu, |batch| {
        batch.set_pipeline(&p_guard);
        batch.set_buffer_read(0, &trans);
        batch.set_buffer_write(1, &mut keep);
        batch.set_bytes(2, &count);
        batch.dispatch_1d(translations.len(), 64);
        Ok(())
    })?;
    Ok(keep.read_vec())
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DatInitParams {
    n_vertices: u32,
    init_val: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DatBoxesParams {
    n_vertices: u32,
    n_faces: u32,
    n_edges: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DatClipParams {
    n_vertices: u32,
    n_faces: u32,
    n_vt: u32,
    n_ee: u32,
    gamma: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DatApplyParams {
    n_vertices: u32,
    radius: f32,
    refresh_radius: f32,
}

/// GPU-resident Divide-and-Truncate (DAT) projection.
pub struct ResidentDat {
    n_vertices: usize,
    n_faces: usize,
    n_edges: usize,
    p_init: Pipeline,
    p_boxes: Pipeline,
    p_clip: Pipeline,
    p_apply: Pipeline,
    p_add: Pipeline,
    p_sub: Pipeline,
    boxes: Buffer<f32>,
    /// Stores positive IEEE-754 float bits as `u32` (initialized to `0x3F800000` = `1.0f`).
    pub minimum_bits: Buffer<u32>,
    pub refresh_flag: Buffer<u32>,
}

impl ResidentDat {
    pub fn new(
        gpu: &mut GpuDevice,
        n_vertices: usize,
        n_faces: usize,
        n_edges: usize,
    ) -> Result<Self> {
        gpu.compile_library("resident_dat", RESIDENT_DAT_SHADER)?;
        let box_count = n_vertices
            .checked_add(n_faces)
            .and_then(|v| v.checked_add(n_edges))
            .ok_or_else(|| anyhow::anyhow!("DAT box count overflow"))?;
        ensure!(
            box_count.checked_mul(6).is_some_and(|v| v <= i32::MAX as usize),
            "DAT box buffer ({box_count} boxes) exceeds 32-bit shader indexing limit"
        );
        Ok(Self {
            n_vertices,
            n_faces,
            n_edges,
            p_init: gpu.pipeline("resident_dat", "dat_init_fractions")?,
            p_boxes: gpu.pipeline("resident_dat", "resident_dat_boxes")?,
            p_clip: gpu.pipeline("resident_dat", "resident_dat_clip")?,
            p_apply: gpu.pipeline("resident_dat", "resident_dat_apply")?,
            p_add: gpu.pipeline("resident_dat", "vec3_add")?,
            p_sub: gpu.pipeline("resident_dat", "vec3_sub")?,
            boxes: gpu.alloc_zeroed(box_count * 6)?,
            minimum_bits: gpu.alloc_zeroed(n_vertices)?,
            refresh_flag: gpu.alloc_zeroed(1)?,
        })
    }

    pub(crate) fn encode_add(
        &self,
        batch: &mut CommandBatch,
        a: &Buffer<f32>,
        b: &Buffer<f32>,
        out: &mut Buffer<f32>,
    ) {
        let count = (self.n_vertices * 3) as u32;
        batch.set_pipeline(&self.p_add);
        batch.set_buffer_read(0, a);
        batch.set_buffer_read(1, b);
        batch.set_buffer_write(2, out);
        batch.set_bytes(3, &count);
        batch.dispatch_1d(self.n_vertices * 3, 128);
    }

    pub(crate) fn encode_sub(
        &self,
        batch: &mut CommandBatch,
        a: &Buffer<f32>,
        b: &Buffer<f32>,
        out: &mut Buffer<f32>,
    ) {
        let count = (self.n_vertices * 3) as u32;
        batch.set_pipeline(&self.p_sub);
        batch.set_buffer_read(0, a);
        batch.set_buffer_read(1, b);
        batch.set_buffer_write(2, out);
        batch.set_bytes(3, &count);
        batch.dispatch_1d(self.n_vertices * 3, 128);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_project(
        &mut self,
        batch: &mut CommandBatch,
        current: &Buffer<f32>,
        proposed: &Buffer<f32>,
        reference: &Buffer<f32>,
        faces: &Buffer<i32>,
        edges: &Buffer<i32>,
        vt_a: &Buffer<i32>,
        vt_b: &Buffer<i32>,
        n_vt: usize,
        ee_a: &Buffer<i32>,
        ee_b: &Buffer<i32>,
        n_ee: usize,
        positions_out: &mut Buffer<f32>,
        radius: f32,
        gamma: f32,
    ) {
        let ip = DatInitParams {
            n_vertices: self.n_vertices as u32,
            init_val: 0x3F80_0000u32, // 1.0f32
        };
        batch.set_pipeline(&self.p_init);
        batch.set_buffer_write(0, &mut self.minimum_bits);
        batch.set_buffer_write(1, &mut self.refresh_flag);
        batch.set_bytes(2, &ip);
        batch.dispatch_1d(self.n_vertices, 128);

        let pair_count = n_vt + n_ee;
        if pair_count > 0 {
            let bp = DatBoxesParams {
                n_vertices: self.n_vertices as u32,
                n_faces: self.n_faces as u32,
                n_edges: self.n_edges as u32,
            };
            let box_count = self.n_vertices + self.n_faces + self.n_edges;
            batch.set_pipeline(&self.p_boxes);
            batch.set_buffer_read(0, current);
            batch.set_buffer_read(1, proposed);
            batch.set_buffer_read(2, faces);
            batch.set_buffer_read(3, edges);
            batch.set_buffer_write(4, &mut self.boxes);
            batch.set_bytes(5, &bp);
            batch.dispatch_1d(box_count, 128);

            let cp = DatClipParams {
                n_vertices: self.n_vertices as u32,
                n_faces: self.n_faces as u32,
                n_vt: n_vt as u32,
                n_ee: n_ee as u32,
                gamma,
            };
            batch.set_pipeline(&self.p_clip);
            batch.set_buffer_read(0, current);
            batch.set_buffer_read(1, proposed);
            batch.set_buffer_read(2, faces);
            batch.set_buffer_read(3, edges);
            batch.set_buffer_read(4, &self.boxes);
            batch.set_buffer_read(5, vt_a);
            batch.set_buffer_read(6, vt_b);
            batch.set_buffer_read(7, ee_a);
            batch.set_buffer_read(8, ee_b);
            batch.set_buffer_write(9, &mut self.minimum_bits);
            batch.set_bytes(10, &cp);
            batch.dispatch_1d(pair_count, 128);
        }

        let ap = DatApplyParams {
            n_vertices: self.n_vertices as u32,
            radius,
            refresh_radius: radius * (1.0 - 1.0e-6),
        };
        batch.set_pipeline(&self.p_apply);
        batch.set_buffer_read(0, current);
        batch.set_buffer_read(1, proposed);
        batch.set_buffer_read(2, reference);
        batch.set_buffer_read(3, &self.minimum_bits);
        batch.set_buffer_write(4, positions_out);
        batch.set_buffer_write(5, &mut self.refresh_flag);
        batch.set_bytes(6, &ap);
        batch.dispatch_1d(self.n_vertices, 128);
    }

    /// Safe public synchronous DAT projection (validates all buffer lengths).
    #[allow(clippy::too_many_arguments)]
    pub fn project_sync(
        &mut self,
        gpu: &GpuDevice,
        current: &Buffer<f32>,
        proposed: &Buffer<f32>,
        reference: &Buffer<f32>,
        faces: &Buffer<i32>,
        edges: &Buffer<i32>,
        vt_a: &Buffer<i32>,
        vt_b: &Buffer<i32>,
        n_vt: usize,
        ee_a: &Buffer<i32>,
        ee_b: &Buffer<i32>,
        n_ee: usize,
        positions_out: &mut Buffer<f32>,
        radius: f32,
        gamma: f32,
    ) -> Result<()> {
        let n3 = self.n_vertices * 3;
        ensure!(
            current.len() == n3 && proposed.len() == n3 && reference.len() == n3 && positions_out.len() == n3,
            "DAT position buffer length != {n3}"
        );
        ensure!(faces.len() == self.n_faces * 3, "DAT faces len != {}", self.n_faces * 3);
        ensure!(edges.len() == self.n_edges * 2, "DAT edges len != {}", self.n_edges * 2);
        ensure!(n_vt <= vt_a.len() && n_vt <= vt_b.len(), "n_vt {n_vt} exceeds VT buffers");
        ensure!(n_ee <= ee_a.len() && n_ee <= ee_b.len(), "n_ee {n_ee} exceeds EE buffers");
        submit_sync(gpu, |batch| {
            self.encode_project(
                batch, current, proposed, reference, faces, edges, vt_a, vt_b, n_vt, ee_a, ee_b,
                n_ee, positions_out, radius, gamma,
            );
            Ok(())
        })
    }

    pub fn fractions_f32(&self) -> Vec<f32> {
        self.minimum_bits
            .as_slice()
            .iter()
            .map(|&bits| f32::from_bits(bits))
            .collect()
    }

    pub fn needs_refresh(&self) -> bool {
        self.refresh_flag.as_slice()[0] != 0
    }
}

/// Complete persistent-buffer Metal solver for the Two-layers garment simulation.
pub struct TwoLayersSolver {
    pub n_vertices: usize,
    pub body: MovingBodyBvh,
    pub forces: DeviceForces,
    pub vt: MetalPairs,
    pub ee: MetalPairs,
    pub dat: ResidentDat,
    pub network: GarmentNetwork,
    pub graph: GpuGraph,
    pub pinned: Buffer<u8>,
    pub refreshes: usize,
    has_reference: bool,
    // Persistent simulation buffers
    pub x_prev: Buffer<f32>,
    pub inertial: Buffer<f32>,
    pub candidate: Buffer<f32>,
    pub proposed: Buffer<f32>,
    pub accepted: Buffer<f32>,
    pub reference: Buffer<f32>,
    pub grad: Buffer<f32>,
    pub update: Buffer<f32>,
    pub hist: GpuHistory,
    pub next_prev_grad: Buffer<f32>,
    pub next_prev_update: Buffer<f32>,
    pub next_log_scale: Buffer<f32>,
}

impl TwoLayersSolver {
    pub fn new(
        gpu: &mut GpuDevice,
        scene: &TwoLayersSequence,
        weights: &CheckpointWeights,
    ) -> Result<Self> {
        let geom = scene.rest_geometry()?;
        let n = scene.n_vertices;
        let initial_body = scene.body_at_vec(0);
        let body = MovingBodyBvh::new(gpu, &initial_body, &scene.body_faces, &scene.positions)?;
        let forces = DeviceForces::new(gpu, n, &scene.faces, &geom)?;
        let edges_flat: Vec<i32> = geom.edges.iter().flat_map(|e| e.iter().copied()).collect();
        let vt = MetalPairs::new(gpu, &scene.faces, 3, &scene.positions, true)?;
        let ee = MetalPairs::new(gpu, &edges_flat, 2, &scene.positions, false)?;
        let dat = ResidentDat::new(gpu, n, scene.n_faces, geom.edges.len())?;
        let network = GarmentNetwork::new(gpu, weights, n)?;
        let graph = GpuGraph::from_edges(gpu, &geom.edges, n)?;
        let pinned = gpu.alloc_zeroed::<u8>(n)?;

        Ok(Self {
            n_vertices: n,
            body,
            forces,
            vt,
            ee,
            dat,
            network,
            graph,
            pinned,
            refreshes: 0,
            has_reference: false,
            x_prev: gpu.buffer_from_slice(&scene.positions)?,
            inertial: gpu.alloc_zeroed(n * 3)?,
            candidate: gpu.alloc_zeroed(n * 3)?,
            proposed: gpu.alloc_zeroed(n * 3)?,
            accepted: gpu.alloc_zeroed(n * 3)?,
            reference: gpu.alloc_zeroed(n * 3)?,
            grad: gpu.alloc_zeroed(n * 3)?,
            update: gpu.alloc_zeroed(n * 3)?,
            hist: GpuHistory::initial(gpu, n)?,
            next_prev_grad: gpu.alloc_zeroed(n * 3)?,
            next_prev_update: gpu.alloc_zeroed(n * 3)?,
            next_log_scale: gpu.alloc_zeroed(3)?,
        })
    }

    fn detect_internal(&mut self, gpu: &GpuDevice, use_candidate: bool) -> Result<()> {
        let radius = QUERY_RADIUS + QUERY_MARGIN;
        let positions = if use_candidate {
            &self.candidate
        } else {
            &self.x_prev
        };
        let (nvt, nee) = MetalPairs::update_pair(gpu, &mut self.vt, &mut self.ee, positions, radius)?;
        self.forces.ensure_pair_capacity(gpu, nvt + nee)?;
        let src = if use_candidate {
            self.candidate.as_slice()
        } else {
            self.x_prev.as_slice()
        };
        self.reference.as_mut_slice().copy_from_slice(src);
        self.has_reference = true;
        self.refreshes += 1;
        Ok(())
    }

    pub fn detect(&mut self, gpu: &GpuDevice, positions: &Buffer<f32>) -> Result<()> {
        let radius = QUERY_RADIUS + QUERY_MARGIN;
        let (nvt, nee) = MetalPairs::update_pair(gpu, &mut self.vt, &mut self.ee, positions, radius)?;
        self.forces.ensure_pair_capacity(gpu, nvt + nee)?;
        self.reference
            .as_mut_slice()
            .copy_from_slice(positions.as_slice());
        self.has_reference = true;
        self.refreshes += 1;
        Ok(())
    }

    /// Execute one complete physics step (moving-body query + initial DAT + `iterations` NeDO steps).
    pub fn step(
        &mut self,
        gpu: &GpuDevice,
        x_host: &mut [f32],
        v_host: &mut [f32],
        body_now: &[f32],
        body_next: &[f32],
        iterations: usize,
    ) -> Result<()> {
        let n3 = self.n_vertices * 3;
        self.x_prev.write_slice(x_host);
        {
            let inert = self.inertial.as_mut_slice();
            for i in 0..n3 {
                inert[i] = x_host[i] + DT_F32 * v_host[i];
            }
        }

        // 1. Moving-body BVH refit + Metal query + CPU f64 fallback + contact planes.
        self.body
            .prepare_body(gpu, &self.x_prev, body_now, body_next)?;

        // 2. Ensure initial contact pair list exists before first projection.
        if !self.has_reference {
            self.detect_internal(gpu, false)?;
        }

        // 3. Initial DAT projection from x_prev -> inertial => candidate.
        let dat_radius = GAMMA * QUERY_RADIUS * 0.5;
        submit_sync(gpu, |batch| {
            self.dat.encode_project(
                batch,
                &self.x_prev,
                &self.inertial,
                &self.reference,
                &self.vt.ids,
                &self.ee.ids,
                &self.vt.left,
                &self.vt.right,
                self.vt.n_pairs,
                &self.ee.left,
                &self.ee.right,
                self.ee.n_pairs,
                &mut self.candidate,
                dat_radius,
                GAMMA,
            );
            Ok(())
        })?;
        if self.dat.needs_refresh() {
            self.detect_internal(gpu, true)?;
        }

        // 4. `iterations` learned optimization steps, each batched into ONE Metal command buffer!
        for _ in 0..iterations {
            submit_sync(gpu, |batch| {
                self.forces.encode_evaluate(
                    batch,
                    &self.candidate,
                    &self.inertial,
                    &self.x_prev,
                    &self.body.points_buf,
                    &self.body.motion_buf,
                    &self.body.normals_buf,
                    &self.vt.left,
                    &self.vt.right,
                    self.vt.n_pairs,
                    &self.ee.left,
                    &self.ee.right,
                    self.ee.n_pairs,
                    &mut self.grad,
                );
                self.network.encode_forward(
                    batch,
                    &self.grad,
                    &self.hist.prev_grad,
                    &self.hist.prev_update,
                    &self.hist.log_scale,
                    &self.pinned,
                    &self.graph,
                    &mut self.update,
                    &mut self.next_prev_grad,
                    &mut self.next_log_scale,
                );
                self.dat
                    .encode_add(batch, &self.candidate, &self.update, &mut self.proposed);
                self.dat.encode_project(
                    batch,
                    &self.candidate,
                    &self.proposed,
                    &self.reference,
                    &self.vt.ids,
                    &self.ee.ids,
                    &self.vt.left,
                    &self.vt.right,
                    self.vt.n_pairs,
                    &self.ee.left,
                    &self.ee.right,
                    self.ee.n_pairs,
                    &mut self.accepted,
                    dat_radius,
                    GAMMA,
                );
                self.dat.encode_sub(
                    batch,
                    &self.accepted,
                    &self.candidate,
                    &mut self.next_prev_update,
                );
                Ok(())
            })?;

            std::mem::swap(&mut self.candidate, &mut self.accepted);
            std::mem::swap(&mut self.hist.prev_grad, &mut self.next_prev_grad);
            std::mem::swap(&mut self.hist.prev_update, &mut self.next_prev_update);
            std::mem::swap(&mut self.hist.log_scale, &mut self.next_log_scale);

            if self.dat.needs_refresh() {
                self.detect_internal(gpu, true)?;
            }
        }

        // 5. Read back final accepted positions, verify finiteness, update velocity.
        let nxt = self.candidate.as_slice();
        if nxt.iter().any(|v| !v.is_finite()) {
            bail!("Nonfinite cloth state detected");
        }
        for i in 0..n3 {
            v_host[i] = (nxt[i] - x_host[i]) / DT_F32;
            x_host[i] = nxt[i];
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct TwoLayersReport {
    pub scene: String,
    pub backend: String,
    pub device: String,
    pub vertices: usize,
    pub triangles: usize,
    pub body_triangles: usize,
    pub iterations: usize,
    pub steps: usize,
    pub dt: f64,
    pub query_radius_m: f32,
    pub simulation_seconds: f64,
    pub effective_fps: f64,
    pub contact_refreshes: usize,
    pub frame_stride: usize,
    pub first_step_seconds: f64,
}

#[derive(Clone, Debug, Serialize)]
struct ProgressReport {
    step: usize,
    saved_frames: usize,
    iterations: usize,
    seconds: f64,
    total_steps: usize,
}

/// Run the full (or prefix) Two-layers rollout and save compatible `positions.npy`,
/// `steps.npy`, `progress.json`, and `result.json` into `output_dir` (if `Some`).
/// Rejects an existing `output_dir` unless `overwrite` is `true` (matching Python's `exist_ok=False`).
#[allow(clippy::too_many_arguments)]
pub fn run_two_layers(
    gpu: &mut GpuDevice,
    scene: &TwoLayersSequence,
    weights: &CheckpointWeights,
    output_dir: Option<&Path>,
    iterations: usize,
    steps: Option<usize>,
    verbose: bool,
    overwrite: bool,
) -> Result<TwoLayersReport> {
    let total = scene.total_steps();
    let steps = steps.unwrap_or(total);
    if steps < 1 || steps > total || (iterations != 5 && iterations != 20) {
        bail!("Use 1 <= steps <= {total} and iterations in {{5, 20}}");
    }

    if let Some(dir) = output_dir
        && dir.exists()
        && !overwrite
    {
        bail!(
            "Rollout directory '{}' already exists (pass --overwrite to reuse)",
            dir.display()
        );
    }

    // Initialize GPU solver BEFORE creating/truncating output files so setup failures leave
    // the filesystem untouched and never pair zeroed frames with stale metadata.
    let mut solver = TwoLayersSolver::new(gpu, scene, weights)?;
    let mut x = scene.positions.clone();
    let mut v = scene.velocities.clone();
    let mut body_now = scene.body_at_vec(0);
    let mut body_next = vec![0.0_f32; body_now.len()];

    let mut saved_steps: Vec<i64> = (0..=steps).step_by(10).map(|s| s as i64).collect();
    if *saved_steps.last().unwrap() != steps as i64 {
        saved_steps.push(steps as i64);
    }

    let mut writer = if let Some(dir) = output_dir {
        if dir.exists() {
            // Remove stale rollout metadata before truncating/preallocating positions.npy.
            for stale in ["result.json", "result.tmp", "progress.json", "progress.tmp"] {
                let p = dir.join(stale);
                if p.exists() {
                    std::fs::remove_file(&p)?;
                }
            }
        } else {
            if let Some(parent) = dir.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::create_dir(dir)?;
        }
        write_npy(&dir.join("steps.npy"), "<i8", &[saved_steps.len()], &saved_steps)?;
        let mut w = StreamingNpyWriter::create(
            &dir.join("positions.npy"),
            "<f4",
            &[saved_steps.len(), scene.n_vertices, 3],
        )?;
        w.write_frame(&x)?;
        Some(w)
    } else {
        None
    };

    let mut frame_index = 0usize;
    let mut total_sim_secs = 0.0_f64;
    let mut first_step_secs = 0.0_f64;

    for step in 1..=steps {
        let step_start = Instant::now();
        scene.body_at(step, &mut body_next);
        solver
            .step(gpu, &mut x, &mut v, &body_now, &body_next, iterations)
            .map_err(|e| anyhow::anyhow!("Step {step} failed: {e}"))?;
        std::mem::swap(&mut body_now, &mut body_next);
        if step % 10 == 0 || step == steps {
            frame_index += 1;
            if let Some(w) = writer.as_mut() {
                w.write_frame(&x)?;
            }
        }
        let dt_step = step_start.elapsed().as_secs_f64();
        if step == 1 {
            first_step_secs = dt_step;
        }
        total_sim_secs += dt_step;

        if step == 1 || step == steps || step % 100 == 0 {
            if let Some(dir) = output_dir {
                if let Some(w) = writer.as_mut() {
                    w.flush()?;
                }
                let progress = ProgressReport {
                    step,
                    saved_frames: frame_index + 1,
                    iterations,
                    seconds: total_sim_secs,
                    total_steps: steps,
                };
                let tmp = dir.join("progress.tmp");
                std::fs::write(&tmp, serde_json::to_string(&progress)?)?;
                std::fs::rename(&tmp, dir.join("progress.json"))?;
            }
            if verbose {
                println!(
                    "step {step}/{steps}, {total_sim_secs:.2}s, {} VT, {} EE",
                    solver.vt.n_pairs, solver.ee.n_pairs
                );
            }
        }
    }

    if let Some(w) = writer.as_mut() {
        w.flush()?;
    }

    let report = TwoLayersReport {
        scene: "two-layers".to_string(),
        backend: "rust-metal".to_string(),
        device: gpu.name(),
        vertices: scene.n_vertices,
        triangles: scene.n_faces,
        body_triangles: scene.n_body_faces,
        iterations,
        steps,
        dt: DT,
        query_radius_m: QUERY_RADIUS,
        simulation_seconds: total_sim_secs,
        effective_fps: 60.0 * (steps as f64) * DT / total_sim_secs,
        contact_refreshes: solver.refreshes,
        frame_stride: 10,
        first_step_seconds: first_step_secs,
    };

    if let Some(dir) = output_dir {
        let tmp = dir.join("result.tmp");
        std::fs::write(&tmp, format!("{}\n", serde_json::to_string_pretty(&report)?))?;
        std::fs::rename(&tmp, dir.join("result.json"))?;
    }

    Ok(report)
}

/// Capture the five real garment network inputs from the first physics step (for `bench network`).
pub struct FirstStepNetworkSample {
    pub gradient: Buffer<f32>,
    pub prev_grad: Buffer<f32>,
    pub prev_update: Buffer<f32>,
    pub log_scale: Buffer<f32>,
}

/// Capture the exact 5 first-step network calls for isolated network benchmarking (`bench network`).
pub fn capture_first_step_network_inputs(
    gpu: &mut GpuDevice,
    scene: &TwoLayersSequence,
    weights: &CheckpointWeights,
) -> Result<(GarmentNetwork, GpuGraph, Buffer<u8>, Vec<FirstStepNetworkSample>)> {
    let mut solver = TwoLayersSolver::new(gpu, scene, weights)?;
    let mut x = scene.positions.clone();
    let v = scene.velocities.clone();
    let body_now = scene.body_at_vec(0);
    let body_next = scene.body_at_vec(1);

    let n3 = scene.n_vertices * 3;
    solver.x_prev.write_slice(&x);
    {
        let inert = solver.inertial.as_mut_slice();
        for i in 0..n3 {
            inert[i] = x[i] + DT_F32 * v[i];
        }
    }
    solver
        .body
        .prepare_body(gpu, &solver.x_prev, &body_now, &body_next)?;
    let x_copy = gpu.buffer_from_slice(solver.x_prev.as_slice())?;
    solver.detect(gpu, &x_copy)?;

    let dat_radius = GAMMA * QUERY_RADIUS * 0.5;
    submit_sync(gpu, |batch| {
        solver.dat.encode_project(
            batch,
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
            dat_radius,
            GAMMA,
        );
        Ok(())
    })?;
    if solver.dat.needs_refresh() {
        let tmp = gpu.buffer_from_slice(solver.candidate.as_slice())?;
        solver.detect(gpu, &tmp)?;
    }

    let mut samples = Vec::with_capacity(5);
    for _ in 0..5 {
        submit_sync(gpu, |batch| {
            solver.forces.encode_evaluate(
                batch,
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
            );
            Ok(())
        })?;

        samples.push(FirstStepNetworkSample {
            gradient: gpu.buffer_from_slice(solver.grad.as_slice())?,
            prev_grad: gpu.buffer_from_slice(solver.hist.prev_grad.as_slice())?,
            prev_update: gpu.buffer_from_slice(solver.hist.prev_update.as_slice())?,
            log_scale: gpu.buffer_from_slice(solver.hist.log_scale.as_slice())?,
        });

        submit_sync(gpu, |batch| {
            solver.network.encode_forward(
                batch,
                &solver.grad,
                &solver.hist.prev_grad,
                &solver.hist.prev_update,
                &solver.hist.log_scale,
                &solver.pinned,
                &solver.graph,
                &mut solver.update,
                &mut solver.next_prev_grad,
                &mut solver.next_log_scale,
            );
            solver
                .dat
                .encode_add(batch, &solver.candidate, &solver.update, &mut solver.proposed);
            solver.dat.encode_project(
                batch,
                &solver.candidate,
                &solver.proposed,
                &solver.reference,
                &solver.vt.ids,
                &solver.ee.ids,
                &solver.vt.left,
                &solver.vt.right,
                solver.vt.n_pairs,
                &solver.ee.left,
                &solver.ee.right,
                solver.ee.n_pairs,
                &mut solver.accepted,
                dat_radius,
                GAMMA,
            );
            solver.dat.encode_sub(
                batch,
                &solver.accepted,
                &solver.candidate,
                &mut solver.next_prev_update,
            );
            Ok(())
        })?;

        std::mem::swap(&mut solver.candidate, &mut solver.accepted);
        std::mem::swap(&mut solver.hist.prev_grad, &mut solver.next_prev_grad);
        std::mem::swap(&mut solver.hist.prev_update, &mut solver.next_prev_update);
        std::mem::swap(&mut solver.hist.log_scale, &mut solver.next_log_scale);
        if solver.dat.needs_refresh() {
            let tmp = gpu.buffer_from_slice(solver.candidate.as_slice())?;
            solver.detect(gpu, &tmp)?;
        }
    }
    let _ = &mut x;
    Ok((solver.network, solver.graph, solver.pinned, samples))
}
