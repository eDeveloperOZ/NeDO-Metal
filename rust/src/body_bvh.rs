//! Native Rust CPU BVH for the moving body mesh + Metal signed closest-point traversal +
//! f64 double-precision Woop watertight ray fallback + contact-plane assembly.

use anyhow::{Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

use crate::gpu::{Buffer, GpuDevice, Pipeline, submit_sync};

pub const BODY_QUERY_SHADER: &str = include_str!("../shaders/body_query.metal");

/// Deterministic single parity ray matching pinned Warp backend (seed 42).
const PARITY_RAY: [f32; 3] = [
    f32::from_bits(0x3f83cd3e), // 0x1.079a7cp0f
    f32::from_bits(0x3f8b1186), // 0x1.16230cp0f
    f32::from_bits(0x3f8470e2), // 0x1.08e1c4p0f
];

#[inline]
fn pos3(buf: &[f32], i: usize) -> [f32; 3] {
    [buf[3 * i], buf[3 * i + 1], buf[3 * i + 2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn min3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])]
}

#[inline]
fn max3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]
}

#[inline]
fn box_dist_sq(p: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> f32 {
    let dx = (lo[0] - p[0]).max(p[0] - hi[0]).max(0.0);
    let dy = (lo[1] - p[1]).max(p[1] - hi[1]).max(0.0);
    let dz = (lo[2] - p[2]).max(p[2] - hi[2]).max(0.0);
    dx * dx + dy * dy + dz * dz
}

/// Closest point on triangle `(a, b, c)` to `p` returning barycentric `(u, v)` matching Warp/Metal.
#[inline]
pub fn triangle_barycentric(a: [f32; 3], b: [f32; 3], c: [f32; 3], p: [f32; 3]) -> [f32; 2] {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let d1 = dot3(ab, sub3(p, a));
    let d2 = dot3(ac, sub3(p, a));
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0];
    }
    let d3 = dot3(ab, sub3(p, b));
    let d4 = dot3(ac, sub3(p, b));
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [1.0 - v, v];
    }
    let d5 = dot3(ab, sub3(p, c));
    let d6 = dot3(ac, sub3(p, c));
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return [1.0 - d2 / (d2 - d6), 0.0];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 >= d3 && d5 >= d6 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let v = 1.0 - w;
        return [1.0 - v - w, v];
    }
    let inv = 1.0 / (va + vb + vc);
    let v = vb * inv;
    let w = vc * inv;
    [1.0 - v - w, v]
}

/// Closest point on triangle `(a, b, c)` to `p` returning point (matching `geometry.py::triangle_closest_point`).
#[inline]
fn triangle_closest_point_hint(a: [f32; 3], b: [f32; 3], c: [f32; 3], p: [f32; 3]) -> [f32; 3] {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let normal = cross3(ab, ac);
    let area_sq = dot3(normal, normal);
    if area_sq > 0.0 {
        let v = dot3(cross3(sub3(p, a), ac), normal) / area_sq;
        let w = dot3(cross3(ab, sub3(p, a)), normal) / area_sq;
        let u = 1.0 - v - w;
        if u.min(v).min(w) >= 0.0 {
            return [
                a[0] + v * ab[0] + w * ac[0],
                a[1] + v * ab[1] + w * ac[1],
                a[2] + v * ab[2] + w * ac[2],
            ];
        }
    }
    let verts = [a, b, c];
    let mut closest = a;
    let mut best = dot3(sub3(p, a), sub3(p, a));
    for i in 0..3 {
        let j = (i + 1) % 3;
        let edge = sub3(verts[j], verts[i]);
        let len_sq = dot3(edge, edge);
        if len_sq > 0.0 {
            let t = (dot3(sub3(p, verts[i]), edge) / len_sq).clamp(0.0, 1.0);
            let pt = [
                verts[i][0] + t * edge[0],
                verts[i][1] + t * edge[1],
                verts[i][2] + t * edge[2],
            ];
            let d = dot3(sub3(p, pt), sub3(p, pt));
            if d < best {
                best = d;
                closest = pt;
            }
        }
    }
    closest
}

#[inline]
fn diff_product_f32(a: f32, b: f32, c: f32, d: f32) -> f32 {
    let cd = c * d;
    a.mul_add(b, -cd) + (-c).mul_add(d, cd)
}

/// Watertight Woop ray-triangle intersection matching Warp `intersect_ray_tri_woop`,
/// including the exact `f64` double-precision fallback on exact edge hits.
#[inline]
pub fn woop_ray_tri_hit(p: [f32; 3], dir: [f32; 3], a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> bool {
    let mut kz = 0usize;
    if dir[1].abs() > dir[kz].abs() {
        kz = 1;
    }
    if dir[2].abs() > dir[kz].abs() {
        kz = 2;
    }
    let mut kx = (kz + 1) % 3;
    let mut ky = (kx + 1) % 3;
    if dir[kz] < 0.0 {
        std::mem::swap(&mut kx, &mut ky);
    }
    let sx = dir[kx] / dir[kz];
    let sy = dir[ky] / dir[kz];
    let sz = 1.0 / dir[kz];

    let aa = sub3(a, p);
    let bb = sub3(b, p);
    let cc = sub3(c, p);

    let ax = aa[kx] - sx * aa[kz];
    let ay = aa[ky] - sy * aa[kz];
    let bx = bb[kx] - sx * bb[kz];
    let by = bb[ky] - sy * bb[kz];
    let cx = cc[kx] - sx * cc[kz];
    let cy = cc[ky] - sy * cc[kz];

    let mut u = diff_product_f32(cx, by, cy, bx);
    let mut v = diff_product_f32(ax, cy, ay, cx);
    let mut w = diff_product_f32(bx, ay, by, ax);

    if u == 0.0 || v == 0.0 || w == 0.0 {
        u = ((cx as f64) * (by as f64) - (cy as f64) * (bx as f64)) as f32;
        v = ((ax as f64) * (cy as f64) - (ay as f64) * (cx as f64)) as f32;
        w = ((bx as f64) * (ay as f64) - (by as f64) * (ax as f64)) as f32;
    }

    if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
        return false;
    }
    let det = u + v + w;
    if det == 0.0 {
        return false;
    }

    let az = sz * aa[kz];
    let bz = sz * bb[kz];
    let cz = sz * cc[kz];
    let t = u * az + v * bz + w * cz;

    let det_sign = det.to_bits() & 0x8000_0000;
    let t_xored = f32::from_bits(t.to_bits() ^ det_sign);
    t_xored >= 0.0
}

/// Build Morton ordering for 3D points (matches `metal_search.py::morton_order`).
pub fn morton_order(points: &[f32]) -> Vec<i32> {
    let n = points.len() / 3;
    if n == 0 {
        return Vec::new();
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for i in 0..n {
        for c in 0..3 {
            let v = points[3 * i + c];
            lo[c] = lo[c].min(v);
            hi[c] = hi[c].max(v);
        }
    }
    let span = [
        (hi[0] - lo[0]).max(1.0e-7),
        (hi[1] - lo[1]).max(1.0e-7),
        (hi[2] - lo[2]).max(1.0e-7),
    ];

    #[inline]
    fn spread(mut v: u32) -> u32 {
        v = (v | (v << 16)) & 0x0300_00FF;
        v = (v | (v << 8)) & 0x0300_F00F;
        v = (v | (v << 4)) & 0x030C_30C3;
        (v | (v << 2)) & 0x0924_9249
    }

    let mut codes: Vec<(u32, i32)> = (0..n)
        .map(|i| {
            let qx = (((points[3 * i] - lo[0]) / span[0]) * 1023.0) as u32;
            let qy = (((points[3 * i + 1] - lo[1]) / span[1]) * 1023.0) as u32;
            let qz = (((points[3 * i + 2] - lo[2]) / span[2]) * 1023.0) as u32;
            let code = spread(qx) | (spread(qy) << 1) | (spread(qz) << 2);
            (code, i as i32)
        })
        .collect();
    codes.sort_by_key(|&(code, _)| code);
    codes.into_iter().map(|(_, idx)| idx).collect()
}

/// CPU BVH node topology (stored in pre-order so parent < children; refit runs in reverse).
#[derive(Clone, Copy, Debug)]
struct BvhNodeTopo {
    /// For internal node: `>= 0` left child index. For leaf: `!(start as i32)` (`< 0`).
    left_or_neg_start: i32,
    /// For internal node: right child index. For leaf: `end as i32` (exclusive).
    right_or_end: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BodyQueryParams {
    n_queries: u32,
    root: i32,
    max_depth: i32,
}

/// Native Rust moving-body BVH + Metal signed closest-point query + CPU f64 fallback.
pub struct MovingBodyBvh {
    n_cloth: usize,
    pub body_faces: Vec<i32>,
    topo: Vec<BvhNodeTopo>,
    order: Vec<i32>,
    max_depth: usize,
    // Persistent Metal buffers for GPU traversal
    p_query: Pipeline,
    body_faces_buf: Buffer<i32>,
    order_buf: Buffer<i32>,
    queries_buf: Buffer<i32>,
    body_pos_buf: Buffer<f32>,
    lo_buf: Buffer<f32>,
    hi_buf: Buffer<f32>,
    hint_buf: Buffer<i32>,
    results_buf: Buffer<f32>,
    // Output contact planes (shared-memory GPU buffers read directly by DeviceForces)
    pub points_buf: Buffer<f32>,
    pub motion_buf: Buffer<f32>,
    pub normals_buf: Buffer<f32>,
}

impl MovingBodyBvh {
    pub fn new(
        gpu: &mut GpuDevice,
        initial_body: &[f32],
        body_faces: &[i32],
        initial_cloth: &[f32],
    ) -> Result<Self> {
        gpu.compile_library("body_query", BODY_QUERY_SHADER)?;
        let p_query = gpu.pipeline("body_query", "signed_body_query")?;

        let n_faces = body_faces.len() / 3;
        let n_cloth = initial_cloth.len() / 3;
        if n_faces == 0 {
            bail!("Body mesh has zero triangles");
        }

        // Precompute initial triangle centroids and AABBs for top-down median BVH construction.
        let mut order: Vec<i32> = (0..n_faces as i32).collect();
        let mut centroids: Vec<[f32; 3]> = Vec::with_capacity(n_faces);
        let mut tri_lo: Vec<[f32; 3]> = Vec::with_capacity(n_faces);
        let mut tri_hi: Vec<[f32; 3]> = Vec::with_capacity(n_faces);
        for f in 0..n_faces {
            let a = pos3(initial_body, body_faces[3 * f] as usize);
            let b = pos3(initial_body, body_faces[3 * f + 1] as usize);
            let c = pos3(initial_body, body_faces[3 * f + 2] as usize);
            centroids.push([
                (a[0] + b[0] + c[0]) * (1.0 / 3.0),
                (a[1] + b[1] + c[1]) * (1.0 / 3.0),
                (a[2] + b[2] + c[2]) * (1.0 / 3.0),
            ]);
            tri_lo.push(min3(a, min3(b, c)));
            tri_hi.push(max3(a, max3(b, c)));
        }

        let mut topo = Vec::with_capacity(n_faces * 2);
        let mut max_depth = 0usize;
        build_recursive(
            &mut topo,
            &mut order,
            &centroids,
            0,
            n_faces,
            0,
            &mut max_depth,
        );
        if max_depth + 2 > 64 {
            bail!("Body BVH depth {max_depth} exceeds Metal fixed stack (64)");
        }
        let num_nodes = topo.len();
        if num_nodes.max(n_faces) >= (1 << 24) {
            bail!("Body BVH exceeds float32 exact integer range");
        }

        let queries = morton_order(initial_cloth);

        let mut bvh = Self {
            n_cloth,
            body_faces: body_faces.to_vec(),
            topo,
            order: order.clone(),
            max_depth,
            p_query,
            body_faces_buf: gpu.buffer_from_slice(body_faces)?,
            order_buf: gpu.buffer_from_slice(&order)?,
            queries_buf: gpu.buffer_from_slice(&queries)?,
            body_pos_buf: gpu.buffer_from_slice(initial_body)?,
            lo_buf: gpu.alloc_zeroed(num_nodes * 4)?,
            hi_buf: gpu.alloc_zeroed(num_nodes * 4)?,
            hint_buf: gpu.buffer_from_slice(&vec![-1i32; n_cloth])?,
            results_buf: gpu.alloc_zeroed(n_cloth * 4)?,
            points_buf: gpu.alloc_zeroed(n_cloth * 3)?,
            motion_buf: gpu.alloc_zeroed(n_cloth * 3)?,
            normals_buf: gpu.alloc_zeroed(n_cloth * 3)?,
        };
        bvh.refit(initial_body);
        Ok(bvh)
    }

    /// Bottom-up CPU refit directly into the shared-memory Metal `lo_buf` and `hi_buf`.
    pub fn refit(&mut self, body_next: &[f32]) {
        self.body_pos_buf.write_slice(body_next);
        let lo = self.lo_buf.as_mut_slice();
        let hi = self.hi_buf.as_mut_slice();
        let faces = &self.body_faces;
        let order = &self.order;
        let topo = &self.topo;

        for node in (0..topo.len()).rev() {
            let t = topo[node];
            let (bmin, bmax) = if t.left_or_neg_start < 0 {
                let start = (!t.left_or_neg_start) as usize;
                let end = t.right_or_end as usize;
                let mut mn = [f32::INFINITY; 3];
                let mut mx = [f32::NEG_INFINITY; 3];
                for &f in &order[start..end] {
                    let fu = f as usize;
                    for c in 0..3 {
                        let p = pos3(body_next, faces[3 * fu + c] as usize);
                        mn = min3(mn, p);
                        mx = max3(mx, p);
                    }
                }
                (mn, mx)
            } else {
                let l = t.left_or_neg_start as usize;
                let r = t.right_or_end as usize;
                let lmin = [lo[4 * l], lo[4 * l + 1], lo[4 * l + 2]];
                let rmin = [lo[4 * r], lo[4 * r + 1], lo[4 * r + 2]];
                let lmax = [hi[4 * l], hi[4 * l + 1], hi[4 * l + 2]];
                let rmax = [hi[4 * r], hi[4 * r + 1], hi[4 * r + 2]];
                (min3(lmin, rmin), max3(lmax, rmax))
            };
            lo[4 * node] = bmin[0];
            lo[4 * node + 1] = bmin[1];
            lo[4 * node + 2] = bmin[2];
            lo[4 * node + 3] = t.left_or_neg_start as f32;
            hi[4 * node] = bmax[0];
            hi[4 * node + 1] = bmax[1];
            hi[4 * node + 2] = bmax[2];
            hi[4 * node + 3] = t.right_or_end as f32;
        }
    }

    /// Execute the raw Metal signed-body query (takes `&mut self` so callers cannot hold a
    /// borrowed result slice across a subsequent query).
    pub fn query_metal(&mut self, gpu: &GpuDevice, x_buf: &Buffer<f32>) -> Result<&[f32]> {
        ensure!(
            x_buf.len() == self.n_cloth * 3,
            "query_metal x_buf len {} != {}",
            x_buf.len(),
            self.n_cloth * 3
        );
        let qp = BodyQueryParams {
            n_queries: self.n_cloth as u32,
            root: 0,
            max_depth: self.max_depth as i32,
        };
        submit_sync(gpu, |batch| {
            batch.set_pipeline(&self.p_query);
            batch.set_buffer_read(0, x_buf);
            batch.set_buffer_read(1, &self.body_pos_buf);
            batch.set_buffer_read(2, &self.body_faces_buf);
            batch.set_buffer_read(3, &self.order_buf);
            batch.set_buffer_read(4, &self.lo_buf);
            batch.set_buffer_read(5, &self.hi_buf);
            batch.set_buffer_read(6, &self.queries_buf);
            batch.set_buffer_read(7, &self.hint_buf);
            batch.set_buffer_write(8, &mut self.results_buf);
            batch.set_bytes(9, &qp);
            batch.dispatch_1d(self.n_cloth, 64);
            Ok(())
        })?;
        Ok(self.results_buf.as_slice())
    }

    /// Refit BVH for `body_next`, run Metal signed closest-point traversal, run CPU f64
    /// fallback for any ambiguous ray hits, and assemble moving-body contact planes into
    /// `self.points_buf`, `self.motion_buf`, `self.normals_buf` (updating `self.hint_buf`).
    pub fn prepare_body(
        &mut self,
        gpu: &GpuDevice,
        x_buf: &Buffer<f32>,
        body_now: &[f32],
        body_next: &[f32],
    ) -> Result<()> {
        ensure!(
            x_buf.len() == self.n_cloth * 3,
            "prepare_body x_buf len {} != {}",
            x_buf.len(),
            self.n_cloth * 3
        );
        ensure!(
            body_now.len() == self.body_pos_buf.len() && body_next.len() == self.body_pos_buf.len(),
            "prepare_body vertex buffer length mismatch (expected {})",
            self.body_pos_buf.len()
        );
        self.refit(body_next);
        self.query_metal(gpu, x_buf)?;

        let x = x_buf.as_slice();
        let results = self.results_buf.as_slice();
        let lo = self.lo_buf.as_slice();
        let hi = self.hi_buf.as_slice();
        let faces = &self.body_faces;
        let order = &self.order;
        let topo = &self.topo;

        let points = self.points_buf.as_mut_slice();
        let motion = self.motion_buf.as_mut_slice();
        let normals = self.normals_buf.as_mut_slice();
        let hints = self.hint_buf.as_mut_slice();

        // Parallel contact-plane assembly over cloth vertices.
        points
            .par_chunks_exact_mut(3)
            .zip(motion.par_chunks_exact_mut(3))
            .zip(normals.par_chunks_exact_mut(3))
            .zip(hints.par_iter_mut())
            .enumerate()
            .for_each(|(i, (((pt_out, dx_out), n_out), hint_out))| {
                let p = pos3(x, i);
                let metal_face = results[4 * i];
                let (pt, dx, face, normal) = if metal_face >= 0.0 {
                    let f = metal_face as i32;
                    let u = results[4 * i + 1];
                    let v = results[4 * i + 2];
                    let sign = results[4 * i + 3];
                    contact_plane(p, body_now, body_next, faces, f, u, v, sign)
                } else {
                    // Ambiguous ray or missed hint: run exact CPU BVH + f64 Woop parity ray.
                    let old = *hint_out;
                    let mut radius = 1.0e8_f32;
                    if old >= 0 {
                        let a = pos3(body_next, faces[3 * old as usize] as usize);
                        let b = pos3(body_next, faces[3 * old as usize + 1] as usize);
                        let c = pos3(body_next, faces[3 * old as usize + 2] as usize);
                        let near = triangle_closest_point_hint(a, b, c, p);
                        let d = sub3(near, p);
                        radius = 1.001 * dot3(d, d).sqrt() + 1.0e-4;
                    }
                    let mut hit = cpu_query_point_sign_parity(
                        p, body_next, faces, order, topo, lo, hi, radius,
                    );
                    if hit.is_none() && radius < 1.0e8 {
                        hit = cpu_query_point_sign_parity(
                            p, body_next, faces, order, topo, lo, hi, 1.0e8,
                        );
                    }
                    if let Some((f, u, v, sign)) = hit {
                        contact_plane(p, body_now, body_next, faces, f, u, v, sign)
                    } else {
                        let up = [0.0, 1.0, 0.0];
                        (
                            [p[0], p[1] - 1.0e8, p[2]],
                            [0.0, 0.0, 0.0],
                            -1,
                            up,
                        )
                    }
                };
                pt_out.copy_from_slice(&pt);
                dx_out.copy_from_slice(&dx);
                n_out.copy_from_slice(&normal);
                *hint_out = face;
            });

        Ok(())
    }

    pub fn hints(&self) -> &[i32] {
        self.hint_buf.as_slice()
    }

    pub fn last_results(&self) -> &[f32] {
        self.results_buf.as_slice()
    }

    /// Expose direct CPU signed-point query (used by unit tests comparing Metal vs CPU f64 fallback).
    pub fn query_cpu_reference(
        &self,
        p: [f32; 3],
        body_next: &[f32],
        max_dist: f32,
    ) -> Option<(i32, f32, f32, f32)> {
        cpu_query_point_sign_parity(
            p,
            body_next,
            &self.body_faces,
            &self.order,
            &self.topo,
            self.lo_buf.as_slice(),
            self.hi_buf.as_slice(),
            max_dist,
        )
    }
}

/// Assemble moving-body contact plane `(closest, motion, face, normal)` matching `geometry.py::contact_plane`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn contact_plane(
    point: [f32; 3],
    current: &[f32],
    next: &[f32],
    faces: &[i32],
    face: i32,
    u: f32,
    v: f32,
    sign: f32,
) -> ([f32; 3], [f32; 3], i32, [f32; 3]) {
    let f = face as usize;
    let a = faces[3 * f] as usize;
    let b = faces[3 * f + 1] as usize;
    let c = faces[3 * f + 2] as usize;
    let pa = pos3(next, a);
    let pb = pos3(next, b);
    let pc = pos3(next, c);
    let w = 1.0 - u - v;
    let closest = [
        u * pa[0] + v * pb[0] + w * pc[0],
        u * pa[1] + v * pb[1] + w * pc[1],
        u * pa[2] + v * pb[2] + w * pc[2],
    ];
    let relative = sub3(point, closest);
    let len = dot3(relative, relative).sqrt();
    let normal = if len > 1.0e-7 {
        [
            sign * (relative[0] / len),
            sign * (relative[1] / len),
            sign * (relative[2] / len),
        ]
    } else {
        let n = cross3(sub3(pb, pa), sub3(pc, pa));
        let nl = dot3(n, n).sqrt();
        if nl > 0.0 {
            [n[0] / nl, n[1] / nl, n[2] / nl]
        } else {
            [0.0, 1.0, 0.0]
        }
    };
    let ca = pos3(current, a);
    let cb = pos3(current, b);
    let cc = pos3(current, c);
    let motion = [
        (pa[0] - ca[0]) * u + (pb[0] - cb[0]) * v + (pc[0] - cc[0]) * w,
        (pa[1] - ca[1]) * u + (pb[1] - cb[1]) * v + (pc[1] - cc[1]) * w,
        (pa[2] - ca[2]) * u + (pb[2] - cb[2]) * v + (pc[2] - cc[2]) * w,
    ];
    (closest, motion, face, normal)
}

/// Exact CPU BVH closest-point + watertight Woop ray sign parity query (with f64 edge fallback).
#[allow(clippy::too_many_arguments)]
fn cpu_query_point_sign_parity(
    p: [f32; 3],
    body: &[f32],
    faces: &[i32],
    order: &[i32],
    topo: &[BvhNodeTopo],
    lo: &[f32],
    hi: &[f32],
    max_dist: f32,
) -> Option<(i32, f32, f32, f32)> {
    let mut stack = [0usize; 64];
    let mut top = 1usize;
    stack[0] = 0;

    let mut min_dist_sq = max_dist * max_dist;
    let mut min_face = -1i32;
    let mut min_v = 0.0_f32;
    let mut min_w = 0.0_f32;

    while top > 0 {
        top -= 1;
        let node = stack[top];
        let lower = [lo[4 * node], lo[4 * node + 1], lo[4 * node + 2]];
        let upper = [hi[4 * node], hi[4 * node + 1], hi[4 * node + 2]];
        if box_dist_sq(p, lower, upper) > min_dist_sq {
            continue;
        }
        let t = topo[node];
        if t.left_or_neg_start < 0 {
            let start = (!t.left_or_neg_start) as usize;
            let end = t.right_or_end as usize;
            for &f in &order[start..end] {
                let fu = f as usize;
                let a = pos3(body, faces[3 * fu] as usize);
                let b = pos3(body, faces[3 * fu + 1] as usize);
                let c = pos3(body, faces[3 * fu + 2] as usize);
                let e0 = sub3(b, a);
                let e1 = sub3(c, a);
                let e2 = sub3(c, b);
                let n = cross3(e0, e1);
                let denom = dot3(e0, e0) + dot3(e1, e1) + dot3(e2, e2);
                if dot3(n, n).sqrt() / denom < 1.0e-6 {
                    continue;
                }
                let coords = triangle_barycentric(a, b, c, p);
                let u = coords[0];
                let v = coords[1];
                let w = 1.0 - u - v;
                let closest = [
                    u * a[0] + v * b[0] + w * c[0],
                    u * a[1] + v * b[1] + w * c[1],
                    u * a[2] + v * b[2] + w * c[2],
                ];
                let d = sub3(closest, p);
                let dist_sq = dot3(d, d);
                if dist_sq < min_dist_sq {
                    min_dist_sq = dist_sq;
                    min_v = v;
                    min_w = w;
                    min_face = f;
                }
            }
        } else {
            let l = t.left_or_neg_start as usize;
            let r = t.right_or_end as usize;
            let dl = box_dist_sq(
                p,
                [lo[4 * l], lo[4 * l + 1], lo[4 * l + 2]],
                [hi[4 * l], hi[4 * l + 1], hi[4 * l + 2]],
            );
            let dr = box_dist_sq(
                p,
                [lo[4 * r], lo[4 * r + 1], lo[4 * r + 2]],
                [hi[4 * r], hi[4 * r + 1], hi[4 * r + 2]],
            );
            if dl < dr {
                if dr < min_dist_sq {
                    stack[top] = r;
                    top += 1;
                }
                if dl < min_dist_sq {
                    stack[top] = l;
                    top += 1;
                }
            } else {
                if dl < min_dist_sq {
                    stack[top] = l;
                    top += 1;
                }
                if dr < min_dist_sq {
                    stack[top] = r;
                    top += 1;
                }
            }
        }
    }

    if min_face < 0 {
        return None;
    }

    // Ray-cast parity check with Woop f64 edge fallback.
    let inv_ray = [
        1.0 / PARITY_RAY[0],
        1.0 / PARITY_RAY[1],
        1.0 / PARITY_RAY[2],
    ];
    let mut hits = 0u32;
    top = 1;
    stack[0] = 0;
    while top > 0 {
        top -= 1;
        let node = stack[top];
        let lower = [lo[4 * node], lo[4 * node + 1], lo[4 * node + 2]];
        let upper = [hi[4 * node], hi[4 * node + 1], hi[4 * node + 2]];
        let nx = (lower[0] - p[0]) * inv_ray[0];
        let ny = (lower[1] - p[1]) * inv_ray[1];
        let nz = (lower[2] - p[2]) * inv_ray[2];
        let fx = (upper[0] - p[0]) * inv_ray[0];
        let fy = (upper[1] - p[1]) * inv_ray[1];
        let fz = (upper[2] - p[2]) * inv_ray[2];
        let tmin = nx.max(ny).max(nz).max(0.0);
        let tmax = fx.min(fy).min(fz);
        if tmin > tmax {
            continue;
        }
        let t = topo[node];
        if t.left_or_neg_start < 0 {
            let start = (!t.left_or_neg_start) as usize;
            let end = t.right_or_end as usize;
            for &f in &order[start..end] {
                let fu = f as usize;
                let a = pos3(body, faces[3 * fu] as usize);
                let b = pos3(body, faces[3 * fu + 1] as usize);
                let c = pos3(body, faces[3 * fu + 2] as usize);
                if woop_ray_tri_hit(p, PARITY_RAY, a, b, c) {
                    hits += 1;
                }
            }
        } else {
            stack[top] = t.left_or_neg_start as usize;
            top += 1;
            stack[top] = t.right_or_end as usize;
            top += 1;
        }
    }

    let u = 1.0 - min_v - min_w;
    let v = min_v;
    let sign = if hits % 2 == 1 { -1.0 } else { 1.0 };
    Some((min_face, u, v, sign))
}

/// Top-down balanced median-split BVH builder (pre-order node layout, leaf size <= 4).
fn build_recursive(
    topo: &mut Vec<BvhNodeTopo>,
    order: &mut [i32],
    centroids: &[[f32; 3]],
    start: usize,
    end: usize,
    depth: usize,
    max_depth: &mut usize,
) -> usize {
    *max_depth = (*max_depth).max(depth);
    let node_idx = topo.len();
    topo.push(BvhNodeTopo {
        left_or_neg_start: 0,
        right_or_end: 0,
    });
    let count = end - start;
    if count <= 4 {
        topo[node_idx] = BvhNodeTopo {
            left_or_neg_start: !(start as i32),
            right_or_end: end as i32,
        };
        return node_idx;
    }

    // Choose longest centroid extent axis.
    let mut cmin = [f32::INFINITY; 3];
    let mut cmax = [f32::NEG_INFINITY; 3];
    for &f in &order[start..end] {
        let c = centroids[f as usize];
        cmin = min3(cmin, c);
        cmax = max3(cmax, c);
    }
    let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };

    let mid = start + count / 2;
    order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
        centroids[a as usize][axis].total_cmp(&centroids[b as usize][axis])
    });

    let left = build_recursive(topo, order, centroids, start, mid, depth + 1, max_depth);
    let right = build_recursive(topo, order, centroids, mid, end, depth + 1, max_depth);
    topo[node_idx] = BvhNodeTopo {
        left_or_neg_start: left as i32,
        right_or_end: right as i32,
    };
    node_idx
}
