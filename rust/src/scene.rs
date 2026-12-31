//! Scene generators, native NPZ loader with SHA-256 verification, and rest-geometry setup.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow, bail};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

use crate::npy::read_npz;

pub const DT: f64 = 1.0 / 300.0;
pub const DT_F32: f32 = (1.0_f64 / 300.0_f64) as f32;
pub const GRAVITY: f32 = 9.81;

pub const TWO_LAYERS_URL: &str = "https://www.dropbox.com/scl/fo/j3puihucujjhusfx2c032/AGu0QpQhrjpCZPbdRH5TAwk?rlkey=v2drpf47bvf4g9t86a9f67jxh&dl=1";

pub const DIGESTS: &[(&str, &str)] = &[
    (
        "garment.npz",
        "3639d915e4cf8151824861cb35c64115df00b0397e658979e59e21ee2a1edbf0",
    ),
    (
        "body.npz",
        "7d284b373f863434647eee6f8ec833e4fc57ef18a90a08714efab79a208372cf",
    ),
];

/// Rest-pose elastic geometry and vertex gather CSR table shared by hanging-cloth and two-layers.
#[derive(Clone, Debug)]
pub struct RestGeometry {
    pub edges: Vec<[i32; 2]>,
    pub hinges: Vec<[i32; 4]>,
    pub bend_weights: Vec<f32>,
    /// Flattened 2x2 inverse rest-shape matrices `[dm00, dm01, dm10, dm11]` per face.
    pub dm_inv: Vec<f32>,
    pub area: Vec<f32>,
    pub mass: Vec<f32>,
    /// CSR offsets (len `n_vertices + 1`) and corner slot indices into `(rows, 7, 3)`.
    pub elastic_offsets: Vec<i32>,
    pub elastic_corners: Vec<i32>,
}

/// Hanging-cloth scene (horizontal 1m square, Y up, anchored at back two corners).
#[derive(Clone, Debug)]
pub struct HangingClothScene {
    pub grid_size: usize,
    pub n_vertices: usize,
    /// Packed 3-float rest positions (len `3 * n_vertices`).
    pub rest: Vec<f32>,
    /// Flattened triangle vertex indices (len `3 * n_faces`).
    pub faces: Vec<i32>,
    pub pinned: Vec<u8>,
    pub geom: RestGeometry,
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
fn norm3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
fn pos3(buf: &[f32], i: usize) -> [f32; 3] {
    [buf[3 * i], buf[3 * i + 1], buf[3 * i + 2]]
}

/// Compute rest geometry (edges, hinges, bending weights, Dm^-1, area, mass, CSR elastic gather).
/// Uses `density` and `bend_stiffness` (hanging cloth: `0.2, 0.001`; two-layers: `0.25, 0.0005`).
/// When `sort_hinges` is `true` (hanging cloth), hinges follow sorted edge order; when `false`
/// (two-layers garment), hinges preserve first-encounter insertion order matching Python's `dict`.
pub fn compute_rest_geometry(
    rest: &[f32],
    faces: &[i32],
    density: f32,
    bend_stiffness: f32,
    check_manifold: bool,
    sort_hinges: bool,
) -> Result<RestGeometry> {
    let n_vertices = rest.len() / 3;
    let n_faces = faces.len() / 3;
    let mut dm_inv = Vec::with_capacity(n_faces * 4);
    let mut area = Vec::with_capacity(n_faces);
    let mut double_areas = Vec::with_capacity(n_faces);
    let mut mass = vec![0.0_f32; n_vertices];

    // Preserve first-encounter insertion order matching Python dict (`adjacent.setdefault(...)`).
    let mut edge_to_slot: HashMap<(i32, i32), usize> = HashMap::with_capacity(n_faces * 2);
    let mut edge_entries: Vec<((i32, i32), Vec<i32>)> = Vec::with_capacity(n_faces * 2);

    for f in 0..n_faces {
        let i0 = faces[3 * f];
        let i1 = faces[3 * f + 1];
        let i2 = faces[3 * f + 2];
        let p = pos3(rest, i0 as usize);
        let q = pos3(rest, i1 as usize);
        let r = pos3(rest, i2 as usize);
        let u = sub3(q, p);
        let v = sub3(r, p);
        let n = cross3(u, v);
        let double_area = norm3(n);
        if double_area <= 2.0e-12 {
            bail!("Degenerate rest triangle {f} (double_area={double_area})");
        }
        let u_len = norm3(u);
        let basis0 = [u[0] / u_len, u[1] / u_len, u[2] / u_len];
        let n_unit = [n[0] / double_area, n[1] / double_area, n[2] / double_area];
        let basis1 = cross3(n_unit, basis0);

        // Dm = [basis0; basis1] @ [u, v]
        let dm00 = dot3(basis0, u);
        let dm01 = dot3(basis0, v);
        let dm10 = dot3(basis1, u);
        let dm11 = dot3(basis1, v);
        let det = dm00 * dm11 - dm01 * dm10;
        let inv_det = 1.0 / det;
        dm_inv.push(dm11 * inv_det);
        dm_inv.push(-dm01 * inv_det);
        dm_inv.push(-dm10 * inv_det);
        dm_inv.push(dm00 * inv_det);

        area.push(double_area * 0.5);
        double_areas.push(double_area);

        for (a, b, tip) in [(i0, i1, i2), (i1, i2, i0), (i2, i0, i1)] {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&slot) = edge_to_slot.get(&key) {
                edge_entries[slot].1.push(tip);
            } else {
                let slot = edge_entries.len();
                edge_to_slot.insert(key, slot);
                edge_entries.push((key, vec![tip]));
            }
        }
    }

    // Corner-major mass accumulation matching `for corner in faces.T: np.add.at(mass, corner, ...)`.
    for corner in 0..3 {
        for (f, &da) in double_areas.iter().enumerate() {
            let v = faces[3 * f + corner] as usize;
            mass[v] += density * da / 6.0;
        }
    }

    if check_manifold && edge_entries.iter().any(|(_, tips)| tips.len() > 2) {
        bail!("Nonmanifold garment mesh");
    }

    let mut edges: Vec<[i32; 2]> = edge_entries.iter().map(|&((a, b), _)| [a, b]).collect();
    edges.sort_unstable();

    let mut hinges = Vec::new();
    let mut bend_weights = Vec::new();
    if sort_hinges {
        let mut sorted_entries = edge_entries;
        sorted_entries.sort_unstable_by_key(|&(k, _)| k);
        for ((e0, e1), tips) in sorted_entries {
            if tips.len() == 2 {
                hinges.push([tips[0], tips[1], e0, e1]);
                let d = sub3(pos3(rest, e1 as usize), pos3(rest, e0 as usize));
                bend_weights.push(bend_stiffness * norm3(d));
            }
        }
    } else {
        for ((e0, e1), tips) in edge_entries {
            if tips.len() == 2 {
                hinges.push([tips[0], tips[1], e0, e1]);
                let d = sub3(pos3(rest, e1 as usize), pos3(rest, e0 as usize));
                bend_weights.push(bend_stiffness * norm3(d));
            }
        }
    }

    let (elastic_offsets, elastic_corners) =
        build_elastic_gather_csr(faces, &hinges, n_vertices);

    Ok(RestGeometry {
        edges,
        hinges,
        bend_weights,
        dm_inv,
        area,
        mass,
        elastic_offsets,
        elastic_corners,
    })
}

/// Build CSR gather table mapping each vertex to its sorted slot indices in `(rows, 7, 3)`
/// matching the Warp reference scatter order in `elastic_metal.py`.
pub fn build_elastic_gather_csr(
    faces: &[i32],
    hinges: &[[i32; 4]],
    n_vertices: usize,
) -> (Vec<i32>, Vec<i32>) {
    let n_faces = faces.len() / 3;
    let mut per_vertex: Vec<Vec<i32>> = vec![Vec::new(); n_vertices];
    for r in 0..n_faces {
        for c in 0..3 {
            let v = faces[3 * r + c] as usize;
            per_vertex[v].push((7 * r + c) as i32);
        }
    }
    for (r, h) in hinges.iter().enumerate() {
        for (c, &vid) in h.iter().enumerate() {
            per_vertex[vid as usize].push((7 * r + 3 + c) as i32);
        }
    }
    let mut offsets = Vec::with_capacity(n_vertices + 1);
    let mut corners = Vec::with_capacity(n_faces * 3 + hinges.len() * 4);
    offsets.push(0i32);
    for list in &mut per_vertex {
        list.sort_unstable();
        corners.extend_from_slice(list);
        offsets.push(corners.len() as i32);
    }
    (offsets, corners)
}

/// Construct the contact-free hanging-cloth benchmark scene (matches `cloth.py::hanging_cloth`).
pub fn hanging_cloth(size: usize) -> Result<HangingClothScene> {
    if size < 2 {
        bail!("grid_size must be >= 2");
    }
    let n_vertices = size * size;
    let mut rest = Vec::with_capacity(n_vertices * 3);
    let denom = (size - 1) as f32;
    for row in 0..size {
        let z = (row as f32) / denom;
        for col in 0..size {
            let x = (col as f32) / denom - 0.5_f32;
            rest.push(x);
            rest.push(0.0_f32);
            rest.push(z);
        }
    }
    let mut faces = Vec::with_capacity((size - 1) * (size - 1) * 6);
    for row in 0..(size - 1) {
        for col in 0..(size - 1) {
            let a = (row * size + col) as i32;
            let s = size as i32;
            faces.extend_from_slice(&[a, a + s, a + 1]);
            faces.extend_from_slice(&[a + 1, a + s, a + s + 1]);
        }
    }
    let mut pinned = vec![0u8; n_vertices];
    pinned[0] = 1;
    pinned[size - 1] = 1;

    let geom = compute_rest_geometry(&rest, &faces, 0.2, 0.001, false, true)?;
    Ok(HangingClothScene {
        grid_size: size,
        n_vertices,
        rest,
        faces,
        pinned,
        geom,
    })
}

/// Two-layers stair-climbing scene loaded from `garment.npz` and `body.npz`.
#[derive(Clone, Debug)]
pub struct TwoLayersSequence {
    pub n_vertices: usize,
    pub n_faces: usize,
    pub n_body_vertices: usize,
    pub n_body_faces: usize,
    pub n_body_frames: usize,
    /// Packed 3-float garment rest positions (len `3 * n_vertices`).
    pub rest: Vec<f32>,
    /// Packed 3-float initial garment positions (len `3 * n_vertices`).
    pub positions: Vec<f32>,
    /// Packed 3-float initial garment velocities (len `3 * n_vertices`).
    pub velocities: Vec<f32>,
    /// Flattened garment triangle indices (len `3 * n_faces`).
    pub faces: Vec<i32>,
    /// Per-vertex garment component id (0 = dress, 1 = jacket).
    pub components: Vec<i32>,
    /// Packed body vertex trajectories: `n_body_frames * n_body_vertices * 3`.
    pub bodies: Vec<f32>,
    /// Body frame timestamps in seconds (len `n_body_frames`).
    pub times: Vec<f64>,
    /// Flattened body triangle indices (len `3 * n_body_faces`).
    pub body_faces: Vec<i32>,
}

impl TwoLayersSequence {
    /// Total physics steps in the full sequence (`round(times.last() / DT)` = 4040).
    pub fn total_steps(&self) -> usize {
        (self.times[self.times.len() - 1] / DT).round() as usize
    }

    /// Interpolate moving-body vertices at physics step `step` (exact match to `scene.py::body_at`).
    pub fn body_at(&self, step: usize, out: &mut [f32]) {
        let stride = self.n_body_vertices * 3;
        debug_assert_eq!(out.len(), stride);
        let t = (step as f64) * DT;
        // searchsorted(times, t, side="right") - 1
        let right = self.times.partition_point(|&ts| ts <= t);
        let idx = right.saturating_sub(1).min(self.n_body_frames - 2);
        let t0 = self.times[idx];
        let t1 = self.times[idx + 1];
        let weight = (((t - t0) / (t1 - t0)).clamp(0.0, 1.0)) as f32;
        let b0 = &self.bodies[idx * stride..(idx + 1) * stride];
        let b1 = &self.bodies[(idx + 1) * stride..(idx + 2) * stride];
        for i in 0..stride {
            out[i] = b0[i] + weight * (b1[i] - b0[i]);
        }
    }

    pub fn body_at_vec(&self, step: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; self.n_body_vertices * 3];
        self.body_at(step, &mut out);
        out
    }

    pub fn rest_geometry(&self) -> Result<RestGeometry> {
        compute_rest_geometry(&self.rest, &self.faces, 0.25, 0.0005, true, false)
    }
}

/// Verify SHA-256 digests of `garment.npz` and `body.npz`.
pub fn verify_two_layers_files(dir: &Path) -> Result<()> {
    for &(name, expected) in DIGESTS {
        let path = dir.join(name);
        let mut file = File::open(&path)
            .with_context(|| format!("Missing scene file {}", path.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 65536];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let digest = format!("{:x}", hasher.finalize());
        if digest != expected {
            bail!(
                "{name} differs from the authors' two-layers data (got {digest}, expected {expected})"
            );
        }
    }
    Ok(())
}

/// Download and verify `garment.npz` and `body.npz` into `destination` if absent (matches `fetch.py`).
pub fn fetch_two_layers(destination: &Path) -> Result<()> {
    if destination.exists() {
        return verify_two_layers_files(destination);
    }
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let tmp_dir = TempDir::new_in(parent).context("Failed to create temporary fetch directory")?;

    let mut curl = Command::new("/usr/bin/curl")
        .args(["-fLsS", "--connect-timeout", "30", TWO_LAYERS_URL])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("Failed to spawn /usr/bin/curl")?;
    let curl_out = curl
        .stdout
        .take()
        .ok_or_else(|| anyhow!("curl stdout missing"))?;

    let mut unwrap = Command::new("/usr/bin/tar")
        .args(["-xOqf", "-", "nedo-examples.zip"])
        .stdin(Stdio::from(curl_out))
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("Failed to spawn /usr/bin/tar (unwrap)")?;
    let unwrap_out = unwrap
        .stdout
        .take()
        .ok_or_else(|| anyhow!("tar unwrap stdout missing"))?;

    let status = Command::new("/usr/bin/tar")
        .args([
            "-xqf",
            "-",
            "-C",
            tmp_dir
                .path()
                .to_str()
                .ok_or_else(|| anyhow!("Non-UTF8 temp path"))?,
            "nedo-examples/two-layers/garment.npz",
            "nedo-examples/two-layers/body.npz",
        ])
        .stdin(Stdio::from(unwrap_out))
        .status()
        .context("Failed to run /usr/bin/tar (extract)")?;

    let _ = unwrap.kill();
    let _ = curl.kill();
    let _ = unwrap.wait();
    let _ = curl.wait();

    if !status.success() {
        bail!("Failed to extract two-layers scene from archive (tar exit {status})");
    }

    let extracted = tmp_dir.path().join("nedo-examples").join("two-layers");
    verify_two_layers_files(&extracted)?;
    match std::fs::rename(&extracted, destination) {
        Ok(()) => Ok(()),
        Err(e) => {
            if destination.exists() {
                verify_two_layers_files(destination)
            } else {
                Err(e).context("Failed to move fetched two-layers directory")
            }
        }
    }
}

/// Load and SHA-256-verify the two-layers scene from `dir`.
pub fn load_two_layers_sequence(dir: &Path) -> Result<TwoLayersSequence> {
    verify_two_layers_files(dir)?;
    let mut g = read_npz(&dir.join("garment.npz"))?;
    let mut b = read_npz(&dir.join("body.npz"))?;

    let (rest_shape, rest) = g
        .remove("rest")
        .ok_or_else(|| anyhow!("Missing 'rest' in garment.npz"))?
        .into_f32()?;
    let (_, positions) = g
        .remove("cloth_positions")
        .ok_or_else(|| anyhow!("Missing 'cloth_positions' in garment.npz"))?
        .into_f32()?;
    let (_, velocities) = g
        .remove("cloth_velocities")
        .ok_or_else(|| anyhow!("Missing 'cloth_velocities' in garment.npz"))?
        .into_f32()?;
    let (faces_shape, faces) = g
        .remove("triangles")
        .ok_or_else(|| anyhow!("Missing 'triangles' in garment.npz"))?
        .into_i32()?;
    let (_, components) = g
        .remove("component_id")
        .ok_or_else(|| anyhow!("Missing 'component_id' in garment.npz"))?
        .into_i32()?;

    let (bodies_shape, bodies) = b
        .remove("vertices")
        .ok_or_else(|| anyhow!("Missing 'vertices' in body.npz"))?
        .into_f32()?;
    let (_, times) = b
        .remove("timestamps")
        .ok_or_else(|| anyhow!("Missing 'timestamps' in body.npz"))?
        .into_f64()?;
    let (bfaces_shape, body_faces) = b
        .remove("body_triangles")
        .ok_or_else(|| anyhow!("Missing 'body_triangles' in body.npz"))?
        .into_i32()?;

    Ok(TwoLayersSequence {
        n_vertices: rest_shape[0],
        n_faces: faces_shape[0],
        n_body_frames: bodies_shape[0],
        n_body_vertices: bodies_shape[1],
        n_body_faces: bfaces_shape[0],
        rest,
        positions,
        velocities,
        faces,
        components,
        bodies,
        times,
        body_faces,
    })
}
