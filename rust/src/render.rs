//! Native Rust software triangle rasterizer piping raw RGB24 frames to `ffmpeg`.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow, bail, ensure};
use tempfile::TempDir;

use crate::npy::read_npy;
use crate::scene::{DT, TwoLayersSequence};

/// Verify `ffmpeg` is available on `PATH` before launching long simulations or renders.
pub fn ensure_ffmpeg_available() -> Result<()> {
    let status = Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .context("ffmpeg is required for MP4 encoding but could not be executed from PATH")?;
    ensure!(status.success(), "ffmpeg -version exited with {status}");
    Ok(())
}

const HANGING_W: usize = 800;
const HANGING_H: usize = 640;
const TWO_LAYERS_W: usize = 1280;
const TWO_LAYERS_H: usize = 720;
const FPS: usize = 30;

struct Canvas {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

impl Canvas {
    fn new(w: usize, h: usize, bg: [u8; 3]) -> Self {
        let mut rgb = vec![0u8; w * h * 3];
        for px in rgb.chunks_exact_mut(3) {
            px.copy_from_slice(&bg);
        }
        Self { w, h, rgb }
    }

    #[inline]
    fn put(&mut self, x: isize, y: isize, color: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let off = ((y as usize) * self.w + (x as usize)) * 3;
            self.rgb[off] = color[0];
            self.rgb[off + 1] = color[1];
            self.rgb[off + 2] = color[2];
        }
    }

    fn blit(&mut self, src: &Canvas, dst_x: usize, dst_y: usize) {
        for y in 0..src.h {
            let ty = dst_y + y;
            if ty >= self.h {
                break;
            }
            let copy_w = src.w.min(self.w.saturating_sub(dst_x));
            let s_off = y * src.w * 3;
            let d_off = (ty * self.w + dst_x) * 3;
            self.rgb[d_off..d_off + copy_w * 3].copy_from_slice(&src.rgb[s_off..s_off + copy_w * 3]);
        }
    }

    fn draw_circle(&mut self, cx: isize, cy: isize, r: isize, color: [u8; 3]) {
        let r2 = r * r;
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r2 {
                    self.put(cx + dx, cy + dy, color);
                }
            }
        }
    }

    fn draw_text(&mut self, x: usize, y: usize, text: &str, color: [u8; 3], scale: usize) {
        let mut cursor = x as isize;
        let advance = (6 * scale) as isize;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch);
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 != 0 {
                        for sy in 0..scale {
                            for sx in 0..scale {
                                self.put(
                                    cursor + (col * scale + sx) as isize,
                                    (y + row * scale + sy) as isize,
                                    color,
                                );
                            }
                        }
                    }
                }
            }
            cursor += advance;
        }
    }

    fn draw_text_right(&mut self, right_x: usize, y: usize, text: &str, color: [u8; 3], scale: usize) {
        let width = text.chars().count() * 6 * scale;
        let start_x = right_x.saturating_sub(width);
        self.draw_text(start_x, y, text, color, scale);
    }
}

/// Minimal crisp 5x7 uppercase/lowercase/digit/punctuation bitmap font for video HUD labels.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        _ => [0x00; 7],
    }
}

struct FfmpegPipe {
    child: std::process::Child,
    stdin: Option<std::process::ChildStdin>,
    _tmp_dir: TempDir,
    tmp_path: std::path::PathBuf,
    final_path: std::path::PathBuf,
    finished: bool,
}

impl Drop for FfmpegPipe {
    fn drop(&mut self) {
        if !self.finished {
            drop(self.stdin.take());
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

impl FfmpegPipe {
    fn open(output: &Path, width: usize, height: usize, fps: usize) -> Result<Self> {
        if let Some(parent) = output.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let tmp_dir =
            TempDir::new_in(parent).context("Failed to create temporary render directory")?;
        let tmp_path = tmp_dir.path().join("video.mp4");
        let mut child = Command::new("ffmpeg")
            .args([
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                &format!("{width}x{height}"),
                "-r",
                &fps.to_string(),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
                tmp_path
                    .to_str()
                    .ok_or_else(|| anyhow!("Non-UTF8 temp video path"))?,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .context("Failed to spawn ffmpeg (ensure ffmpeg is installed in PATH)")?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow!("Failed to open ffmpeg stdin"))?;
        Ok(Self {
            child,
            stdin: Some(stdin),
            _tmp_dir: tmp_dir,
            tmp_path,
            final_path: output.to_path_buf(),
            finished: false,
        })
    }

    fn write_frame(&mut self, rgb: &[u8]) -> Result<()> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| anyhow!("ffmpeg stdin already closed"))?;
        stdin
            .write_all(rgb)
            .context("Failed writing frame to ffmpeg stdin")
    }

    fn finish(mut self) -> Result<()> {
        if let Some(mut stdin) = self.stdin.take() {
            stdin.flush()?;
        }
        let status = self.child.wait()?;
        self.finished = true;
        if !status.success() {
            bail!("ffmpeg exited with status {status}");
        }
        std::fs::rename(&self.tmp_path, &self.final_path).with_context(|| {
            format!(
                "Failed to move rendered video to {}",
                self.final_path.display()
            )
        })?;
        Ok(())
    }
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1.0e-12);
    [v[0] / len, v[1] / len, v[2] / len]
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
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Software z-buffered triangle rasterizer with per-vertex Gouraud luminance.
fn rasterize_mesh(
    points: &[[f32; 3]],
    faces: &[i32],
    luminance: &[f32],
    face_colors: &[[f32; 3]],
    width: usize,
    height: usize,
    bg: [u8; 3],
) -> Canvas {
    let mut canvas = Canvas::new(width, height, bg);
    let mut depth = vec![f32::NEG_INFINITY; width * height];
    let n_faces = faces.len() / 3;

    for i in 0..n_faces {
        let a = faces[3 * i] as usize;
        let b = faces[3 * i + 1] as usize;
        let c = faces[3 * i + 2] as usize;
        let p = points[a];
        let q = points[b];
        let r = points[c];
        let det = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
        if det.abs() < 1.0e-9 {
            continue;
        }
        let inv_det = 1.0 / det;
        let min_x = p[0].min(q[0]).min(r[0]).floor().max(0.0) as usize;
        let max_x = ((p[0].max(q[0]).max(r[0]).ceil() as isize) + 1)
            .clamp(0, width as isize) as usize;
        let min_y = p[1].min(q[1]).min(r[1]).floor().max(0.0) as usize;
        let max_y = ((p[1].max(q[1]).max(r[1]).ceil() as isize) + 1)
            .clamp(0, height as isize) as usize;

        let col = face_colors[i];
        let la = luminance[a];
        let lb = luminance[b];
        let lc = luminance[c];
        let r1_p1 = r[1] - p[1];
        let r0_p0 = r[0] - p[0];
        let q0_p0 = q[0] - p[0];
        let q1_p1 = q[1] - p[1];

        for y in min_y..max_y {
            let dy = (y as f32) + 0.5 - p[1];
            let row_off = y * width;
            for x in min_x..max_x {
                let dx = (x as f32) + 0.5 - p[0];
                let v = (dx * r1_p1 - dy * r0_p0) * inv_det;
                let w = (q0_p0 * dy - q1_p1 * dx) * inv_det;
                let u = 1.0 - v - w;
                if u >= 0.0 && v >= 0.0 && w >= 0.0 {
                    let z = u * p[2] + v * q[2] + w * r[2];
                    let idx = row_off + x;
                    if z > depth[idx] {
                        depth[idx] = z;
                        let shade = u * la + v * lb + w * lc;
                        let px = idx * 3;
                        canvas.rgb[px] = (col[0] * shade).clamp(0.0, 255.0) as u8;
                        canvas.rgb[px + 1] = (col[1] * shade).clamp(0.0, 255.0) as u8;
                        canvas.rgb[px + 2] = (col[2] * shade).clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }
    canvas
}

/// Render the hanging-cloth preview MP4 (matches `src/nedo_metal/render.py`).
pub fn render_hanging_cloth(
    frames: &[Vec<f32>],
    faces: &[i32],
    pins: &[u8],
    output: &Path,
) -> Result<()> {
    ensure!(!frames.is_empty(), "Cannot render empty hanging-cloth rollout");
    let first_len = frames[0].len();
    ensure!(
        first_len > 0 && first_len.is_multiple_of(3),
        "Invalid vertex buffer length {first_len} (must be positive multiple of 3)"
    );
    let n_verts = first_len / 3;
    ensure!(
        frames.iter().all(|f| f.len() == first_len),
        "Inconsistent frame lengths in hanging-cloth rollout"
    );
    ensure!(faces.len().is_multiple_of(3), "Invalid face index array length {}", faces.len());
    ensure!(
        faces.iter().all(|&idx| idx >= 0 && (idx as usize) < n_verts),
        "Out-of-bounds vertex index in hanging-cloth faces"
    );
    ensure!(
        pins.len() == n_verts,
        "Pinned mask length {} != vertex count {n_verts}",
        pins.len()
    );

    let view = normalize3([0.84, 0.58, 1.5]);
    let right = normalize3(cross3([0.0, 1.0, 0.0], view));
    let up = cross3(view, right);
    let light = [0.3_f32, 0.8, 0.52];

    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    for frame in frames {
        let n = frame.len() / 3;
        for i in 0..n {
            let p = [frame[3 * i], frame[3 * i + 1], frame[3 * i + 2]];
            let u = dot3(p, right);
            let v = -dot3(p, up);
            lo[0] = lo[0].min(u);
            lo[1] = lo[1].min(v);
            hi[0] = hi[0].max(u);
            hi[1] = hi[1].max(v);
        }
    }
    let sx = ((HANGING_W as f32) - 120.0) / (hi[0] - lo[0]).max(1.0e-6);
    let sy = ((HANGING_H as f32) - 120.0) / (hi[1] - lo[1]).max(1.0e-6);
    let scale = sx.min(sy);
    let ox = (HANGING_W as f32) * 0.5 - scale * (hi[0] + lo[0]) * 0.5;
    let oy = (HANGING_H as f32) * 0.5 - scale * (hi[1] + lo[1]) * 0.5;

    let n_faces = faces.len() / 3;
    let rest = &frames[0];
    let mut base_palette = Vec::with_capacity(n_faces);
    for f in 0..n_faces {
        let i0 = faces[3 * f] as usize;
        let i1 = faces[3 * f + 1] as usize;
        let i2 = faces[3 * f + 2] as usize;
        let cx = (rest[3 * i0] + rest[3 * i1] + rest[3 * i2]) / 3.0;
        let cz = (rest[3 * i0 + 2] + rest[3 * i1 + 2] + rest[3 * i2 + 2]) / 3.0;
        let check = (((cx + 0.5) * 8.0).floor() as i32 + (cz * 8.0).floor() as i32).rem_euclid(2);
        if check == 0 {
            base_palette.push([55.0_f32, 141.0, 174.0]);
        } else {
            base_palette.push([143.0_f32, 202.0, 208.0]);
        }
    }

    let n_verts = frames[0].len() / 3;
    let _ = n_verts;
    let count = (((frames.len().saturating_sub(1)) as f64) * DT * (FPS as f64))
        .round()
        .max(1.0) as usize;

    let mut pipe = FfmpegPipe::open(output, HANGING_W, HANGING_H, FPS)?;
    let ones_lum = vec![1.0_f32; n_verts];

    for k in 0..count {
        let idx = if count <= 1 {
            0
        } else {
            ((k as f64) * ((frames.len() - 1) as f64) / ((count - 1) as f64)).round() as usize
        };
        let x = &frames[idx];
        let mut pts = Vec::with_capacity(n_verts);
        for v in 0..n_verts {
            let p = [x[3 * v], x[3 * v + 1], x[3 * v + 2]];
            pts.push([
                dot3(p, right) * scale + ox,
                -dot3(p, up) * scale + oy,
                dot3(p, view),
            ]);
        }
        let mut face_colors = Vec::with_capacity(n_faces);
        for f in 0..n_faces {
            let i0 = faces[3 * f] as usize;
            let i1 = faces[3 * f + 1] as usize;
            let i2 = faces[3 * f + 2] as usize;
            let p0 = [x[3 * i0], x[3 * i0 + 1], x[3 * i0 + 2]];
            let p1 = [x[3 * i1], x[3 * i1 + 1], x[3 * i1 + 2]];
            let p2 = [x[3 * i2], x[3 * i2 + 1], x[3 * i2 + 2]];
            let n = normalize3(cross3(
                [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]],
                [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]],
            ));
            let shade = 0.58 + 0.42 * dot3(n, light).abs();
            let c = base_palette[f];
            face_colors.push([c[0] * shade, c[1] * shade, c[2] * shade]);
        }

        let mut canvas = rasterize_mesh(
            &pts,
            faces,
            &ones_lum,
            &face_colors,
            HANGING_W,
            HANGING_H,
            [246, 245, 241],
        );
        for v in 0..n_verts {
            if pins[v] != 0 {
                canvas.draw_circle(
                    pts[v][0].round() as isize,
                    pts[v][1].round() as isize,
                    5,
                    [164, 61, 40],
                );
            }
        }
        let label = format!("NeDO  /  Hanging cloth    {:.2} s", (idx as f64) * DT);
        canvas.draw_text(25, 24, &label, [42, 54, 60], 2);
        pipe.write_frame(&canvas.rgb)?;
    }

    pipe.finish()
}

#[allow(clippy::too_many_arguments)]
fn render_two_layers_view(
    vertices: &[f32],
    faces: &[i32],
    face_colors: &[[f32; 3]],
    center: [f32; 3],
    direction: [f32; 3],
    scale: f32,
    width: usize,
    height: usize,
) -> Canvas {
    let n_verts = vertices.len() / 3;
    let n_faces = faces.len() / 3;
    let mut normals = vec![[0.0_f32; 3]; n_verts];
    for f in 0..n_faces {
        let a = faces[3 * f] as usize;
        let b = faces[3 * f + 1] as usize;
        let c = faces[3 * f + 2] as usize;
        let pa = [vertices[3 * a], vertices[3 * a + 1], vertices[3 * a + 2]];
        let pb = [vertices[3 * b], vertices[3 * b + 1], vertices[3 * b + 2]];
        let pc = [vertices[3 * c], vertices[3 * c + 1], vertices[3 * c + 2]];
        let an = cross3(
            [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]],
            [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]],
        );
        for v in [a, b, c] {
            normals[v][0] += an[0];
            normals[v][1] += an[1];
            normals[v][2] += an[2];
        }
    }

    let dir = normalize3(direction);
    let light = [-0.35_f32, 0.70, 0.62];
    let right = normalize3(cross3([0.0, 1.0, 0.0], dir));
    let up = cross3(dir, right);

    let mut luminance = Vec::with_capacity(n_verts);
    let mut points = Vec::with_capacity(n_verts);
    let hw = (width as f32) * 0.5;
    let hh = (height as f32) * 0.5;
    for v in 0..n_verts {
        let mut n = normalize3(normals[v]);
        if dot3(n, dir) < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        luminance.push(0.52 + 0.48 * dot3(n, light).clamp(0.0, 1.0));

        let dx = vertices[3 * v] - center[0];
        let dy = vertices[3 * v + 1] - center[1];
        let dz = vertices[3 * v + 2] - center[2];
        let p = [dx, dy, dz];
        points.push([
            dot3(p, right) * scale + hw,
            -dot3(p, up) * scale + hh,
            dot3(p, dir),
        ]);
    }

    rasterize_mesh(
        &points,
        faces,
        &luminance,
        face_colors,
        width,
        height,
        [236, 238, 233],
    )
}

fn median_pos(cloth: &[f32]) -> [f32; 3] {
    let n = cloth.len() / 3;
    let mut out = [0.0_f32; 3];
    for c in 0..3 {
        let mut vals: Vec<f32> = (0..n).map(|i| cloth[3 * i + c]).collect();
        let mid = n / 2;
        vals.select_nth_unstable_by(mid, f32::total_cmp);
        out[c] = vals[mid];
    }
    out
}

/// Render the two-layers moving body + jacket + dress dual-view MP4 (matches `two_layers/render.py`).
pub fn render_two_layers(
    scene: &TwoLayersSequence,
    rollout_dir: &Path,
    output: &Path,
) -> Result<()> {
    let (pos_shape, positions) = read_npy(&rollout_dir.join("positions.npy"))?.into_f32()?;
    let (_, steps) = read_npy(&rollout_dir.join("steps.npy"))?.into_i64()?;
    ensure!(!steps.is_empty(), "Empty steps.npy in {}", rollout_dir.display());
    if pos_shape.len() != 3
        || pos_shape[0] != steps.len()
        || pos_shape[1] != scene.n_vertices
        || pos_shape[2] != 3
    {
        bail!(
            "Incompatible positions.npy shape {pos_shape:?} for steps len {} and {} vertices",
            steps.len(),
            scene.n_vertices
        );
    }
    ensure!(
        steps.iter().all(|&s| s >= 0),
        "Negative step index in steps.npy"
    );

    let body_count = scene.n_body_vertices as i32;
    let mut combined_faces = Vec::with_capacity((scene.n_body_faces + scene.n_faces) * 3);
    combined_faces.extend_from_slice(&scene.body_faces);
    for &idx in &scene.faces {
        combined_faces.push(idx + body_count);
    }

    let mut face_colors = Vec::with_capacity(scene.n_body_faces + scene.n_faces);
    for _ in 0..scene.n_body_faces {
        face_colors.push([215.0_f32, 208.0, 190.0]);
    }
    for f in 0..scene.n_faces {
        let v0 = scene.faces[3 * f] as usize;
        let comp = scene.components[v0];
        if comp == 0 {
            face_colors.push([235.0_f32, 165.0, 65.0]);
        } else {
            face_colors.push([37.0_f32, 161.0, 157.0]);
        }
    }

    let n_render_frames = if steps.len() > 1 { steps.len() - 1 } else { 1 };
    let mut body_buf = vec![0.0_f32; scene.n_body_vertices * 3];
    let mut verts = Vec::with_capacity((scene.n_body_vertices + scene.n_vertices) * 3);
    let stride = scene.n_vertices * 3;

    let mut pipe = FfmpegPipe::open(output, TWO_LAYERS_W, TWO_LAYERS_H, FPS)?;
    for k in 0..n_render_frames {
        let step = steps[k] as usize;
        let cloth = &positions[k * stride..(k + 1) * stride];
        scene.body_at(step, &mut body_buf);
        verts.clear();
        verts.extend_from_slice(&body_buf);
        verts.extend_from_slice(cloth);

        let mut bmin = [f32::INFINITY; 3];
        let mut bmax = [f32::NEG_INFINITY; 3];
        for i in 0..scene.n_body_vertices {
            for c in 0..3 {
                let v = body_buf[3 * i + c];
                bmin[c] = bmin[c].min(v);
                bmax[c] = bmax[c].max(v);
            }
        }
        let left_center = [
            (bmin[0] + bmax[0]) * 0.5,
            (bmin[1] + bmax[1]) * 0.5,
            (bmin[2] + bmax[2]) * 0.5,
        ];
        let left = render_two_layers_view(
            &verts,
            &combined_faces,
            &face_colors,
            left_center,
            [0.44, 0.12, 1.0],
            276.0,
            666,
            560,
        );
        let right_center = median_pos(cloth);
        let right = render_two_layers_view(
            &verts,
            &combined_faces,
            &face_colors,
            right_center,
            [-0.60, 0.09, 1.0],
            438.0,
            526,
            560,
        );

        let mut frame = Canvas::new(TWO_LAYERS_W, TWO_LAYERS_H, [248, 248, 244]);
        frame.blit(&left, 30, 81);
        frame.blit(&right, 724, 81);
        frame.draw_text(30, 26, "NeDO-Metal  /  Two layers", [21, 50, 54], 3);
        let ts = format!("{:05.2} s", (step as f64) * DT);
        frame.draw_text_right(1248, 32, &ts, [21, 50, 54], 3);
        frame.draw_text(31, 664, "Stair climb   /   full body", [38, 68, 71], 2);
        frame.draw_text(725, 664, "Garment detail", [38, 68, 71], 2);
        pipe.write_frame(&frame.rgb)?;
    }

    pipe.finish()
}
