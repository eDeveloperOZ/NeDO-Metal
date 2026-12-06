"""Render the moving body and both simulated garments from two tracking views."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw
import warp as wp

from .scene import DT, load_sequence

WIDTH, HEIGHT = 1280, 720
FPS = 30


@wp.kernel
def rasterize(
    vertices: wp.array[wp.vec3],
    faces: wp.array2d[int],
    luminance: wp.array[float],
    colors: wp.array[wp.vec3],
    depth: wp.array2d[float],
    image: wp.array3d[wp.uint8],
):
    # The CPU backend visits faces serially. Keep the nearest visible surface per pixel.
    i = wp.tid()
    a, b, c = faces[i, 0], faces[i, 1], faces[i, 2]
    p, q, r = vertices[a], vertices[b], vertices[c]
    det = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    if wp.abs(det) < 1.0e-9:
        return
    lo, hi = wp.min(p, wp.min(q, r)), wp.max(p, wp.max(q, r))
    for y in range(
        wp.max(0, int(wp.floor(lo[1]))), wp.min(depth.shape[0], int(wp.ceil(hi[1])) + 1)
    ):
        for x in range(
            wp.max(0, int(wp.floor(lo[0]))),
            wp.min(depth.shape[1], int(wp.ceil(hi[0])) + 1),
        ):
            dx, dy = float(x) + 0.5 - p[0], float(y) + 0.5 - p[1]
            v = (dx * (r[1] - p[1]) - dy * (r[0] - p[0])) / det
            w = ((q[0] - p[0]) * dy - (q[1] - p[1]) * dx) / det
            u = 1.0 - v - w
            if wp.min(u, wp.min(v, w)) >= 0.0:
                z = u * p[2] + v * q[2] + w * r[2]
                if z > depth[y, x]:
                    depth[y, x] = z
                    shade = u * luminance[a] + v * luminance[b] + w * luminance[c]
                    for channel in range(3):
                        image[y, x, channel] = wp.uint8(
                            wp.clamp(colors[i][channel] * shade, 0.0, 255.0)
                        )


def view(vertices, faces, face_buffer, colors, center, direction, scale, size):
    normal = np.zeros_like(vertices)
    tris = vertices[faces]
    area_normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    for corner in faces.T:
        np.add.at(normal, corner, area_normals)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.0e-12)
    direction = np.asarray(direction, np.float32)
    direction /= np.linalg.norm(direction)
    # Two-sided fabric shaded on the side facing the camera.
    normal *= np.where((normal @ direction)[:, None] >= 0, 1, -1)
    light = np.array([-0.35, 0.70, 0.62], np.float32)
    shade = (0.52 + 0.48 * np.clip(normal @ light, 0, 1)).astype(np.float32)
    right = np.cross([0.0, 1.0, 0.0], direction)
    right /= np.linalg.norm(right)
    up = np.cross(direction, right)
    basis = np.array([right * scale, -up * scale, direction], np.float32)
    points = (vertices - center) @ basis.T
    width, height = size
    points[:, :2] += (width / 2, height / 2)
    pixels = np.full((height, width, 3), [236, 238, 233], np.uint8)
    depth = np.full((height, width), -np.inf, np.float32)
    wp.launch(
        rasterize,
        len(faces),
        inputs=[
            wp.array(points, dtype=wp.vec3),
            face_buffer,
            wp.array(shade),
            colors,
            wp.array(depth, copy=False),
            wp.array(pixels, copy=False),
        ],
        device="cpu",
    )
    return Image.fromarray(pixels)


def render(data, rollout, output):
    scene = load_sequence(data)
    result = json.loads((rollout / "result.json").read_text())
    positions = np.load(rollout / "positions.npy", mmap_mode="r")
    steps = np.load(rollout / "steps.npy")
    # At 30 Hz the last saved state is the endpoint of the last displayed interval.
    # Including both endpoints would add one frame to the measured playback duration.
    if steps[-1] != result["steps"] or len(steps) != len(positions):
        raise ValueError("Incomplete trajectory")
    body_count = len(scene.bodies[0])
    faces = np.concatenate((scene.body_faces, scene.faces + body_count))
    face_buffer = wp.array(faces, dtype=wp.int32, device="cpu")
    cloth_colors = np.array([[235, 165, 65], [37, 161, 157]], np.float32)
    palette = np.concatenate(
        (
            np.tile([215, 208, 190], (len(scene.body_faces), 1)),
            cloth_colors[scene.components[scene.faces[:, 0]]],
        )
    )
    colors = wp.array(palette, dtype=wp.vec3, device="cpu")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        movie = Path(tmp) / "sequence.mp4"
        writer = imageio_ffmpeg.write_frames(
            str(movie),
            (WIDTH, HEIGHT),
            fps=FPS,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        )
        with closing(writer):
            writer.send(None)
            for k, step in enumerate(steps[:-1]):
                cloth = positions[k]
                body = scene.body_at(int(step))
                vertices = np.concatenate((body, cloth))
                center = (body.min(axis=0) + body.max(axis=0)) / 2
                left = view(
                    vertices,
                    faces,
                    face_buffer,
                    colors,
                    center,
                    (0.44, 0.12, 1),
                    276,
                    (666, 560),
                )
                center = np.median(cloth, axis=0)
                right = view(
                    vertices,
                    faces,
                    face_buffer,
                    colors,
                    center,
                    (-0.60, 0.09, 1),
                    438,
                    (526, 560),
                )
                frame = Image.new("RGB", (WIDTH, HEIGHT), (248, 248, 244))
                frame.paste(left, (30, 81))
                frame.paste(right, (724, 81))
                draw = ImageDraw.Draw(frame)
                draw.text(
                    (30, 22), "NeDO-Metal  /  Two layers", fill="#153236", font_size=34
                )
                draw.text(
                    (1248, 30),
                    f"{step * DT:05.2f} s",
                    anchor="ra",
                    fill="#153236",
                    font_size=25,
                )
                draw.text(
                    (31, 657),
                    "Stair climb   /   full body",
                    fill="#264447",
                    font_size=22,
                )
                draw.text((725, 657), "Garment detail", fill="#264447", font_size=22)
                writer.send(frame.tobytes())
        movie.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.data, args.rollout, args.output)
