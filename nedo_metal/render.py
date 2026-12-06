"""Fixed-camera preview of the simulated triangle mesh."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from .cloth import DT

SIZE = (800, 640)
FPS = 30


def render_video(frames, faces, pins, output):
    view = np.array([0.84, 0.58, 1.5])
    view /= np.linalg.norm(view)
    right = np.cross([0, 1, 0], view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    basis = np.stack([right, -up], axis=1)
    rows = frames @ basis
    low, high = rows.min(axis=(0, 1)), rows.max(axis=(0, 1))
    scale = min((np.array(SIZE) - 120) / np.maximum(high - low, 1e-6))
    offset = np.array(SIZE) / 2 - scale * (high + low) / 2
    light = np.array([0.3, 0.8, 0.52])
    # Color in material coordinates so the checks follow the cloth.
    centers = frames[0][faces].mean(axis=1)
    checks = (np.floor((centers[:, 0] + 0.5) * 8) + np.floor(centers[:, 2] * 8)) % 2
    palette = np.where(checks[:, None] == 0, [55, 141, 174], [143, 202, 208])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        video = Path(temp) / "preview.mp4"
        writer = imageio_ffmpeg.write_frames(str(video), SIZE, fps=FPS, codec="libx264",
                                              output_params=["-movflags", "+faststart"])
        with closing(writer):
            writer.send(None)
            count = max(1, round((len(frames) - 1) * DT * FPS))
            # Include both release and final configuration in the preview.
            for index in np.linspace(0, len(frames) - 1, count).round().astype(int):
                x = frames[index]
                points = np.rint((x @ basis) * scale + offset).astype(int)
                tri = x[faces]
                normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
                shade = 0.58 + 0.42 * np.abs(normals @ light)
                colors = (palette * shade[:, None]).astype(int)
                canvas = Image.new("RGB", SIZE, (246, 245, 241))
                draw = ImageDraw.Draw(canvas)
                for face in np.argsort(tri.mean(axis=1) @ view):
                    draw.polygon([tuple(p) for p in points[faces[face]]], fill=tuple(colors[face]))
                for px, py in points[pins]:
                    draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(164, 61, 40))
                draw.text((25, 24), f"NeDO   /   Hanging cloth     {index * DT:.2f} s",
                          fill=(42, 54, 60), font_size=18)
                writer.send(canvas.tobytes())
        video.replace(output)
