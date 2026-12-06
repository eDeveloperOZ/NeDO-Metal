"""Single-mesh MLX port of the NeDO learned optimizer (see NOTICE)."""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import data_file


WEIGHTS = data_file("checkpoints/nedo.safetensors")


def graph_neighbors(edges, vertices):
    """Padded incoming neighbors in upstream order, including each self loop."""
    rows = [[] for _ in range(vertices)]
    for src, dst in edges:
        rows[dst].append(src)
    for src, dst in edges:
        rows[src].append(dst)
    for i, row in enumerate(rows):
        row.append(i)
    degree = np.array([len(row) for row in rows], dtype=np.int32)
    # Index the appended zero row for unused slots.
    indices = np.full((vertices, degree.max()), vertices, dtype=np.int32)
    for i, row in enumerate(rows):
        indices[i, :len(row)] = row
    return mx.array(indices), mx.array(degree[:, None])


def initial_history(positions):
    return (mx.zeros_like(positions), mx.zeros_like(positions),
            mx.full((1, 3), math.log(1e-4)))


class GraphBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.neighbor_sum = None
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = [nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)]

    def __call__(self, x, graph):
        indices, degree = graph
        norm = self.norm1(x)
        if self.neighbor_sum is not None:
            total = self.neighbor_sum(norm, indices, degree)
        else:
            padded = mx.concatenate([norm, mx.zeros_like(norm[:1])])
            total = padded[indices].sum(axis=1)
        mean = total / degree
        mean = mean.astype(x.dtype)
        x = x + self.projection(mean)
        return x + self.mlp[2](self.mlp[1](self.mlp[0](self.norm2(x))))


class SiLU(nn.Module):
    def __call__(self, x):
        # Match the operation order of PyTorch's float32 CPU SiLU.
        return x / (1 + mx.exp(-x))


def perceptron(first, width, last):
    return [nn.Linear(first, width), SiLU(), nn.Linear(width, last)]


def run_layers(layers, x):
    for layer in layers:
        x = layer(x)
    return x


class Optimizer(nn.Module):
    def __init__(self):
        super().__init__()
        width = 96
        self.input_encoder = perceptron(9, width, width)
        self.blocks = [GraphBlock(width)]
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = perceptron(width, width, 3)
        self.scale_head = perceptron(width, width, 3)

    def encode(self, features, graph):
        hidden = run_layers(self.input_encoder, features.astype(self.input_encoder[0].weight.dtype))
        for block in self.blocks:
            hidden = block(hidden, graph)
        return self.output_norm(hidden)

    def pool(self, hidden):
        return hidden.astype(self.scale_head[0].weight.dtype).mean(axis=0, keepdims=True)

    def __call__(self, gradient, history, pinned, graph):
        prev_grad, prev_update, log_scale = history
        raw = mx.where(pinned[:, None], 0, gradient)
        peak = mx.max(mx.abs(raw))
        scaled = raw / mx.where(peak > 0, peak, 1)
        count = mx.maximum(3 * mx.sum(~pinned), 1)
        tiny = float(np.finfo(np.float32).tiny)
        rms = mx.maximum(peak * mx.sqrt(mx.maximum(mx.sum(scaled ** 2) / count, tiny)), tiny)
        scale = mx.maximum(mx.exp(log_scale), tiny)
        channels = [raw / rms, mx.where(pinned[:, None], 0, prev_grad) / rms,
                    mx.where(pinned[:, None], 0, prev_update) / scale]
        features = 10 * mx.tanh(mx.concatenate(channels, axis=-1) / 10)
        hidden = self.encode(features, graph)
        direction = mx.tanh(run_layers(self.direction_head, hidden))
        pooled = self.pool(hidden)
        control = run_layers(self.scale_head, pooled)
        log_scale = log_scale + (2 * mx.tanh(control / 2) - 1)
        update = mx.exp(log_scale) * direction.astype(log_scale.dtype)
        return update, (raw, update, log_scale)


def load_optimizer(model_type=Optimizer):
    model = model_type()
    model.load_weights(str(WEIGHTS), strict=True)
    mx.eval(model.parameters())
    return model
