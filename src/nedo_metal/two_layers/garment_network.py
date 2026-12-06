"""FP16 inference for the released 96-channel, single-block garment checkpoint."""

import mlx.core as mx

from ..network import Optimizer, run_layers


_normalize = mx.fast.metal_kernel(
    name="nedo_garment_normalize",
    input_names=["x", "skip", "weight", "bias", "eps"],
    output_names=["normalized", "residual"],
    source="""
    #pragma clang fp reassociate(off)
    uint v_id = thread_position_in_grid.x / 32;
    uint lane = thread_index_in_simdgroup;
    if (v_id >= x_shape[0]) return;

    // MLX reduces eight consecutive channels per lane. For width 96 the
    // reduction fits in one SIMD group. Inactive lanes contribute zero.
    uint channel4 = lane * 2;
    uint offset = v_id * 24 + channel4;
    half4 values[2] = {half4(0), half4(0)};
    float4 centered[2];
    float sum = 0;
    for (uint j = 0; j < 2; ++j) {
        if (lane < 12) {
            values[j] = ((device const half4*)x)[offset+j];
            if (ADD) values[j] += ((device const half4*)skip)[offset+j];
            if (SAVE) ((device half4*)residual)[offset+j] = values[j];
        }
        centered[j] = float4(values[j]);
        for (uint k = 0; k < 4; ++k) sum += centered[j][k];
    }
    float mean = simd_sum(sum) / 96.f;
    float squares = 0;
    for (uint j = 0; j < 2; ++j) {
        centered[j] -= mean;
        for (uint k = 0; k < 4; ++k)
            squares = fma(centered[j][k], centered[j][k], squares);
    }
    float variance = simd_sum(lane < 12 ? squares : 0.f) / 96.f;
    float inv = precise::rsqrt(variance + eps[0]);
    if (lane < 12) {
        for (uint j = 0; j < 2; ++j) {
            half4 w = ((device const half4*)weight)[channel4+j];
            half4 b = ((device const half4*)bias)[channel4+j];
            ((device half4*)normalized)[offset+j] = fma(half4(centered[j]*inv), w, b);
        }
    }
    """,
)


def _norm(x, layer, skip=None, save=False):
    result, residual = _normalize(
        inputs=[
            x,
            x if skip is None else skip,
            layer.weight,
            layer.bias,
            mx.array([layer.eps]),
        ],
        template=[("ADD", skip is not None), ("SAVE", save)],
        grid=(len(x) * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape, x.shape if save else (1,)],
        output_dtypes=[x.dtype, x.dtype],
    )
    return (result, residual) if save else result


_mean = mx.fast.metal_kernel(
    name="nedo_garment_neighbor_mean",
    input_names=["x", "indices", "degree"],
    output_names=["y"],
    source="""
    uint i = thread_position_in_grid.x;
    uint v_id = i / 24, channel = i % 24;
    if (v_id >= x_shape[0]) return;
    int count = degree[v_id];
    half4 sum = 0;
    // Preserve the eight partial sums of the reference FP16 reduction.
    for (int lane = 0; lane < min(8, count); ++lane) {
        half4 partial = 0;
        for (int k = lane; k < count; k += 8) {
            int neighbor = indices[v_id * indices_shape[1] + k];
            partial += ((device const half4*)x)[neighbor * 24 + channel];
        }
        sum += partial;
    }
    ((device half4*)y)[i] = sum / half(count);
    """,
)


def _neighbors(x, graph):
    return _mean(
        inputs=[x, *graph],
        grid=(len(x) * 24, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


_pool_rows = mx.fast.metal_kernel(
    name="nedo_garment_pool_rows",
    input_names=["x"],
    output_names=["partial"],
    source="""
    #pragma clang fp reassociate(off)
    uint i = thread_position_in_grid.x, start = i / 24, channel = i % 24;
    float4 sum = 0;
    // Match MLX's two-pass column reduction: 32 blocks of 32 rows.
    for (uint v = start; v < x_shape[0]; v += 1024)
        sum += float4(((device const half4*)x)[v*24 + channel]);
    ((device float4*)partial)[i] = sum;
    """,
)

_pool_blocks = mx.fast.metal_kernel(
    name="nedo_garment_pool_blocks",
    input_names=["partial"],
    output_names=["sums"],
    source="""
    uint lane = thread_index_in_simdgroup, i = thread_position_in_grid.x / 32;
    uint channel = i % 96, block = i / 96;
    float sum = simd_sum(partial[(block * 32 + lane) * 96 + channel]);
    if (lane == 0) sums[i] = sum;
    """,
)


class GarmentOptimizer(Optimizer):
    def encode(self, features, graph):
        if self.input_encoder[0].weight.dtype != mx.float16:
            return super().encode(features, graph)
        x = run_layers(self.input_encoder, features.astype(mx.float16))
        block = self.blocks[0]
        neighbors = _neighbors(_norm(x, block.norm1), graph)
        z, residual = _norm(block.projection(neighbors), block.norm2, x, save=True)
        return _norm(run_layers(block.mlp, z), self.output_norm, residual)

    def pool(self, hidden):
        # Small meshes benefit from the ordinary single expression.
        if hidden.dtype != mx.float16 or len(hidden) < 8192:
            return super().pool(hidden)
        partial = _pool_rows(
            inputs=[hidden],
            grid=(1024 * 24, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1024, 96)],
            output_dtypes=[mx.float32],
        )[0]
        sums = _pool_blocks(
            inputs=[partial],
            grid=(32 * 96 * 32, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(32, 96)],
            output_dtypes=[mx.float32],
        )[0]
        return mx.sum(sums, axis=0, keepdims=True) * (1 / len(hidden))
