"""Fused half-precision neighbor reduction used by the garment network."""

import mlx.core as mx

_reduce = mx.fast.metal_kernel(
    name="nedo_neighbor_sum",
    input_names=["features", "indices", "degree"],
    output_names=["sums"],
    source="""
    uint i = thread_position_in_grid.x;
    if (i >= features_shape[0] * features_shape[1]) return;
    uint v_id = i / features_shape[1], channel = i % features_shape[1];
    half sum = 0;
    // Same eight partial sums and FP16 rounding order as MLX's small-column
    // reduction on this garment graph. Omit the zero-padding neighbors.
    for (int lane = 0; lane < 8; ++lane) {
        half partial = 0;
        for (int k = lane; k < degree[v_id]; k += 8) {
            int neighbor = indices[v_id * indices_shape[1] + k];
            partial += features[neighbor * features_shape[1] + channel];
        }
        sum += partial;
    }
    sums[i] = sum;
    """,
)


def neighbor_sum(features, indices, degree):
    return _reduce(
        inputs=[features, indices, degree],
        grid=(features.size, 1, 1),
        threadgroup=(192, 1, 1),
        output_shapes=[features.shape],
        output_dtypes=[mx.float16],
    )[0]
