// Standalone Metal compute shaders for the FP32 NeDO graph optimizer (hanging cloth).
// Packed 3-float vertex arrays (12-byte stride). Explicit math order matching MLX/PyTorch.

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

// High-accuracy 2-region FP32 erf(x) (max error < 1.8e-7 across all finite floats).
inline float nedo_erff(float x) {
    float ax = abs(x);
    if (ax >= 4.0f) return copysign(1.0f, x);
    if (ax < 1.0f) {
        float z = x * x;
        float p = fma(z, fma(z, fma(z, fma(z, fma(z, fma(z, 8.005512063e-05f, -8.053394849e-04f),
                  5.192923360e-03f), -2.685605548e-02f), 1.128363460e-01f), -3.761262894e-01f),
                  1.128379226e+00f);
        return x * p;
    }
    float t = 1.0f / (1.0f + 0.5f * ax);
    float p = fma(t, fma(t, fma(t, fma(t, fma(t, fma(t, fma(t, 1.190052480e-01f, -4.700750113e-01f),
              5.616955757e-01f), -1.023907363e-01f), 3.472332060e-01f), 2.598477900e-01f),
              2.848873734e-01f), -1.524780528e-04f);
    return copysign(1.0f - p * precise::exp(-ax * ax), x);
}

inline float nedo_silu_f32(float x) {
    // Match PyTorch/MLX float32 operation order: x / (1 + exp(-x))
    return x / (1.0f + precise::exp(-x));
}

inline float nedo_gelu_f32(float x) {
    constexpr float INV_SQRT2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + nedo_erff(x * INV_SQRT2));
}

inline float nedo_tanh_f32(float x) {
    return precise::tanh(x);
}

struct RmsParams {
    uint num_verts;
    uint num_blocks;
    float denom_count; // max(3 * num_unpinned, 1)
};

// Pass 1: mask pinned vertices into raw, compute block-wise peak = max(|raw|)
kernel void nedo_fp32_rms_peak_blocks(
    device const float* grad [[buffer(0)]],
    device const uint* pinned [[buffer(1)]],
    device float* raw [[buffer(2)]],
    device float* block_peaks [[buffer(3)]],
    constant RmsParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float smem[256];
    uint total = p.num_verts * 3u;
    uint idx = tg_id * tg_size + tid;
    float local_max = 0.0f;
    if (idx < total) {
        uint v = idx / 3u;
        float val = pinned[v] != 0u ? 0.0f : grad[idx];
        raw[idx] = val;
        local_max = abs(val);
    }
    smem[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2u; s > 0u; s >>= 1u) {
        if (tid < s) smem[tid] = max(smem[tid], smem[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) block_peaks[tg_id] = smem[0];
}

// Pass 2: reduce block_peaks -> scalar[0] = peak
kernel void nedo_fp32_rms_peak_finish(
    device const float* block_peaks [[buffer(0)]],
    device float* scalars [[buffer(1)]],
    constant RmsParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float smem[256];
    float local_max = 0.0f;
    for (uint i = tid; i < p.num_blocks; i += tg_size) {
        local_max = max(local_max, block_peaks[i]);
    }
    smem[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2u; s > 0u; s >>= 1u) {
        if (tid < s) smem[tid] = max(smem[tid], smem[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) scalars[0] = smem[0];
}

// Pass 3: compute block-wise sum of (raw / (peak > 0 ? peak : 1))^2
kernel void nedo_fp32_rms_sq_blocks(
    device const float* raw [[buffer(0)]],
    device const float* scalars [[buffer(1)]],
    device float* block_sums [[buffer(2)]],
    constant RmsParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float smem[256];
    uint total = p.num_verts * 3u;
    uint idx = tg_id * tg_size + tid;
    float peak = scalars[0];
    float denom = peak > 0.0f ? peak : 1.0f;
    float acc = 0.0f;
    if (idx < total) {
        float sc = raw[idx] / denom;
        acc = sc * sc;
    }
    smem[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2u; s > 0u; s >>= 1u) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) block_sums[tg_id] = smem[0];
}

// Pass 4: finish RMS -> scalars[1] = rms
kernel void nedo_fp32_rms_finish(
    device const float* block_sums [[buffer(0)]],
    device float* scalars [[buffer(1)]],
    constant RmsParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float smem[256];
    float acc = 0.0f;
    for (uint i = tid; i < p.num_blocks; i += tg_size) {
        acc += block_sums[i];
    }
    smem[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size / 2u; s > 0u; s >>= 1u) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        constexpr float TINY = 1.1754943508222875e-38f;
        float peak = scalars[0];
        float rms = max(peak * precise::sqrt(max(smem[0] / p.denom_count, TINY)), TINY);
        scalars[1] = rms;
    }
}

struct FeatureParams {
    uint num_verts;
};

// Build [N, 9] FP32 input features: 10 * tanh([raw/rms, prev_grad_masked/rms, prev_update_masked/scale] / 10)
kernel void nedo_fp32_make_features(
    device const float* raw [[buffer(0)]],
    device const float* prev_grad [[buffer(1)]],
    device const float* prev_update [[buffer(2)]],
    device const float* log_scale [[buffer(3)]],
    device const uint* pinned [[buffer(4)]],
    device const float* scalars [[buffer(5)]],
    device float* features [[buffer(6)]],
    constant FeatureParams& p [[buffer(7)]],
    uint v [[thread_position_in_grid]]
) {
    if (v >= p.num_verts) return;
    constexpr float TINY = 1.1754943508222875e-38f;
    float rms = scalars[1];
    bool is_pin = pinned[v] != 0u;
    for (uint c = 0u; c < 3u; ++c) {
        float r = raw[3u * v + c];
        float pg = is_pin ? 0.0f : prev_grad[3u * v + c];
        float pu = is_pin ? 0.0f : prev_update[3u * v + c];
        float sc = max(precise::exp(log_scale[c]), TINY);
        features[9u * v + c]      = 10.0f * nedo_tanh_f32((r / rms) / 10.0f);
        features[9u * v + 3u + c] = 10.0f * nedo_tanh_f32((pg / rms) / 10.0f);
        features[9u * v + 6u + c] = 10.0f * nedo_tanh_f32((pu / sc) / 10.0f);
    }
}

struct LinearParams {
    uint n_rows;
    uint in_dim;
    uint out_dim;
    uint act_mode;   // 0=none, 1=silu, 2=gelu, 3=tanh
    uint add_skip;   // 0=no, 1=add skip[row, col]
};

// FP32 Linear + optional skip + optional activation: Y[row, col] = act(dot(X[row], W[col]) + B[col]) + skip
kernel void nedo_fp32_linear(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device const float* skip [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant LinearParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.n_rows || col >= p.out_dim) return;
    device const float* xr = x + row * p.in_dim;
    device const float* wc = w + col * p.in_dim;
    float acc = 0.0f;
    for (uint k = 0u; k < p.in_dim; ++k) {
        acc += xr[k] * wc[k];
    }
    acc += b[col];
    if (p.act_mode == 1u) {
        acc = nedo_silu_f32(acc);
    } else if (p.act_mode == 2u) {
        acc = nedo_gelu_f32(acc);
    } else if (p.act_mode == 3u) {
        acc = nedo_tanh_f32(acc);
    }
    if (p.add_skip != 0u) {
        acc += skip[row * p.out_dim + col];
    }
    y[row * p.out_dim + col] = acc;
}

struct NormParams {
    uint num_verts;
    float eps;
};

// FP32 LayerNorm over width 96 (one SIMD group = 32 lanes per vertex, matching MLX reduction).
kernel void nedo_fp32_layernorm96(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant NormParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint v = gid / 32u;
    if (v >= p.num_verts) return;
    float vals[3] = {0.0f, 0.0f, 0.0f};
    float s = 0.0f;
    for (uint j = 0u; j < 3u; ++j) {
        uint ch = lane + j * 32u;
        vals[j] = x[v * 96u + ch];
        s += vals[j];
    }
    float mean = simd_sum(s) / 96.0f;
    float sq = 0.0f;
    for (uint j = 0u; j < 3u; ++j) {
        vals[j] -= mean;
        sq += vals[j] * vals[j];
    }
    float var = simd_sum(sq) / 96.0f;
    float inv = precise::rsqrt(var + p.eps);
    for (uint j = 0u; j < 3u; ++j) {
        uint ch = lane + j * 32u;
        out[v * 96u + ch] = vals[j] * inv * weight[ch] + bias[ch];
    }
}

struct NeighborParams {
    uint num_verts;
    uint max_deg;
};

// FP32 incoming neighbor mean (width 96, including self-loop; padded entries are skipped via degree[v]).
kernel void nedo_fp32_neighbor_mean96(
    device const float* x [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device const int* degree [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant NeighborParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint v = gid / 96u;
    uint ch = gid % 96u;
    if (v >= p.num_verts) return;
    int deg = degree[v];
    float sum = 0.0f;
    for (int k = 0; k < deg; ++k) {
        int nb = indices[v * p.max_deg + uint(k)];
        sum += x[uint(nb) * 96u + ch];
    }
    out[gid] = sum / float(deg);
}

struct PoolParams {
    uint num_verts;
};

// FP32 column mean [N, 96] -> [96] (one thread per channel, 96 threads total).
kernel void nedo_fp32_pool96(
    device const float* x [[buffer(0)]],
    device float* pooled [[buffer(1)]],
    constant PoolParams& p [[buffer(2)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= 96u) return;
    float acc = 0.0f;
    for (uint v = 0u; v < p.num_verts; ++v) {
        acc += x[v * 96u + ch];
    }
    pooled[ch] = acc / float(p.num_verts);
}

// Single-threadgroup FP32 scale_head ([96]->[96]->[3]) + log_scale update.
kernel void nedo_fp32_scale_head(
    device const float* pooled [[buffer(0)]],
    device const float* w0 [[buffer(1)]],
    device const float* b0 [[buffer(2)]],
    device const float* w2 [[buffer(3)]],
    device const float* b2 [[buffer(4)]],
    device float* log_scale [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float hidden[96];
    if (tid < 96u) {
        float acc = 0.0f;
        for (uint k = 0u; k < 96u; ++k) {
            acc += pooled[k] * w0[tid * 96u + k];
        }
        hidden[tid] = nedo_silu_f32(acc + b0[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 3u) {
        float acc = 0.0f;
        for (uint k = 0u; k < 96u; ++k) {
            acc += hidden[k] * w2[tid * 96u + k];
        }
        float ctrl = acc + b2[tid];
        log_scale[tid] = log_scale[tid] + (2.0f * nedo_tanh_f32(ctrl * 0.5f) - 1.0f);
    }
}

// Compute update[v, c] = exp(log_scale[c]) * direction[v, c]
kernel void nedo_fp32_apply_scale(
    device const float* direction [[buffer(0)]],
    device const float* log_scale [[buffer(1)]],
    device float* update [[buffer(2)]],
    constant FeatureParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_verts * 3u) return;
    uint c = gid % 3u;
    update[gid] = precise::exp(log_scale[c]) * direction[gid];
}

// Hanging-cloth iteration update: next_x = pinned ? rest : x + update; prev_grad = raw; prev_update = next_x - x
kernel void nedo_fp32_hanging_apply_update(
    device float* x [[buffer(0)]],
    device const float* rest [[buffer(1)]],
    device const float* update [[buffer(2)]],
    device const float* raw [[buffer(3)]],
    device const uint* pinned [[buffer(4)]],
    device float* prev_grad [[buffer(5)]],
    device float* prev_update [[buffer(6)]],
    constant FeatureParams& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_verts * 3u) return;
    uint v = gid / 3u;
    float cur = x[gid];
    float nxt = pinned[v] != 0u ? rest[gid] : (cur + update[gid]);
    x[gid] = nxt;
    prev_grad[gid] = raw[gid];
    prev_update[gid] = nxt - cur;
}
