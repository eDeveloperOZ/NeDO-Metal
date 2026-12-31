// Standalone Metal compute shaders for the Two-Layers Garment NeDO optimizer.
// FP16 hidden layers & direction head with STRICT FP32 ACCUMULATION in GEMM
// (using Apple Silicon simdgroup_half8x8 -> simdgroup_float8x8 matrix multiply-accumulate).
// FP32 physical state, RMS normalization, global pooling, and scale controller.
// Normalization, 8-part neighbor mean, and 2-pass pooling match Apple MLX 0.32.5 reduction order
// (see NOTICE).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float garment_erff(float x) {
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

inline float garment_silu_f32(float x) {
    return x / (1.0f + precise::exp(-x));
}

inline float garment_gelu_f32(float x) {
    constexpr float INV_SQRT2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + garment_erff(x * INV_SQRT2));
}

inline float garment_tanh_f32(float x) {
    return precise::tanh(x);
}

struct GarmentRmsParams {
    uint num_verts;
    uint num_blocks;
    float denom_count;
};

// RMS Pass 1 (no pinned vertices in garment, but keep mask support for generality)
kernel void nedo_garment_rms_peak_blocks(
    device const float* grad [[buffer(0)]],
    device float* raw [[buffer(1)]],
    device float* block_peaks [[buffer(2)]],
    constant GarmentRmsParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float smem[256];
    uint total = p.num_verts * 3u;
    uint idx = tg_id * tg_size + tid;
    float local_max = 0.0f;
    if (idx < total) {
        float val = grad[idx];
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

kernel void nedo_garment_rms_peak_finish(
    device const float* block_peaks [[buffer(0)]],
    device float* scalars [[buffer(1)]],
    constant GarmentRmsParams& p [[buffer(2)]],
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

kernel void nedo_garment_rms_sq_blocks(
    device const float* raw [[buffer(0)]],
    device const float* scalars [[buffer(1)]],
    device float* block_sums [[buffer(2)]],
    constant GarmentRmsParams& p [[buffer(3)]],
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

kernel void nedo_garment_rms_finish(
    device const float* block_sums [[buffer(0)]],
    device float* scalars [[buffer(1)]],
    constant GarmentRmsParams& p [[buffer(2)]],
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
        scalars[1] = max(peak * precise::sqrt(max(smem[0] / p.denom_count, TINY)), TINY);
    }
}

struct GarmentFeatureParams {
    uint num_verts;
};

// Build [N, 9] FP16 input features from FP32 raw, prev_grad, prev_update, log_scale.
kernel void nedo_garment_make_features_f16(
    device const float* raw [[buffer(0)]],
    device const float* prev_grad [[buffer(1)]],
    device const float* prev_update [[buffer(2)]],
    device const float* log_scale [[buffer(3)]],
    device const float* scalars [[buffer(4)]],
    device half* features [[buffer(5)]],
    constant GarmentFeatureParams& p [[buffer(6)]],
    uint v [[thread_position_in_grid]]
) {
    if (v >= p.num_verts) return;
    constexpr float TINY = 1.1754943508222875e-38f;
    float rms = scalars[1];
    for (uint c = 0u; c < 3u; ++c) {
        float sc = max(precise::exp(log_scale[c]), TINY);
        float f0 = 10.0f * garment_tanh_f32((raw[3u * v + c] / rms) / 10.0f);
        float f1 = 10.0f * garment_tanh_f32((prev_grad[3u * v + c] / rms) / 10.0f);
        float f2 = 10.0f * garment_tanh_f32((prev_update[3u * v + c] / sc) / 10.0f);
        features[9u * v + c]      = half(f0);
        features[9u * v + 3u + c] = half(f1);
        features[9u * v + 6u + c] = half(f2);
    }
}

struct GemmParams {
    uint n_rows;
    uint in_dim;
    uint out_dim;
    uint act_mode; // 0=none, 1=silu, 2=gelu, 3=tanh
};

// Tiled FP16-in / FP32-accumulate / FP16-out GEMM using Apple Silicon simdgroup_matrix.
// Tile: BM=32, BN=64, BK=32 with padded threadgroup arrays (zero bank conflicts).
// Dispatch threadgroups: ((out_dim + 63) / 64, (n_rows + 31) / 32, 1), tg: (32, 4, 1) = 128 threads.
kernel void nedo_garment_gemm_f16_acc32(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const half* b [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant GemmParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid_x [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[32][40];
    threadgroup half Bs[32][72];
    threadgroup float Cs[32][68];

    uint row_base = tg_pos.y * 32u;
    uint col_base = tg_pos.x * 64u;
    uint lin_tid = sg_id * 32u + tid_x; // 0..127

    uint sg_r = (sg_id >> 1u) * 16u;
    uint sg_c = (sg_id & 1u) * 32u;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < p.in_dim; k_base += 32u) {
        // Load As[32][32] (1024 halfs / 128 threads = 8/thread)
        for (uint step = 0u; step < 8u; ++step) {
            uint idx = lin_tid + step * 128u;
            uint r = idx >> 5u;
            uint c = idx & 31u;
            uint gr = row_base + r;
            uint gk = k_base + c;
            As[r][c] = (gr < p.n_rows && gk < p.in_dim) ? x[gr * p.in_dim + gk] : half(0.0h);
        }
        // Load Bs[32][64] (2048 halfs / 128 threads = 16/thread): Bs[k_local][n_local] = W[col_base + n, k_base + k]
        for (uint step = 0u; step < 16u; ++step) {
            uint idx = lin_tid + step * 128u;
            uint r = idx >> 6u; // 0..31 (k_local)
            uint c = idx & 63u; // 0..63 (n_local)
            uint gc = col_base + c;
            uint gk = k_base + r;
            Bs[r][c] = (gc < p.out_dim && gk < p.in_dim) ? w[gc * p.in_dim + gk] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &As[sg_r][kk], 40);
            simdgroup_load(a1, &As[sg_r + 8u][kk], 40);
            simdgroup_load(b0, &Bs[kk][sg_c], 72);
            simdgroup_load(b1, &Bs[kk][sg_c + 8u], 72);
            simdgroup_load(b2, &Bs[kk][sg_c + 16u], 72);
            simdgroup_load(b3, &Bs[kk][sg_c + 24u], 72);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, &Cs[sg_r][sg_c], 68);
    simdgroup_store(acc01, &Cs[sg_r][sg_c + 8u], 68);
    simdgroup_store(acc02, &Cs[sg_r][sg_c + 16u], 68);
    simdgroup_store(acc03, &Cs[sg_r][sg_c + 24u], 68);
    simdgroup_store(acc10, &Cs[sg_r + 8u][sg_c], 68);
    simdgroup_store(acc11, &Cs[sg_r + 8u][sg_c + 8u], 68);
    simdgroup_store(acc12, &Cs[sg_r + 8u][sg_c + 16u], 68);
    simdgroup_store(acc13, &Cs[sg_r + 8u][sg_c + 24u], 68);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0u; step < 16u; ++step) {
        uint idx = lin_tid + step * 128u;
        uint r = idx >> 6u;
        uint c = idx & 63u;
        uint gr = row_base + r;
        uint gc = col_base + c;
        if (gr < p.n_rows && gc < p.out_dim) {
            half h = half(Cs[r][c] + float(b[gc]));
            if (p.act_mode == 1u) {
                float v = float(h);
                h = half(garment_silu_f32(v));
            } else if (p.act_mode == 2u) {
                float v = float(h);
                h = half(garment_gelu_f32(v));
            } else if (p.act_mode == 3u) {
                float v = float(h);
                h = half(garment_tanh_f32(v));
            }
            y[gr * p.out_dim + gc] = h;
        }
    }
}

struct GarmentNormParams {
    uint num_verts;
    uint add_skip;
    uint save_residual;
    float eps;
};

// Exact port of `nedo_garment_normalize` from garment_network.py (MLX reduction order).
kernel void nedo_garment_normalize(
    device const half* x [[buffer(0)]],
    device const half* skip [[buffer(1)]],
    device const half* weight [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    device half* normalized [[buffer(4)]],
    device half* residual [[buffer(5)]],
    constant GarmentNormParams& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    #pragma clang fp reassociate(off)
    uint v_id = gid / 32u;
    if (v_id >= p.num_verts) return;

    uint channel4 = lane * 2u;
    uint offset = v_id * 24u + channel4;
    half4 values[2] = {half4(0), half4(0)};
    float4 centered[2];
    float sum = 0.0f;
    for (uint j = 0u; j < 2u; ++j) {
        if (lane < 12u) {
            values[j] = ((device const half4*)x)[offset + j];
            if (p.add_skip != 0u) values[j] += ((device const half4*)skip)[offset + j];
            if (p.save_residual != 0u) ((device half4*)residual)[offset + j] = values[j];
        }
        centered[j] = float4(values[j]);
        for (uint k = 0u; k < 4u; ++k) sum += centered[j][k];
    }
    float mean = simd_sum(sum) / 96.0f;
    float squares = 0.0f;
    for (uint j = 0u; j < 2u; ++j) {
        centered[j] -= mean;
        for (uint k = 0u; k < 4u; ++k)
            squares = fma(centered[j][k], centered[j][k], squares);
    }
    float variance = simd_sum(lane < 12u ? squares : 0.0f) / 96.0f;
    float inv = precise::rsqrt(variance + p.eps);
    if (lane < 12u) {
        for (uint j = 0u; j < 2u; ++j) {
            half4 w = ((device const half4*)weight)[channel4 + j];
            half4 b = ((device const half4*)bias)[channel4 + j];
            ((device half4*)normalized)[offset + j] = fma(half4(centered[j] * inv), w, b);
        }
    }
}

struct GarmentNeighborParams {
    uint num_verts;
    uint max_deg;
};

// Exact port of `nedo_garment_neighbor_mean` from garment_network.py (8 partial FP16 sums).
kernel void nedo_garment_neighbor_mean(
    device const half* x [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device const int* degree [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant GarmentNeighborParams& p [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    uint v_id = i / 24u;
    uint channel = i % 24u;
    if (v_id >= p.num_verts) return;
    int count = degree[v_id];
    half4 sum = half4(0);
    for (int lane = 0; lane < min(8, count); ++lane) {
        half4 partial = half4(0);
        for (int k = lane; k < count; k += 8) {
            int neighbor = indices[v_id * p.max_deg + uint(k)];
            partial += ((device const half4*)x)[uint(neighbor) * 24u + channel];
        }
        sum += partial;
    }
    ((device half4*)y)[i] = sum / half(count);
}

// Exact port of `nedo_garment_pool_rows` (two-pass column reduction: 1024 x 96 partial sums).
kernel void nedo_garment_pool_rows(
    device const half* x [[buffer(0)]],
    device float* partial [[buffer(1)]],
    constant GarmentFeatureParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    #pragma clang fp reassociate(off)
    uint start = i / 24u;
    uint channel = i % 24u;
    float4 sum = float4(0.0f);
    for (uint v = start; v < p.num_verts; v += 1024u) {
        sum += float4(((device const half4*)x)[v * 24u + channel]);
    }
    ((device float4*)partial)[i] = sum;
}

// Exact port of `nedo_garment_pool_blocks` (32 x 96 block sums).
kernel void nedo_garment_pool_blocks(
    device const float* partial [[buffer(0)]],
    device float* sums [[buffer(1)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint i = gid / 32u;
    uint channel = i % 96u;
    uint block = i / 96u;
    float sum = simd_sum(partial[(block * 32u + lane) * 96u + channel]);
    if (lane == 0u) sums[i] = sum;
}

// Finalize pooled[96] from sums[32, 96] (for N >= 8192) or directly from x[N, 96] (for N < 8192).
kernel void nedo_garment_pool_finish(
    device const float* sums [[buffer(0)]],
    device float* pooled [[buffer(1)]],
    constant GarmentFeatureParams& p [[buffer(2)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= 96u) return;
    float acc = 0.0f;
    for (uint b = 0u; b < 32u; ++b) {
        acc += sums[b * 96u + ch];
    }
    pooled[ch] = acc * (1.0f / float(p.num_verts));
}

kernel void nedo_garment_pool_small(
    device const half* x [[buffer(0)]],
    device float* pooled [[buffer(1)]],
    constant GarmentFeatureParams& p [[buffer(2)]],
    uint ch [[thread_position_in_grid]]
) {
    if (ch >= 96u) return;
    float acc = 0.0f;
    for (uint v = 0u; v < p.num_verts; ++v) {
        acc += float(x[v * 96u + ch]);
    }
    pooled[ch] = acc / float(p.num_verts);
}

// FP32 scale_head ([96]->[96]->[3]) + log_scale update.
kernel void nedo_garment_scale_head(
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
        hidden[tid] = garment_silu_f32(acc + b0[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 3u) {
        float acc = 0.0f;
        for (uint k = 0u; k < 96u; ++k) {
            acc += hidden[k] * w2[tid * 96u + k];
        }
        float ctrl = acc + b2[tid];
        log_scale[tid] = log_scale[tid] + (2.0f * garment_tanh_f32(ctrl * 0.5f) - 1.0f);
    }
}

// Compute FP32 update[v, c] = exp(log_scale[c]) * float(direction_f16[v, c])
// and optionally proposed[v, c] = candidate[v, c] + update[v, c]
kernel void nedo_garment_apply_scale(
    device const half* direction [[buffer(0)]],
    device const float* log_scale [[buffer(1)]],
    device float* update [[buffer(2)]],
    constant GarmentFeatureParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_verts * 3u) return;
    uint c = gid % 3u;
    update[gid] = precise::exp(log_scale[c]) * float(direction[gid]);
}

// Add update to candidate -> proposed, and update history after DAT projection:
// proposed = candidate + update
kernel void nedo_vec_add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant GarmentFeatureParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_verts * 3u) return;
    out[gid] = a[gid] + b[gid];
}

// prev_update = accepted - candidate; prev_grad = raw; candidate = accepted
kernel void nedo_garment_commit_iter(
    device float* candidate [[buffer(0)]],
    device const float* accepted [[buffer(1)]],
    device const float* raw [[buffer(2)]],
    device float* prev_grad [[buffer(3)]],
    device float* prev_update [[buffer(4)]],
    constant GarmentFeatureParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_verts * 3u) return;
    float acc = accepted[gid];
    float cur = candidate[gid];
    prev_grad[gid] = raw[gid];
    prev_update[gid] = acc - cur;
    candidate[gid] = acc;
}
