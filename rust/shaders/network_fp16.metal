// Standalone FP16-in / FP32-accumulate / FP16-out neural optimizer shaders for the
// two-layers 96-channel garment network.
// Preserves MLX's exact SIMD-group LayerNorm reduction, 8-part FP16 neighbor reduction,
// two-pass FP32 global pooling, and FP32 scale controller.

#include <metal_stdlib>
using namespace metal;

inline float garment_erff(float x) {
    float ax = abs(x);
    float sign = x < 0.0f ? -1.0f : 1.0f;
    if (ax < 0.84375f) {
        if (ax < 1.0e-4f) {
            return x * 1.1283791670955126f;
        }
        float z = ax * ax;
        float r = 1.2837916613e-01f + z * (-3.2504209876e-01f + z * (-2.8481749818e-02f
                  + z * (-5.7702702470e-03f + z * -2.3763017452e-05f)));
        float s = 1.0f + z * (3.9791721106e-01f + z * (6.5022252500e-02f
                  + z * (5.0813062117e-03f + z * (1.3249473704e-04f + z * -3.9602282019e-06f))));
        return sign * (ax + ax * (r / s));
    }
    if (ax < 1.25f) {
        float s2 = ax - 1.0f;
        float P = -2.3621185683e-03f + s2 * (4.1485610604e-01f + s2 * (-3.7220788002e-01f
                  + s2 * (3.1834661961e-01f + s2 * (-1.1089469492e-01f
                  + s2 * (3.5478305072e-02f + s2 * -2.1663755178e-03f)))));
        float Q = 1.0f + s2 * (1.0642088205e-01f + s2 * (5.4039794207e-01f
                  + s2 * (7.1828655899e-02f + s2 * (1.2617121637e-01f
                  + s2 * (1.3637083583e-02f + s2 * 1.1984500103e-02f)))));
        return sign * (0.84506291151f + P / Q);
    }
    if (ax >= 6.0f) {
        return sign;
    }
    float s = 1.0f / (ax * ax);
    float R, S;
    if (ax < 2.857143f) {
        R = -9.8649440333e-03f + s * (-6.9385856390e-01f + s * (-1.0558626175e+01f
            + s * (-6.2375331879e+01f + s * (-1.6239666748e+02f + s * (-1.8460508728e+02f
            + s * (-8.1287437439e+01f + s * -9.8143291473e+00f))))));
        S = 1.0f + s * (1.9651271820e+01f + s * (1.3765776062e+02f
            + s * (4.3456588745e+02f + s * (6.4538726807e+02f + s * (4.2900814819e+02f
            + s * (1.0863500214e+02f + s * (6.5702495575e+00f + s * -6.0424413532e-02f)))))));
    } else {
        R = -9.8649431020e-03f + s * (-7.9928326607e-01f + s * (-1.7757955551e+01f
            + s * (-1.6063638306e+02f + s * (-6.3756646729e+02f + s * (-1.0250950928e+03f
            + s * -4.8351919556e+02f)))));
        S = 1.0f + s * (3.0338060379e+01f + s * (3.2579251099e+02f
            + s * (1.5367296143e+03f + s * (3.1998581543e+03f + s * (2.5530502930e+03f
            + s * (4.7452853394e+02f + s * -2.2440952301e+01f))))));
    }
    float z = as_type<float>(as_type<uint>(ax) & 0xfffff000u);
    float r = precise::exp(-z * z - 0.5625f) * precise::exp((z - ax) * (z + ax) + R / S);
    return sign * (1.0f - r / ax);
}

inline float garment_tanh(float x) {
    if (x >= 10.0f) return 1.0f;
    if (x <= -10.0f) return -1.0f;
    return precise::tanh(x);
}

inline half garment_silu_f16(half xh) {
    float x = float(xh);
    return half(x / (1.0f + precise::exp(-x)));
}

inline half garment_gelu_f16(half xh) {
    float x = float(xh);
    return half(x * (1.0f + garment_erff(x * 0.7071067811865475f)) * 0.5f);
}

// Build 9-channel FP16 features directly from FP32 physical state and stats[2] = rms.
kernel void garment_build_features_f16(
    device const float* raw [[buffer(0)]],
    device const float* prev_grad [[buffer(1)]],
    device const float* prev_update [[buffer(2)]],
    device const float* log_scale [[buffer(3)]],
    device const uchar* pinned [[buffer(4)]],
    device const float* stats [[buffer(5)]],
    device half* features [[buffer(6)]],
    constant uint& n_vertices [[buffer(7)]],
    uint v [[thread_position_in_grid]]
) {
    if (v >= n_vertices) return;
    constexpr float tiny = 0x1.0p-126f;
    float rms = stats[2];
    bool pin = pinned[v] != 0;
    float s0 = max(precise::exp(log_scale[0]), tiny);
    float s1 = max(precise::exp(log_scale[1]), tiny);
    float s2 = max(precise::exp(log_scale[2]), tiny);

    float c[9];
    c[0] = raw[3 * v + 0] / rms;
    c[1] = raw[3 * v + 1] / rms;
    c[2] = raw[3 * v + 2] / rms;
    c[3] = (pin ? 0.0f : prev_grad[3 * v + 0]) / rms;
    c[4] = (pin ? 0.0f : prev_grad[3 * v + 1]) / rms;
    c[5] = (pin ? 0.0f : prev_grad[3 * v + 2]) / rms;
    c[6] = (pin ? 0.0f : prev_update[3 * v + 0]) / s0;
    c[7] = (pin ? 0.0f : prev_update[3 * v + 1]) / s1;
    c[8] = (pin ? 0.0f : prev_update[3 * v + 2]) / s2;

    for (uint k = 0; k < 9; ++k) {
        features[9 * v + k] = half(10.0f * garment_tanh(c[k] / 10.0f));
    }
}

// Input encoder layer 0: [M, 9] f16 @ [96, 9]^T f16 + bias -> [M, 96] f16 + SiLU (FP32 accum).
kernel void garment_linear_9_to_96_silu(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const half* bias [[buffer(2)]],
    device half* out [[buffer(3)]],
    constant uint& n_vertices [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint v = tid / 96;
    uint o = tid % 96;
    if (v >= n_vertices) return;
    device const half* xv = x + v * 9;
    device const half* wo = w + o * 9;
    float acc = 0.0f;
    for (uint k = 0; k < 9; ++k) {
        acc += float(xv[k]) * float(wo[k]);
    }
    half lin = half(acc + float(bias[o]));
    out[tid] = garment_silu_f16(lin);
}

// Direction head layer 2: [M, 96] f16 @ [3, 96]^T f16 + bias -> [M, 3] f16 + tanh (FP32 accum).
kernel void garment_linear_96_to_3_tanh(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const half* bias [[buffer(2)]],
    device const float* log_scale [[buffer(3)]],
    device float* update [[buffer(4)]],
    constant uint& n_vertices [[buffer(5)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // 1 SIMD group (32 threads) per vertex; each lane sums 3 of the 96 channels.
    uint v = tid / 32;
    if (v >= n_vertices) return;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (uint j = 0; j < 3; ++j) {
        uint k = lane + j * 32;
        float xv = float(x[v * 96 + k]);
        s0 += xv * float(w[0 * 96 + k]);
        s1 += xv * float(w[1 * 96 + k]);
        s2 += xv * float(w[2 * 96 + k]);
    }
    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    if (lane == 0) {
        half d0 = half(garment_tanh(float(half(s0 + float(bias[0])))));
        half d1 = half(garment_tanh(float(half(s1 + float(bias[1])))));
        half d2 = half(garment_tanh(float(half(s2 + float(bias[2])))));
        update[3 * v + 0] = precise::exp(log_scale[0]) * float(d0);
        update[3 * v + 1] = precise::exp(log_scale[1]) * float(d1);
        update[3 * v + 2] = precise::exp(log_scale[2]) * float(d2);
    }
}

struct GemmF16Params {
    uint m;
    uint k;
    uint n;
    uint act; // 0: none, 1: SiLU, 2: GELU
};

// Hardware simdgroup_matrix FP16-in / FP32-accumulate / FP16-out tiled GEMM.
// Tile: BM=32, BN=32, BK=32; 4 simdgroups (128 threads) arranged 2x2, each computing 16x16.
// Requires K and N to be multiples of 32 (true for all 96x96, 96x384, 384x96 layers).
// Handles arbitrary M (including partial tiles like 131, 8193, 23059) safely via bounds checks.
kernel void garment_gemm_f16_acc_f32(
    device const half* A [[buffer(0)]],      // [M, K] row-major
    device const half* B [[buffer(1)]],      // [K, N] row-major (pre-transposed W^T)
    device const half* bias [[buffer(2)]],   // [N]
    device half* C [[buffer(3)]],            // [M, N] row-major
    constant GemmF16Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;
    constexpr uint AS_STRIDE = BK + 8; // bank-conflict padding
    constexpr uint BS_STRIDE = BN + 8;

    threadgroup half As[BM * AS_STRIDE];
    threadgroup half Bs[BK * BS_STRIDE];
    threadgroup float Cs[BM * BN];

    uint block_m = tgid.y * BM;
    uint block_n = tgid.x * BN;

    uint sg_m = (sg_id >> 1) * 16; // 0 or 16
    uint sg_n = (sg_id & 1) * 16;  // 0 or 16

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < p.k; k0 += BK) {
        // 128 threads load 32x32 = 1024 halfs (8 halfs = 2 half4 per thread) for A and B.
        for (uint idx = tid; idx < (BM * BK) / 4; idx += 128) {
            uint r = (idx * 4) / BK;
            uint c = (idx * 4) % BK;
            uint gm = block_m + r;
            uint gk = k0 + c;
            half4 val = half4(0);
            if (gm < p.m) {
                val = ((device const half4*)(A + gm * p.k + gk))[0];
            }
            ((threadgroup half4*)(As + r * AS_STRIDE + c))[0] = val;
        }
        for (uint idx = tid; idx < (BK * BN) / 4; idx += 128) {
            uint r = (idx * 4) / BN;
            uint c = (idx * 4) % BN;
            uint gk = k0 + r;
            uint gn = block_n + c;
            half4 val = ((device const half4*)(B + gk * p.n + gn))[0];
            ((threadgroup half4*)(Bs + r * BS_STRIDE + c))[0] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a_frag[2];
            simdgroup_half8x8 b_frag[2];
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(a_frag[i], As + (sg_m + i * 8) * AS_STRIDE + kk, AS_STRIDE);
            }
            for (uint j = 0; j < 2; ++j) {
                simdgroup_load(b_frag[j], Bs + kk * BS_STRIDE + (sg_n + j * 8), BS_STRIDE);
            }
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store FP32 accumulators to shared memory, apply bias + activation, write FP16 output.
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], Cs + (sg_m + i * 8) * BN + (sg_n + j * 8), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gm = block_m + r;
        uint gn = block_n + c;
        if (gm < p.m) {
            half v = half(Cs[idx] + float(bias[gn]));
            if (p.act == 1u) {
                v = garment_silu_f16(v);
            } else if (p.act == 2u) {
                v = garment_gelu_f16(v);
            }
            C[gm * p.n + gn] = v;
        }
    }
}

struct NormParams {
    uint n_vertices;
    uint add_skip;
    uint save_residual;
    float eps;
};

// Exact port of `nedo_garment_normalize` from `garment_network.py`.
// Matches MLX's 8-channels-per-lane SIMD-group reduction order.
kernel void garment_normalize(
    device const half* x [[buffer(0)]],
    device const half* skip [[buffer(1)]],
    device const half* weight [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    device half* normalized [[buffer(4)]],
    device half* residual [[buffer(5)]],
    constant NormParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    #pragma clang fp reassociate(off)
    uint v_id = tid / 32;
    if (v_id >= p.n_vertices) return;

    uint channel4 = lane * 2;
    uint offset = v_id * 24 + channel4;
    half4 values[2] = {half4(0), half4(0)};
    float4 centered[2];
    float sum = 0.0f;
    for (uint j = 0; j < 2; ++j) {
        if (lane < 12) {
            values[j] = ((device const half4*)x)[offset + j];
            if (p.add_skip != 0u) values[j] += ((device const half4*)skip)[offset + j];
            if (p.save_residual != 0u) ((device half4*)residual)[offset + j] = values[j];
        }
        centered[j] = float4(values[j]);
        for (uint k = 0; k < 4; ++k) sum += centered[j][k];
    }
    float mean = simd_sum(sum) / 96.0f;
    float squares = 0.0f;
    for (uint j = 0; j < 2; ++j) {
        centered[j] -= mean;
        for (uint k = 0; k < 4; ++k)
            squares = fma(centered[j][k], centered[j][k], squares);
    }
    float variance = simd_sum(lane < 12 ? squares : 0.0f) / 96.0f;
    float inv = precise::rsqrt(variance + p.eps);
    if (lane < 12) {
        for (uint j = 0; j < 2; ++j) {
            half4 w = ((device const half4*)weight)[channel4 + j];
            half4 b = ((device const half4*)bias)[channel4 + j];
            ((device half4*)normalized)[offset + j] = fma(half4(centered[j] * inv), w, b);
        }
    }
}

struct GarmentNeighborParams {
    uint n_vertices;
    uint max_deg;
};

// Exact port of `nedo_garment_neighbor_mean` from `garment_network.py`.
// Preserves the eight partial sums of the reference FP16 reduction.
kernel void garment_neighbor_mean(
    device const half* x [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device const int* degree [[buffer(2)]],
    device half* y [[buffer(3)]],
    constant GarmentNeighborParams& p [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    uint v_id = i / 24;
    uint channel = i % 24;
    if (v_id >= p.n_vertices) return;
    int count = degree[v_id];
    half4 sum = half4(0);
    int limit = min(8, count);
    for (int lane = 0; lane < limit; ++lane) {
        half4 partial = half4(0);
        for (int k = lane; k < count; k += 8) {
            int neighbor = indices[v_id * p.max_deg + k];
            partial += ((device const half4*)x)[neighbor * 24 + channel];
        }
        sum += partial;
    }
    ((device half4*)y)[i] = sum / half(count);
}

// Exact port of `nedo_garment_pool_rows` from `garment_network.py` (for N >= 8192).
kernel void garment_pool_rows(
    device const half* x [[buffer(0)]],
    device float* partial [[buffer(1)]],
    constant uint& n_vertices [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    #pragma clang fp reassociate(off)
    if (i >= 1024u * 24u) return;
    uint start = i / 24;
    uint channel = i % 24;
    float4 sum = float4(0);
    for (uint v = start; v < n_vertices; v += 1024u) {
        sum += float4(((device const half4*)x)[v * 24 + channel]);
    }
    ((device float4*)partial)[i] = sum;
}

// Exact port of `nedo_garment_pool_blocks` from `garment_network.py`.
kernel void garment_pool_blocks(
    device const float* partial [[buffer(0)]],
    device float* sums [[buffer(1)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint i = tid / 32;
    if (i >= 32u * 96u) return;
    uint channel = i % 96;
    uint block = i / 96;
    float sum = simd_sum(partial[(block * 32 + lane) * 96 + channel]);
    if (lane == 0) sums[i] = sum;
}

// Finalize 32 block sums into [96] FP32 pooled vector.
kernel void garment_pool_finalize(
    device const float* sums [[buffer(0)]],
    device float* pooled [[buffer(1)]],
    constant uint& n_vertices [[buffer(2)]],
    uint channel [[thread_position_in_grid]]
) {
    if (channel >= 96) return;
    float total = 0.0f;
    for (uint b = 0; b < 32; ++b) {
        total += sums[b * 96 + channel];
    }
    pooled[channel] = total * (1.0f / float(n_vertices));
}

// Direct FP32 pooling for small meshes (N < 8192).
kernel void garment_pool_small(
    device const half* x [[buffer(0)]],
    device float* pooled [[buffer(1)]],
    constant uint& n_vertices [[buffer(2)]],
    uint channel [[thread_position_in_grid]]
) {
    if (channel >= 96) return;
    float total = 0.0f;
    for (uint v = 0; v < n_vertices; ++v) {
        total += float(x[v * 96 + channel]);
    }
    pooled[channel] = total / float(n_vertices);
}
