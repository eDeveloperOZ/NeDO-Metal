// Standalone FP32 neural optimizer shaders for NeDO hanging-cloth simulation.
// Preserves PyTorch/MLX FP32 SiLU (x / (1 + exp(-x))), exact erf-based GELU,
// LayerNorm (eps = 1e-5), and upstream neighbor summation order.

#include <metal_stdlib>
using namespace metal;

// Accurate float32 erf(x) using Sun/FreeBSD/musl minimax rational polynomials (< 1 ULP).
inline float nedo_erff(float x) {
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

inline float nedo_tanh(float x) {
    if (x >= 10.0f) return 1.0f;
    if (x <= -10.0f) return -1.0f;
    return precise::tanh(x);
}

inline float nedo_silu(float x) {
    // Match the operation order of PyTorch's float32 CPU SiLU.
    return x / (1.0f + precise::exp(-x));
}

inline float nedo_gelu(float x) {
    return x * (1.0f + nedo_erff(x * 0.7071067811865475f)) * 0.5f;
}

struct RmsParams {
    uint n_vertices;
    uint n_groups;
};

// Pass 1: mask pinned vertices into `raw`, compute per-threadgroup max(|raw|) and free vertex count.
kernel void fp32_rms_peak(
    device const float* gradient [[buffer(0)]],
    device const uchar* pinned [[buffer(1)]],
    device float* raw [[buffer(2)]],
    device float* group_peak [[buffer(3)]],
    device uint* group_free [[buffer(4)]],
    constant RmsParams& p [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_peak[256];
    threadgroup uint s_free[256];
    float local_peak = 0.0f;
    uint local_free = 0u;
    uint stride = p.n_groups * tg_size;
    for (uint v = gid * tg_size + tid; v < p.n_vertices; v += stride) {
        bool pin = pinned[v] != 0;
        float g0 = pin ? 0.0f : gradient[3 * v + 0];
        float g1 = pin ? 0.0f : gradient[3 * v + 1];
        float g2 = pin ? 0.0f : gradient[3 * v + 2];
        raw[3 * v + 0] = g0;
        raw[3 * v + 1] = g1;
        raw[3 * v + 2] = g2;
        local_peak = max(local_peak, max(abs(g0), max(abs(g1), abs(g2))));
        if (!pin) local_free += 1u;
    }
    s_peak[tid] = local_peak;
    s_free[tid] = local_free;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_peak[tid] = max(s_peak[tid], s_peak[tid + s]);
            s_free[tid] += s_free[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        group_peak[gid] = s_peak[0];
        group_free[gid] = s_free[0];
    }
}

// Pass 1b: reduce per-group peak and free count into scalar stats[0]=peak, stats[1]=free_count_f32.
kernel void fp32_rms_peak_finalize(
    device const float* group_peak [[buffer(0)]],
    device const uint* group_free [[buffer(1)]],
    device float* stats [[buffer(2)]],
    constant RmsParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_peak[256];
    threadgroup uint s_free[256];
    float lp = 0.0f;
    uint lf = 0u;
    for (uint i = tid; i < p.n_groups; i += tg_size) {
        lp = max(lp, group_peak[i]);
        lf += group_free[i];
    }
    s_peak[tid] = lp;
    s_free[tid] = lf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_peak[tid] = max(s_peak[tid], s_peak[tid + s]);
            s_free[tid] += s_free[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        stats[0] = s_peak[0];
        stats[1] = float(max(3u * s_free[0], 1u));
    }
}

// Pass 2: compute sum((raw / denom_peak)^2) per threadgroup.
kernel void fp32_rms_sumsq(
    device const float* raw [[buffer(0)]],
    device const float* stats [[buffer(1)]],
    device float* group_sum [[buffer(2)]],
    constant RmsParams& p [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_sum[256];
    float peak = stats[0];
    float denom = peak > 0.0f ? peak : 1.0f;
    float local_sum = 0.0f;
    uint stride = p.n_groups * tg_size;
    for (uint v = gid * tg_size + tid; v < p.n_vertices; v += stride) {
        float r0 = raw[3 * v + 0] / denom;
        float r1 = raw[3 * v + 1] / denom;
        float r2 = raw[3 * v + 2] / denom;
        local_sum += r0 * r0 + r1 * r1 + r2 * r2;
    }
    s_sum[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        group_sum[gid] = s_sum[0];
    }
}

// Pass 2b: finalize rms -> stats[2].
kernel void fp32_rms_finalize(
    device const float* group_sum [[buffer(0)]],
    device float* stats [[buffer(1)]],
    constant RmsParams& p [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    threadgroup float s_sum[256];
    float ls = 0.0f;
    for (uint i = tid; i < p.n_groups; i += tg_size) {
        ls += group_sum[i];
    }
    s_sum[tid] = ls;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        constexpr float tiny = 0x1.0p-126f; // np.finfo(np.float32).tiny
        float peak = stats[0];
        float count = stats[1];
        float rms = max(peak * precise::sqrt(max(s_sum[0] / count, tiny)), tiny);
        stats[2] = rms;
    }
}

// Pass 3: build 9-channel FP32 features per vertex.
kernel void fp32_build_features(
    device const float* raw [[buffer(0)]],
    device const float* prev_grad [[buffer(1)]],
    device const float* prev_update [[buffer(2)]],
    device const float* log_scale [[buffer(3)]],
    device const uchar* pinned [[buffer(4)]],
    device const float* stats [[buffer(5)]],
    device float* features [[buffer(6)]],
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
        features[9 * v + k] = 10.0f * nedo_tanh(c[k] / 10.0f);
    }
}

struct LinearParams {
    uint m;
    uint k;
    uint n;
    uint act;      // 0: none, 1: SiLU, 2: GELU, 3: tanh
    uint add_skip; // 0: no, 1: add skip buffer
};

// General FP32 linear layer: out[row, col] = act(dot(x[row], w[col]) + bias[col]) + (add_skip ? skip[row, col] : 0)
kernel void fp32_linear(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* skip [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant LinearParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = p.m * p.n;
    if (tid >= total) return;
    uint row = tid / p.n;
    uint col = tid % p.n;
    device const float* xr = x + row * p.k;
    device const float* wc = w + col * p.k;
    float sum = 0.0f;
    for (uint i = 0; i < p.k; ++i) {
        sum += xr[i] * wc[i];
    }
    float val = sum + bias[col];
    if (p.act == 1u) {
        val = nedo_silu(val);
    } else if (p.act == 2u) {
        val = nedo_gelu(val);
    } else if (p.act == 3u) {
        val = nedo_tanh(val);
    }
    if (p.add_skip != 0u) {
        val += skip[tid];
    }
    out[tid] = val;
}

// FP32 LayerNorm over 96 channels (1 SIMD group per vertex, exact 2-pass mean/var).
kernel void fp32_layernorm_96(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& n_vertices [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint v = tid / 32;
    if (v >= n_vertices) return;
    float vals[3];
    float sum = 0.0f;
    for (uint j = 0; j < 3; ++j) {
        uint c = lane + j * 32;
        vals[j] = x[v * 96 + c];
        sum += vals[j];
    }
    float mean = simd_sum(sum) / 96.0f;
    float sq = 0.0f;
    for (uint j = 0; j < 3; ++j) {
        vals[j] -= mean;
        sq += vals[j] * vals[j];
    }
    float var = simd_sum(sq) / 96.0f;
    float inv = precise::rsqrt(var + 1.0e-5f);
    for (uint j = 0; j < 3; ++j) {
        uint c = lane + j * 32;
        out[v * 96 + c] = vals[j] * inv * weight[c] + bias[c];
    }
}

struct NeighborParams {
    uint n_vertices;
    uint max_deg;
    uint width;
};

// FP32 neighbor mean in exact upstream index order (including self-loop).
kernel void fp32_neighbor_mean(
    device const float* x [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device const int* degree [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant NeighborParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = p.n_vertices * p.width;
    if (tid >= total) return;
    uint v = tid / p.width;
    uint c = tid % p.width;
    int deg = degree[v];
    float sum = 0.0f;
    for (int k = 0; k < deg; ++k) {
        int nb = indices[v * p.max_deg + k];
        sum += x[nb * p.width + c];
    }
    out[tid] = sum / float(deg);
}

// FP32 global mean pooling over vertices for 96 channels (1 thread per channel).
kernel void fp32_pool_mean_96(
    device const float* hidden [[buffer(0)]],
    device float* pooled [[buffer(1)]],
    constant uint& n_vertices [[buffer(2)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= 96) return;
    float sum = 0.0f;
    for (uint v = 0; v < n_vertices; ++v) {
        sum += hidden[v * 96 + c];
    }
    pooled[c] = sum / float(n_vertices);
}

// Single-threadgroup FP32 scale head MLP (96 -> 96 SiLU -> 3) + log_scale update.
kernel void fp32_scale_head(
    device const float* pooled [[buffer(0)]],
    device const float* w0 [[buffer(1)]],
    device const float* b0 [[buffer(2)]],
    device const float* w2 [[buffer(3)]],
    device const float* b2 [[buffer(4)]],
    device const float* log_scale_in [[buffer(5)]],
    device float* log_scale_out [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float h[96];
    if (tid < 96) {
        float sum = 0.0f;
        device const float* row = w0 + tid * 96;
        for (uint k = 0; k < 96; ++k) {
            sum += pooled[k] * row[k];
        }
        h[tid] = nedo_silu(sum + b0[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 3) {
        float sum = 0.0f;
        device const float* row = w2 + tid * 96;
        for (uint k = 0; k < 96; ++k) {
            sum += h[k] * row[k];
        }
        float control = sum + b2[tid];
        log_scale_out[tid] = log_scale_in[tid] + (2.0f * nedo_tanh(control * 0.5f) - 1.0f);
    }
}

// Compute final FP32 update = exp(log_scale) * direction.
kernel void fp32_apply_scale(
    device const float* direction [[buffer(0)]],
    device const float* log_scale [[buffer(1)]],
    device float* update [[buffer(2)]],
    constant uint& n_vertices [[buffer(3)]],
    uint v [[thread_position_in_grid]]
) {
    if (v >= n_vertices) return;
    float s0 = precise::exp(log_scale[0]);
    float s1 = precise::exp(log_scale[1]);
    float s2 = precise::exp(log_scale[2]);
    update[3 * v + 0] = s0 * direction[3 * v + 0];
    update[3 * v + 1] = s1 * direction[3 * v + 1];
    update[3 * v + 2] = s2 * direction[3 * v + 2];
}

// Apply update with pinned-vertex restoration and update prev_update = next_x - x.
kernel void fp32_step_candidate(
    device const float* x [[buffer(0)]],
    device const float* rest [[buffer(1)]],
    device const float* update [[buffer(2)]],
    device const uchar* pinned [[buffer(3)]],
    device float* next_x [[buffer(4)]],
    device float* accepted_update [[buffer(5)]],
    constant uint& n_vertices [[buffer(6)]],
    uint v [[thread_position_in_grid]]
) {
    if (v >= n_vertices) return;
    bool pin = pinned[v] != 0;
    for (uint c = 0; c < 3; ++c) {
        uint idx = 3 * v + c;
        float nx = pin ? rest[idx] : (x[idx] + update[idx]);
        next_x[idx] = nx;
        accepted_update[idx] = nx - x[idx];
    }
}
