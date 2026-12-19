"""Opt-in simdgroup_half8x8 fused FP16 inference for the 96-channel garment network.

Collapses the 13-stage FP16 garment network into four Metal compute dispatches
using Apple Silicon ``simdgroup_matrix<half, 8, 8>`` tiles:

  1. Feature normalization + ``input_encoder`` (9 -> 96 -> SiLU -> 96) + ``norm1``
  2. Graph neighbor mean + ``projection`` (96 -> 96) + ``norm2`` residual
  3. Tiled ``mlp`` (96 -> 384 -> GELU -> 96, keeping the 384-wide hidden state in
     threadgroup SRAM so it never round-trips through unified memory) +
     ``output_norm`` residual + deterministic per-threadgroup FP32 pool partials
  4. ``direction_head`` (96 -> 96 -> SiLU -> 3) + ``tanh * exp(log_scale)``

Unlike :class:`GarmentOptimizer`, this path changes FP16 matrix-product
accumulation order via ``simdgroup_multiply_accumulate`` and therefore trades
bitwise identity against the MLX reference for lower memory traffic and higher
throughput. ``GarmentOptimizer`` remains the default bit-exact path.
"""

import mlx.core as mx
import numpy as np

from ..network import Optimizer, run_layers


_FUSED_IN_ENC_NORM1 = mx.fast.metal_kernel(
    name="nedo_fused_in_enc_norm1",
    input_names=[
        "raw", "prev_grad", "prev_upd", "pinned", "rms", "scale",
        "w0t", "b0", "w2t", "b2", "n1_w", "n1_b", "n1_eps",
    ],
    output_names=["x_skip", "x_norm1"],
    header="""
    #include <metal_simdgroup_matrix>
    inline float safe_tanh_in(float x) {
        return tanh(clamp(x, -15.0f, 15.0f));
    }
    inline half exact_silu_h(float x) {
        return half(x / (1.0f + exp(-clamp(x, -20.0f, 20.0f))));
    }
    """,
    source="""
    uint sg_id = simdgroup_index_in_threadgroup;
    uint lane  = thread_index_in_simdgroup;
    uint N     = raw_shape[0];
    uint row0  = (threadgroup_position_in_grid.x * 2u + sg_id) * 8u;
    if (row0 >= N) return;

    threadgroup half  h0_shm[2][8 * 96];
    threadgroup float y_flt[2][8 * 96];

    float rms_v = rms[0];
    float s0 = scale[0];
    float s1 = scale[1];
    float s2 = scale[2];

    for (uint r = 0u; r < 8u; ++r) {
        uint gr = min(row0 + r, N - 1u);
        bool is_pin = pinned[gr];
        uint i3 = gr * 3u;
        float f[9];
        if (is_pin) {
            for (uint k = 0u; k < 9u; ++k) f[k] = 0.0f;
        } else {
            f[0] = 10.0f * safe_tanh_in((raw[i3 + 0u] / rms_v) * 0.1f);
            f[1] = 10.0f * safe_tanh_in((raw[i3 + 1u] / rms_v) * 0.1f);
            f[2] = 10.0f * safe_tanh_in((raw[i3 + 2u] / rms_v) * 0.1f);
            f[3] = 10.0f * safe_tanh_in((prev_grad[i3 + 0u] / rms_v) * 0.1f);
            f[4] = 10.0f * safe_tanh_in((prev_grad[i3 + 1u] / rms_v) * 0.1f);
            f[5] = 10.0f * safe_tanh_in((prev_grad[i3 + 2u] / rms_v) * 0.1f);
            f[6] = 10.0f * safe_tanh_in((prev_upd[i3 + 0u] / s0) * 0.1f);
            f[7] = 10.0f * safe_tanh_in((prev_upd[i3 + 1u] / s1) * 0.1f);
            f[8] = 10.0f * safe_tanh_in((prev_upd[i3 + 2u] / s2) * 0.1f);
        }
        for (uint p = 0u; p < 3u; ++p) {
            uint c = lane + p * 32u;
            float acc = float(b0[c]);
            for (uint k = 0u; k < 9u; ++k) {
                acc = fma(f[k], float(w0t[k * 96u + c]), acc);
            }
            h0_shm[sg_id][r * 96u + c] = exact_silu_h(acc);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> acc[12];
    for (uint o = 0u; o < 12u; ++o) {
        acc[o] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint k0 = 0u; k0 < 96u; k0 += 8u) {
        simdgroup_matrix<half, 8, 8> ha;
        simdgroup_load(ha, &h0_shm[sg_id][k0], 96);
        for (uint o = 0u; o < 12u; ++o) {
            simdgroup_matrix<half, 8, 8> wb;
            simdgroup_load(wb, &w2t[k0 * 96u + o * 8u], 96);
            simdgroup_multiply_accumulate(acc[o], ha, wb, acc[o]);
        }
    }
    for (uint o = 0u; o < 12u; ++o) {
        simdgroup_store(acc[o], &y_flt[sg_id][o * 8u], 96);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float eps = n1_eps[0];
    for (uint r = 0u; r < 8u; ++r) {
        uint gr = row0 + r;
        if (gr >= N) break;
        float v[3];
        float s = 0.0f;
        for (uint p = 0u; p < 3u; ++p) {
            uint c = lane + p * 32u;
            half xv = half(y_flt[sg_id][r * 96u + c] + float(b2[c]));
            x_skip[gr * 96u + c] = xv;
            v[p] = float(xv);
            s += v[p];
        }
        float mean = simd_sum(s) * (1.0f / 96.0f);
        float sq = 0.0f;
        for (uint p = 0u; p < 3u; ++p) {
            v[p] -= mean;
            sq = fma(v[p], v[p], sq);
        }
        float inv = precise::rsqrt(simd_sum(sq) * (1.0f / 96.0f) + eps);
        for (uint p = 0u; p < 3u; ++p) {
            uint c = lane + p * 32u;
            x_norm1[gr * 96u + c] = fma(half(v[p] * inv), n1_w[c], n1_b[c]);
        }
    }
    """,
)


_FUSED_NB_PROJ_NORM2 = mx.fast.metal_kernel(
    name="nedo_fused_nb_proj_norm2",
    input_names=[
        "x_norm1", "x_skip", "indices", "degree",
        "wpt", "bp", "n2_w", "n2_b", "n2_eps",
    ],
    output_names=["z_norm2", "resid"],
    header="""
    #include <metal_simdgroup_matrix>
    """,
    source="""
    uint sg_id = simdgroup_index_in_threadgroup;
    uint lane  = thread_index_in_simdgroup;
    uint N     = x_norm1_shape[0];
    uint K     = indices_shape[1];
    uint row0  = (threadgroup_position_in_grid.x * 2u + sg_id) * 8u;
    if (row0 >= N) return;

    threadgroup half  nb_shm[2][8 * 96];
    threadgroup float y_flt[2][8 * 96];

    for (uint r = 0u; r < 8u; ++r) {
        uint gr = min(row0 + r, N - 1u);
        int deg = degree[gr];
        uint i_off = gr * K;
        float inv_d = 1.0f / float(deg);
        for (uint p = 0u; p < 3u; ++p) {
            uint c = lane + p * 32u;
            float acc = 0.0f;
            for (int k = 0; k < deg; ++k) {
                uint nb = uint(indices[i_off + uint(k)]);
                if (nb < N) {
                    acc += float(x_norm1[nb * 96u + c]);
                }
            }
            nb_shm[sg_id][r * 96u + c] = half(acc * inv_d);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> acc[12];
    for (uint o = 0u; o < 12u; ++o) {
        acc[o] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint k0 = 0u; k0 < 96u; k0 += 8u) {
        simdgroup_matrix<half, 8, 8> ha;
        simdgroup_load(ha, &nb_shm[sg_id][k0], 96);
        for (uint o = 0u; o < 12u; ++o) {
            simdgroup_matrix<half, 8, 8> wb;
            simdgroup_load(wb, &wpt[k0 * 96u + o * 8u], 96);
            simdgroup_multiply_accumulate(acc[o], ha, wb, acc[o]);
        }
    }
    for (uint o = 0u; o < 12u; ++o) {
        simdgroup_store(acc[o], &y_flt[sg_id][o * 8u], 96);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float eps = n2_eps[0];
    for (uint r = 0u; r < 8u; ++r) {
        uint gr = row0 + r;
        if (gr >= N) break;
        float v[3];
        float s = 0.0f;
        for (uint p = 0u; p < 3u; ++p) {
            uint c = lane + p * 32u;
            half rv = half(y_flt[sg_id][r * 96u + c] + float(bp[c])) + x_skip[gr * 96u + c];
            resid[gr * 96u + c] = rv;
            v[p] = float(rv);
            s += v[p];
        }
        float mean = simd_sum(s) * (1.0f / 96.0f);
        float sq = 0.0f;
        for (uint p = 0u; p < 3u; ++p) {
            v[p] -= mean;
            sq = fma(v[p], v[p], sq);
        }
        float inv = precise::rsqrt(simd_sum(sq) * (1.0f / 96.0f) + eps);
        for (uint p = 0u; p < 3u; ++p) {
            uint c = lane + p * 32u;
            z_norm2[gr * 96u + c] = fma(half(v[p] * inv), n2_w[c], n2_b[c]);
        }
    }
    """,
)


_FUSED_MLP_OUTNORM_POOL = mx.fast.metal_kernel(
    name="nedo_fused_mlp_outnorm_pool",
    input_names=[
        "z", "resid", "w1t", "b1", "w2t", "b2",
        "on_w", "on_b", "on_eps",
    ],
    output_names=["hidden", "sg_pool"],
    header="""
    #include <metal_simdgroup_matrix>
    // Abramowitz & Stegun 7.1.26 erf approximation (max abs error < 1.5e-7)
    inline float approx_erf(float x) {
        float ax = abs(x);
        float t = 1.0f / (1.0f + 0.3275911f * ax);
        float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                      - 0.284496736f) * t + 0.254829592f) * t;
        float e = 1.0f - poly * exp(-ax * ax);
        return x >= 0.0f ? e : -e;
    }
    inline half exact_gelu_h(float x) {
        return half(0.5f * x * (1.0f + approx_erf(x * 0.7071067811865475f)));
    }
    """,
    source="""
    uint sg_id = simdgroup_index_in_threadgroup;
    uint lane  = thread_index_in_simdgroup;
    uint sg_global = threadgroup_position_in_grid.x * 2u + sg_id;
    uint N     = z_shape[0];
    uint row0  = sg_global * 8u;
    uint num_sgs = ((N + 15u) / 16u) * 2u;
    if (row0 >= N) {
        // Zero unused tail SIMD-group pool slot so deterministic sum is exact.
        if (sg_global < num_sgs) {
            for (uint p = 0u; p < 3u; ++p) {
                sg_pool[sg_global * 96u + lane + p * 32u] = 0.0f;
            }
        }
        return;
    }

    threadgroup half  z_shm[2][8 * 96];
    threadgroup float h_flt[2][8 * 32];
    threadgroup half  h_hlf[2][8 * 32];
    threadgroup float y_flt[2][8 * 96];

    for (uint idx = lane; idx < 8u * 96u; idx += 32u) {
        uint r = idx / 96u;
        uint c = idx % 96u;
        uint gr = min(row0 + r, N - 1u);
        z_shm[sg_id][idx] = z[gr * 96u + c];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> acc[12];
    for (uint o = 0u; o < 12u; ++o) {
        acc[o] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint h0 = 0u; h0 < 384u; h0 += 32u) {
        simdgroup_matrix<float, 8, 8> h_acc[4];
        for (uint t = 0u; t < 4u; ++t) {
            h_acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (uint k0 = 0u; k0 < 96u; k0 += 8u) {
            simdgroup_matrix<half, 8, 8> za;
            simdgroup_load(za, &z_shm[sg_id][k0], 96);
            for (uint t = 0u; t < 4u; ++t) {
                simdgroup_matrix<half, 8, 8> wb;
                simdgroup_load(wb, &w1t[k0 * 384u + h0 + t * 8u], 384);
                simdgroup_multiply_accumulate(h_acc[t], za, wb, h_acc[t]);
            }
        }
        for (uint t = 0u; t < 4u; ++t) {
            simdgroup_store(h_acc[t], &h_flt[sg_id][t * 8u], 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = lane; idx < 8u * 32u; idx += 32u) {
            uint c = idx % 32u;
            h_hlf[sg_id][idx] = exact_gelu_h(h_flt[sg_id][idx] + float(b1[h0 + c]));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint hk = 0u; hk < 32u; hk += 8u) {
            simdgroup_matrix<half, 8, 8> ha;
            simdgroup_load(ha, &h_hlf[sg_id][hk], 32);
            for (uint o = 0u; o < 12u; ++o) {
                simdgroup_matrix<half, 8, 8> w2b;
                simdgroup_load(w2b, &w2t[(h0 + hk) * 96u + o * 8u], 96);
                simdgroup_multiply_accumulate(acc[o], ha, w2b, acc[o]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint o = 0u; o < 12u; ++o) {
        simdgroup_store(acc[o], &y_flt[sg_id][o * 8u], 96);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float eps = on_eps[0];
    float p_acc[3] = {0.0f, 0.0f, 0.0f};
    for (uint r = 0u; r < 8u; ++r) {
        uint gr = row0 + r;
        if (gr >= N) break;
        float v[3];
        float s = 0.0f;
        for (uint p = 0u; p < 3u; ++p) {
            uint c = lane + p * 32u;
            half xv = half(y_flt[sg_id][r * 96u + c] + float(b2[c])) + resid[gr * 96u + c];
            v[p] = float(xv);
            s += v[p];
        }
        float mean = simd_sum(s) * (1.0f / 96.0f);
        float sq = 0.0f;
        for (uint p = 0u; p < 3u; ++p) {
            v[p] -= mean;
            sq = fma(v[p], v[p], sq);
        }
        float inv = precise::rsqrt(simd_sum(sq) * (1.0f / 96.0f) + eps);
        for (uint p = 0u; p < 3u; ++p) {
            uint c = lane + p * 32u;
            half hv = fma(half(v[p] * inv), on_w[c], on_b[c]);
            hidden[gr * 96u + c] = hv;
            p_acc[p] += float(hv);
        }
    }
    for (uint p = 0u; p < 3u; ++p) {
        sg_pool[sg_global * 96u + lane + p * 32u] = p_acc[p];
    }
    """,
)


_FUSED_DIR_HEAD = mx.fast.metal_kernel(
    name="nedo_fused_dir_head",
    input_names=["hidden", "log_scale", "wd0t", "bd0", "wd2", "bd2"],
    output_names=["update"],
    header="""
    #include <metal_simdgroup_matrix>
    inline float exact_silu_f(float x) {
        return x / (1.0f + exp(-clamp(x, -20.0f, 20.0f)));
    }
    inline float safe_tanh_d(float x) {
        return tanh(clamp(x, -15.0f, 15.0f));
    }
    """,
    source="""
    uint sg_id = simdgroup_index_in_threadgroup;
    uint lane  = thread_index_in_simdgroup;
    uint N     = hidden_shape[0];
    uint row0  = (threadgroup_position_in_grid.x * 2u + sg_id) * 8u;
    if (row0 >= N) return;

    threadgroup half  h_shm[2][8 * 96];
    threadgroup float y_flt[2][8 * 96];

    for (uint idx = lane; idx < 8u * 96u; idx += 32u) {
        uint r = idx / 96u;
        uint c = idx % 96u;
        uint gr = min(row0 + r, N - 1u);
        h_shm[sg_id][idx] = hidden[gr * 96u + c];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> acc[12];
    for (uint o = 0u; o < 12u; ++o) {
        acc[o] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint k0 = 0u; k0 < 96u; k0 += 8u) {
        simdgroup_matrix<half, 8, 8> ha;
        simdgroup_load(ha, &h_shm[sg_id][k0], 96);
        for (uint o = 0u; o < 12u; ++o) {
            simdgroup_matrix<half, 8, 8> wb;
            simdgroup_load(wb, &wd0t[k0 * 96u + o * 8u], 96);
            simdgroup_multiply_accumulate(acc[o], ha, wb, acc[o]);
        }
    }
    for (uint o = 0u; o < 12u; ++o) {
        simdgroup_store(acc[o], &y_flt[sg_id][o * 8u], 96);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float s0 = exp(log_scale[0]);
    float s1 = exp(log_scale[1]);
    float s2 = exp(log_scale[2]);
    for (uint r = 0u; r < 8u; ++r) {
        uint gr = row0 + r;
        if (gr >= N) break;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        for (uint p = 0u; p < 3u; ++p) {
            uint c = lane + p * 32u;
            float a = exact_silu_f(y_flt[sg_id][r * 96u + c] + float(bd0[c]));
            d0 = fma(a, float(wd2[0u * 96u + c]), d0);
            d1 = fma(a, float(wd2[1u * 96u + c]), d1);
            d2 = fma(a, float(wd2[2u * 96u + c]), d2);
        }
        float out0 = simd_sum(d0);
        float out1 = simd_sum(d1);
        float out2 = simd_sum(d2);
        if (lane == 0u) {
            uint i3 = gr * 3u;
            update[i3 + 0u] = s0 * safe_tanh_d(out0 + float(bd2[0u]));
            update[i3 + 1u] = s1 * safe_tanh_d(out1 + float(bd2[1u]));
            update[i3 + 2u] = s2 * safe_tanh_d(out2 + float(bd2[2u]));
        }
    }
    """,
)


class FusedGarmentOptimizer(Optimizer):
    """Opt-in 4-kernel ``simdgroup_half8x8`` FP16 garment optimizer."""

    def __init__(self):
        super().__init__()
        self._packed_key = None
        self._packed = None

    def _packed_weights(self):
        # Cache transposed FP16 weight layouts keyed by parameter object identities so
        # `update(...)` and `set_dtype(...)` automatically refresh without stale state.
        w_in0 = self.input_encoder[0].weight
        w_m0 = self.blocks[0].mlp[0].weight
        w_d0 = self.direction_head[0].weight
        key = (id(w_in0), id(w_m0), id(w_d0), w_in0.dtype)
        if self._packed_key != key:
            blk = self.blocks[0]
            self._packed = (
                mx.contiguous(w_in0.T),
                self.input_encoder[0].bias,
                mx.contiguous(self.input_encoder[2].weight.T),
                self.input_encoder[2].bias,
                blk.norm1.weight,
                blk.norm1.bias,
                mx.array([blk.norm1.eps], dtype=mx.float32),
                mx.contiguous(blk.projection.weight.T),
                blk.projection.bias,
                blk.norm2.weight,
                blk.norm2.bias,
                mx.array([blk.norm2.eps], dtype=mx.float32),
                mx.contiguous(w_m0.T),
                blk.mlp[0].bias,
                mx.contiguous(blk.mlp[2].weight.T),
                blk.mlp[2].bias,
                self.output_norm.weight,
                self.output_norm.bias,
                mx.array([self.output_norm.eps], dtype=mx.float32),
                mx.contiguous(w_d0.T),
                self.direction_head[0].bias,
                mx.contiguous(self.direction_head[2].weight),
                self.direction_head[2].bias,
            )
            self._packed_key = key
        return self._packed

    def __call__(self, gradient, history, pinned, graph):
        if self.input_encoder[0].weight.dtype != mx.float16:
            return super().__call__(gradient, history, pinned, graph)

        prev_grad, prev_update, log_scale = history
        raw = mx.where(pinned[:, None], 0, gradient)
        peak = mx.max(mx.abs(raw))
        scaled = raw / mx.where(peak > 0, peak, 1)
        count = mx.maximum(3 * mx.sum(~pinned), 1)
        tiny = float(np.finfo(np.float32).tiny)
        rms = mx.maximum(
            peak * mx.sqrt(mx.maximum(mx.sum(scaled ** 2) / count, tiny)), tiny
        ).reshape((1,))
        scale = mx.maximum(mx.exp(log_scale), tiny).reshape((3,))

        (
            w0t, b0, w2t, b2, n1_w, n1_b, n1_eps,
            wpt, bp, n2_w, n2_b, n2_eps,
            w1t, bm1, wm2t, bm2, on_w, on_b, on_eps,
            wd0t, bd0, wd2, bd2,
        ) = self._packed_weights()

        n = gradient.shape[0]
        num_tgs = (n + 15) // 16
        num_sgs = num_tgs * 2
        grid_64 = (num_tgs * 64, 1, 1)
        indices, degree = graph
        deg_1d = degree.reshape((-1,))

        x_skip, x_norm1 = _FUSED_IN_ENC_NORM1(
            inputs=[
                raw, prev_grad, prev_update, pinned, rms, scale,
                w0t, b0, w2t, b2, n1_w, n1_b, n1_eps,
            ],
            grid=grid_64,
            threadgroup=(64, 1, 1),
            output_shapes=[(n, 96), (n, 96)],
            output_dtypes=[mx.float16, mx.float16],
        )

        z_norm2, resid = _FUSED_NB_PROJ_NORM2(
            inputs=[
                x_norm1, x_skip, indices, deg_1d,
                wpt, bp, n2_w, n2_b, n2_eps,
            ],
            grid=grid_64,
            threadgroup=(64, 1, 1),
            output_shapes=[(n, 96), (n, 96)],
            output_dtypes=[mx.float16, mx.float16],
        )

        hidden, sg_pool = _FUSED_MLP_OUTNORM_POOL(
            inputs=[
                z_norm2, resid, w1t, bm1, wm2t, bm2,
                on_w, on_b, on_eps,
            ],
            grid=grid_64,
            threadgroup=(64, 1, 1),
            output_shapes=[(n, 96), (num_sgs, 96)],
            output_dtypes=[mx.float16, mx.float32],
        )

        pooled = mx.sum(sg_pool, axis=0, keepdims=True) * (1.0 / float(n))
        control = run_layers(
            self.scale_head, pooled.astype(self.scale_head[0].weight.dtype)
        )
        log_scale = log_scale + (2 * mx.tanh(control / 2) - 1)

        update = _FUSED_DIR_HEAD(
            inputs=[hidden, log_scale.reshape((3,)), wd0t, bd0, wd2, bd2],
            grid=grid_64,
            threadgroup=(64, 1, 1),
            output_shapes=[(n, 3)],
            output_dtypes=[mx.float32],
        )[0]
        return update, (raw, update, log_scale)
