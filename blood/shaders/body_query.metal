// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Standalone Metal signed closest-point body BVH traversal adapted from
// src/nedo_metal/two_layers/body_query.metal and body_traversal.metal.
// Packed 3-float position storage (12-byte stride).

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

inline float3 xyz(device const float* a, int i) {
    return float3(a[3 * i], a[3 * i + 1], a[3 * i + 2]);
}
inline float dot3(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline float3 cross3(float3 a, float3 b) {
    return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
                  a.x * b.y - a.y * b.x);
}
inline float2 barycentric(float3 a, float3 b, float3 c, float3 p) {
    float3 ab = b - a, ac = c - a;
    float d1 = dot3(ab, p - a), d2 = dot3(ac, p - a);
    if (d1 <= 0 && d2 <= 0)
        return float2(1, 0);
    float d3 = dot3(ab, p - b), d4 = dot3(ac, p - b);
    if (d3 >= 0 && d4 <= d3)
        return float2(0, 1);
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        float v = d1 / (d1 - d3);
        return float2(1 - v, v);
    }
    float d5 = dot3(ab, p - c), d6 = dot3(ac, p - c);
    if (d6 >= 0 && d5 <= d6)
        return float2(0, 0);
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0)
        return float2(1 - d2 / (d2 - d6), 0);
    float va = d3 * d6 - d5 * d4;
    if (va <= 0 && d4 >= d3 && d5 >= d6) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        float v = 1.f - w;
        return float2(1.f - v - w, v);
    }
    float inv = 1.f / (va + vb + vc), v = vb * inv, w = vc * inv;
    return float2(1 - v - w, v);
}
inline float box_distance(float3 p, float3 lo, float3 hi) {
    float3 d = max(float3(0), max(lo - p, p - hi));
    return dot3(d, d);
}
inline float determinant(float2 a, float2 b) {
    float cd = a.y * b.x;
    return fma(a.x, b.y, -cd) + fma(-a.y, b.x, cd);
}
// Deterministic single parity ray of the pinned Warp backend (seed 42).
constant float3 kBodyRay(0x1.079a7cp0f, 0x1.16230cp0f, 0x1.08e1c4p0f);
inline float2 shear(float3 d) { return d.zx - (kBodyRay.zx / kBodyRay.y) * d.y; }
inline int ray_hit(float3 a, float3 b, float3 c) {
    float2 sa = shear(a), sb = shear(b), sc = shear(c);
    float u = determinant(sc, sb), v = determinant(sa, sc),
          w = determinant(sb, sa);
    // Delegate exact edge hits to CPU f64 fallback.
    if (u == 0 || v == 0 || w == 0)
        return -1;
    if (min(u, min(v, w)) < 0 && max(u, max(v, w)) > 0)
        return 0;
    float inv = 1.f / kBodyRay.y;
    float t = u * (inv * a.y) + v * (inv * b.y) + w * (inv * c.y);
    return t == 0 ? -1 : int((t > 0) == (u + v + w > 0));
}

struct BodyQueryParams {
    int num_queries;
    int root;
};

kernel void nedo_signed_body_query(
    device const float* x [[buffer(0)]],
    device const float* body [[buffer(1)]],
    device const int* faces [[buffer(2)]],
    device const int* order [[buffer(3)]],
    device const float* lo [[buffer(4)]],
    device const float* hi [[buffer(5)]],
    device const int* queries [[buffer(6)]],
    device const int* hint [[buffer(7)]],
    device float* results [[buffer(8)]],
    constant BodyQueryParams& p_cfg [[buffer(9)]],
    uint lane_u [[thread_position_in_grid]]
) {
    int lane = int(lane_u);
    if (lane >= p_cfg.num_queries)
        return;
    int i = queries[lane];
    float3 p = xyz(x, i);
    int stack[64], top, face = -1, hits = 0;
    bool uncertain = false;
    float best = 1.e16f;
    float2 uv = 0;
    if (hint[i] >= 0) {
        float3 d = xyz(body, faces[3 * hint[i]]) - p;
        best = dot3(d, d) * 1.01f + 1.e-6f;
    }
    auto low = [&](int n) {
        return float3(lo[4 * n], lo[4 * n + 1], lo[4 * n + 2]);
    };
    auto high = [&](int n) {
        return float3(hi[4 * n], hi[4 * n + 1], hi[4 * n + 2]);
    };
    for (int pass = 0; pass < 2; ++pass) {
        top = 1;
        stack[0] = p_cfg.root;
        while (top) {
            int node = stack[--top];
            float3 lower = low(node), upper = high(node);
            if (pass == 0) {
                if (box_distance(p, lower, upper) > best)
                    continue;
            } else {
                float3 inv = 1.f / kBodyRay;
                float3 near = (lower - p) * inv, far = (upper - p) * inv;
                if (max(0.f, max(near.x, max(near.y, near.z))) >
                    min(far.x, min(far.y, far.z)))
                    continue;
            }
            int left = int(lo[4 * node + 3]), right = int(hi[4 * node + 3]);
            if (left >= 0) {
                if (pass == 0) {
                    float dl = box_distance(p, low(left), high(left));
                    float dr = box_distance(p, low(right), high(right));
                    if (dl < dr) {
                        if (dr < best)
                            stack[top++] = right;
                        if (dl < best)
                            stack[top++] = left;
                    } else {
                        if (dl < best)
                            stack[top++] = left;
                        if (dr < best)
                            stack[top++] = right;
                    }
                } else {
                    stack[top++] = left;
                    stack[top++] = right;
                }
                continue;
            }
            for (int j = ~left; j < (right < 0 ? ~right : right); ++j) {
                int f = order[j];
                float3 a = xyz(body, faces[3 * f]), b = xyz(body, faces[3 * f + 1]),
                       c = xyz(body, faces[3 * f + 2]);
                if (pass == 1) {
                    int hit = ray_hit(a - p, b - p, c - p);
                    if (hit < 0)
                        uncertain = true;
                    else
                        hits += hit;
                    continue;
                }
                float3 n = cross3(b - a, c - a);
                if (precise::sqrt(dot3(n, n)) /
                        (dot3(b - a, b - a) + dot3(c - a, c - a) + dot3(c - b, c - b)) <
                    1.e-6f)
                    continue;
                float2 coords = barycentric(a, b, c, p);
                float w = 1.f - coords.x - coords.y;
                float3 d = coords.x * a + coords.y * b + w * c - p;
                float dist = dot3(d, d);
                if (dist < best) {
                    best = dist;
                    face = f;
                    uv = coords;
                }
            }
        }
    }
    results[4 * i] = float(uncertain ? -1 : face);
    results[4 * i + 1] = 1.f - uv.y - (1.f - uv.x - uv.y);
    results[4 * i + 2] = uv.y;
    results[4 * i + 3] = hits % 2 ? -1.f : 1.f;
}
