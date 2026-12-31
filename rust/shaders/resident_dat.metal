// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Standalone Metal Divide-and-Truncate (DAT) projection shaders (ported from resident_dat.metal / resident_dat.py).

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

#define RD3(buffer, index) \
    float3(buffer[3 * (index)], buffer[3 * (index) + 1], buffer[3 * (index) + 2])

inline float rdot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float rnorm2(float3 v) { return rdot(v, v); }
inline float rlength(float3 v) { return precise::sqrt(rnorm2(v)); }
inline float3 rcross(float3 a, float3 b) {
    return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
inline float rmax(float3 x) { return max(x.x, max(x.y, x.z)); }
inline float reps(float scale) { return max(1.e-6f, 4.76837158203125e-7f * scale); }

inline float3 triangle_point(float3 a, float3 b, float3 c, float3 p) {
    float3 ab = b - a, ac = c - a, n = rcross(ab, ac);
    float n2 = rnorm2(n);
    if (n2 > 0.f) {
        float v = rdot(rcross(p - a, ac), n) / n2;
        float w = rdot(rcross(ab, p - a), n) / n2;
        if (min(1.f - v - w, min(v, w)) >= 0.f)
            return a + v * ab + w * ac;
    }
    float3 vertices[] = {a, b, c};
    float3 closest = a;
    float best = rnorm2(p - a);
    for (int i = 0; i < 3; ++i) {
        float3 edge = vertices[(i + 1) % 3] - vertices[i];
        float denom = rnorm2(edge);
        if (denom <= 0.f)
            continue;
        float t = clamp(rdot(p - vertices[i], edge) / denom, 0.f, 1.f);
        float3 q = vertices[i] + t * edge;
        float d = rnorm2(p - q);
        if (d < best) {
            best = d;
            closest = q;
        }
    }
    return closest;
}

inline float det2(float a, float b, float c, float d) {
    float cd = c * d;
    return fma(a, b, -cd) + fma(-c, d, cd);
}

inline float2 edge_parameters(float3 a, float3 b, float3 c, float3 d) {
    float3 u = b - a, v = d - c, r = a - c;
    float uu = rnorm2(u), vv = rnorm2(v), vr = rdot(v, r), ur = rdot(u, r);
    constexpr float tiny = 1.e-9f * 1.e-9f;
    if (uu <= tiny)
        return float2(0.f, vv <= tiny ? 0.f : clamp(vr / vv, 0.f, 1.f));
    if (vv <= tiny)
        return float2(clamp(-ur / uu, 0.f, 1.f), 0.f);
    float uv = rdot(u, v), denom = det2(uu, vv, uv, uv);
    float s = denom > 0.f ? clamp(det2(uv, vr, ur, vv) / denom, 0.f, 1.f) : 0.f;
    float t = (uv * s + vr) / vv;
    if (t < 0.f)
        return float2(clamp(-ur / uu, 0.f, 1.f), 0.f);
    if (t > 1.f)
        return float2(clamp((uv - ur) / uu, 0.f, 1.f), 1.f);
    return float2(s, t);
}

inline float3 feature_cross(float3 a, float3 b) {
    float aa = rnorm2(a), bb = rnorm2(b);
    if (aa <= 1.e-18f || bb <= 1.e-18f)
        return float3(0);
    float3 n = rcross(a, b);
    float nn = rnorm2(n);
    return nn <= 1.e-8f * aa * bb ? float3(0) : n / precise::sqrt(nn);
}

inline float3 segment_point(float3 p, float3 a, float3 b) {
    float3 d = b - a;
    float nn = rnorm2(d);
    if (nn <= 1.e-18f)
        return a;
    if (rnorm2(p - a) <= rnorm2(p - b))
        return a + clamp(rdot(p - a, d) / nn, 0.f, 1.f) * d;
    return b - clamp(rdot(p - b, -d) / nn, 0.f, 1.f) * d;
}

struct RPlane {
    float3 normal;
    float3 support;
    float gap;
};

inline RPlane certify(float3 axis, thread const float3* p, int split) {
    float len = rlength(axis);
    RPlane best = {float3(0), p[split], 0.f};
    if (len <= 1.e-9f)
        return best;
    for (int orientation = 0; orientation < 2; ++orientation) {
        float3 n = (orientation == 0 ? axis : -axis) / len;
        float lo = rdot(n, p[0] - p[split]);
        if (split == 2)
            lo = min(lo, rdot(n, p[1] - p[split]));
        float hi = 0.f;
        float3 support = p[split];
        for (int k = split + 1; k < 4; ++k) {
            float q = rdot(n, p[k] - p[split]);
            if (q > hi) {
                hi = q;
                support = p[k];
            }
        }
        float gap = lo - hi;
        if (gap > 0.f) {
            best.normal = n;
            best.support = support;
            best.gap = gap;
            return best;
        }
    }
    return best;
}

inline RPlane split_plane(thread const float3* p, int split, float eps) {
    float3 axis;
    if (split == 1)
        axis = p[0] - triangle_point(p[1], p[2], p[3], p[0]);
    else {
        float2 st = edge_parameters(p[0], p[1], p[2], p[3]);
        axis = p[0] + st.x * (p[1] - p[0]) - p[2] - st.y * (p[3] - p[2]);
    }
    RPlane best = certify(axis, p, split);
    if (best.gap >= 2.f * eps)
        return best;
    if (split == 1) {
        float3 ab = p[2] - p[1], ac = p[3] - p[1], bc = p[3] - p[2];
        float3 n = feature_cross(ab, ac);
        float3 axes[] = {n, rcross(n, ab), rcross(n, ac), rcross(n, bc)};
        for (int i = 0; i < 4; ++i) {
            RPlane candidate = certify(axes[i], p, split);
            if (candidate.gap > best.gap)
                best = candidate;
        }
    } else {
        float3 u = p[1] - p[0], v = p[3] - p[2];
        float uu = rnorm2(u), vv = rnorm2(v);
        float3 axes[] = {
            feature_cross(v, u),
            p[0] - segment_point(p[0], p[2], p[3]),
            p[1] - segment_point(p[1], p[2], p[3]),
            segment_point(p[2], p[0], p[1]) - p[2],
            segment_point(p[3], p[0], p[1]) - p[3],
            uu > 1.e-18f ? axis - rdot(axis, u) / uu * u : float3(0),
            vv > 1.e-18f ? axis - rdot(axis, v) / vv * v : float3(0)
        };
        for (int i = 0; i < 7; ++i) {
            RPlane candidate = certify(axes[i], p, split);
            if (candidate.gap > best.gap)
                best = candidate;
        }
    }
    return best;
}

inline float clip_fraction(float3 p, float3 dp, float3 n, float3 plane, float eps, float gamma) {
    float s0 = rdot(n, p - plane) - eps, s1 = s0 + rdot(n, dp);
    if (s0 < 0.f)
        return s1 >= s0 ? 1.f : 0.f;
    return s1 >= 0.f ? 1.f : clamp(s0 / (s0 - s1) * gamma, 0.f, 1.f);
}

struct DatInitParams {
    uint n_vertices;
    uint init_val;
};

kernel void dat_init_fractions(
    device uint* minimum [[buffer(0)]],
    device uint* refresh_flag [[buffer(1)]],
    constant DatInitParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < p.n_vertices) {
        minimum[i] = p.init_val;
    }
    if (i == 0) {
        refresh_flag[0] = 0u;
    }
}

struct DatBoxesParams {
    uint n_vertices;
    uint n_faces;
    uint n_edges;
};

kernel void resident_dat_boxes(
    device const float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const int* faces [[buffer(2)]],
    device const int* edges [[buffer(3)]],
    device float* boxes [[buffer(4)]],
    constant DatBoxesParams& bp [[buffer(5)]],
    uint row_u [[thread_position_in_grid]]
) {
    int row = int(row_u);
    int nv = int(bp.n_vertices), nf = int(bp.n_faces), ne = int(bp.n_edges);
    if (row >= nv + nf + ne) return;
    int n = row < nv ? 1 : (row < nv + nf ? 3 : 2);
    float3 lo = float3(INFINITY), hi = float3(-INFINITY);
    float motion = 0.f;
    for (int k = 0; k < n; ++k) {
        int id = n == 1 ? row : (n == 3 ? faces[3 * (row - nv) + k] : edges[2 * (row - nv - nf) + k]);
        float3 p = RD3(x, id);
        lo = min(lo, p);
        hi = max(hi, p);
        motion = max(motion, rnorm2(RD3(y, id) - p));
    }
    float scale = max(1.f, rmax(max(abs(lo), abs(hi))));
    float pad = (precise::sqrt(motion) + 24.f * reps(scale) + 0.01f * rmax(hi - lo)) * (1.f / .94f)
                + 1.e-5f * scale;
    for (int k = 0; k < 3; ++k) {
        boxes[6 * row + k] = lo[k] - pad;
        boxes[6 * row + 3 + k] = hi[k] + pad;
    }
}

struct DatClipParams {
    uint n_vertices;
    uint n_faces;
    uint n_vt;
    uint n_ee;
    float gamma;
};

kernel void resident_dat_clip(
    device const float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const int* faces [[buffer(2)]],
    device const int* edges [[buffer(3)]],
    device const float* boxes [[buffer(4)]],
    device const int* vertices [[buffer(5)]],
    device const int* triangles [[buffer(6)]],
    device const int* edge_a [[buffer(7)]],
    device const int* edge_b [[buffer(8)]],
    device atomic_uint* minimum [[buffer(9)]],
    constant DatClipParams& cp [[buffer(10)]],
    uint row_u [[thread_position_in_grid]]
) {
    int row = int(row_u);
    int nvt = int(cp.n_vt), nv = int(cp.n_vertices), nf = int(cp.n_faces);
    if (row >= nvt + int(cp.n_ee)) return;
    int split = row < nvt ? 1 : 2;
    int a, b, box_a, box_b;
    if (split == 1) {
        a = vertices[row];
        b = triangles[row];
        box_a = a;
        box_b = nv + b;
    } else {
        a = edge_a[row - nvt];
        b = edge_b[row - nvt];
        box_a = nv + nf + a;
        box_b = nv + nf + b;
    }
    if (any(RD3(boxes, 2 * box_a + 1) < RD3(boxes, 2 * box_b)) ||
        any(RD3(boxes, 2 * box_b + 1) < RD3(boxes, 2 * box_a))) return;
    int4 ids;
    if (split == 1)
        ids = int4(a, faces[3 * b], faces[3 * b + 1], faces[3 * b + 2]);
    else
        ids = int4(edges[2 * a], edges[2 * a + 1], edges[2 * b], edges[2 * b + 1]);
    float3 p[4], dp[4];
    float magnitude = 1.f, max_motion = 0.f;
    for (int i = 0; i < 4; ++i) {
        p[i] = RD3(x, ids[i]);
        dp[i] = RD3(y, ids[i]) - p[i];
        magnitude = max(magnitude, rmax(abs(p[i])));
        max_motion = max(max_motion, rnorm2(dp[i]));
    }
    if (max_motion == 0.f) return;
    float eps = reps(magnitude);
    RPlane sep = split_plane(p, split, eps);
    if (sep.gap <= 0.f) return;
    float ratio = 0.5f;
    if (sep.gap >= 2.f * eps) {
        float pos = 0.f, neg = 0.f;
        for (int i = 0; i < 4; ++i) {
            float approaching = rdot(sep.normal, dp[i]);
            if (i < split) pos = max(pos, -approaching);
            else neg = max(neg, approaching);
        }
        if (pos + neg > 0.f) ratio = neg / (pos + neg);
        float lo = max(.05f, eps / sep.gap);
        ratio = clamp(ratio, lo, 1.f - lo);
    }
    float3 plane = sep.support + (ratio * sep.gap) * sep.normal;
    for (int i = 0; i < 4; ++i) {
        float t = clip_fraction(p[i], dp[i], i < split ? sep.normal : -sep.normal, plane, eps, cp.gamma);
        if (t < 1.f) {
            atomic_fetch_min_explicit(minimum + ids[i], as_type<uint>(max(0.f, t)), memory_order_relaxed);
        }
    }
}

struct DatApplyParams {
    uint n_vertices;
    float radius;
    float refresh_radius;
};

kernel void resident_dat_apply(
    device const float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const float* ref [[buffer(2)]],
    device const float* fraction [[buffer(3)]],
    device float* positions [[buffer(4)]],
    device atomic_uint* refresh_flag [[buffer(5)]],
    constant DatApplyParams& ap [[buffer(6)]],
    uint i_u [[thread_position_in_grid]]
) {
    if (i_u >= ap.n_vertices) return;
    int i = int(i_u);
    float3 p = RD3(x, i), reference = RD3(ref, i);
    float3 d = (RD3(y, i) - p) * fraction[i], offset = p - reference;
    float a = rnorm2(d), b = 2.f * rdot(offset, d), c = rnorm2(offset) - ap.radius * ap.radius;
    float budget = 1.f;
    if (rlength(offset + d) > ap.radius && a > 0.f) {
        float disc = precise::sqrt(max(b * b - 4.f * a * c, 0.f));
        float root = b >= 0.f ? -2.f * c / max(b + disc, 1.e-30f) : (-b + disc) / max(2.f * a, 1.e-30f);
        budget = clamp(root, 0.f, 1.f);
    }
    float3 next = p + d * budget;
    for (int k = 0; k < 3; ++k) positions[3 * i + k] = next[k];
    if (budget < 1.f || rlength(next - reference) >= ap.refresh_radius) {
        atomic_store_explicit(refresh_flag, 1u, memory_order_relaxed);
    }
}

// Compute proposed = candidate + update on GPU to avoid CPU round-trip.
kernel void vec3_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < count) out[i] = a[i] + b[i];
}

// Compute accepted_update = accepted - candidate on GPU to keep history device-resident.
kernel void vec3_sub(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < count) out[i] = a[i] - b[i];
}
