// SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Metal translation of the separation planes and displacement budget in NeDO.
// Preserve the FP32 operation order used in the CPU implementation.
#pragma clang fp contract(off)

#define RD3(buffer, index)                                                                         \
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
// The first 'split' vertices form the positive primitive, the rest the negative one.
inline RPlane certify(float3 axis, thread const float3 *p, int split) {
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
inline RPlane split_plane(thread const float3 *p, int split, float eps) {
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
    // Retain the upstream fallback axes for coplanar, parallel and short features.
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
        float3 axes[] = {feature_cross(v, u),
                         p[0] - segment_point(p[0], p[2], p[3]),
                         p[1] - segment_point(p[1], p[2], p[3]),
                         segment_point(p[2], p[0], p[1]) - p[2],
                         segment_point(p[3], p[0], p[1]) - p[3],
                         uu > 1.e-18f ? axis - rdot(axis, u) / uu * u : float3(0),
                         vv > 1.e-18f ? axis - rdot(axis, v) / vv * v : float3(0)};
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
