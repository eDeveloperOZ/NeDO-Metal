// SPDX-License-Identifier: Apache-2.0
// FP32 contact equations from the released NeDO and Warp kernels.
#pragma clang fp contract(off)
inline float force_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline bool contact_boxes_overlap(float3 alo, float3 ahi, float3 blo, float3 bhi, float radius) {
    float3 bounds = max(max(abs(alo), abs(ahi)), max(abs(blo), abs(bhi)));
    float magnitude = max(1.f, max(bounds.x, max(bounds.y, bounds.z)));
    // Warp leaves forty separation epsilons for rounding before the exact distance check.
    float epsilon = max(1.e-6f, 4.76837158203125e-7f * magnitude);
    float cutoff = radius + 40.f * epsilon;
    float3 gap = max(max(alo - bhi, blo - ahi), float3(0));
    return force_dot(gap, gap) <= cutoff * cutoff;
}
inline float3 force_cross(float3 a, float3 b) {
    return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
inline float3 friction_gradient(float3 relative, float3 normal, float magnitude) {
    float3 tangent = relative - force_dot(relative, normal) * normal;
    float length = precise::sqrt(force_dot(tangent, tangent));
    if (length <= 0)
        return float3(0);
    constexpr float epsilon = 1.f / 30000.f;
    float ratio = min(length / epsilon, 1.f);
    float derivative = length < epsilon ? magnitude * ratio * (2.f - ratio) : magnitude;
    float3 gradient = derivative * (tangent / length);
    return gradient - force_dot(gradient, normal) * normal;
}
inline float3 nearest_face(float3 p, float3 a, float3 b, float3 c, thread float3 &weights) {
    float3 ab = b - a, ac = c - a, n = force_cross(ab, ac);
    float denom = force_dot(n, n);
    if (denom > 0) {
        float v = force_dot(force_cross(p - a, ac), n) / denom,
              w = force_dot(force_cross(ab, p - a), n) / denom;
        weights = float3(1.f - v - w, v, w);
        if (min(weights.x, min(weights.y, weights.z)) >= 0)
            return a + v * ab + w * ac;
    }
    float3 tri[3] = {a, b, c}, closest = a;
    weights = float3(1, 0, 0);
    float best = force_dot(p - a, p - a);
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        float3 edge = tri[j] - tri[i];
        float len2 = force_dot(edge, edge);
        if (len2 > 0) {
            float t = clamp(force_dot(p - tri[i], edge) / len2, 0.f, 1.f);
            float3 point = tri[i] + t * edge;
            float distance = force_dot(p - point, p - point);
            if (distance < best) {
                best = distance;
                closest = point;
                weights = float3(0);
                weights[i] = 1.f - t;
                weights[j] = t;
            }
        }
    }
    return closest;
}
inline float product_difference(float a, float b, float c, float d) {
    float cd = c * d;
    return fma(a, b, -cd) + fma(-c, d, cd);
}
inline float2 edge_coordinates(float3 p, float3 q, float3 c, float3 d) {
    float3 u = q - p, v = d - c, r = p - c;
    float a = force_dot(u, u), e = force_dot(v, v), f = force_dot(v, r), g = force_dot(u, r);
    float s = 0, t = 0;
    if (a <= 1.e-5f) {
        if (e > 1.e-5f)
            t = clamp(f / e, 0.f, 1.f);
    } else if (e <= 1.e-5f) {
        s = clamp(-g / a, 0.f, 1.f);
    } else {
        float b = force_dot(u, v);
        float denom = product_difference(a, e, b, b);
        if (denom > 0)
            s = clamp(product_difference(b, f, g, e) / denom, 0.f, 1.f);
        t = (b * s + f) / e;
        if (t < 0) {
            t = 0;
            s = clamp(-g / a, 0.f, 1.f);
        } else if (t > 1) {
            t = 1;
            s = clamp((b - g) / a, 0.f, 1.f);
        }
    }
    return float2(s, t);
}
