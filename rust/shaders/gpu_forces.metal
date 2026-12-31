// SPDX-License-Identifier: Apache-2.0
// Standalone Metal contact and body force gradients (ported from gpu_forces.metal / gpu_forces.py).

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

inline float force_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline bool contact_boxes_overlap(float3 alo, float3 ahi, float3 blo, float3 bhi, float radius) {
    float3 bounds = max(max(abs(alo), abs(ahi)), max(abs(blo), abs(bhi)));
    float magnitude = max(1.f, max(bounds.x, max(bounds.y, bounds.z)));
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

kernel void zero_i32_buffer(
    device int* buf [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < count) buf[i] = 0;
}

kernel void vertex_body_gradient(
    device const float* x [[buffer(0)]],
    device const float* inertial [[buffer(1)]],
    device const float* prev [[buffer(2)]],
    device const float* points [[buffer(3)]],
    device const float* motion [[buffer(4)]],
    device const float* normals [[buffer(5)]],
    device const float* mass [[buffer(6)]],
    device float* gradient [[buffer(7)]],
    constant uint& n_vertices [[buffer(8)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n_vertices) return;
    auto load = [&](device const float* array) {
        return float3(array[3 * i], array[3 * i + 1], array[3 * i + 2]);
    };
    float3 p = load(x), norm = load(normals);
    constexpr float dt = 1.f / 300.f;
    float3 g = mass[i] * (p - load(inertial)) / (dt * dt);
    g.y += 9.81f * mass[i];
    float penetration = max(0.005f - force_dot(p - load(points), norm), 0.f);
    float force = 2000.f * (penetration / 0.005f) * penetration;
    if (force > 0) {
        float3 slip = friction_gradient(p - load(prev) - load(motion), norm, 0.7f * force);
        g += (-force * norm + slip);
    }
    gradient[3 * i] = g.x;
    gradient[3 * i + 1] = g.y;
    gradient[3 * i + 2] = g.z;
}

struct ContactPairsParams {
    uint n_vt;
    uint n_ee;
};

kernel void active_contact_terms(
    device const float* x [[buffer(0)]],
    device const float* prev [[buffer(1)]],
    device const int* faces [[buffer(2)]],
    device const int* edges [[buffer(3)]],
    device const int* vt_a [[buffer(4)]],
    device const int* vt_b [[buffer(5)]],
    device const int* ee_a [[buffer(6)]],
    device const int* ee_b [[buffer(7)]],
    device atomic_int* head [[buffer(8)]],
    device atomic_int* links [[buffer(9)]],
    device atomic_int* term [[buffer(10)]],
    constant ContactPairsParams& p [[buffer(11)]],
    uint row [[thread_position_in_grid]]
) {
    uint total = p.n_vt + p.n_ee;
    if (row >= total) return;
    int4 ids;
    bool vt = row < p.n_vt;
    if (vt) {
        int f = vt_b[row];
        ids = int4(vt_a[row], faces[3 * f], faces[3 * f + 1], faces[3 * f + 2]);
    } else {
        int k = int(row - p.n_vt);
        int e = ee_a[k], f = ee_b[k];
        ids = int4(edges[2 * e], edges[2 * e + 1], edges[2 * f], edges[2 * f + 1]);
    }
    auto at = [&](int idx) { return float3(x[3 * idx], x[3 * idx + 1], x[3 * idx + 2]); };
    float3 a = at(ids.x), b = at(ids.y), c = at(ids.z), d = at(ids.w);
    float3 alo = vt ? a : min(a, b);
    float3 ahi = vt ? a : max(a, b);
    float3 blo = vt ? min(b, min(c, d)) : min(c, d);
    float3 bhi = vt ? max(b, max(c, d)) : max(c, d);
    if (!contact_boxes_overlap(alo, ahi, blo, bhi, 0.002f)) return;
    float3 separation;
    float4 weights;
    if (vt) {
        float3 bary;
        separation = a - nearest_face(a, b, c, d, bary);
        weights = float4(1.f, -bary.x, -bary.y, -bary.z);
    } else {
        float2 st = edge_coordinates(a, b, c, d);
        separation = (a + st.x * (b - a)) - (c + st.y * (d - c));
        weights = float4(1.f - st.x, st.x, st.y - 1.f, -st.y);
    }
    float distance = precise::sqrt(force_dot(separation, separation));
    if (!(distance > 0 && distance < 0.002f)) return;
    float penetration = 0.002f - distance;
    float force = 1000.f * (penetration / 0.002f) * penetration;
    float3 normal = separation / distance;
    float3 relative = float3(0);
    for (int i = 0; i < 4; ++i) {
        int v = ids[i];
        relative += weights[i] * (at(v) - float3(prev[3 * v], prev[3 * v + 1], prev[3 * v + 2]));
    }
    float3 gradient = -force * normal + friction_gradient(relative, normal, 0.8f * force);
    for (int i = 0; i < 3; ++i) {
        atomic_store_explicit(&term[7 * row + i], as_type<int>(gradient[i]), memory_order_relaxed);
    }
    for (int i = 0; i < 4; ++i) {
        int node = 4 * int(row) + i;
        atomic_store_explicit(&term[7 * row + 3 + i], as_type<int>(weights[i]), memory_order_relaxed);
        int old = atomic_exchange_explicit(&head[ids[i]], node + 1, memory_order_relaxed);
        atomic_store_explicit(&links[node], old, memory_order_relaxed);
    }
}

kernel void accumulate_contacts(
    device const float* base [[buffer(0)]],
    device const int* head [[buffer(1)]],
    device const int* links [[buffer(2)]],
    device const int* term [[buffer(3)]],
    device float* gradient [[buffer(4)]],
    constant uint& n_vertices [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n_vertices) return;
    float3 total(base[3 * i], base[3 * i + 1], base[3 * i + 2]);
    auto accumulate = [&](int n) {
        int row = n / 4, corner = n % 4;
        float3 f(
            as_type<float>(term[7 * row]),
            as_type<float>(term[7 * row + 1]),
            as_type<float>(term[7 * row + 2])
        );
        total += as_type<float>(term[7 * row + 3 + corner]) * f;
    };
    int ordered[16], count = 0, next = head[i];
    while (next && count < 16) {
        int n = next - 1, j = count;
        while (j > 0 && ordered[j - 1] > n) {
            ordered[j] = ordered[j - 1];
            --j;
        }
        ordered[j] = n;
        ++count;
        next = links[n];
    }
    if (!next) {
        for (int j = 0; j < count; ++j) accumulate(ordered[j]);
    } else {
        int last = -1;
        while (true) {
            int smallest = 0x7fffffff;
            for (int p = head[i]; p; p = links[p - 1]) {
                if (p - 1 > last) smallest = min(smallest, p - 1);
            }
            if (smallest == 0x7fffffff) break;
            accumulate(smallest);
            last = smallest;
        }
    }
    gradient[3 * i] = total.x;
    gradient[3 * i + 1] = total.y;
    gradient[3 * i + 2] = total.z;
}

// Helper for verifying force culling guard scaling with world coordinate magnitude.
kernel void test_contact_boxes_overlap(
    device const float* translation [[buffer(0)]],
    device uchar* keep [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= count) return;
    float3 a(translation[i], 0.f, 0.f);
    float3 b = a + float3(0.f, 0.0022f, 0.f);
    keep[i] = contact_boxes_overlap(a, a, b, b, 0.002f) ? 1 : 0;
}
