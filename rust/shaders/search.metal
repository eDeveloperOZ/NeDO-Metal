// SPDX-License-Identifier: Apache-2.0
// Standalone Metal Morton BVH refit and stackless right-first VT/EE contact pair search.
// Ported from search.metal and metal_search.py with packed 3-float (12-byte stride) positions.

#include <metal_stdlib>
using namespace metal;

inline float sq(float3 u) { return dot(u, u); }

inline float seg_sq(float3 p, float3 a, float3 b) {
    float3 d = b - a;
    float t = clamp(dot(p - a, d) / max(sq(d), 1.e-30f), 0.f, 1.f);
    return sq(p - a - t * d);
}

inline float tri_sq(float3 p, float3 a, float3 b, float3 c) {
    float3 u = b - a, v = c - a, n = cross(u, v), r = p - a;
    float d = sq(n);
    if (d > 0.f) {
        float s = dot(cross(r, v), n) / d;
        float t = dot(cross(u, r), n) / d;
        if (s >= 0.f && t >= 0.f && s + t <= 1.f) return sq(r - s * u - t * v);
    }
    return min(seg_sq(p, a, b), min(seg_sq(p, b, c), seg_sq(p, c, a)));
}

inline float diff_prod(float a, float b, float c, float d) {
    float cd = c * d;
    return fma(a, b, -cd) + fma(-c, d, cd);
}

inline float edge_sq(float3 p, float3 q, float3 c, float3 d) {
    float3 u = q - p, v = d - c, r = p - c;
    float a = sq(u), e = sq(v), b = dot(u, v), f = dot(v, r), g = dot(u, r);
    float det = diff_prod(a, e, b, b);
    float s = det > 0.f ? clamp(diff_prod(b, f, g, e) / det, 0.f, 1.f) : 0.f;
    float t = (b * s + f) / max(e, 1.e-30f);
    if (t < 0.f) s = clamp(-g / max(a, 1.e-30f), 0.f, 1.f);
    if (t > 1.f) s = clamp((b - g) / max(a, 1.e-30f), 0.f, 1.f);
    t = clamp(t, 0.f, 1.f);
    if (e <= 1.e-5f) s = clamp(-g / max(a, 1.e-30f), 0.f, 1.f);
    if (a <= 1.e-5f) {
        s = 0.f;
        t = clamp(f / max(e, 1.e-30f), 0.f, 1.f);
    }
    if (e <= 1.e-5f) t = 0.f;
    return sq(r + s * u - t * v);
}

inline float3 at3(device const float* v, int i) {
    return float3(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
}

inline void store3(device float* v, int i, float3 p) {
    v[3 * i] = p.x;
    v[3 * i + 1] = p.y;
    v[3 * i + 2] = p.z;
}

struct BvhLeafParams {
    uint n_prims;
    uint leaves;
    uint k_arity; // 3 for triangles, 2 for edges
};

// Populate leaf level of the binary heap BVH at indices [leaves .. 2*leaves).
kernel void bvh_leaf_bounds(
    device const float* x [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device const int* order [[buffer(2)]],
    device float* lo [[buffer(3)]],
    device float* hi [[buffer(4)]],
    constant BvhLeafParams& p [[buffer(5)]],
    uint leaf [[thread_position_in_grid]]
) {
    if (leaf >= p.leaves) return;
    int node = int(p.leaves + leaf);
    if (leaf >= p.n_prims) {
        store3(lo, node, float3(INFINITY));
        store3(hi, node, float3(-INFINITY));
        return;
    }
    int prim = order[leaf];
    float3 bmin = float3(INFINITY);
    float3 bmax = float3(-INFINITY);
    for (uint c = 0; c < p.k_arity; ++c) {
        float3 pt = at3(x, ids[prim * int(p.k_arity) + int(c)]);
        bmin = min(bmin, pt);
        bmax = max(bmax, pt);
    }
    store3(lo, node, bmin);
    store3(hi, node, bmax);
}

// Bottom-up reduction for one internal level of the binary heap BVH: nodes [level_start .. 2*level_start).
kernel void bvh_reduce_level(
    device float* lo [[buffer(0)]],
    device float* hi [[buffer(1)]],
    constant uint& level_start [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= level_start) return;
    int node = int(level_start + idx);
    int left = 2 * node;
    int right = 2 * node + 1;
    store3(lo, node, min(at3(lo, left), at3(lo, right)));
    store3(hi, node, max(at3(hi, left), at3(hi, right)));
}

struct PairQueryParams {
    uint n_queries;
    uint n_prims;
    uint leaves;
    uint cap;
    uint k_arity; // 3 for VT, 2 for EE
    uint vt;      // 1 for VT, 0 for EE
    float radius;
};

// Stackless right-first traversal emitting non-incident VT or EE pairs in reverse Morton order.
kernel void bvh_pairs_query(
    device const float* x [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device const int* order [[buffer(2)]],
    device const int* queries [[buffer(3)]],
    device const float* lo [[buffer(4)]],
    device const float* hi [[buffer(5)]],
    device int* counts [[buffer(6)]],
    device int* hits [[buffer(7)]],
    constant PairQueryParams& qp [[buffer(8)]],
    uint lane_id [[thread_position_in_grid]]
) {
    if (lane_id >= qp.n_queries) return;
    int n_q = int(qp.n_queries);
    int i = queries[lane_id];
    bool is_vt = qp.vt != 0u;
    int a = is_vt ? i : ids[2 * i];
    int b = is_vt ? i : ids[2 * i + 1];
    float3 p = at3(x, a);
    float3 q = at3(x, b);
    float3 low = min(p, q) - qp.radius;
    float3 high = max(p, q) + qp.radius;
    float r2 = qp.radius * qp.radius;

    int next = 1;
    int count = 0;
    int leaves = int(qp.leaves);
    int n_prims = int(qp.n_prims);
    int k_arity = int(qp.k_arity);
    int cap = int(qp.cap);

    while (next != 0) {
        int node = next;
        next = (node >> ctz(uint(node))) - 1;
        if (any(at3(lo, node) > high) || any(at3(hi, node) < low)) continue;
        if (node < leaves) {
            next = 2 * node + 1;
            continue;
        }
        int leaf = node - leaves;
        if (leaf >= n_prims) continue;
        int j = order[leaf];
        if (!is_vt && j <= i) continue;
        int c = ids[j * k_arity];
        int d = ids[j * k_arity + 1];
        if (a == c || a == d || b == c || b == d) continue;
        float dist;
        if (is_vt) {
            int e = ids[j * k_arity + 2];
            if (a == e) continue;
            dist = tri_sq(p, at3(x, c), at3(x, d), at3(x, e));
        } else {
            dist = edge_sq(p, q, at3(x, c), at3(x, d));
        }
        if (dist < r2) {
            if (count < cap) {
                hits[count * n_q + i] = j;
            }
            ++count;
        }
    }
    counts[i] = count;
}

kernel void pack_pairs(
    device const int* counts [[buffer(0)]],
    device const int* offset [[buffer(1)]],
    device const int* hits [[buffer(2)]],
    device int* left [[buffer(3)]],
    device int* right [[buffer(4)]],
    constant uint& n_queries [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n_queries) return;
    int cnt = counts[i];
    int base = offset[i] - cnt;
    int n_q = int(n_queries);
    for (int k = 0; k < cnt; ++k) {
        int row = base + k;
        left[row] = int(i);
        right[row] = hits[k * n_q + int(i)];
    }
}
