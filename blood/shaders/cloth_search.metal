// Standalone Metal compute shaders for Cloth Morton BVH bounds refit,
// right-first stackless VT/EE pair search, inclusive prefix sum, and pair packing.
// Adapted from src/nedo_metal/two_layers/search.metal and metal_search.py.
// Packed 3-float vertex arrays (12-byte stride).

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
        float s = dot(cross(r, v), n) / d, t = dot(cross(u, r), n) / d;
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
    if (a <= 1.e-5f) { s = 0.f; t = clamp(f / max(e, 1.e-30f), 0.f, 1.f); }
    if (e <= 1.e-5f) t = 0.f;
    return sq(r + s * u - t * v);
}
inline float3 at3(device const float* v, int i) {
    return float3(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
}

struct LeafBoundsParams {
    int num_prims;
    int leaves;
    int k_verts; // 3 for triangles, 2 for edges
};

// Populate heap leaf slots [leaves .. 2*leaves - 1] in 1-indexed binary heap.
kernel void nedo_bvh_init_leaves(
    device const float* x [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device const int* order [[buffer(2)]],
    device float* lo [[buffer(3)]],
    device float* hi [[buffer(4)]],
    constant LeafBoundsParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    int leaf = int(tid);
    if (leaf >= p.leaves) return;
    int node = p.leaves + leaf;
    if (leaf >= p.num_prims) {
        lo[3 * node]     = INFINITY;
        lo[3 * node + 1] = INFINITY;
        lo[3 * node + 2] = INFINITY;
        hi[3 * node]     = -INFINITY;
        hi[3 * node + 1] = -INFINITY;
        hi[3 * node + 2] = -INFINITY;
        return;
    }
    int prim = order[leaf];
    float3 bmin = at3(x, ids[prim * p.k_verts]);
    float3 bmax = bmin;
    for (int k = 1; k < p.k_verts; ++k) {
        float3 v = at3(x, ids[prim * p.k_verts + k]);
        bmin = min(bmin, v);
        bmax = max(bmax, v);
    }
    lo[3 * node]     = bmin.x;
    lo[3 * node + 1] = bmin.y;
    lo[3 * node + 2] = bmin.z;
    hi[3 * node]     = bmax.x;
    hi[3 * node + 1] = bmax.y;
    hi[3 * node + 2] = bmax.z;
}

struct ReduceLevelParams {
    int level_start; // 1, 2, 4, ..., leaves/2
};

// Reduce one level of the 1-indexed binary heap: node in [level_start .. 2*level_start - 1].
kernel void nedo_bvh_reduce_level(
    device float* lo [[buffer(0)]],
    device float* hi [[buffer(1)]],
    constant ReduceLevelParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    int idx = int(tid);
    if (idx >= p.level_start) return;
    int node = p.level_start + idx;
    int l = 2 * node;
    int r = l + 1;
    float3 bmin = min(at3(lo, l), at3(lo, r));
    float3 bmax = max(at3(hi, l), at3(hi, r));
    lo[3 * node]     = bmin.x;
    lo[3 * node + 1] = bmin.y;
    lo[3 * node + 2] = bmin.z;
    hi[3 * node]     = bmax.x;
    hi[3 * node + 1] = bmax.y;
    hi[3 * node + 2] = bmax.z;
}

struct PairSearchParams {
    int n_queries;
    int num_prims;
    int is_vt;
    int k_verts;
    int leaves;
    int cap;
    float radius;
};

// Exact right-first stackless traversal emitting pairs in reverse Morton order per query.
kernel void nedo_bvh_pairs(
    device const float* x [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device const int* order [[buffer(2)]],
    device const int* queries [[buffer(3)]],
    device const float* lo [[buffer(4)]],
    device const float* hi [[buffer(5)]],
    device int* counts [[buffer(6)]],
    device int* hits [[buffer(7)]],
    constant PairSearchParams& cfg [[buffer(8)]],
    uint lane_u [[thread_position_in_grid]]
) {
    int lane_id = int(lane_u);
    if (lane_id >= cfg.n_queries) return;
    int i = queries[lane_id];
    int a = cfg.is_vt ? i : ids[2 * i];
    int b = cfg.is_vt ? i : ids[2 * i + 1];
    float3 p = at3(x, a), q = at3(x, b);
    float3 low = min(p, q) - cfg.radius, high = max(p, q) + cfg.radius;
    float rad2 = cfg.radius * cfg.radius;
    int next = 1, count = 0;
    while (next != 0) {
        int node = next;
        next = (node >> ctz(uint(node))) - 1;
        if (any(at3(lo, node) > high) || any(at3(hi, node) < low)) continue;
        if (node < cfg.leaves) {
            next = 2 * node + 1;
            continue;
        }
        int leaf = node - cfg.leaves;
        if (leaf >= cfg.num_prims) continue;
        int j = order[leaf];
        if (!cfg.is_vt && j <= i) continue;
        int c = ids[j * cfg.k_verts], d = ids[j * cfg.k_verts + 1];
        if (a == c || a == d || b == c || b == d) continue;
        float dist;
        if (cfg.is_vt) {
            int e = ids[j * cfg.k_verts + 2];
            if (a == e) continue;
            dist = tri_sq(p, at3(x, c), at3(x, d), at3(x, e));
        } else {
            dist = edge_sq(p, q, at3(x, c), at3(x, d));
        }
        if (dist < rad2) {
            if (count < cfg.cap) hits[count * cfg.n_queries + i] = j;
            ++count;
        }
    }
    counts[i] = count;
}

struct ScanParams {
    uint n;
    uint num_blocks;
};

// Block-level inclusive prefix sum (tg_size = 256) + block max.
kernel void nedo_scan_blocks(
    device const int* counts [[buffer(0)]],
    device int* offsets [[buffer(1)]],
    device int* block_totals [[buffer(2)]],
    device int* block_maxs [[buffer(3)]],
    constant ScanParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    threadgroup int s_sum[256];
    threadgroup int s_max[256];
    uint idx = tg_id * 256u + tid;
    int val = idx < p.n ? counts[idx] : 0;
    s_sum[tid] = val;
    s_max[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Hillis-Steele inclusive scan inside 256-thread block
    for (uint step = 1u; step < 256u; step <<= 1u) {
        int add = tid >= step ? s_sum[tid - step] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_sum[tid] += add;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Tree max inside 256-thread block
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) s_max[tid] = max(s_max[tid], s_max[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (idx < p.n) {
        offsets[idx] = s_sum[tid];
    }
    if (tid == 255u) {
        block_totals[tg_id] = s_sum[255];
        block_maxs[tg_id] = s_max[0];
    }
}

// Single-threadgroup exclusive scan of block_totals (up to 65536 blocks = 16M elements)
// and computes summary[0] = total_pairs, summary[1] = max_count.
kernel void nedo_scan_block_totals(
    device int* block_totals [[buffer(0)]],
    device const int* block_maxs [[buffer(1)]],
    device int* summary [[buffer(2)]],
    constant ScanParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid != 0u) return;
    int running = 0;
    int mx = 0;
    for (uint b = 0u; b < p.num_blocks; ++b) {
        int t = block_totals[b];
        block_totals[b] = running;
        running += t;
        mx = max(mx, block_maxs[b]);
    }
    summary[0] = running;
    summary[1] = mx;
}

// Add scanned block prefix to each block's local inclusive offsets.
kernel void nedo_scan_add_blocks(
    device int* offsets [[buffer(0)]],
    device const int* block_offsets [[buffer(1)]],
    constant ScanParams& p [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]]
) {
    uint idx = tg_id * 256u + tid;
    if (idx < p.n) {
        offsets[idx] += block_offsets[tg_id];
    }
}

struct PackParams {
    int n_queries;
};

// Exact port of `nedo_pack_pairs` from metal_search.py.
kernel void nedo_pack_pairs(
    device const int* counts [[buffer(0)]],
    device const int* offset [[buffer(1)]],
    device const int* hits [[buffer(2)]],
    device int* left [[buffer(3)]],
    device int* right [[buffer(4)]],
    constant PackParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    int i = int(tid);
    if (i < p.n_queries) {
        int c = counts[i];
        int base = offset[i] - c;
        for (int k = 0; k < c; ++k) {
            int row = base + k;
            left[row] = i;
            right[row] = hits[k * p.n_queries + i];
        }
    }
}
