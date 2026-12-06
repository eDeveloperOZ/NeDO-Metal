"""Refit a balanced Morton BVH and enumerate VT/EE contact candidates on Metal."""

from pathlib import Path

import mlx.core as mx
import numpy as np

_QUERY = mx.fast.metal_kernel(
    name="nedo_bvh_pairs",
    input_names=["x", "ids", "order", "queries", "lo", "hi", "radius"],
    output_names=["counts", "hits"],
    header=Path(__file__).with_name("search.metal").read_text(),
    source="""
    int lane_id=thread_position_in_grid.x;
    if(lane_id>=N) return;
    int i=queries[lane_id];
    int a=VT?i:ids[2*i], b=VT?i:ids[2*i+1];
    float3 p=at3(x,a), q=at3(x,b);
    float3 low=min(p,q)-radius[0], high=max(p,q)+radius[0];
    int next = 1, count = 0;
    while (next != 0) {
        int node = next;
        // Heap indices end in 0 for left children and 1 for right children.
        // After this subtree, climb past completed left children and visit
        // the left sibling of the first right ancestor. At the root this is 0.
        next = (node >> ctz(uint(node))) - 1;
        if(any(at3(lo,node)>high) || any(at3(hi,node)<low)) continue;
        if (node < LEAVES) {
            next = 2 * node + 1;
            continue;
        }
        int leaf=node-LEAVES;
        if(leaf>=order_shape[0]) continue;
        int j=order[leaf];
        if(!VT && j<=i) continue;
        int c=ids[j*K], d=ids[j*K+1];
        if(a==c || a==d || b==c || b==d) continue;
        float dist;
        if(VT) {
            int e=ids[j*K+2]; if(a==e) continue;
            dist=tri_sq(p,at3(x,c),at3(x,d),at3(x,e));
        } else dist=edge_sq(p,q,at3(x,c),at3(x,d));
        if(dist<radius[0]*radius[0]) {
            if(count<CAP) hits[count*N+i]=j;
            ++count;
        }
    }
    counts[i]=count;
    """,
)
_PACK = mx.fast.metal_kernel(
    name="nedo_pack_pairs",
    input_names=["counts", "offset", "hits"],
    output_names=["left", "right"],
    source="""
    int i=thread_position_in_grid.x;
    if(i<counts_shape[0]) for(int k=0;k<counts[i];++k) {
        int row=offset[i]-counts[i]+k;
        left[row]=i; right[row]=hits[k*counts_shape[0]+i];
    }
    """,
)


def morton_order(points):
    low = points.min(axis=0)
    q = ((points - low) / np.maximum(points.max(axis=0) - low, 1.0e-7) * 1023).astype(
        np.uint32
    )

    def spread(v):
        v = (v | v << 16) & 0x030000FF
        v = (v | v << 8) & 0x0300F00F
        v = (v | v << 4) & 0x030C30C3
        return (v | v << 2) & 0x09249249

    return np.argsort(
        spread(q[:, 0]) | spread(q[:, 1]) << 1 | spread(q[:, 2]) << 2
    ).astype(np.int32)


class MetalPairs:
    def __init__(self, ids, initial, vt):
        self.vt = vt
        self.n = len(initial) if vt else len(ids)
        self.ids = mx.array(ids)
        self.leaves = 1 << (len(ids) - 1).bit_length()
        self.cap = 32
        order = morton_order(initial[ids].mean(axis=1))
        self.order = mx.array(order)
        # Neighboring lanes traverse similar BVH branches. Results still use the
        # original query index and descending Morton traversal within each row.
        self.queries = mx.array(morton_order(initial)) if vt else self.order
        ordered = mx.array(ids[order])
        padding = self.leaves - len(ids)

        @mx.compile
        def bounds(x):
            prim = x[ordered]
            low = mx.concatenate(
                [prim.min(axis=1), mx.full((padding, 3), float("inf"))]
            )
            high = mx.concatenate(
                [prim.max(axis=1), mx.full((padding, 3), -float("inf"))]
            )
            lows, highs = [low], [high]
            while len(low) > 1:
                low = mx.minimum(low[::2], low[1::2])
                high = mx.maximum(high[::2], high[1::2])
                lows.append(low)
                highs.append(high)
            return mx.concatenate([low, *reversed(lows)]), mx.concatenate(
                [high, *reversed(highs)]
            )

        self.bounds = bounds

    def pairs(self, x, radius):
        return tuple(np.asarray(v) for v in self.device_pairs(x, radius))

    def device_pairs(self, x, radius):
        lo, hi = self.bounds(x)
        while True:
            counts, hits = _QUERY(
                inputs=[
                    x,
                    self.ids,
                    self.order,
                    self.queries,
                    lo,
                    hi,
                    mx.array([radius]),
                ],
                template=[
                    ("N", self.n),
                    ("VT", self.vt),
                    ("K", self.ids.shape[1]),
                    ("LEAVES", self.leaves),
                    ("CAP", self.cap),
                ],
                grid=(self.n, 1, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(self.n,), (self.cap, self.n)],
                output_dtypes=[mx.int32, mx.int32],
            )
            offset = mx.cumsum(counts)
            maximum, total = counts.max(), offset[-1]
            mx.eval(maximum, total)
            if maximum.item() <= self.cap:
                break
            self.cap = 1 << (int(maximum.item()) - 1).bit_length()
        size = total.item()
        if not size:
            return mx.zeros((0,), mx.int32), mx.zeros((0,), mx.int32)
        packed = _PACK(
            inputs=[counts, offset, hits],
            grid=(self.n, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(size,), (size,)],
            output_dtypes=[mx.int32, mx.int32],
        )
        mx.eval(*packed)
        return packed
