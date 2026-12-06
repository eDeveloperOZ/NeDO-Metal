"""Conservative Metal culling before the CPU's exact contact kernels."""

from pathlib import Path

import mlx.core as mx

_header = Path(__file__).with_name("cull.metal").read_text()
_contact = mx.fast.metal_kernel(
    name="nedo_cull_contact",
    input_names=["x", "indices", "first", "second", "radius"],
    output_names=["keep"],
    header=_header,
    source="""
    uint i = thread_position_in_grid.x;
    if (i >= first_shape[0]) return;
    int p = first[i], q = second[i];
    device const packed_float3* pos = (device const packed_float3*)x;
    float3 a, b, c, d, axis;
    if (VT) {
        a = pos[p];
        b = pos[indices[3*q]]; c = pos[indices[3*q+1]]; d = pos[indices[3*q+2]];
        axis = cross(c-b, d-b);
    } else {
        a = pos[indices[2*p]]; b = pos[indices[2*p+1]];
        c = pos[indices[2*q]]; d = pos[indices[2*q+1]];
        axis = cross(b-a, d-c);
    }
    float3 alo = VT ? a : min(a,b), ahi = VT ? a : max(a,b);
    float3 blo = min(c,d), bhi = max(c,d);
    if (VT) { blo = min(blo,b); bhi = max(bhi,b); }
    float mag = max(1.f, max(max3(max(abs(alo),abs(ahi))), max3(max(abs(blo),abs(bhi)))));
    float band = radius[0] + 4.e-5f*mag;
    float3 gap = max(max(alo-bhi,blo-ahi),float3(0));
    keep[i] = dot(gap,gap) <= band*band && !separated(axis,a,b,c,d,VT,band);
    """,
)


def contact_mask(x, pairs, radius):
    if not len(pairs.left):
        return mx.zeros((0,), dtype=mx.bool_)
    return _contact(
        inputs=[x, pairs.search.ids, pairs.left, pairs.right, radius],
        template=[("VT", pairs.search.vt)],
        grid=(len(pairs.left), 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(len(pairs.left),)],
        output_dtypes=[mx.bool_],
    )[0]
