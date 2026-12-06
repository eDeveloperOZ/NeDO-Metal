"""Cull DAT pairs on Metal, preserving the CPU solver's accepted displacements."""

from pathlib import Path

import mlx.core as mx
import numpy as np
import warp as wp

from . import truncate
from .separators import ee_division_plane, vt_division_plane


def _kernel(name, inputs, source):
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["out"],
        header=Path(__file__).with_name("dat_metal.metal").read_text(),
        source=source,
    )


_bounds = _kernel(
    "nedo_dat_boxes",
    ["x", "y", "faces", "edges"],
    """
    int row = thread_position_in_grid.x;
    int nv = x_shape[0], nf = faces_shape[0];
    if (row >= nv + nf + edges_shape[0]) return;
    int count = row < nv ? 1 : (row < nv + nf ? 3 : 2);
    float3 lo = INFINITY, hi = -INFINITY;
    float motion2 = 0;
    for (int k=0; k<count; ++k) {
        int i = count == 1 ? row : (count == 3 ? faces[3*(row-nv)+k]
                                                 : edges[2*(row-nv-nf)+k]);
        float3 p = DAT_VEC(x,i);
        float3 d = DAT_VEC(y,i) - p;
        lo = min(lo,p); hi = max(hi,p);
        motion2 = max(motion2,dot(d,d));
    }
    float scale = max(1.f, dat_max(max(abs(lo),abs(hi))));
    float eps = max(1.e-6f,4.7683716e-7f*scale);
    float pad = (sqrt(motion2) + 24.f*eps + 0.01f*dat_max(hi-lo)) / .94f + 1.e-5f*scale;
    for (int k=0; k<3; ++k) {
        out[6*row+k] = lo[k]-pad; out[6*row+3+k] = hi[k]+pad;
    }
""",
)

_overlap = _kernel(
    "nedo_dat_box_overlap",
    ["boxes", "v", "f", "ea", "eb"],
    """
    int i = thread_position_in_grid.x;
    int nvt = v_shape[0];
    if (i >= nvt + ea_shape[0]) return;
    int a,b;
    if (i<nvt) { a=v[i]; b=NV+f[i]; }
    else { a=NV+NF+ea[i-nvt]; b=NV+NF+eb[i-nvt]; }
    float3 alo=DAT_VEC(boxes,2*a), ahi=DAT_VEC(boxes,2*a+1);
    float3 blo=DAT_VEC(boxes,2*b), bhi=DAT_VEC(boxes,2*b+1);
    float3 ext=max(max(abs(alo),abs(ahi)), max(abs(blo),abs(bhi)));
    float gap=dat_max(max(alo-bhi,blo-ahi));
    float slack=1.e-5f*max(1.f,dat_max(ext));
    // Classify only well away from the decision boundary. Warp recomputes
    // its own unrounded test on ambiguous pairs before making a displacement.
    out[i] = gap > slack ? 0 : (gap < -slack ? 1 : 2);
""",
)


@wp.kernel(enable_backward=False)
def _initialize(
    current: wp.array[wp.vec3],
    proposed: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    fractions: wp.array[float],
    refresh: wp.array[int],
):
    i = wp.tid()
    displacement[i] = proposed[i] - current[i]
    fractions[i] = 1.0
    if i == 0:
        refresh[0] = 0


@wp.kernel(enable_backward=False)
def _narrow(
    x: wp.array[wp.vec3],
    dx: wp.array[wp.vec3],
    faces: wp.array2d[int],
    edges: wp.array2d[int],
    v: wp.array[int],
    f: wp.array[int],
    ea: wp.array[int],
    eb: wp.array[int],
    selected: wp.array[int],
    flags: wp.array[wp.uint8],
    gamma: float,
    fractions: wp.array[float],
):
    row = selected[wp.tid()]
    vt = row < v.shape[0]
    ids = wp.vec4i()
    if vt:
        face = f[row]
        ids = wp.vec4i(v[row], faces[face, 0], faces[face, 1], faces[face, 2])
    else:
        j = row - v.shape[0]
        first = ea[j]
        second = eb[j]
        ids = wp.vec4i(
            edges[first, 0], edges[first, 1], edges[second, 0], edges[second, 1]
        )
    p0, p1, p2, p3 = x[ids[0]], x[ids[1]], x[ids[2]], x[ids[3]]
    d0, d1, d2, d3 = dx[ids[0]], dx[ids[1]], dx[ids[2]], dx[ids[3]]
    if flags[row] == wp.uint8(2):
        if vt:
            lo, hi = truncate._expand_box(p0, p0, wp.length(d0))
            blo, bhi = truncate._expand_box(
                wp.min(p1, wp.min(p2, p3)),
                wp.max(p1, wp.max(p2, p3)),
                wp.sqrt(
                    wp.max(wp.length_sq(d1), wp.max(wp.length_sq(d2), wp.length_sq(d3)))
                ),
            )
            if truncate._aabbs_separated(lo, hi, blo, bhi):
                return
        else:
            lo, hi = truncate._expand_box(
                wp.min(p0, p1),
                wp.max(p0, p1),
                wp.sqrt(wp.max(wp.length_sq(d0), wp.length_sq(d1))),
            )
            blo, bhi = truncate._expand_box(
                wp.min(p2, p3),
                wp.max(p2, p3),
                wp.sqrt(wp.max(wp.length_sq(d2), wp.length_sq(d3))),
            )
            if truncate._aabbs_separated(lo, hi, blo, bhi):
                return
    if vt:
        valid, n, plane, eps = vt_division_plane(p0, d0, p1, d1, p2, d2, p3, d3)
        if valid:
            truncate._clip_vertex(ids[0], p0, d0, n, plane, gamma, eps, fractions)
            truncate._clip_vertex(ids[1], p1, d1, -n, plane, gamma, eps, fractions)
            truncate._clip_vertex(ids[2], p2, d2, -n, plane, gamma, eps, fractions)
            truncate._clip_vertex(ids[3], p3, d3, -n, plane, gamma, eps, fractions)
    else:
        valid, n, plane, eps = ee_division_plane(p0, d0, p1, d1, p2, d2, p3, d3)
        if valid:
            truncate._clip_vertex(ids[0], p0, d0, n, plane, gamma, eps, fractions)
            truncate._clip_vertex(ids[1], p1, d1, n, plane, gamma, eps, fractions)
            truncate._clip_vertex(ids[2], p2, d2, -n, plane, gamma, eps, fractions)
            truncate._clip_vertex(ids[3], p3, d3, -n, plane, gamma, eps, fractions)


def fractions(solver, current, proposed, gamma):
    """Prepare the proposed displacement and compute its DAT clipping fractions."""
    wp.launch(
        _initialize,
        solver.n,
        inputs=[current, proposed, solver.disp, solver.fractions, solver.refresh],
        device="cpu",
    )
    nv, nf, ne = solver.n, len(solver.faces), len(solver.edges)
    vt, ee = solver.vt, solver.ee
    nvt, nee = len(vt.left), len(ee.left)
    if nvt + nee == 0:
        return
    boxes = _bounds(
        inputs=[
            mx.array(current.numpy()),
            mx.array(proposed.numpy()),
            vt.search.ids,
            ee.search.ids,
        ],
        grid=(nv + nf + ne, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(nv + nf + ne, 6)],
        output_dtypes=[mx.float32],
    )[0]
    flags = _overlap(
        inputs=[boxes, vt.left, vt.right, ee.left, ee.right],
        template=[("NV", nv), ("NF", nf)],
        grid=(nvt + nee, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(nvt + nee,)],
        output_dtypes=[mx.uint8],
    )[0]
    status = np.asarray(flags)
    rows = np.flatnonzero(status).astype(np.int32)
    if not len(rows):
        return
    row_ids = wp.array(rows, dtype=int, device="cpu", copy=False)
    status = wp.array(status, dtype=wp.uint8, device="cpu", copy=False)
    solver.local_min.fill(1)

    def clip(part):
        first = len(rows) * part // solver.parts
        stop = len(rows) * (part + 1) // solver.parts
        if stop > first:
            wp.launch(
                _narrow,
                stop - first,
                inputs=[
                    current,
                    solver.disp,
                    solver.faces,
                    solver.edges,
                    vt.a,
                    vt.b,
                    ee.a,
                    ee.b,
                    row_ids[first:stop],
                    status,
                    gamma,
                    solver.fraction_rows[part],
                ],
                device="cpu",
            )

    solver.each(clip, range(solver.parts))
    np.min(solver.local_min, axis=0, out=solver.fractions.numpy())
