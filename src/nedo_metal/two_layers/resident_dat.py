"""Divide and Truncate using FP32 Metal buffers for the entire projection."""

from pathlib import Path

import mlx.core as mx

_HEADER = Path(__file__).with_name("resident_dat.metal").read_text()

_boxes = mx.fast.metal_kernel(
    name="nedo_resident_dat_boxes",
    input_names=["x", "y", "faces", "edges"],
    output_names=["boxes"],
    header=_HEADER,
    source="""
    int row=thread_position_in_grid.x;
    int nv=x_shape[0], nf=faces_shape[0];
    if (row>=nv+nf+edges_shape[0]) return;
    int n=row<nv ? 1 : (row<nv+nf ? 3 : 2);
    float3 lo=INFINITY,hi=-INFINITY;
    float motion=0.f;
    for (int k=0;k<n;++k) {
        int id=n==1 ? row : (n==3 ? faces[3*(row-nv)+k] : edges[2*(row-nv-nf)+k]);
        float3 p=RD3(x,id);
        lo=min(lo,p); hi=max(hi,p);
        motion=max(motion,rnorm2(RD3(y,id)-p));
    }
    float scale=max(1.f,rmax(max(abs(lo),abs(hi))));
    float pad=(precise::sqrt(motion)+24.f*reps(scale)+0.01f*rmax(hi-lo))*(1.f/.94f)+1.e-5f*scale;
    for(int k=0;k<3;++k) { boxes[6*row+k]=lo[k]-pad; boxes[6*row+3+k]=hi[k]+pad; }
    """,
)
_clip = mx.fast.metal_kernel(
    name="nedo_resident_dat_clip",
    input_names=[
        "x",
        "y",
        "faces",
        "edges",
        "boxes",
        "vertices",
        "triangles",
        "edge_a",
        "edge_b",
        "gamma",
    ],
    output_names=["minimum"],
    header=_HEADER,
    atomic_outputs=True,
    source="""
    int row=thread_position_in_grid.x, nvt=vertices_shape[0],nv=x_shape[0], nf=faces_shape[0];
    if (row>=nvt+edge_a_shape[0]) return;
    int split=row<nvt ? 1 : 2;
    int a,b,box_a,box_b;
    if (split==1) {
        a=vertices[row]; b=triangles[row]; box_a=a; box_b=nv+b;
    } else {
        a=edge_a[row-nvt]; b=edge_b[row-nvt]; box_a=nv+nf+a; box_b=nv+nf+b;
    }
    if (any(RD3(boxes,2*box_a+1)<RD3(boxes,2*box_b)) ||
        any(RD3(boxes,2*box_b+1)<RD3(boxes,2*box_a))) return;
    int4 ids;
    if(split==1) ids=int4(a,faces[3*b],faces[3*b+1],faces[3*b+2]);
    else ids=int4(edges[2*a],edges[2*a+1],edges[2*b],edges[2*b+1]);
    float3 p[4], dp[4];
    float magnitude=1.f, max_motion=0.f;
    for(int i=0;i<4;++i) {
        p[i]=RD3(x,ids[i]); dp[i]=RD3(y,ids[i])-p[i];
        magnitude=max(magnitude,rmax(abs(p[i])));
        max_motion=max(max_motion,rnorm2(dp[i]));
    }
    if(max_motion==0.f) return;
    float eps=reps(magnitude);
    RPlane sep=split_plane(p,split,eps);
    if(sep.gap<=0.f) return;
    float ratio=0.5f;
    if (sep.gap>=2.f*eps) {
        float pos=0.f,neg=0.f;
        for(int i=0;i<4;++i) {
            float approaching=rdot(sep.normal,dp[i]);
            if(i<split) pos=max(pos,-approaching);
            else neg=max(neg,approaching);
        }
        if (pos+neg>0.f) ratio=neg/(pos+neg);
        float lo=max(.05f,eps/sep.gap);
        ratio=clamp(ratio,lo,1.f-lo);
    }
    float3 plane=sep.support+(ratio*sep.gap)*sep.normal;
    for(int i=0;i<4;++i) {
        float t=clip_fraction(p[i],dp[i],i<split?sep.normal:-sep.normal,plane,eps,gamma[0]);
        // Positive IEEE-754 values have the same order as their unsigned bit patterns.
        if (t<1.f) atomic_fetch_min_explicit(minimum+ids[i],as_type<uint>(max(0.f,t)),memory_order_relaxed);
    }
    """,
)
_apply = mx.fast.metal_kernel(
    name="nedo_resident_dat_apply",
    input_names=["x", "y", "ref", "fraction", "radius", "refresh_radius"],
    output_names=["positions", "refresh"],
    header=_HEADER,
    source="""
    int i=thread_position_in_grid.x;
    if(i>=x_shape[0]) return;
    float3 p=RD3(x,i), reference=RD3(ref,i);
    float3 d=(RD3(y,i)-p)*fraction[i], offset=p-reference;
    float a=rnorm2(d), b=2.f*rdot(offset,d), c=rnorm2(offset)-radius[0]*radius[0];
    float budget=1.f;
    if(rlength(offset+d)>radius[0] && a>0.f) {
        float disc=precise::sqrt(max(b*b-4.f*a*c,0.f));
        float root=b>=0.f ? -2.f*c/max(b+disc,1.e-30f) : (-b+disc)/max(2.f*a,1.e-30f);
        budget=clamp(root,0.f,1.f);
    }
    float3 next=p+d*budget;
    for(int k=0;k<3;++k) positions[3*i+k]=next[k];
    refresh[i]=budget<1.f || rlength(next-reference)>=refresh_radius[0];
    """,
)


def fractions(current, proposed, faces, edges, vt, ee, gamma=0.85):
    """Return each vertex's most restrictive pairwise displacement fraction."""
    pair_count = len(vt[0]) + len(ee[0])
    if not pair_count:
        return mx.ones((len(current),), dtype=mx.float32)
    size = len(current) + len(faces) + len(edges)
    boxes = _boxes(
        inputs=[current, proposed, faces, edges],
        grid=(size, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(size, 6)],
        output_dtypes=[mx.float32],
    )[0]
    minimum = _clip(
        inputs=[
            current,
            proposed,
            faces,
            edges,
            boxes,
            *vt,
            *ee,
            mx.array([gamma], mx.float32),
        ],
        grid=(pair_count, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(len(current),)],
        output_dtypes=[mx.uint32],
        init_value=0x3F800000,
    )[0]
    return minimum.view(mx.float32)


def project(
    current,
    proposed,
    reference,
    faces,
    edges,
    vt,
    ee,
    radius=0.85 * 0.007 / 2,
    gamma=0.85,
):
    """Return the accepted positions and a device scalar signaling a pair refresh."""
    fraction = fractions(current, proposed, faces, edges, vt, ee, gamma)
    result, refresh = _apply(
        inputs=[
            current,
            proposed,
            reference,
            fraction,
            mx.array([radius], mx.float32),
            mx.array([radius * (1 - 1.0e-6)], mx.float32),
        ],
        grid=(len(current), 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[current.shape, (len(current),)],
        output_dtypes=[mx.float32, mx.bool_],
    )
    return result, mx.any(refresh)
