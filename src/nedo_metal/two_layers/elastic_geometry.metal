// SPDX-License-Identifier: Apache-2.0
// Preserve the Warp reference's FP32 multiply/add order in the macOS CPU backend.
#pragma clang fp contract(off)
inline float elastic_dot(float3 a, float3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}
inline float3 elastic_cross(float3 a, float3 b) {
    return float3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}

struct HingeGeometry {
    float3 a, b, c, d, n1, n2, tangent, axis;
    float al, bl, el, cosine, sine;
    bool valid;
};

inline HingeGeometry hinge_geometry(float3 x0, float3 x1, float3 x2, float3 x3) {
    HingeGeometry h;
    h.a = x2-x0; h.b = x3-x0; h.c = x3-x1; h.d = x2-x1;
    float3 first = elastic_cross(h.a,h.b), second = elastic_cross(h.c,h.d), edge = x3-x2;
    h.al = precise::sqrt(elastic_dot(first,first));
    h.bl = precise::sqrt(elastic_dot(second,second));
    h.el = precise::sqrt(elastic_dot(edge,edge));
    h.valid = min(h.al, min(h.bl, h.el)) >= 1.e-6f;
    h.sine = 0.f; h.cosine = 1.f;
    if (h.valid) {
        h.n1 = first/h.al; h.n2 = second/h.bl; h.tangent = edge/h.el;
        h.axis = elastic_cross(h.n1,h.n2);
        h.cosine = elastic_dot(h.n1,h.n2);
        h.sine = elastic_dot(h.tangent,h.axis);
    }
    return h;
}
