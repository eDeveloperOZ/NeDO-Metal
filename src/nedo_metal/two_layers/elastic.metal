// SPDX-License-Identifier: Apache-2.0
// FP32 derivatives adapted from the released NeDO stretch and hinge energies.
#pragma clang fp contract(off)
int row = thread_position_in_grid.x;
if (row >= max(faces_shape[0], hinges_shape[0])) return;
auto read_position = [&](int i) { return float3(x[3*i], x[3*i+1], x[3*i+2]); };
auto store = [&](int corner, float3 value) {
    int i = 3 * (7*row + corner);
    terms[i] = value.x;
    terms[i+1] = value.y;
    terms[i+2] = value.z;
};
if (row < faces_shape[0]) {
    float3 p = read_position(faces[3*row]);
    float3 a = read_position(faces[3*row+1]) - p;
    float3 b = read_position(faces[3*row+2]) - p;
    float dm00 = dm[4*row], dm01 = dm[4*row+1];
    float dm10 = dm[4*row+2], dm11 = dm[4*row+3];
    float3 f0 = a*dm00 + b*dm10, f1 = a*dm01 + b*dm11;
    float3 normal = elastic_cross(f0, f1);
    float det = elastic_dot(normal, normal);
    float ratio = precise::sqrt(max(det, 1.e-20f));
    float deriv = det < 1.e-20f ? -2.75e11f : (40.f * (ratio-1.f) - 15.f) / (2.f*ratio);
    float3 p0 = area[row] * (15.f*f0 + 2.f*deriv*elastic_cross(f1, normal));
    float3 p1 = area[row] * (15.f*f1 + 2.f*deriv*elastic_cross(normal, f0));
    float3 g1 = p0*dm00 + p1*dm01, g2 = p0*dm10 + p1*dm11;
    store(0, -g1-g2);
    store(1, g1);
    store(2, g2);
}
if (row < hinges_shape[0]) {
    float3 x0 = read_position(hinges[4*row]), x1 = read_position(hinges[4*row+1]);
    float3 x2 = read_position(hinges[4*row+2]), x3 = read_position(hinges[4*row+3]);
    HingeGeometry h = hinge_geometry(x0, x1, x2, x3);
    if (!h.valid) {
        for (int i=3; i<7; ++i) store(i, float3(0));
    } else {
#ifdef NEDO_DEVICE_ANGLE
        float angle = hinge_angle(h.sine, h.cosine);
#else
        float angle = angles[row];
#endif
        float scale = weights[row]*angle/(h.cosine*h.cosine + h.sine*h.sine);
        float dc = -h.sine*scale, ds = h.cosine*scale;
        auto normal_derivative = [](float3 n, float len, float3 g) {
            return (g - n*elastic_dot(n,g))/len;
        };
        float3 g1 = normal_derivative(h.n1, h.al, dc*h.n2 + ds*elastic_cross(h.n2,h.tangent));
        float3 g2 = normal_derivative(h.n2, h.bl, dc*h.n1 + ds*elastic_cross(h.tangent,h.n1));
        float3 ge = normal_derivative(h.tangent, h.el, ds*h.axis);
        float3 ga = elastic_cross(h.b,g1), gb = elastic_cross(g1,h.a), gc = elastic_cross(h.d,g2), gd = elastic_cross(g2,h.c);
        store(3, -ga-gb);
        store(4, -gc-gd);
        store(5, ga+gd-ge);
        store(6, gb+gc+ge);
    }
}
