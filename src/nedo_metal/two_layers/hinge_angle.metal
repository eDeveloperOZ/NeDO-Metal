// Independent Metal evaluation of the mathematical atan2f approximation documented
// by Eric Postpischil (July 2007) in Apple Libm, Source/Intel/atan2f.s:
// https://github.com/apple-oss-distributions/Libm/blob/17a5f9daa3f5679f7536b26f133b40cc078753c3/Source/Intel/atan2f.s
// Metal lacks native FP64. Store a high and a low float and carry the discarded
// bits through each polynomial factor so rounding tracks the CPU's hinge angles.
// Operands are the signed sine and cosine of valid, normalized mesh hinges.
#pragma clang fp contract(off)
inline float2 renorm(float a, float b) {
    float sum = a + b;
    return float2(sum, b - (sum - a));
}
inline float2 add_pair(float2 a, float2 b) {
    float s = a.x + b.x, v = s - a.x;
    float e = ((a.x - (s - v)) + (b.x - v)) + (a.y + b.y);
    return renorm(s, e);
}
inline float2 mul_pair(float2 a, float2 b) {
    float p = a.x * b.x;
    float e = fma(a.x, b.x, -p) + (a.x * b.y + a.y * b.x);
    return renorm(p, e);
}
inline float2 angle_factor(float2 t, float2 a, float2 b) {
    return add_pair(mul_pair(add_pair(t, a), t), b);
}
inline float hinge_angle(float y, float x) {
    float u = abs(x), v = abs(y);
    if (v == 0.f)
        return signbit(x) ? copysign(0x1.921fb4p+1f, y) : y;
    if (v == u) {
        return copysign(x < 0 ? 0x1.2d97c8p+1f : 0x1.921fb6p-1f, y);
    }
    bool swap = v > u;
    float a = swap ? -x : y, b = swap ? y : x;
    float q = a / b;
    if (!swap && x > 0 && abs(q) < 0x1p-50f)
        return q;
    float2 r = renorm(q, fma(-q, b, a) / b);
    if (!swap && x < 0 && abs(q) <= 0x1p-22f)
        return copysign(0x1.921fb4p+1f, y);
    float2 t = mul_pair(r, r);
    float2 p0 = angle_factor(t, float2(0x1.260938p+1f, -0x1.bf123ap-24f),
                             float2(0x1.38f4cp+1f, 0x1.c2d8fp-25f));
    float2 p1 = angle_factor(t, float2(-0x1.792d5cp+1f, 0x1.d07e88p-28f),
                             float2(0x1.5e4316p+2f, 0x1.1af856p-23f));
    float2 p2 = angle_factor(t, float2(0x1.53db4ap-6f, -0x1.180c26p-32f),
                             float2(0x1.e4fa48p+1f, -0x1.a35bfp-25f));
    float2 p3 = angle_factor(t, float2(-0x1.3e3702p+2f, 0x1.731b2ap-23f),
                             float2(0x1.ae0fbp+2f, 0x1.1e5b8p-23f));
    float2 poly = mul_pair(mul_pair(mul_pair(p0, p1), r),
                           mul_pair(mul_pair(p2, p3), float2(0x1.80bc1p-9f, -0x1.dcdfc4p-37f)));
    float2 base = swap ? float2(0x1.921fb6p+0f, -0x1.777a5cp-25f)
                       : (x < 0 ? float2(0x1.921fb6p+1f, -0x1.777a5cp-24f) : float2(0));
    if (signbit(y))
        base = -base;
    float2 result = add_pair(poly, base);
    // Within this guard band the low float may place a half-ULP tie on the
    // other side of the CPU result. Re-evaluate only those lanes in binary64.
    float high = abs(result.x), low = abs(result.y);
    int dir = signbit(result.x) == signbit(result.y) ? 1 : -1;
    float half_ulp = .5f * abs(as_type<float>(uint(int(as_type<uint>(high)) + dir)) - high);
    if (high > 0x1p-50f && abs(low - half_ulp) < half_ulp * 0x1p-14f)
        return precision_boundary_angle(a, b, swap, x, y);
    return result.x;
}
