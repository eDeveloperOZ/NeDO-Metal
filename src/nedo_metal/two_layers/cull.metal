inline float max3(float3 x) { return max(x.x, max(x.y, x.z)); }
// A separating axis gives a lower bound on the distance. Any nonzero axis
// is valid, including a poorly conditioned face normal or edge cross product.
inline bool separated(float3 axis, float3 a, float3 b, float3 c, float3 d, bool vt,
                      float radius) {
    // Translate before projecting. Avoid cancellation when the outfit moves.
    float qb = dot(axis, b - a);
    float qc = dot(axis, c - a);
    float qd = dot(axis, d - a);
    float amin = vt ? 0.0f : min(0.0f, qb);
    float amax = vt ? 0.0f : max(0.0f, qb);
    float bmin = min(qc, qd);
    float bmax = max(qc, qd);
    if (vt) {
        bmin = min(qb, bmin);
        bmax = max(qb, bmax);
    }
    float gap = max(bmin - amax, amin - bmax);
    return gap > 0.0f && gap * gap > radius * radius * dot(axis, axis);
}
