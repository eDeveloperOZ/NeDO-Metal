// SPDX-License-Identifier: Apache-2.0
// Standalone Metal shaders for device-resident NeDO elastic, body-contact, and
// cloth VT/EE contact gradients.
// Adapted from src/nedo_metal/two_layers/{elastic_geometry,hinge_precision,
// hinge_angle,elastic,gpu_forces}.metal and {elastic_metal,gpu_forces}.py.
// Packed 3-float position storage (12-byte stride).

#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

// --- Elastic geometry & binary64-guarded Darwin-exact atan2f ---

inline float elastic_dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline float3 elastic_cross(float3 a, float3 b) {
    return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

struct HingeGeometry {
    float3 a, b, c, d, n1, n2, tangent, axis;
    float al, bl, el, cosine, sine;
    bool valid;
};

inline HingeGeometry hinge_geometry(float3 x0, float3 x1, float3 x2, float3 x3) {
    HingeGeometry h;
    h.a = x2 - x0; h.b = x3 - x0; h.c = x3 - x1; h.d = x2 - x1;
    float3 first = elastic_cross(h.a, h.b), second = elastic_cross(h.c, h.d), edge = x3 - x2;
    h.al = precise::sqrt(elastic_dot(first, first));
    h.bl = precise::sqrt(elastic_dot(second, second));
    h.el = precise::sqrt(elastic_dot(edge, edge));
    h.valid = min(h.al, min(h.bl, h.el)) >= 1.e-6f;
    h.sine = 0.f; h.cosine = 1.f;
    if (h.valid) {
        h.n1 = first / h.al; h.n2 = second / h.bl; h.tangent = edge / h.el;
        h.axis = elastic_cross(h.n1, h.n2);
        h.cosine = elastic_dot(h.n1, h.n2);
        h.sine = elastic_dot(h.tangent, h.axis);
    }
    return h;
}

struct HingeDouble {
    ulong mantissa;
    int exponent;
    bool negative;
};
struct HingeBits {
    ulong hi, lo;
};
struct HingeAccum {
    HingeBits bits;
    int exponent;
    bool negative;
};

inline HingeBits shift_left(HingeBits a, uint n) {
    if (!n) return a;
    if (n >= 64) return {a.lo << (n - 64), 0};
    return {(a.hi << n) | (a.lo >> (64 - n)), a.lo << n};
}
inline HingeBits shift_right_sticky(HingeBits a, uint n) {
    if (!n) return a;
    if (n >= 128) return {0, (a.hi | a.lo) != 0};
    if (n == 64) return {0, a.hi | ulong(a.lo != 0)};
    if (n > 64) return {0, (a.hi >> (n - 64)) | ulong((a.hi << (128 - n)) != 0 || a.lo != 0)};
    return {a.hi >> n, (a.lo >> n) | (a.hi << (64 - n)) | ulong((a.lo << (64 - n)) != 0)};
}
inline HingeBits full_product(ulong x, ulong y) {
    ulong a = uint(x), b = x >> 32, c = uint(y), d = y >> 32;
    ulong low = a * c, left = a * d, right = b * c;
    ulong middle = (low >> 32) + uint(left) + uint(right);
    return {b * d + (left >> 32) + (right >> 32) + (middle >> 32), (middle << 32) | uint(low)};
}
inline HingeAccum expand_double(HingeDouble x) {
    return {{x.mantissa << 5, 0}, x.exponent, x.negative};
}
inline HingeAccum exact_product(HingeDouble a, HingeDouble b) {
    HingeBits bits = full_product(a.mantissa, b.mantissa);
    int carry = (bits.hi >> 41) != 0;
    return {shift_left(bits, 17 - carry), a.exponent + b.exponent + carry,
            a.negative != b.negative};
}
inline HingeDouble to_double_precision(HingeAccum x) {
    if (!(x.bits.hi | x.bits.lo)) return {0, 0, false};
    int shift = x.bits.hi ? int(clz(x.bits.hi)) - 6 : 58 + int(clz(x.bits.lo));
    HingeBits bits = shift >= 0 ? shift_left(x.bits, shift) : shift_right_sticky(x.bits, -shift);
    int exponent = x.exponent - shift;
    ulong m = bits.hi >> 5, rem = bits.hi & 31;
    m += rem > 16 || (rem == 16 && (bits.lo != 0 || (m & 1) != 0));
    if (m >> 53) {
        m >>= 1;
        ++exponent;
    }
    return {m, exponent, x.negative};
}
inline HingeDouble precise_sum(HingeAccum x, HingeAccum y) {
    if (!(x.bits.hi | x.bits.lo)) return to_double_precision(y);
    if (!(y.bits.hi | y.bits.lo)) return to_double_precision(x);
    bool swap = x.exponent < y.exponent ||
                (x.exponent == y.exponent &&
                 (x.bits.hi < y.bits.hi || (x.bits.hi == y.bits.hi && x.bits.lo < y.bits.lo)));
    if (swap) {
        HingeAccum temp = x;
        x = y;
        y = temp;
    }
    HingeBits b = shift_right_sticky(y.bits, x.exponent - y.exponent), a = x.bits;
    HingeBits result;
    if (x.negative == y.negative) {
        result.lo = a.lo + b.lo;
        result.hi = a.hi + b.hi + (result.lo < a.lo);
    } else {
        result.lo = a.lo - b.lo;
        result.hi = a.hi - b.hi - (a.lo < b.lo);
    }
    return to_double_precision({result, x.exponent, x.negative});
}
inline HingeDouble precise_multiply(HingeDouble x, HingeDouble y) {
    return to_double_precision(exact_product(x, y));
}
inline HingeDouble precise_factor(HingeDouble t, HingeDouble a, HingeDouble b) {
    HingeDouble sum = precise_sum(expand_double(t), expand_double(a));
    return precise_sum(exact_product(sum, t), expand_double(b));
}
inline HingeDouble precise_ratio(float a, float b) {
    uint x = as_type<uint>(abs(a)), y = as_type<uint>(abs(b));
    ulong xm = (x & 0x7fffff) | 0x800000, ym = (y & 0x7fffff) | 0x800000;
    int exponent = int(x >> 23) - int(y >> 23);
    if (xm < ym) {
        xm <<= 1;
        --exponent;
    }
    ulong num = xm << 26;
    ulong m = (num / ym) << 26;
    num = (num % ym) << 26;
    m += num / ym;
    ulong rem = num % ym;
    m += (rem * 2 > ym || (rem * 2 == ym && (m & 1) != 0));
    if (m >> 53) {
        m >>= 1;
        ++exponent;
    }
    return {m, exponent, signbit(a) != signbit(b)};
}
inline float float_from_double(HingeDouble x) {
    ulong m = x.mantissa >> 29, rem = x.mantissa & 0x1ffffffful;
    m += rem > 0x10000000ul || (rem == 0x10000000ul && (m & 1) != 0);
    if (m >> 24) {
        m >>= 1;
        ++x.exponent;
    }
    return as_type<float>((uint(x.negative) << 31) | (uint(x.exponent + 127) << 23) |
                          (uint(m) & 0x7fffff));
}
inline float precision_boundary_angle(float a, float b, bool swap, float x, float y) {
    HingeDouble r = precise_ratio(a, b), t = precise_multiply(r, r);
    HingeDouble p0 = precise_factor(t, {0x12609372076e2cul, 1, false}, {0x138f4c070b63c1ul, 1, false});
    HingeDouble p1 = precise_factor(t, {0x1792d5bf17c0bcul, 1, true}, {0x15e43168d7c2b6ul, 2, false});
    HingeDouble p2 = precise_factor(t, {0x153db49b9fcf6bul, -6, false}, {0x1e4fa479729042ul, 1, false});
    HingeDouble p3 = precise_factor(t, {0x13e370146726b3ul, 2, true}, {0x1ae0fb08f2dc00ul, 2, false});
    HingeDouble left = precise_multiply(precise_multiply(p0, p2), {0x180bc0fe23203dul, -9, false});
    HingeDouble right = precise_multiply(precise_multiply(p1, p3), r);
    HingeDouble poly = precise_multiply(left, right);
    if (swap || x < 0) {
        HingeDouble base = swap ? HingeDouble{0x1921fb54442d18ul, 0, false}
                                : HingeDouble{0x1921fb54442d18ul, 1, false};
        base.negative = signbit(y);
        poly = precise_sum(expand_double(poly), expand_double(base));
    }
    return float_from_double(poly);
}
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
    if (v == 0.f) return signbit(x) ? copysign(0x1.921fb4p+1f, y) : y;
    if (v == u) return copysign(x < 0 ? 0x1.2d97c8p+1f : 0x1.921fb6p-1f, y);
    bool swap = v > u;
    float a = swap ? -x : y, b = swap ? y : x;
    float q = a / b;
    if (!swap && x > 0 && abs(q) < 0x1p-50f) return q;
    float2 r = renorm(q, fma(-q, b, a) / b);
    if (!swap && x < 0 && abs(q) <= 0x1p-22f) return copysign(0x1.921fb4p+1f, y);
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
    if (signbit(y)) base = -base;
    float2 result = add_pair(poly, base);
    float high = abs(result.x), low = abs(result.y);
    int dir = signbit(result.x) == signbit(result.y) ? 1 : -1;
    float half_ulp = .5f * abs(as_type<float>(uint(int(as_type<uint>(high)) + dir)) - high);
    if (high > 0x1p-50f && abs(low - half_ulp) < half_ulp * 0x1p-14f)
        return precision_boundary_angle(a, b, swap, x, y);
    return result.x;
}

// --- Contact force math helpers ---

inline float force_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline bool contact_boxes_overlap(float3 alo, float3 ahi, float3 blo, float3 bhi, float radius) {
    float3 bounds = max(max(abs(alo), abs(ahi)), max(abs(blo), abs(bhi)));
    float magnitude = max(1.f, max(bounds.x, max(bounds.y, bounds.z)));
    float epsilon = max(1.e-6f, 4.76837158203125e-7f * magnitude);
    float cutoff = radius + 40.f * epsilon;
    float3 gap = max(max(alo - bhi, blo - ahi), float3(0));
    return force_dot(gap, gap) <= cutoff * cutoff;
}
inline float3 force_cross(float3 a, float3 b) {
    return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
inline float3 friction_gradient(float3 relative, float3 normal, float magnitude) {
    float3 tangent = relative - force_dot(relative, normal) * normal;
    float length = precise::sqrt(force_dot(tangent, tangent));
    if (length <= 0) return float3(0);
    constexpr float epsilon = 1.f / 30000.f;
    float ratio = min(length / epsilon, 1.f);
    float derivative = length < epsilon ? magnitude * ratio * (2.f - ratio) : magnitude;
    float3 gradient = derivative * (tangent / length);
    return gradient - force_dot(gradient, normal) * normal;
}
inline float3 nearest_face(float3 p, float3 a, float3 b, float3 c, thread float3& weights) {
    float3 ab = b - a, ac = c - a, n = force_cross(ab, ac);
    float denom = force_dot(n, n);
    if (denom > 0) {
        float v = force_dot(force_cross(p - a, ac), n) / denom,
              w = force_dot(force_cross(ab, p - a), n) / denom;
        weights = float3(1.f - v - w, v, w);
        if (min(weights.x, min(weights.y, weights.z)) >= 0)
            return a + v * ab + w * ac;
    }
    float3 tri[3] = {a, b, c}, closest = a;
    weights = float3(1, 0, 0);
    float best = force_dot(p - a, p - a);
    for (int i = 0; i < 3; ++i) {
        int j = (i + 1) % 3;
        float3 edge = tri[j] - tri[i];
        float len2 = force_dot(edge, edge);
        if (len2 > 0) {
            float t = clamp(force_dot(p - tri[i], edge) / len2, 0.f, 1.f);
            float3 point = tri[i] + t * edge;
            float distance = force_dot(p - point, p - point);
            if (distance < best) {
                best = distance;
                closest = point;
                weights = float3(0);
                weights[i] = 1.f - t;
                weights[j] = t;
            }
        }
    }
    return closest;
}
inline float product_difference(float a, float b, float c, float d) {
    float cd = c * d;
    return fma(a, b, -cd) + fma(-c, d, cd);
}
inline float2 edge_coordinates(float3 p, float3 q, float3 c, float3 d) {
    float3 u = q - p, v = d - c, r = p - c;
    float a = force_dot(u, u), e = force_dot(v, v), f = force_dot(v, r), g = force_dot(u, r);
    float s = 0, t = 0;
    if (a <= 1.e-5f) {
        if (e > 1.e-5f) t = clamp(f / e, 0.f, 1.f);
    } else if (e <= 1.e-5f) {
        s = clamp(-g / a, 0.f, 1.f);
    } else {
        float b = force_dot(u, v);
        float denom = product_difference(a, e, b, b);
        if (denom > 0) s = clamp(product_difference(b, f, g, e) / denom, 0.f, 1.f);
        t = (b * s + f) / e;
        if (t < 0) {
            t = 0;
            s = clamp(-g / a, 0.f, 1.f);
        } else if (t > 1) {
            t = 1;
            s = clamp((b - g) / a, 0.f, 1.f);
        }
    }
    return float2(s, t);
}

// --- Kernels ---

struct VertexBodyParams {
    int num_verts;
};

kernel void nedo_vertex_body_gradient(
    device const float* x [[buffer(0)]],
    device const float* inertial [[buffer(1)]],
    device const float* prev [[buffer(2)]],
    device const float* points [[buffer(3)]],
    device const float* motion [[buffer(4)]],
    device const float* normals [[buffer(5)]],
    device const float* mass [[buffer(6)]],
    device float* gradient [[buffer(7)]],
    constant VertexBodyParams& cfg [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    int i = int(tid);
    if (i >= cfg.num_verts) return;
    auto load = [&](device const float* arr) { return float3(arr[3 * i], arr[3 * i + 1], arr[3 * i + 2]); };
    float3 p = load(x), norm = load(normals);
    constexpr float dt = 1.f / 300.f;
    float3 g = mass[i] * (p - load(inertial)) / (dt * dt);
    g.y += 9.81f * mass[i];
    float penetration = max(0.005f - force_dot(p - load(points), norm), 0.f);
    float force = 2000.f * (penetration / 0.005f) * penetration;
    if (force > 0) {
        float3 slip = friction_gradient(p - load(prev) - load(motion), norm, 0.7f * force);
        g += (-force * norm + slip);
    }
    gradient[3 * i] = g.x;
    gradient[3 * i + 1] = g.y;
    gradient[3 * i + 2] = g.z;
}

// Contact-free hanging-cloth base inertia + gravity gradient
kernel void nedo_hanging_vertex_gradient(
    device const float* x [[buffer(0)]],
    device const float* inertial [[buffer(1)]],
    device const float* mass [[buffer(2)]],
    device float* gradient [[buffer(3)]],
    constant VertexBodyParams& cfg [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    int i = int(tid);
    if (i >= cfg.num_verts) return;
    constexpr float dt = 1.f / 300.f;
    float m = mass[i];
    float3 p(x[3 * i], x[3 * i + 1], x[3 * i + 2]);
    float3 in_p(inertial[3 * i], inertial[3 * i + 1], inertial[3 * i + 2]);
    float3 g = m * (p - in_p) / (dt * dt);
    g.y += 9.81f * m;
    gradient[3 * i] = g.x;
    gradient[3 * i + 1] = g.y;
    gradient[3 * i + 2] = g.z;
}

struct ElasticParams {
    int num_faces;
    int num_hinges;
    float mu;
    float bulk;
    float slope;
};

kernel void nedo_device_elastic_gradient(
    device const float* x [[buffer(0)]],
    device const int* faces [[buffer(1)]],
    device const int* hinges [[buffer(2)]],
    device const float* dm [[buffer(3)]],
    device const float* area [[buffer(4)]],
    device const float* weights [[buffer(5)]],
    device float* terms [[buffer(6)]],
    constant ElasticParams& cfg [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    int row = int(tid);
    if (row >= max(cfg.num_faces, cfg.num_hinges)) return;
    auto read_pos = [&](int i) { return float3(x[3 * i], x[3 * i + 1], x[3 * i + 2]); };
    auto store = [&](int corner, float3 value) {
        int idx = 3 * (7 * row + corner);
        terms[idx] = value.x;
        terms[idx + 1] = value.y;
        terms[idx + 2] = value.z;
    };
    if (row < cfg.num_faces) {
        float3 p = read_pos(faces[3 * row]);
        float3 a = read_pos(faces[3 * row + 1]) - p;
        float3 b = read_pos(faces[3 * row + 2]) - p;
        float dm00 = dm[4 * row], dm01 = dm[4 * row + 1];
        float dm10 = dm[4 * row + 2], dm11 = dm[4 * row + 3];
        float3 f0 = a * dm00 + b * dm10, f1 = a * dm01 + b * dm11;
        float3 normal = elastic_cross(f0, f1);
        float det = elastic_dot(normal, normal);
        float ratio = precise::sqrt(max(det, 1.e-20f));
        float deriv = det < 1.e-20f ? cfg.slope : (cfg.bulk * (ratio - 1.f) - cfg.mu) / (2.f * ratio);
        float3 p0 = area[row] * (cfg.mu * f0 + 2.f * deriv * elastic_cross(f1, normal));
        float3 p1 = area[row] * (cfg.mu * f1 + 2.f * deriv * elastic_cross(normal, f0));
        float3 g1 = p0 * dm00 + p1 * dm01, g2 = p0 * dm10 + p1 * dm11;
        store(0, -g1 - g2);
        store(1, g1);
        store(2, g2);
    }
    if (row < cfg.num_hinges) {
        float3 x0 = read_pos(hinges[4 * row]), x1 = read_pos(hinges[4 * row + 1]);
        float3 x2 = read_pos(hinges[4 * row + 2]), x3 = read_pos(hinges[4 * row + 3]);
        HingeGeometry h = hinge_geometry(x0, x1, x2, x3);
        if (!h.valid) {
            for (int i = 3; i < 7; ++i) store(i, float3(0));
        } else {
            float angle = hinge_angle(h.sine, h.cosine);
            float scale = weights[row] * angle / (h.cosine * h.cosine + h.sine * h.sine);
            float dc = -h.sine * scale, ds = h.cosine * scale;
            auto normal_deriv = [](float3 n, float len, float3 g) {
                return (g - n * elastic_dot(n, g)) / len;
            };
            float3 g1 = normal_deriv(h.n1, h.al, dc * h.n2 + ds * elastic_cross(h.n2, h.tangent));
            float3 g2 = normal_deriv(h.n2, h.bl, dc * h.n1 + ds * elastic_cross(h.tangent, h.n1));
            float3 ge = normal_deriv(h.tangent, h.el, ds * h.axis);
            float3 ga = elastic_cross(h.b, g1), gb = elastic_cross(g1, h.a);
            float3 gc = elastic_cross(h.d, g2), gd = elastic_cross(g2, h.c);
            store(3, -ga - gb);
            store(4, -gc - gd);
            store(5, ga + gd - ge);
            store(6, gb + gc + ge);
        }
    }
}

kernel void nedo_gather_elastic_gradient(
    device const float* base [[buffer(0)]],
    device const float* terms [[buffer(1)]],
    device const int* offsets [[buffer(2)]],
    device const int* corners [[buffer(3)]],
    device float* gradient [[buffer(4)]],
    constant VertexBodyParams& cfg [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    int v_id = int(tid);
    if (v_id >= cfg.num_verts) return;
    float3 sum(base[3 * v_id], base[3 * v_id + 1], base[3 * v_id + 2]);
    for (int k = offsets[v_id]; k < offsets[v_id + 1]; ++k) {
        int index = 3 * corners[k];
        sum += float3(terms[index], terms[index + 1], terms[index + 2]);
    }
    gradient[3 * v_id] = sum.x;
    gradient[3 * v_id + 1] = sum.y;
    gradient[3 * v_id + 2] = sum.z;
}

struct ContactPairsParams {
    int n_vt;
    int n_ee;
};

kernel void nedo_active_contact_terms(
    device const float* x [[buffer(0)]],
    device const float* prev [[buffer(1)]],
    device const int* faces [[buffer(2)]],
    device const int* edges [[buffer(3)]],
    device const int* vt_a [[buffer(4)]],
    device const int* vt_b [[buffer(5)]],
    device const int* ee_a [[buffer(6)]],
    device const int* ee_b [[buffer(7)]],
    device atomic_int* head [[buffer(8)]],
    device atomic_int* links [[buffer(9)]],
    device atomic_int* term [[buffer(10)]],
    constant ContactPairsParams& cfg [[buffer(11)]],
    uint tid [[thread_position_in_grid]]
) {
    int row = int(tid);
    if (row >= cfg.n_vt + cfg.n_ee) return;
    int4 ids;
    bool vt = row < cfg.n_vt;
    if (vt) {
        int f = vt_b[row];
        ids = int4(vt_a[row], faces[3 * f], faces[3 * f + 1], faces[3 * f + 2]);
    } else {
        int k = row - cfg.n_vt, e = ee_a[k], f = ee_b[k];
        ids = int4(edges[2 * e], edges[2 * e + 1], edges[2 * f], edges[2 * f + 1]);
    }
    auto at = [&](int i) { return float3(x[3 * i], x[3 * i + 1], x[3 * i + 2]); };
    float3 a = at(ids.x), b = at(ids.y), c = at(ids.z), d = at(ids.w);
    float3 alo = vt ? a : min(a, b), ahi = vt ? a : max(a, b);
    float3 blo = vt ? min(b, min(c, d)) : min(c, d), bhi = vt ? max(b, max(c, d)) : max(c, d);
    if (!contact_boxes_overlap(alo, ahi, blo, bhi, 0.002f)) return;
    float3 separation;
    float4 weights;
    if (vt) {
        float3 bary;
        separation = a - nearest_face(a, b, c, d, bary);
        weights = float4(1, -bary.x, -bary.y, -bary.z);
    } else {
        float2 st = edge_coordinates(a, b, c, d);
        separation = (a + st.x * (b - a)) - (c + st.y * (d - c));
        weights = float4(1 - st.x, st.x, st.y - 1, -st.y);
    }
    float distance = precise::sqrt(force_dot(separation, separation));
    if (!(distance > 0 && distance < 0.002f)) return;
    float penetration = 0.002f - distance;
    float force = 1000.f * (penetration / 0.002f) * penetration;
    float3 normal = separation / distance, relative = 0;
    for (int i = 0; i < 4; ++i) {
        int v = ids[i];
        relative += weights[i] * (at(v) - float3(prev[3 * v], prev[3 * v + 1], prev[3 * v + 2]));
    }
    float3 gradient = -force * normal + friction_gradient(relative, normal, 0.8f * force);
    for (int i = 0; i < 3; ++i)
        atomic_store_explicit(&term[7 * row + i], as_type<int>(gradient[i]), memory_order_relaxed);
    for (int i = 0; i < 4; ++i) {
        int node = 4 * row + i;
        atomic_store_explicit(&term[7 * row + 3 + i], as_type<int>(weights[i]), memory_order_relaxed);
        int old = atomic_exchange_explicit(&head[ids[i]], node + 1, memory_order_relaxed);
        atomic_store_explicit(&links[node], old, memory_order_relaxed);
    }
}

kernel void nedo_accumulate_contacts(
    device const float* base [[buffer(0)]],
    device const int* head [[buffer(1)]],
    device const int* links [[buffer(2)]],
    device const int* term [[buffer(3)]],
    device float* gradient [[buffer(4)]],
    constant VertexBodyParams& cfg [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    int i = int(tid);
    if (i >= cfg.num_verts) return;
    float3 total(base[3 * i], base[3 * i + 1], base[3 * i + 2]);
    auto accumulate = [&](int n) {
        int row = n / 4, corner = n % 4;
        float3 f(as_type<float>(term[7 * row]), as_type<float>(term[7 * row + 1]),
                 as_type<float>(term[7 * row + 2]));
        total += as_type<float>(term[7 * row + 3 + corner]) * f;
    };
    int ordered[16], count = 0, next = head[i];
    while (next && count < 16) {
        int n = next - 1, j = count;
        while (j > 0 && ordered[j - 1] > n) { ordered[j] = ordered[j - 1]; --j; }
        ordered[j] = n;
        ++count;
        next = links[n];
    }
    if (!next) {
        for (int j = 0; j < count; ++j) accumulate(ordered[j]);
    } else {
        int last = -1;
        while (true) {
            int smallest = 0x7fffffff;
            for (int p = head[i]; p; p = links[p - 1])
                if (p - 1 > last) smallest = min(smallest, p - 1);
            if (smallest == 0x7fffffff) break;
            accumulate(smallest);
            last = smallest;
        }
    }
    gradient[3 * i] = total.x;
    gradient[3 * i + 1] = total.y;
    gradient[3 * i + 2] = total.z;
}

// Test helper kernel for verifying hinge_angle directly against reference
struct CountParams {
    uint n;
};
kernel void nedo_test_hinge_angle(
    device const float* operands [[buffer(0)]],
    device float* angles [[buffer(1)]],
    constant CountParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < p.n) {
        angles[i] = hinge_angle(operands[2 * i], operands[2 * i + 1]);
    }
}
