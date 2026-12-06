// Software binary64 arithmetic for finite normalized hinge inputs near an FP32
// rounding boundary. The wide accumulator retains the entire 106-bit product
// for a single correctly rounded fused multiply-add.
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
    if (!n)
        return a;
    if (n >= 64)
        return {a.lo << (n - 64), 0};
    return {(a.hi << n) | (a.lo >> (64 - n)), a.lo << n};
}
inline HingeBits shift_right_sticky(HingeBits a, uint n) {
    if (!n)
        return a;
    if (n >= 128)
        return {0, (a.hi | a.lo) != 0};
    if (n == 64)
        return {0, a.hi | ulong(a.lo != 0)};
    if (n > 64)
        return {0, (a.hi >> (n - 64)) | ulong((a.hi << (128 - n)) != 0 || a.lo != 0)};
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
    if (!(x.bits.hi | x.bits.lo))
        return {0, 0, false};
    // Leading bit lies at 121 (high limb bit 57) for normalized accumulators.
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
    if (!(x.bits.hi | x.bits.lo))
        return to_double_precision(y);
    if (!(y.bits.hi | y.bits.lo))
        return to_double_precision(x);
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
// Polynomial in binary64, fused inside each quartic.
inline float precision_boundary_angle(float a, float b, bool swap, float x, float y) {
    HingeDouble r = precise_ratio(a, b), t = precise_multiply(r, r);
    HingeDouble p0 =
        precise_factor(t, {0x12609372076e2cul, 1, false}, {0x138f4c070b63c1ul, 1, false});
    HingeDouble p1 =
        precise_factor(t, {0x1792d5bf17c0bcul, 1, true}, {0x15e43168d7c2b6ul, 2, false});
    HingeDouble p2 =
        precise_factor(t, {0x153db49b9fcf6bul, -6, false}, {0x1e4fa479729042ul, 1, false});
    HingeDouble p3 =
        precise_factor(t, {0x13e370146726b3ul, 2, true}, {0x1ae0fb08f2dc00ul, 2, false});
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
