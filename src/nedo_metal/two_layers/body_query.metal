// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Closest-triangle coordinates and watertight ray test adapted from NVIDIA
// Warp 1.18.0 native/intersect.h and mesh.h (Apache-2.0).
#pragma clang fp contract(off)
inline float3 xyz(device const float *a, int i) {
  return float3(a[3 * i], a[3 * i + 1], a[3 * i + 2]);
}
inline float dot3(float3 a, float3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline float3 cross3(float3 a, float3 b) {
  return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
                a.x * b.y - a.y * b.x);
}
inline float2 barycentric(float3 a, float3 b, float3 c, float3 p) {
  float3 ab = b - a, ac = c - a;
  float d1 = dot3(ab, p - a), d2 = dot3(ac, p - a);
  if (d1 <= 0 && d2 <= 0)
    return float2(1, 0);
  float d3 = dot3(ab, p - b), d4 = dot3(ac, p - b);
  if (d3 >= 0 && d4 <= d3)
    return float2(0, 1);
  float vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    float v = d1 / (d1 - d3);
    return float2(1 - v, v);
  }
  float d5 = dot3(ab, p - c), d6 = dot3(ac, p - c);
  if (d6 >= 0 && d5 <= d6)
    return float2(0, 0);
  float vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0)
    return float2(1 - d2 / (d2 - d6), 0);
  float va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 >= d3 && d5 >= d6) {
    // Keep Warp's FP32 rounding at the shared edge.
    float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    float v = 1.f - w;
    return float2(1.f - v - w, v);
  }
  float inv = 1.f / (va + vb + vc), v = vb * inv, w = vc * inv;
  return float2(1 - v - w, v);
}
inline float box_distance(float3 p, float3 lo, float3 hi) {
  float3 d = max(float3(0), max(lo - p, p - hi));
  return dot3(d, d);
}
inline float determinant(float2 a, float2 b) {
  float cd = a.y * b.x;
  return fma(a.x, b.y, -cd) + fma(-a.y, b.x, cd);
}
// Deterministic single parity ray of the pinned Warp backend (seed 42).
constant float3 ray(0x1.079a7cp0f, 0x1.16230cp0f, 0x1.08e1c4p0f);
inline float2 shear(float3 d) { return d.zx - (ray.zx / ray.y) * d.y; }
inline int ray_hit(float3 a, float3 b, float3 c) {
  float2 sa = shear(a), sb = shear(b), sc = shear(c);
  float u = determinant(sc, sb), v = determinant(sa, sc),
        w = determinant(sb, sa);
  // Warp switches to double precision on exact edge hits. Delegate them.
  if (u == 0 || v == 0 || w == 0)
    return -1;
  if (min(u, min(v, w)) < 0 && max(u, max(v, w)) > 0)
    return 0;
  float inv = 1.f / ray.y;
  float t = u * (inv * a.y) + v * (inv * b.y) + w * (inv * c.y);
  return t == 0 ? -1 : int((t > 0) == (u + v + w > 0));
}
