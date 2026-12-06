// SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma clang fp contract(off)
int lane = thread_position_in_grid.x;
if (lane >= x_shape[0])
  return;
int i = queries[lane];
float3 p = xyz(x, i);
int stack[DEPTH + 2], top, face = -1, hits = 0;
bool uncertain = false;
float best = 1.e16f;
float2 uv = 0;
if (hint[i] >= 0) {
  // A vertex of the last hit face supplies an upper bound after refit.
  float3 d = xyz(body, faces[3 * hint[i]]) - p;
  best = dot3(d, d) * 1.01f + 1.e-6f;
}
auto low = [&](int n) {
  return float3(lo[4 * n], lo[4 * n + 1], lo[4 * n + 2]);
};
auto high = [&](int n) {
  return float3(hi[4 * n], hi[4 * n + 1], hi[4 * n + 2]);
};
// First find the closest face, then count forward ray intersections for its
// sign.
for (int pass = 0; pass < 2; ++pass) {
  top = 1;
  stack[0] = ROOT;
  while (top) {
    int node = stack[--top];
    float3 lower = low(node), upper = high(node);
    if (pass == 0) {
      if (box_distance(p, lower, upper) > best)
        continue;
    } else {
      float3 inv = 1.f / ray;
      float3 near = (lower - p) * inv, far = (upper - p) * inv;
      if (max(0.f, max(near.x, max(near.y, near.z))) >
          min(far.x, min(far.y, far.z)))
        continue;
    }
    int left = int(lo[4 * node + 3]), right = int(hi[4 * node + 3]);
    if (left >= 0) {
      if (pass == 0) {
        float dl = box_distance(p, low(left), high(left));
        float dr = box_distance(p, low(right), high(right));
        if (dl < dr) {
          if (dr < best)
            stack[top++] = right;
          if (dl < best)
            stack[top++] = left;
        } else {
          if (dl < best)
            stack[top++] = left;
          if (dr < best)
            stack[top++] = right;
        }
      } else {
        stack[top++] = left;
        stack[top++] = right;
      }
      continue;
    }
    // The lower half carries the leaf bit. The upper half stores the
    // exclusive end of the primitive range.
    for (int j = ~left; j < (right < 0 ? ~right : right); ++j) {
      int f = order[j];
      float3 a = xyz(body, faces[3 * f]), b = xyz(body, faces[3 * f + 1]),
             c = xyz(body, faces[3 * f + 2]);
      if (pass == 1) {
        int hit = ray_hit(a - p, b - p, c - p);
        if (hit < 0)
          uncertain = true;
        else
          hits += hit;
        continue;
      }
      float3 n = cross3(b - a, c - a);
      if (precise::sqrt(dot3(n, n)) /
              (dot3(b - a, b - a) + dot3(c - a, c - a) + dot3(c - b, c - b)) <
          1.e-6f)
        continue;
      float2 coords = barycentric(a, b, c, p);
      float w = 1.f - coords.x - coords.y;
      float3 d = coords.x * a + coords.y * b + w * c - p;
      float dist = dot3(d, d);
      if (dist < best) {
        best = dist;
        face = f;
        uv = coords;
      }
    }
  }
}
results[4 * i] = float(uncertain ? -1 : face);
results[4 * i + 1] = 1.f - uv.y - (1.f - uv.x - uv.y);
results[4 * i + 2] = uv.y;
results[4 * i + 3] = hits % 2 ? -1.f : 1.f;
