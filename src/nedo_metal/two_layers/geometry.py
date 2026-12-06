# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted via zhojyu/nedo, ef77a7c. See NOTICE.

import warp as wp

@wp.func
def triangle_closest_point(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3):
    ab = b - a
    ac = c - a
    normal = wp.cross(ab, ac)
    area_sq = wp.length_sq(normal)
    if area_sq > 0.0:
        v = wp.dot(wp.cross(p - a, ac), normal) / area_sq
        w = wp.dot(wp.cross(ab, p - a), normal) / area_sq
        u = 1.0 - v - w
        if wp.min(wp.vec3(u, v, w)) >= 0.0:
            return a + v * ab + w * ac, wp.vec3(u, v, w)

    vertices = wp.matrix_from_rows(a, b, c)
    closest = a
    bary = wp.vec3(1.0, 0.0, 0.0)
    best = wp.length_sq(p - a)
    for i in range(3):
        j = (i + 1) % 3
        edge = vertices[j] - vertices[i]
        length_sq = wp.length_sq(edge)
        if length_sq > 0.0:
            t = wp.clamp(wp.dot(p - vertices[i], edge) / length_sq, 0.0, 1.0)
            point = vertices[i] + t * edge
            distance = wp.length_sq(p - point)
            if distance < best:
                best = distance
                closest = point
                bary = wp.vec3(0.0)
                bary[i] = 1.0 - t
                bary[j] = t
    return closest, bary


@wp.func
def contact_plane(point: wp.vec3, current: wp.array[wp.vec3], next: wp.array[wp.vec3],
                  faces: wp.array2d[wp.int32], face: int, u: float, v: float, sign: float):
    a, b, c = faces[face, 0], faces[face, 1], faces[face, 2]
    pa, pb, pc = next[a], next[b], next[c]
    w = 1.0 - u - v
    closest = u * pa + v * pb + w * pc
    relative = point - closest
    length = wp.length(relative)
    if length > 1.0e-7:
        normal = sign * (relative / length)
    else:
        normal = wp.normalize(wp.cross(pb - pa, pc - pa))
    motion = (pa - current[a]) * u + (pb - current[b]) * v + (pc - current[c]) * w
    return closest, motion, wp.int64(face), wp.vec3(u, v, w), normal, sign * length


@wp.func
def contact_point(point: wp.vec3, current: wp.array[wp.vec3], next: wp.array[wp.vec3],
                  faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float):
    result = wp.mesh_query_point_sign_parity(mesh, point, max_dist)
    if not result.result:
        up = wp.vec3(0.0, 1.0, 0.0)
        return point - 1.0e8 * up, wp.vec3(0.0), wp.int64(-1), wp.vec3(0.0), up, max_dist
    return contact_plane(point, current, next, faces, result.face, result.u, result.v, result.sign)
