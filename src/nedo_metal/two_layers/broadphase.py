"""Signed moving-body contact planes using the original Warp mesh query."""

import warp as wp

from .geometry import triangle_closest_point, contact_point

wp.set_module_options({"enable_backward": False})


@wp.kernel
def body_planes(
    x: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    triangles: wp.array2d[int],
    mesh: wp.uint64,
    hint: wp.array[int],
    points: wp.array2d[wp.vec3],
    motion: wp.array2d[wp.vec3],
    normals: wp.array2d[wp.vec3],
):
    i = wp.tid()
    radius = float(1.0e8)
    old = hint[i]
    if old >= 0:
        a, b, c = triangles[old, 0], triangles[old, 1], triangles[old, 2]
        near, bary = triangle_closest_point(current[a], current[b], current[c], x[i])
        radius = 1.001 * wp.length(near - x[i]) + 1.0e-4
    pt, dx, face, weights, normal, gap = contact_point(
        x[i], previous, current, triangles, mesh, radius
    )
    points[i, 0] = pt
    motion[i, 0] = dx
    normals[i, 0] = normal
    hint[i] = wp.int32(face)
