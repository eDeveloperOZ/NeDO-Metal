"""Build moving-body contact planes from a Metal hit or a Warp reference query."""

import warp as wp

from .geometry import triangle_closest_point, contact_point, contact_plane

wp.set_module_options({"enable_backward": False})


@wp.kernel
def body_planes(
    x: wp.array[wp.vec3],
    previous: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    triangles: wp.array2d[int],
    mesh: wp.uint64,
    hint: wp.array[int],
    metal: wp.array[wp.vec4],
    points: wp.array2d[wp.vec3],
    motion: wp.array2d[wp.vec3],
    normals: wp.array2d[wp.vec3],
):
    i = wp.tid()
    if metal.shape[0] > 0 and metal[i][0] >= 0.0:
        row = metal[i]
        pt, dx, face, weights, normal, gap = contact_plane(
            x[i], previous, current, triangles, int(row[0]), row[1], row[2], row[3]
        )
    else:
        radius = float(1.0e8)
        old = hint[i]
        if old >= 0:
            a, b, c = triangles[old, 0], triangles[old, 1], triangles[old, 2]
            near, bary = triangle_closest_point(
                current[a], current[b], current[c], x[i]
            )
            radius = 1.001 * wp.length(near - x[i]) + 1.0e-4
        pt, dx, face, weights, normal, gap = contact_point(
            x[i], previous, current, triangles, mesh, radius
        )
    points[i, 0] = pt
    motion[i, 0] = dx
    normals[i, 0] = normal
    hint[i] = wp.int32(face)
