"""Metal stretch and bend gradients. Darwin atan2f preserves the reference hinge angles."""

from pathlib import Path

import mlx.core as mx
import numpy as np
import warp as wp


_GEOMETRY = Path(__file__).with_name("elastic_geometry.metal").read_text()

_ANGLES = mx.fast.metal_kernel(
    name="nedo_hinge_angle_operands",
    input_names=["x", "hinges"],
    output_names=["operands"],
    header=_GEOMETRY,
    source="""
        int row = thread_position_in_grid.x;
        if (row >= hinges_shape[0]) return;
        auto read = [&](int i) { return float3(x[3*i], x[3*i+1], x[3*i+2]); };
        HingeGeometry h = hinge_geometry(read(hinges[4*row]), read(hinges[4*row+1]),
                                        read(hinges[4*row+2]), read(hinges[4*row+3]));
        operands[2*row] = h.sine;
        operands[2*row+1] = h.cosine;
    """,
)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _reference_angles(operands: wp.array[wp.vec2], angles: wp.array[float]):
    # Darwin libc and Metal's precise atan2 can differ by one ULP.
    i = wp.tid()
    angles[i] = wp.atan2(operands[i][0], operands[i][1])


_PRIMITIVES = mx.fast.metal_kernel(
    name="nedo_elastic_primitives",
    input_names=["x", "faces", "hinges", "dm", "area", "weights", "angles"],
    header=_GEOMETRY,
    output_names=["terms"],
    source=Path(__file__).with_name("elastic.metal").read_text(),
)

_GATHER = mx.fast.metal_kernel(
    name="nedo_gather_elastic_gradient",
    input_names=["base", "terms", "offsets", "corners"],
    output_names=["gradient"],
    source="""
        int v_id = thread_position_in_grid.x;
        if (v_id >= base_shape[0]) return;
        auto sum = float3(base[3*v_id], base[3*v_id+1], base[3*v_id+2]);
        for (int k = offsets[v_id]; k < offsets[v_id+1]; ++k) {
            int index = 3*corners[k];
            sum += float3(terms[index], terms[index+1], terms[index+2]);
        }
        gradient[3*v_id] = sum.x;
        gradient[3*v_id+1] = sum.y;
        gradient[3*v_id+2] = sum.z;
    """,
)


class ElasticGradient:
    def __init__(self, faces, hinges, dm, area, weights, n_vertices):
        self.nhinges = len(hinges)
        self.dummy_angle = mx.zeros((1,), mx.float32)
        self.n = n_vertices
        self.rows = max(len(faces), len(hinges))
        self.inputs = tuple(mx.array(a) for a in (faces, hinges, dm, area, weights))

        # Slot 7*r through 7*r+6 stores the three face contributions followed
        # by the four hinge contributions, in the Warp reference's scatter order.
        face_slots = np.arange(len(faces), dtype=np.int32)[:, None] * 7 + np.arange(3)
        hinge_slots = np.arange(len(hinges), dtype=np.int32)[:, None] * 7 + np.arange(
            3, 7
        )
        vertices = np.concatenate((faces.ravel(), hinges.ravel()))
        slots = np.concatenate((face_slots.ravel(), hinge_slots.ravel()))
        order = np.lexsort((slots, vertices))
        offsets = np.r_[0, np.bincount(vertices, minlength=n_vertices).cumsum()]
        self.corners = mx.array(slots[order].astype(np.int32))
        self.offsets = mx.array(offsets.astype(np.int32))
        mx.eval(*self.inputs, self.corners, self.offsets)

    def terms(self, x):
        angles = self.dummy_angle
        if self.nhinges:
            operands = _ANGLES(
                inputs=[x, self.inputs[1]],
                grid=(self.nhinges, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(self.nhinges, 2)],
                output_dtypes=[mx.float32],
            )[0]
            cpu_operands = wp.array(
                np.asarray(operands), dtype=wp.vec2, device="cpu", copy=False
            )
            cpu_angles = wp.empty(self.nhinges, dtype=float, device="cpu")
            wp.launch(
                _reference_angles,
                self.nhinges,
                inputs=[cpu_operands, cpu_angles],
                device="cpu",
            )
            angles = mx.array(cpu_angles.numpy())

        return _PRIMITIVES(
            inputs=[x, *self.inputs, angles],
            grid=(self.rows, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(self.rows, 7, 3)],
            output_dtypes=[mx.float32],
        )[0]

    def add(self, base, terms):
        return _GATHER(
            inputs=[base, terms, self.offsets, self.corners],
            grid=(self.n, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(self.n, 3)],
            output_dtypes=[mx.float32],
        )[0]

    def __call__(self, x, base):
        return self.add(base, self.terms(x))
