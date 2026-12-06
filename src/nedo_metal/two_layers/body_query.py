"""Signed closest-point queries on the refitted Warp body hierarchy using Metal."""

from pathlib import Path

import mlx.core as mx
import warp as wp

from .metal_search import morton_order


@wp.func_native("""
    auto tree = wp::mesh_get(mesh).bvh;
    return wp::vec3i(tree.num_nodes, *tree.root, tree.max_depth);
""")
def _tree_info(mesh: wp.uint64) -> wp.vec3i: ...


@wp.func_native("""
    auto tree = wp::mesh_get(mesh).bvh;
    auto b = upper ? tree.node_uppers[node] : tree.node_lowers[node];
    int index = static_cast<int>(b.i);
    return wp::vec4(b.x, b.y, b.z, static_cast<float>(b.b ? ~index : index));
""")
def _node(mesh: wp.uint64, node: int, upper: bool) -> wp.vec4: ...


@wp.func_native("return wp::mesh_get(mesh).bvh.primitive_indices[i];")
def _primitive(mesh: wp.uint64, i: int) -> int: ...


@wp.kernel(enable_backward=False)
def _layout(mesh: wp.uint64, info: wp.array[wp.vec3i], order: wp.array[int]):
    i = wp.tid()
    if i == 0:
        info[0] = _tree_info(mesh)
    order[i] = _primitive(mesh, i)


@wp.kernel(enable_backward=False)
def _bounds(mesh: wp.uint64, lower: wp.array[wp.vec4], upper: wp.array[wp.vec4]):
    i = wp.tid()
    lower[i] = _node(mesh, i, False)
    upper[i] = _node(mesh, i, True)


_QUERY = mx.fast.metal_kernel(
    name="nedo_signed_body_query",
    input_names=["x", "body", "faces", "order", "lo", "hi", "queries", "hint"],
    output_names=["results"],
    header=Path(__file__).with_suffix(".metal").read_text(),
    source=Path(__file__).with_name("body_traversal.metal").read_text(),
)


class BodyQuery:
    def __init__(self, mesh, faces, cloth):
        self.mesh = mesh
        info = wp.empty(1, dtype=wp.vec3i, device="cpu")
        order = wp.empty(len(faces), dtype=int, device="cpu")
        wp.launch(_layout, len(faces), [mesh.id, info, order], device="cpu")
        nodes, self.root, self.depth = map(int, info.numpy()[0])
        # Node and face indices travel in packed float4 buffers. If a future
        # body exceeds their exact integer range, use Warp for that mesh.
        self.supported = max(nodes, len(faces)) < 2**24
        self.order, self.faces = mx.array(order.numpy()), mx.array(faces)
        self.lower, self.upper = [
            wp.empty(nodes, dtype=wp.vec4, device="cpu") for _ in range(2)
        ]
        self.queries = mx.array(morton_order(cloth))

    def __call__(self, x, body, hint):
        wp.launch(
            _bounds,
            len(self.lower),
            [self.mesh.id, self.lower, self.upper],
            device="cpu",
        )
        return _QUERY(
            inputs=[
                mx.array(x),
                mx.array(body),
                self.faces,
                self.order,
                mx.array(self.lower.numpy()),
                mx.array(self.upper.numpy()),
                self.queries,
                mx.array(hint),
            ],
            template=[("DEPTH", self.depth), ("ROOT", self.root)],
            grid=(len(x), 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(len(x), 4)],
            output_dtypes=[mx.float32],
        )[0]
