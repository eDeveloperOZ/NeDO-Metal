# Numerical verification

## Hanging cloth and network parity

The MLX optimizer uses the original 24 parameter tensors. At each iteration it reads the current gradient and its history, proposes a displacement, then records the displacement accepted after restoring the two anchors. The implicit Euler objective contains inertia, gravity, triangle stretching and signed-dihedral bending.

Run the physics tests and compare against the pinned, unmodified PyTorch CPU network:

```sh
uv run --locked --python 3.12 --extra verify python -m pytest -q
git clone https://github.com/zhojyu/nedo ../nedo-upstream
git -C ../nedo-upstream checkout ef77a7c9738d705e24c7d5644e4ef968ea6f485a
uv run --locked --python 3.12 --extra verify python tools/check_parity.py ../nedo-upstream
```

The parity check compares every tensor exactly, all 30 optimizer calls in the demo’s first time step and two independent 16-iteration histories on free and partially pinned meshes, including zero gradients. Absolute tolerance is 1e-6 and relative tolerance is 1e-4. On the M1 the largest recurrent differences were 3.97e-7 m for a proposed update and 1.24e-5 for log scale.

The physics tests compare the two elastic gradients against centered finite differences, run a short release and keep a fully pinned mesh fixed for 300 steps. The demo checks finite positions and exact pins throughout, and a drop in the center of mass. The recorded demo reached −0.854 m at its lowest center of mass and ended at −0.287 m relative to release, with zero pin drift.

The optional `--include-all-pinned` probe deliberately exercises the raw network on a fully pinned mesh. It exceeded the target tolerance at iteration 13. After 16 iterations the maximum difference in unused proposed displacement was 2.68e-5 m. The solver returns the stationary trajectory directly when every vertex is fixed.

To regenerate the bundled weights, use the same upstream checkout:

```sh
uv run --locked --python 3.12 --extra verify python tools/convert_weights.py ../nedo-upstream/checkpoints/2026-12-05.pt checkpoints/nedo.safetensors
```

The converter verifies the original SHA-256 and preserves the float32 values, tensor names and shapes. [Original checkpoint and code](https://github.com/zhojyu/nedo/tree/ef77a7c9738d705e24c7d5644e4ef968ea6f485a)

## Two layers

The solver loads the released body motion, rest and initial garment mesh, initial velocities, and faces. It interpolates the body at 300 Hz. Both garment components are free. The network predicts a displacement for each cloth vertex, then the contact projection clips the proposed motion. The next prediction uses the accepted displacement in its recurrent history. The garment network uses half-precision neural layers, a float32 scale controller and float32 physical state.

The public optimizer pools features over the whole cloth graph. This port follows that released checkpoint implementation. The paper describes independent per-object scale control and a fused GPU solver, which can change both the trajectory and timing. [Released network](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/nedo/nn/network.py) · [Paper, implementation appendix](https://zhoujingyu.com/nedo.pdf)

For the garment checks, include both test and simulation dependencies.

```sh
uv run --locked --python 3.12 --extra verify --extra garments python -m pytest -q
```

The tests exercise Metal contact search, dynamic buffer growth, exclusion of incident primitives, and preservation of layer order when a proposed motion would push one sheet through another. The separate CGAL audit counts intersecting triangle pairs on the full saved trajectory. [Run and audit instructions](../examples/README.md#two-layers) · [Recorded results](../benchmarks/two-layers-m1.json)

## Where the M1 spends its time

These profiles use the same first 50 steps of the two-layer stair climb with five optimizer iterations. Both were collected on the same MacBook Pro, one after the other with the same profiling script. The full-sequence benchmark in the README runs without the profiler.

| Wall time for 50 steps | Previous port | Optimized port |
| :--- | ---: | ---: |
| Moving-body queries | 2.41 s | 0.85 s |
| Cloth pair search and refresh | 1.29 s | 1.13 s |
| Cloth projection after separating out search | 2.49 s | 1.42 s |
| Force gradients | 4.20 s | 1.61 s |
| Network, synchronization and other step work | 2.67 s | 2.56 s |
| **Total** | **13.06 s** | **7.56 s** |

The phase times are elapsed on the calling thread and include waiting for each phase. Contact filtering on Metal overlaps the CPU's elastic-force work inside the gradient phase. The last row before the total is the remaining step time, including network inference, device synchronization, state updates and trajectory copies.

The optimized Metal search issues nearby queries together while preserving the pair order used for force accumulation. An expanded-distance check on the GPU filters physically separated pairs before the CPU evaluates contact forces. CPU workers own disjoint vertices during elastic-force accumulation and independent partial minima during projection. The full-run audit also compares the saved geometries for cloth intersections. [Timings, hashes and intersection counts](../benchmarks/two-layers-m1.json)

```sh
uv run --locked --python 3.12 --extra garments python benchmarks/profile_two_layers.py --steps 50
```
