# Numerical verification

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
