# Examples

## Two layers

The authors’ jacket and dress have 45,411 triangles between them. The moving body has 13,776. To run the complete sequence and encode a 13.47-second movie, follow the [quick start](../README.md#try-it-on-your-mac). The standalone commands below also keep the trajectory for inspection.

From the repository root, fetch the published inputs, select a fresh output directory, and run the solver. Choose 5 iterations to reproduce the README result or 20 to try the paper’s higher iteration budget.

```sh
uv run --locked --python 3.12 python -m nedo_metal.two_layers.fetch
uv run --locked --python 3.12 --extra garments python -m nedo_metal.two_layers.run --data outputs/nedo-examples/two-layers --output outputs/outfit-5 --iterations 5
uv run --locked --python 3.12 --extra garments python -m nedo_metal.two_layers.render --data outputs/nedo-examples/two-layers --rollout outputs/outfit-5 --output outputs/outfit.mp4
open outputs/outfit.mp4
```

The output directory contains cloth vertex positions in metres (`positions.npy`), their physics step indices (`steps.npy`) and the solver timing (`result.json`). States include both endpoints. The MP4 shows the 404 intervals between them at 30 FPS. To inspect a short prefix, add `--steps 300` to the solver command for one simulated second.

The default `--backend metal` runs cloth forces, learned updates and motion projection on the GPU. Once per physics step the CPU refits the moving body’s bounding boxes, Metal finds the closest triangle and tests which side of the body each cloth vertex occupies, and the CPU assembles the moving contact planes. Ambiguous ray hits use the Warp CPU reference. Use `--backend hybrid` to reproduce the implementation that computes hinge angles and narrow contact decisions on the CPU. Both options work with the demo and standalone solver.

Count intersecting triangle pairs on the saved geometry with libigl and CGAL. The check covers both garments and the animated body at every saved time.

```sh
uv run --locked --python 3.12 --extra intersections python benchmarks/audit_two_layers.py --data outputs/nedo-examples/two-layers --rollout outputs/outfit-5
```

The paper gives a 7 mm search radius in Table 4, while the public example YAML uses 8 mm. This port uses 7 mm for the comparison. Physical contact distances are 2 mm between cloth surfaces and 5 mm against the body. [Scene configuration](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/examples/configs/two-layers.yaml) · [Paper, Table 4](https://zhoujingyu.com/nedo.pdf)

## Hanging cloth

Release a one-metre square of cloth from horizontal with its two rear corners anchored. The default grid has 17 × 17 vertices, 512 triangles and 0.2 kg total mass. Gravity acts along negative Y. The trajectory spans 300 steps at 1/300 s per step.

From the repository root, run the one-command demo or save the positions and render them separately:

```sh
uv run --locked --python 3.12 python infer.py --config examples/configs/hanging-cloth.yaml --output outputs/sheet
uv run --locked --python 3.12 python render.py outputs/sheet
open outputs/sheet/hanging-cloth.mp4
```

Inference writes `rollout.npz` with positions in metres (initial state followed by one frame per step), triangle indices and the pinned-vertex mask. The adjacent `result.json` contains timing and validation metrics. The renderer accepts an optional `--output` path.

Change `grid_size` or `steps` in the [scene configuration](configs/hanging-cloth.yaml). It inherits the iteration budget from the [base configuration](../config.yaml). To try five optimizer updates per step, add this override to the scene file and run the two commands again:

```yaml
solver:
  iterations: 5
```

For Conda users, running `conda env create -f environment.yml` from the repository root creates an editable install. Activate it with `conda activate nedo-metal` and run `nedo-metal demo hanging-cloth`.

[Watch the hanging sheet](../assets/hanging-cloth.mp4) · [Three-run M1 timings](../benchmarks/apple-m1.json) · [Timing script](../benchmarks/hanging_cloth.py)
