# Hanging cloth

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
