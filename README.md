# NeDO-Metal

Run the pretrained Neural Deformable Optimizer on an Apple GPU. The first scene
releases a horizontal, one-metre cloth sheet with two adjacent corners pinned.

[Watch the one-second M1 simulation (MP4)](examples/hanging-cloth.mp4)

## Measured on Apple M1

With 16 GB unified memory, macOS 27.2.1, Python 3.12.13, MLX 0.32.5 and
PyTorch 2.15.0 (verification only), one run of 300 time steps / 9,000 neural
iterations took **6.82 s** plus **0.27 s** for rendering and encoding. This
run used the local MLX shader cache. The anchors moved **0 m**. The center of
mass reached **−0.854 m** and ended at **−0.287 m** relative to release.
The output contains 30 H.264 frames at 800 × 640. These are single-run wall
times, including synchronization; final coordinates can vary slightly on GPU.

All four physics tests passed. In the 32-step recurrent network check the
largest absolute differences were 3.97e-7 m for a proposed update and 1.24e-5
for log scale. All 30 network calls in the demo's first time step passed the
same mixed absolute/relative tolerance.

## Run

On an Apple Silicon Mac with a macOS version supported by MLX and Python 3.12:

```sh
git clone https://github.com/eDeveloperOZ/NeDO-Metal- NeDO-Metal
cd NeDO-Metal
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
nedo-metal demo hanging-cloth
open outputs/hanging-cloth.mp4
```

The wheel includes the converted pretrained weights and the video encoder is
provided by imageio-ffmpeg. The demo runs offline after installation. Use
`--output path/to/cloth.mp4` to choose a destination. The JSON printed after
encoding includes GPU device, solver time, rendering time, maximum anchor drift
and the mass-weighted center height. The solver time includes the first MLX
compilation, device synchronization and copying the trajectory to the host.

## Simulation

The cloth has 289 vertices, 512 triangles and 0.2 kg total mass. The two corners along the back of the square are pinned. Each of the 300 implicit Euler steps
lasts 1/300 s. Each step runs 30 pretrained graph-network iterations in float32.
MLX differentiates the original membrane and signed-dihedral bending energies.
Gravity acts along negative Y. The network sees the current gradient, previous
gradient and previous accepted update. The solver retains history across steps
and restores the anchors after every update. The result is rendered from a fixed
camera at 30 frames per second. This milestone models contact-free cloth.
Collision detection, DAT and coupling to rigid bodies are future milestones.

## Reproduce the checks

The verification extra supplies PyTorch for the original CPU network. Run the
following from the activated environment and the NeDO-Metal checkout:

```sh
uv pip install -e '.[verify]'
python -m pytest -q
git clone https://github.com/zhojyu/nedo ../nedo-upstream
git -C ../nedo-upstream checkout ef77a7c9738d705e24c7d5644e4ef968ea6f485a
python tools/check_parity.py ../nedo-upstream
```

The parity check loads the original network and state modules directly from the
pinned checkout. It compares all 24 parameter tensors exactly, replays the first 30 optimizer
calls on the demo mesh with identical inputs, then compares two independent
16-iteration histories on small free and partially pinned meshes, including
zero gradients. Absolute tolerance is 1e-6 and relative tolerance is 1e-4.
The physics tests check each elastic energy gradient against centered finite
differences, run a short release and verify a fully pinned mesh stays fixed for 300 steps. The full demo checks every frame for finite
coordinates and exact pin positions and checks the center of mass after release.

To regenerate the bundled weights:

```sh
python tools/convert_weights.py ../nedo-upstream/checkpoints/2026-12-05.pt nedo_metal/weights/nedo.safetensors
```

The converter verifies the SHA-256 of the original checkpoint and preserves
the parameter names, shapes and float32 bytes. The source, pretrained model and
cloth equations are credited in [NOTICE](NOTICE). See the
[NeDO project](https://zhoujingyu.com/nedo/) and [upstream implementation](https://github.com/zhojyu/nedo).

A separate raw-network stress probe can be enabled with `--include-all-pinned`.
On the M1, feeding a fully pinned mesh through the network repeatedly exceeds
the above tolerance at iteration 13. After 16 iterations, the largest absolute
difference in the unused proposed displacement was 2.68e-5 m. A fully pinned
mesh has no degrees of freedom, so the simulator returns its fixed trajectory
directly. The probe retains the original tolerances and exits with a failure
when they are exceeded.
