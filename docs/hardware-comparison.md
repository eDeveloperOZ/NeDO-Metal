# What the M1 and RTX 4090 timings measure

Both implementations solve NeDO’s *Two layers* stair climb with 45,411 cloth triangles, five optimizer iterations per physics step, a 1/300 s time step and a 7 mm contact search radius. Real-time simulation allows 3.33 ms for each physics step. The paper reports 3.08 ms per step on an RTX 4090. The current default on M1 took 96.74 ms per step, about 31.4 times as long. Revision `be12eea` took 185.83 ms per step. The available machine has an Apple M1 GPU. The NVIDIA result is the authors’ measurement, and an independent RTX 4090 rerun would require access to that hardware. [Current full-run results](../README.md#same-scene-on-apple-m1-and-rtx-4090) · [M1 measurement at be12eea](https://github.com/eDeveloperOZ/NeDO-Metal/blob/be12eeaaed592f8e40ee165470117458c4f37bad/benchmarks/two-layers-m1.json) · [Paper, Tables 1 and 4](https://zhoujingyu.com/nedo.pdf)

## What five times real time would require

Each *Two layers* physics step advances the clock by 1/300 s. Real time allows 3.333 ms per step. At five times real time, the budget is **0.667 ms** for all five neural updates, contact handling and the rest of the step. That is **145.1×** the throughput of the current M1 rollout and **4.62×** the throughput of the paper’s RTX 4090 result. The M1 Pro is a different chip from the base M1 tested here.

On the base M1 we also ran the authors’ public *Manipulation* WebGPU demo in headless Chrome 157.0.8103.78 with Apple Metal and FP16. At its default 3,000 vertices, 5,887 triangles and five iterations, the idle tabletop scene advanced from 0.94 to 3.73 simulated seconds in 6.006 wall seconds (0.46× real time). The corresponding on-screen samples ranged from 7.12 to 7.29 ms per step. The *Two layers* benchmark uses 23,059 vertices, 45,411 garment triangles and a moving body. Comparing implementation efficiency directly would require the same scene and contact settings in both backends. [Authors’ interactive demo](https://zhoujingyu.com/nedo/#manipulation)

We replayed the five captured network inputs and recurrent states from the first *Two layers* step, with input computation completed before timing and a GPU wait after each call. Across 50 warmed repetitions, the median was **36.52 ms** per five calls. This isolates the current checkpoint implementation from collision detection and projection. [Replay benchmark](../benchmarks/replay_network.py) · [Measurements](../benchmarks/two-layers-m1.json)

## Does scene size explain the difference?

The same mesh and motion appear on both sides. More vertices mean more network inputs, and a fold can bring many nearby cloth triangles into contact even when the triangle count stays constant. For example, at M1 step 200 the search retained 86,753 vertex–triangle and 250,605 edge–edge candidate pairs. At step 3,100 it retained 61,157 and 178,202 respectively, with the same mesh. Only candidates close enough to touch exert a contact force. This changing workload affects runtime. Determining how the *ratio* changes with scene size would require corresponding measurements at several resolutions on both devices. A timing from a smaller hanging sheet also changes the motion, garment topology and contact workload. [M1 pair counts](../benchmarks/two-layers-m1.json) · [Released two-layer scene](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/examples/configs/two-layers.yaml)

The network gives a sense of the arithmetic involved. Summing the dimensions of the per-vertex dense layers in this checkpoint gives 102,528 multiply–accumulates per vertex and optimizer call. At 23,059 vertices and five calls, that is about 11.8 billion multiply–accumulates per simulated step, before reductions, nonlinearities and contact geometry. The network uses FP16 for these layers. [Ported network and layer dimensions](../src/nedo_metal/network.py)

## How the hardware differs

The tested MacBook Pro has the original M1, an integrated eight-core GPU and 16 GB of memory shared with the CPU. The desktop RTX 4090 has dedicated GPU memory (24 GB GDDR6X) and Tensor Cores for matrix operations. Apple quotes 2.6 TFLOPS of GPU throughput for the M1, while NVIDIA quotes about 83 shader TFLOPS for the RTX 4090. Those vendor peaks differ by roughly 32×. They describe arithmetic throughput. A NeDO step also traverses irregular contact data, moves state between computation stages and waits for dependent results. The peaks alone give neither a predicted NeDO speed ratio nor a hardware/software split for the observed gap. [Apple M1](https://www.apple.com/newsroom/2020/11/apple-unleashes-m1/) · [NVIDIA RTX 4090 specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/) · [NVIDIA shader throughput](https://www.nvidia.com/en-us/geforce/news/rtx-40-series-graphics-cards-announcements/)

## What the implementation changes

The authors compiled the FP16 network and captured the iterative solve in a CUDA Graph to reduce kernel-launch overhead. Their ten-iteration profile on this outfit attributes 53.5% of step time to collision detection and 11.4% to Divide and Truncate, the operation that limits cloth motion to prevent crossings. Network inference took 15.8% in that profile. They measured the 64.98 effective FPS figure with **five** iterations. [Paper, implementation appendix and Figure 32](https://zhoujingyu.com/nedo.pdf)

On the same M1 and the same inputs, moving conservative contact filtering to Metal and parallelizing CPU work shortened the full sequence from 1,309.13 s to 750.74 s. All 405 saved cloth states matched bit for bit. That 1.74× speedup measures a software gain with the hardware held fixed. At revision `be12eea`, the first 50 steps still took 0.85 s for moving-body queries, 1.13 s for cloth pair search, 1.42 s for motion projection and 1.61 s for force gradients. The remaining 2.56 s include network inference, synchronization and other step work. Each new displacement depends on the previous contact solution, so shared memory alone cannot eliminate the wait between CPU and GPU stages. [M1 phase measurements](https://github.com/eDeveloperOZ/NeDO-Metal/blob/be12eeaaed592f8e40ee165470117458c4f37bad/docs/verification.md#where-the-m1-spends-its-time)

Revision `ece18f7` performs the neighbor sum, elastic forces and contact forces on Metal. It also projects the initial inertial prediction and each of the five learned updates on Metal. It preserves the order of additions at each garment vertex. The host still queries the moving body once per step and waits for the GPU to say whether cloth contact lists need rebuilding. Moving those stages reduced the full solve to 513.27 s, with identical positions at all 405 saved states. The first 50 steps spent 33.3 ms per step in the learned network including its measurement fence. This stage alone exceeded the published average for the entire RTX physics step. [Current phase measurements](verification.md#where-the-m1-spends-its-time)

## What Steel-Metal does on the GPU

Steel-Metal groups potential collider pairs into spatial cells, expands compound shapes through local bounding-sphere hierarchies, and dispatches contact tests for the surviving pairs on Metal. It also supports precomputed signed-distance fields for suitable mesh colliders. The animated human in *Two layers* changes shape at every physics step. Using a field baked into one rigid pose would change the contact geometry. [Steel-Metal collision architecture](https://github.com/skild-ai/steel-metal/blob/bb64f25734a183fe6e1d9dbfd35294871d52c2cc/Documentation/Collision.md) · [Steel-Metal collision shaders](https://github.com/skild-ai/steel-metal/blob/bb64f25734a183fe6e1d9dbfd35294871d52c2cc/Sources/Collision/Shaders/README.md)

NeDO-Metal already used Metal to find nearby garment vertices, triangles and edges. The remaining CPU search found the closest of the moving body’s 13,776 triangles for each of the 23,059 cloth vertices and determined whether that vertex lay inside the body. The new Metal kernels traverse the refitted Warp hierarchy in near-first order for distance and count ray intersections for the sign. Nearby cloth vertices are queried together. Preserving Warp’s visit order and floating-point operations matters where several faces share an edge. The CPU refits bounding boxes, handles ambiguous rays and assembles the contact planes. [Warp reference](https://github.com/NVIDIA/warp/blob/v1.18.0/warp/native/mesh.h) · [NVIDIA on coherent GPU tree traversal](https://developer.nvidia.com/blog/thinking-parallel-part-ii-tree-traversal-gpu/) · [Metal traversal](../src/nedo_metal/two_layers/body_traversal.metal)

We also tested rejecting a whole garment edge subtree when every edge in it had already been considered for the current pair. The two searches returned identical ordered pairs at four saved poses. The extra check reduced average search time at one pose and increased it at the other three. The default retains the existing edge search. [Per-pose timings](../benchmarks/two-layers-m1.json)

## Running the released CUDA solver independently

The pinned public release includes a CUDA inference program and a checkpoint. The authors call it a simplified implementation. An independent run would measure that release and provide a second NVIDIA reference. Table 4 remains the source for the research implementation's 3.08 ms figure. [Upstream release](https://github.com/zhojyu/nedo/tree/ef77a7c9738d705e24c7d5644e4ef968ea6f485a) · [Inference program](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/infer.py)

On a Linux x86-64 machine with an RTX 4090, a CUDA 12-compatible driver and Conda, clone the pinned release and install its environment. Place the authors' `nedo-examples` directory alongside the cloned `nedo` directory. The input files for this run are `nedo-examples/two-layers/body.npz` and `garment.npz`. [Download the examples](https://github.com/zhojyu/nedo/tree/ef77a7c9738d705e24c7d5644e4ef968ea6f485a#download-example-data) · [Input SHA-256 hashes](../benchmarks/two-layers-m1.json)

```sh
git clone https://github.com/zhojyu/nedo.git
cd nedo
git checkout --detach ef77a7c9738d705e24c7d5644e4ef968ea6f485a
conda env create -f environment.yml
conda activate nedo
nvidia-smi --query-gpu=index,name,driver_version --format=csv
```

The released example already uses five iterations but sets its search radius to 8 mm. Save a sibling configuration with Table 4's 7 mm radius so the example’s relative paths continue to resolve. Select the 4090 with `CUDA_VISIBLE_DEVICES` if the machine has multiple GPUs. Use a fresh output directory for each run.

```sh
python - <<'PY'
from pathlib import Path
import yaml

source = Path("examples/configs/two-layers.yaml")
plan = yaml.safe_load(source.read_text())
plan["solver"]["query_radius"] = 0.007
source.with_name("two-layers-7mm.yaml").write_text(yaml.safe_dump(plan, sort_keys=False))
PY

python infer.py --config examples/configs/two-layers-7mm.yaml \
    --weights checkpoints/2026-12-05.pt --output outputs/two-layers-7mm
python - <<'PY'
import json
from pathlib import Path

result = json.loads(Path("outputs/two-layers-7mm/result.json").read_text())
assert result["status"] == "complete" and result["steps"] == 4040, result
seconds = result["seconds"]
print(f'{1000 * seconds / 4040:.2f} ms per step, {60 * (4040 / 300) / seconds:.2f} effective FPS')
PY
```

Label this number **public CUDA rollout wall time**. The release starts its clock after model/mesh setup and before creating the simulation state and trajectory recorder. The clock covers solver work, periodic diagnostics, logging and recording. It stops before final trajectory serialization. The M1 benchmark times synchronized physics steps and excludes progress logging. Report both timing scopes, GPU model and driver with any result. On the Mac we checked the config merge, checkpoint and scene reader on CPU, including five iterations, 7 mm, the enabled CUDA Graph setting and all 4,040 steps. GPU inference and the Linux environment require validation on the NVIDIA machine. [CUDA loop and result writer](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/infer.py#L238-L310) · [M1 measurement method](../benchmarks/two-layers-m1.json)

The public rollout includes refitting the moving body’s bounding-volume hierarchy and updating cloth–body contact planes from consecutive body poses. It also includes the initial warm-up and capture of the iteration graph, which happens inside the first solve. Table 4 reports average and maximum step times and specifies cloth–body contact parameters. The authors give no separate body-query timing or stopwatch boundaries for graph setup in that table, so the exact accounting of either cost in the published 3.08 ms is unknown. [CUDA contact update](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/nedo/solver/graph.py#L370-L392) · [Solver creates the graph](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/nedo/solver/solver.py#L334-L356) · [Warm-up and capture](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/nedo/solver/graph.py#L234-L252) · [Paper, Table 4 and Appendix C](https://zhoujingyu.com/nedo.pdf)
