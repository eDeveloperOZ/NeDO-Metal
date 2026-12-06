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

The following historical measurements use the first 50 steps, with five learned updates per step and wall-clock timing on the same MacBook Pro.

| Wall time for 50 steps | Initial port (`a9dda98`) | Earlier release (`be12eea`) |
| :--- | ---: | ---: |
| Moving-body queries | 2.41 s | 0.85 s |
| Cloth pair search and refresh | 1.29 s | 1.13 s |
| Cloth projection after separating out search | 2.49 s | 1.42 s |
| Force gradients | 4.20 s | 1.61 s |
| Network, synchronization and other step work | 2.67 s | 2.56 s |
| **Total** | **13.06 s** | **7.56 s** |

The phase times are elapsed on the calling thread and include waiting for each phase. Contact filtering on Metal overlaps the CPU's elastic-force work inside the gradient phase. The last row before the total is the remaining step time, including network inference, device synchronization, state updates and trajectory copies.

The earlier release issues nearby queries together while preserving the pair order used for force accumulation. An expanded-distance check on the GPU filters physically separated pairs before the CPU evaluates contact forces. CPU workers own disjoint vertices during elastic-force accumulation and independent partial minima during projection. The full-run audit also compares the saved geometries for cloth intersections. [Timings, hashes and intersection counts](../benchmarks/two-layers-m1.json)

### Metal cloth solver at `ece18f7`

Each step updates the moving-body planes on the CPU. The initial projection and all five cycles of force evaluation, network inference and motion projection run on Metal. The CPU reads the projection’s refresh flag and, when the cloth has exhausted its displacement budget, reads the candidate counts for a new pair list. The checks preserve the search radius as the garments move. Metal accumulates elastic and contact force terms in a deterministic vertex order.

The first 50 steps were profiled separately on the same inputs. This diagnostic waits for each GPU phase so the table charges work to the phase that issued it. The full-sequence benchmark uses the regular scheduling. Early steps have different folds and numbers of nearby pairs from later steps.

| Phase | First 50 steps | Mean per step | Share of profiled time |
| :--- | ---: | ---: | ---: |
| Moving-body queries on the CPU | 1.279 s | 25.6 ms | 28.4% |
| Cloth pair search and refresh | 0.914 s | 18.3 ms | 20.3% |
| Cloth projection excluding pair search | 0.233 s | 4.7 ms | 5.2% |
| Force gradients | 0.378 s | 7.6 ms | 8.4% |
| Learned network including the GPU wait | 1.663 s | 33.3 ms | 37.0% |
| State updates, copies and other step work | 0.033 s | 0.7 ms | 0.7% |
| **Total** | **4.500 s** | **90.0 ms** | **100%** |

We also timed the same first 100 steps twice per version in one session, alternating in the order previous → Metal → Metal → previous. The previous release took 14.92 s and 14.93 s. The Metal cloth solver at that revision took 8.74 s and 8.66 s. This comparison includes the first physics step in each fresh process. The full-sequence figures in the README are a single run per implementation. [Machine, full timings and trajectory hash](../benchmarks/two-layers-m1.json)

```sh
uv run --locked --python 3.12 --extra garments python benchmarks/profile_two_layers.py --backend metal --steps 50
```

### Moving-body search on Metal

We alternated fresh processes on the same M1 for the first 100 steps, running the CPU body search first and last and the Metal body search twice in between. The two runs at `ece18f7` took 8.43 s and 8.54 s. The new solver took 7.60 s and 7.51 s. Each timed run includes its first physics step. Normal scheduling was used throughout. [Raw paired measurements and profiles](../benchmarks/two-layers-m1.json)

We then timed the same 100 steps separately, waiting for the GPU after each profiled phase. Moving-body work includes the CPU refit, search, transfer of results and contact-plane assembly. This phase was 2.99× faster. These phase timings describe the first 100 steps. The README reports the full 4,040-step sequence with normal scheduling.

| Mean wall time per physics step | CPU body search (`ece18f7`) | Metal body search |
| :--- | ---: | ---: |
| Moving body | 25.74 ms | 8.60 ms |
| Cloth pair search and refresh | 17.99 ms | 19.24 ms |
| Cloth projection excluding pair search | 5.13 ms | 7.30 ms |
| Force gradients | 8.33 ms | 9.87 ms |
| Network including GPU wait | 34.45 ms | 37.40 ms |
| State updates, copies and other work | 0.81 ms | 1.65 ms |
| **Total** | **92.46 ms** | **84.07 ms** |

The regression test checks signed contact, face choice and contact planes on a deforming mesh, including a ray that needs the reference fallback. The full rollout also reproduced the previous position file’s SHA-256 and the same triangle-intersection counts. [Regression test](../tests/test_body_query.py) · [Full-run measurements and hash](../benchmarks/two-layers-m1.json)

```sh
uv run --locked --python 3.12 --extra garments python benchmarks/profile_two_layers.py --backend metal --steps 100
```

### Stackless cloth pair search

The cloth BVH uses binary heap indices. The Metal query descends the right child first and computes the next unvisited left sibling from the trailing zero bits of the current node index. This removes the per-thread traversal stack and preserves the order of the output pairs. All four tested poses returned identical ordered pairs for both vertex–triangle and edge–edge searches. All 405 saved states of the full run matched the prior file byte for byte. [Search implementation](../src/nedo_metal/two_layers/metal_search.py) · [Per-pose measurements](../benchmarks/two-layers-m1.json)

Fresh processes ran the first 100 steps on the same M1 in the order previous, current, current, previous. The previous version took 7.36 s and 7.40 s. The new version took 6.86 s and 7.12 s. In separate runs with a fence after each profiled phase, garment pair search took 22.15 ms per step before and 17.17 ms after the change.

To measure the learned updates alone, replay the first step’s five network inputs. The benchmark warms the compiled model once and synchronizes each prediction.

```sh
uv run --locked --python 3.12 --extra garments python benchmarks/replay_network.py
```

### Garment network on Metal and WebGPU

All three network timings use the *Two layers* graph (23,059 vertices, 45,411 garment triangles), the garment checkpoint, and the actual gradient and accepted update history for each of the first step’s five predictions. Each call waits for GPU completion. Initial compilation, input preparation, rendering and collision handling are outside the clock. The earlier 36.52 ms M1 observation was a separate session. [Measurements, hardware and numerical checks](../benchmarks/two-layers-network-m1.json)

| Implementation | Median wall time for five predictions |
| :--- | ---: |
| MLX at `e349d1f` | 35.46 ms |
| Optimized MLX and Metal | 30.45 ms |
| Authors’ WebGPU kernels on the same M1, two runs | 32.95 ms / 35.30 ms |

The MLX trials used four alternating blocks of 50 samples, in the order previous, optimized, optimized, previous. The table uses the median of 100 samples per implementation. The browser trials each used 32 samples. The authors’ WGSL packs FP16 weights in blocks, processes 16 vertices in a workgroup, gathers neighbors through compressed sparse rows, and combines the graph block and direction head in one dispatch. Its WGSL GELU uses a polynomial approximation to the error function. The browser’s force pass normally supplies partial gradient norms. Our replay supplied those partials before timing and included the original RMS finalizer and final displacement proposal. The public demo ships different parameter values, so the replay packs the released garment checkpoint for both paths. The browser uses FP16 scale-head weights, while the MLX port keeps that head in float32. Across the five calls the largest absolute component difference between WebGPU and MLX was 3.65e-05 m. [Published WebGPU code](https://zhoujingyu.com/_astro/SimulationExamples.astro_astro_type_script_index_0_lang.BjV3vGyv.js)

The optimized Metal path reads four adjacent channels together during graph aggregation, combines residual addition with layer normalization, and accumulates the half-precision hidden features directly into the FP32 scale pool. It retains MLX matrix products, the original activation functions, the summation order and the recurrent scale controller. The 96 → 384 → 96 MLP remains the most expensive group of layers. Each dense layer in that pair performs about 850 million multiply–accumulates per prediction. Isolated stage measurements below include a GPU fence after each call.

| Stage, five calls | Previous | Optimized |
| :--- | ---: | ---: |
| First normalization and neighbor mean | 5.89 ms | 3.95 ms |
| Graph residual and second normalization | 7.31 ms | 3.69 ms |
| Output residual and normalization | 6.30 ms | 3.36 ms |
| FP32 scale pool | 4.24 ms | 2.59 ms |
| MLP expansion | 6.90 ms | Same operation |
| MLP GELU | 5.83 ms | Same operation |
| MLP contraction | 7.81 ms | Same operation |

Two fresh 4,040-step rollouts on the M1 took 358.77 s with the new network and 384.66 s with the previous code. The optimized version ran first. The 405 saved position arrays and step indices match the reference, including the position file SHA-256. The independent CGAL audit counted zero garment self- or inter-layer crossings and 39 saved states with cloth–body crossings for the optimized trajectory. [Full benchmark](../benchmarks/two-layers-network-m1.json)

To reproduce the isolated Metal measurement and export the same five calls to a browser fixture, run these commands from the repository root. Use a fresh output directory. The exporter verifies the SHA-256 of the authors’ pinned JavaScript bundle.

```sh
uv run --locked --python 3.12 --extra garments python benchmarks/replay_network.py --repeats 50
uv run --locked --python 3.12 --extra garments python benchmarks/export_webgpu_network.py --output outputs/webgpu-network
python3 -m http.server --bind 127.0.0.1 --directory outputs/webgpu-network 8765
```

Open `http://127.0.0.1:8765/` in a WebGPU browser with FP16 support on the same Mac. The page reports the adapter, the timing samples and the maximum and RMS component errors against the Metal predictions.
