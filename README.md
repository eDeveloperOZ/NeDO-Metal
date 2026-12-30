# NeDO-Metal

**A jacket over a dress, simulated on an Apple M1.** As the character climbs and descends the stairs, both garments respond to gravity, the moving body and each other. The body motion comes from the authors’ data. NeDO-Metal computes the motion of all 23,059 cloth vertices from the initial outfit and the pretrained optimizer.

This is an independent Apple Silicon port of **Neural Deformable Optimizer** by **Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen**. The sequence is *Two layers* from Figure 21 of their paper. [Paper (PDF)](https://zhoujingyu.com/nedo.pdf) · [Research project](https://zhoujingyu.com/nedo/) · [Original implementation](https://github.com/zhojyu/nedo)

https://github.com/user-attachments/assets/e87f2f1a-cafb-4858-a94d-4c9704aebd4b

*The full M1 rollout at natural speed, with a second view of the garments. 13.47 seconds · 720p · 30 FPS.* [Download the MP4](assets/two-layers.mp4)

## Try it on your Mac

Use an Apple Silicon Mac, macOS 14 or later and [uv](https://docs.astral.sh/uv/). With Homebrew, install uv with `brew install uv`.

```sh
git clone https://github.com/eDeveloperOZ/NeDO-Metal
cd NeDO-Metal
uv run --locked --python 3.12 --extra garments nedo-metal demo two-layers
open outputs/two-layers.mp4
```

The first run downloads the two original scene files (about 30 MiB), checks their SHA-256 hashes and caches them under `outputs/nedo-examples/two-layers/`. The command prints solver progress before encoding the video. Allow about 6 minutes for the full solve on a base M1. For a quick installation check, append `--steps 30 --output outputs/preview.mp4` to the simulation command.

## Same scene on Apple M1 and RTX 4090

All runs use the original two-layer stair climb, 45,411 garment triangles, a 1/300 s time step, five learned updates per step and the paper’s 7 mm contact search radius. Each M1 measurement covers the full 4,040-step public sequence. The RTX 4090 figures come from the authors’ experiments. [Paper, Tables 1 and 4](https://zhoujingyu.com/nedo.pdf) · [Released scene configuration](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/examples/configs/two-layers.yaml)

| Implementation | Average solver time per step | Effective FPS |
| :--- | ---: | ---: |
| Apple M1 · optimized garment network (default) | **88.80 ms** | **2.25** |
| Apple M1 · previous network (same-session rerun, `e349d1f`) | 95.21 ms | 2.10 |
| Apple M1 · previous cloth pair search (`953f486`) | 108.43 ms | 1.84 |
| Apple M1 · CPU moving-body search (`ece18f7`) | 127.05 ms | 1.57 |
| Apple M1 · hybrid solver | 162.69 ms | 1.23 |
| Apple M1 · previous release (`be12eea`) | 185.83 ms | 1.08 |
| Apple M1 · initial two-layer port | 324.04 ms | 0.62 |
| NVIDIA RTX 4090 · reported by the authors | **3.08 ms** | **64.98** |

The current full solve took **5 min 59 s** on this MacBook Pro. The previous network took **6 min 25 s** in the same session. All 405 saved cloth states match bit for bit. Each M1 step takes **28.8× as long** as the published RTX 4090 average. Each M1 entry is one full run, including the first step, device waits and trajectory copies. Loading, geometry setup and video encoding are excluded. At 60 effective FPS one second of simulated motion takes one second to compute.

**Why the gap persists.** The M1 runs the five cloth updates on its integrated GPU. Metal also finds the closest body triangle for each cloth vertex. The CPU refits body bounds and assembles moving contact planes. For the first 100 profiled steps, the learned network took 35.78 ms and garment pair search took 18.93 ms per step. The authors compiled the network and captured the iterative solver in a CUDA Graph on a dedicated RTX 4090. Both runs use the same garment resolution. Their timings combine hardware throughput, contact workload and implementation costs. Local testing used the M1. [Hardware comparison and CUDA reproduction instructions](docs/hardware-comparison.md) · [M1 phase timings](docs/verification.md#where-the-m1-spends-its-time) · [Measurements](benchmarks/two-layers-m1.json) · [Comparison card](assets/hardware-comparison.png)

On the full garment graph, five isolated neural updates took **30.45 ms** on Metal, down from **35.46 ms** with the previous network. The authors’ WebGPU kernels took **32.95 and 35.30 ms** in two replays of the same inputs. [Layer timings, precision and reproduction](docs/verification.md#garment-network-on-metal-and-webgpu)

**Contact quality.** Across 405 saved M1 states, the intersection audit found zero intersecting triangle pairs within either garment or between garments. Cloth intersected the body in **39 of 405 states**, averaging **1.21 intersecting pairs per state** across the full sequence (peak 84). The jacket slips from the shoulders toward the elbows near the end of the M1 video. The authors report zero intersecting pairs in all three categories on the RTX 4090. [Audit code](benchmarks/audit_two_layers.py) · [Verification details](docs/verification.md)

## Share a run from your Mac

Contributions and benchmark reports are welcome. To compare your Mac with the M1 result, run the full two-layer sequence with five iterations using the standalone solver. Open an issue with your chip model, GPU core count, memory, macOS version, Git commit and the generated `result.json`. [Run instructions](examples/README.md#two-layers) · [Open an issue](https://github.com/eDeveloperOZ/NeDO-Metal/issues/new)

## Inside the repository

| Path | Contents |
| :--- | :--- |
| [src/nedo_metal/](src/nedo_metal/) | Learned optimizer, cloth mechanics, Metal contact search and renderers |
| [rust/](rust/) | Native Rust + Metal port (`nedo-metal-rs`) with zero Python/MLX/Warp runtime dependencies ([build & benchmark guide](rust/README.md)) |
| [checkpoints/](checkpoints/) | Authors’ trained weights converted to safetensors |
| [examples/](examples/) | Run the two-layer outfit or experiment with a small hanging sheet |
| [config.yaml](config.yaml) · [infer.py](infer.py) · [render.py](render.py) | Defaults and trajectory tools for the hanging sheet |
| [assets/](assets/) · [benchmarks/](benchmarks/) | Simulation footage, measurements and intersection audit |
| [tests/](tests/) · [tools/](tools/) | Physics checks, network parity and checkpoint conversion |

## Research credits

Jingyu Zhou and Chenyang Zhou contributed equally. Junjie Cao and Anka He Chen are the corresponding authors. The original team at Dalian University of Technology and NVIDIA designed NeDO, trained the model and released the source, checkpoint and scene data. This port uses their work to run the experiment on Apple Silicon. [Paper](https://zhoujingyu.com/nedo.pdf) · [Authors, project and citation](https://zhoujingyu.com/nedo/) · [Pinned upstream release](https://github.com/zhojyu/nedo/tree/ef77a7c9738d705e24c7d5644e4ef968ea6f485a) · [License](LICENSE) · [Attribution](NOTICE)
