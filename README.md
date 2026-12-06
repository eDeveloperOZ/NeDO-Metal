# NeDO-Metal

**A jacket over a dress, simulated on an Apple M1.** As the character climbs and descends the stairs, both garments respond to gravity, the moving body and each other. The body motion comes from the authors’ data. NeDO-Metal computes the motion of all 23,059 cloth vertices from the initial outfit and the pretrained optimizer.

This is an independent Apple Silicon port of **Neural Deformable Optimizer** by **Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen**. The sequence is *Two layers* from Figure 21 of their paper. [Paper (PDF)](https://zhoujingyu.com/nedo.pdf) · [Research project](https://zhoujingyu.com/nedo/) · [Original implementation](https://github.com/zhojyu/nedo)

https://github.com/user-attachments/assets/e87f2f1a-cafb-4858-a94d-4c9704aebd4b

*The full M1 rollout at natural speed, with a second view of the garments. 13.47 seconds · 720p · 30 FPS.* [Download the MP4](assets/two-layers.mp4)

## Try it on your Mac

Use an Apple Silicon Mac, macOS 14 or later and [uv](https://docs.astral.sh/uv/). With Homebrew, install uv with `brew install uv`.

```sh
git clone https://github.com/eDeveloperOZ/NeDO-Metal- NeDO-Metal
cd NeDO-Metal
uv run --locked --python 3.12 --extra garments nedo-metal demo two-layers
open outputs/two-layers.mp4
```

The first run downloads the two original scene files (about 30 MiB), checks their SHA-256 hashes and caches them under `outputs/nedo-examples/two-layers/`. The command prints solver progress before encoding the video. Allow about 13 minutes for the full solve on a base M1. For a quick installation check, append `--steps 30 --output outputs/preview.mp4` to the simulation command.

## Same scene on Apple M1 and RTX 4090

All runs use the original two-layer stair climb, 45,411 garment triangles, a 1/300 s time step, five learned updates per step and the paper’s 7 mm contact search radius. Each M1 measurement covers the full 4,040-step public sequence. The RTX 4090 figures come from the authors’ experiments. [Paper, Tables 1 and 4](https://zhoujingyu.com/nedo.pdf) · [Released scene configuration](https://github.com/zhojyu/nedo/blob/ef77a7c9738d705e24c7d5644e4ef968ea6f485a/examples/configs/two-layers.yaml)

| Implementation | Average solver time per step | Effective FPS |
| :--- | ---: | ---: |
| Apple M1, 16 GB · optimized port | **185.83 ms** | **1.08** |
| Apple M1, 16 GB · previous port | 324.04 ms | 0.62 |
| NVIDIA RTX 4090 · reported by the authors | **3.08 ms** | **64.98** |

At 60 effective FPS, one second of motion takes one second to compute. On the same MacBook Pro, the full solve went from **21 min 49 s** to **12 min 31 s** (1.74× speedup, 43% less wall time). The two runs produced bit-identical cloth positions in all 405 saved states. Each M1 entry is one end-to-end solver run with device synchronization and trajectory copies. Data loading, geometry setup and video encoding are excluded. The MP4 plays at 30 FPS regardless of solver speed.

Metal runs the network, searches for cloth contact pairs and now rejects pairs that are provably too far apart to exert a force. Four CPU workers share the moving-body queries, elastic forces and cloth projection. The CPU and GPU still synchronize in every learned iteration. The paper describes a solver captured in a CUDA Graph on the RTX 4090. This comparison measures both implementations running on their respective hardware. [Measured time breakdown](docs/verification.md#where-the-m1-spends-its-time) · [Paper, implementation appendix](https://zhoujingyu.com/nedo.pdf) · [M1 measurements](benchmarks/two-layers-m1.json) · [Reproduce the run](examples/README.md#two-layers) · [Comparison card](assets/hardware-comparison.png)

**Contact quality.** Across 405 saved M1 states, the intersection audit found zero intersecting triangle pairs within either garment or between garments. Cloth intersected the body in **39 of 405 states**, averaging **1.21 intersecting pairs per state** across the full sequence (peak 84). The jacket slips from the shoulders toward the elbows near the end of the M1 video. The authors report zero intersecting pairs in all three categories on the RTX 4090. [Audit code](benchmarks/audit_two_layers.py) · [Verification details](docs/verification.md)

## Inside the repository

| Path | Contents |
| :--- | :--- |
| [src/nedo_metal/](src/nedo_metal/) | Learned optimizer, cloth mechanics, Metal contact search and renderers |
| [checkpoints/](checkpoints/) | Authors’ trained weights converted to safetensors |
| [examples/](examples/) | Run the two-layer outfit or experiment with a small hanging sheet |
| [config.yaml](config.yaml) · [infer.py](infer.py) · [render.py](render.py) | Defaults and trajectory tools for the hanging sheet |
| [assets/](assets/) · [benchmarks/](benchmarks/) | Simulation footage, measurements and intersection audit |
| [tests/](tests/) · [tools/](tools/) | Physics checks, network parity and checkpoint conversion |

## Research credits

Jingyu Zhou and Chenyang Zhou contributed equally. Junjie Cao and Anka He Chen are the corresponding authors. The original team at Dalian University of Technology and NVIDIA designed NeDO, trained the model and released the source, checkpoint and scene data. This port uses their work to run the experiment on Apple Silicon. [Paper](https://zhoujingyu.com/nedo.pdf) · [Authors, project and citation](https://zhoujingyu.com/nedo/) · [Pinned upstream release](https://github.com/zhojyu/nedo/tree/ef77a7c9738d705e24c7d5644e4ef968ea6f485a) · [License](LICENSE) · [Attribution](NOTICE)
