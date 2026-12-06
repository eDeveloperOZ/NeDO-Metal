# NeDO-Metal

**Run a learned cloth solver on your Mac.** Two pins hold one edge of a sheet. Release it, and a 113,574-parameter graph network uses the energy gradient to move each vertex. The simulation below ran locally on a 16 GB Apple M1 using MLX and the authors’ pretrained weights.

An independent Apple Silicon port of **Neural Deformable Optimizer** by **Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen**. [Original paper](https://zhoujingyu.com/nedo.pdf) · [Research project](https://zhoujingyu.com/nedo/) · [Original implementation](https://github.com/zhojyu/nedo)

https://github.com/user-attachments/assets/4c6e43a3-d7d3-4996-9bcd-6a287a675605

*One simulated second, played at natural speed. The red dots mark the two fixed corners. The default 30-iteration solve took a median 6.77 seconds on the M1.* [Download the MP4](assets/hanging-cloth.mp4)

## Try it on your Mac

You need an Apple Silicon Mac running macOS 14 or later and `uv`. If you use Homebrew, install it with `brew install uv`. The command below sets up Python 3.12 and the project environment. The weights and video encoder come with the install.

```sh
git clone https://github.com/eDeveloperOZ/NeDO-Metal- NeDO-Metal
cd NeDO-Metal
uv run --locked --python 3.12 nedo-metal demo hanging-cloth
open outputs/hanging-cloth.mp4
```

The terminal prints solver time, video encoding time, anchor drift and the final height of the cloth’s center of mass. To change the grid or save the trajectory for analysis, see the [example guide](examples/README.md).

## Apple M1 and NVIDIA RTX 4090

Both sets of results use a **1/300 s physics step**. The table uses the paper’s **effective FPS** metric throughout. A value of 60 means one simulated second takes one wall-clock second. The MP4 plays at 30 FPS independently of solver speed.

| Scene and evidence | 5 iterations per step | 20 iterations per step |
| :--- | ---: | ---: |
| **Apple M1 · measured here** · 512-triangle hanging sheet, two anchors, contact disabled | **48.40** effective FPS | **13.12** effective FPS |
| **NVIDIA RTX 4090 · authors’ result** · 45.4k-triangle two-layer outfit, cloth and body contact | **64.98** effective FPS | **28.40** effective FPS |

**How to read the comparison.** The rows match the time step, iteration budgets and units. Mesh size, contact handling and inference precision differ. A hardware speed ratio would require running the same scene and settings on both devices. The paper uses FP16 network inference with FP32 physical state. This port uses FP32 throughout. [Paper, Tables 1 and 4 and implementation appendix](https://zhoujingyu.com/nedo.pdf) · [Authors’ results](https://zhoujingyu.com/nedo/#:~:text=Intersection%20and%20performance%20on%20Two%20layers)

The M1 numbers are medians of three one-second runs after one full warm-up per budget, including device synchronization and trajectory copies. Rendering and encoding are timed separately. At the default **30 iterations**, the median was **6.77 s** or **8.86 effective FPS**. [Individual timings and environment](benchmarks/apple-m1.json) · [Benchmark script](benchmarks/hanging_cloth.py) · [Comparison card (PNG)](assets/hardware-comparison.png)

```sh
uv run --locked --python 3.12 python benchmarks/hanging_cloth.py
```

## Inside the repository

| Path | Contents |
| :--- | :--- |
| [src/nedo_metal/](src/nedo_metal/) | MLX graph network, cloth energies, implicit Euler solver and renderer |
| [checkpoints/](checkpoints/) | Original trained parameters converted to safetensors |
| [examples/](examples/) | Runnable scene configuration and a guide to changing it |
| [config.yaml](config.yaml) | Shared solver defaults |
| [infer.py](infer.py) · [render.py](render.py) | Save a trajectory, then render it separately |
| [assets/](assets/) · [benchmarks/](benchmarks/) | Recorded demo, comparison graphic and timing data |
| [tests/](tests/) · [tools/](tools/) | Physics checks, PyTorch parity and weight conversion |

This release implements contact-free cloth with fixed anchors. The upstream research also covers contact, DAT and volumetric bodies. [Numerical checks and scope](docs/verification.md)

## Research credits

**Jingyu Zhou and Chenyang Zhou contributed equally. Junjie Cao and Anka He Chen are the corresponding authors.** The research is a collaboration between Dalian University of Technology and NVIDIA. The original team designed NeDO, trained the checkpoint and published the RTX 4090 measurements. This port adapts their optimizer and cloth equations to MLX. [Paper (PDF)](https://zhoujingyu.com/nedo.pdf) · [Project and citation](https://zhoujingyu.com/nedo/) · [Source and checkpoint](https://github.com/zhojyu/nedo/tree/ef77a7c9738d705e24c7d5644e4ef968ea6f485a) · [License](LICENSE) · [Attribution](NOTICE)
