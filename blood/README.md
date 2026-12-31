# NeDO-Metal in Blood (`v0.0.28`)

A genuine, native **Blood** (`v0.0.28`) + Apple Silicon **Metal** port of [NeDO-Metal](../README.md) with **zero Python, MLX, PyTorch, or Warp dependencies at runtime**.

## Architecture

- **Thin, dumb Objective-C ARC Metal bridge** ([ffi/metal_bridge.m](ffi/metal_bridge.m)): Exposes only generic low-level Metal primitives via `extern service MetalBridge` (device/queue lifecycle, runtime `newLibraryWithSource` shader compilation with explicit `MTLMathModeSafe` / macOS 14 fallback, pipeline creation, shared `MTLBuffer` allocation and typed `memcpy` transfers, and flat `@repr(C)` synchronous `DispatchCmd` compute/blit batch replay). Assigns monotonically increasing, never-reused `uint64_t` handle IDs (never raw object pointers), and validates handle liveness, strict buffer offsets (`offset < length`), non-zero dispatch dimensions, inline byte limits (<=64B), buffer slot limits (<=12), and blit ranges before encoding. Contains **zero** physics, neural-network, BVH, collision, or solver logic.
- **Typed Blood `Gpu` service & compile-time `linear` handles** ([src/gpu.blood](src/gpu.blood)):
  - `GpuLib`, `GpuPipe`, and `GpuBuf` are `linear struct` types and `DispatchCmd` is an opaque descriptor with **private** fields — Blood's ownership checker enforces explicit destruction on every normal and error exit path (via `defer` / `errdefer`), and command builders (`cmd_compute`, `cmd_bind`, `cmd_bind_offset`, `cmd_blit_fill`, `cmd_blit_copy`, `cmd_push_*`) take borrowed linear handles and return `GpuError.InvalidCommand` on any limit, zero-dimension, or bounds violation. Submissions are synchronous-only (`Gpu.submit_batch(cmds)`).
  - All neural and solver orchestration declares `needs { Gpu } fails { GpuError }`, enabling fast, hardware-free orchestration & negative-guard tests via the in-memory `FakeGpu` / `FakeGpuInspect` layer (`provide { FakeGpu }`) alongside native Metal hardware tests (`blood test --engine native --timeout 90`).
- **Standalone Metal shaders** ([shaders/](shaders/)): All 11 `.metal` fragments and inline Python kernels extracted into 6 standalone, runtime-compiled `.metal` libraries — **all compiled with `safe_math = true` (`MTLMathModeSafe`)** — with explicit constant parameter structs and packed 3-float position storage (12-byte stride):
  - [shaders/network_fp32.metal](shaders/network_fp32.metal): Hanging-cloth FP32 96-channel graph optimizer (RMS, exact SiLU, 2-region FP32 `erf` GELU, LayerNorm, neighbor mean, pooling, scale head).
  - [shaders/network_fp16.metal](shaders/network_fp16.metal): Two-layers FP16 hidden layers & direction head with **strict FP32 accumulation** via tiled `32×64` Apple Silicon `simdgroup_half8x8 -> simdgroup_float8x8` GEMM, MLX-matching SIMD LayerNorm (`#pragma clang fp reassociate(off)`), 8-part FP16 neighbor reduction, two-pass pooling (`N >= 8192`), and FP32 scale controller.
  - [shaders/body_query.metal](shaders/body_query.metal): Signed closest-point body BVH traversal (Warp 1.18.0 watertight ray test, `#pragma clang fp contract(off)`).
  - [shaders/cloth_search.metal](shaders/cloth_search.metal): Cloth Morton BVH leaf/level refit, right-first stackless VT/EE pair enumeration, parallel block prefix sum, and pair packing. Contact refreshes batch VT+EE refit/search/scan into 1 GPU wait and VT+EE pack + reference copy into a 2nd wait (2 waits total per refresh).
  - [shaders/elastic_forces.metal](shaders/elastic_forces.metal): Stretching & binary64-guarded Darwin-exact `atan2f` bending gradients, CSR gather, moving-body vertex contact/friction, cloth VT/EE contact linked-list scatter, and deterministic sorted valence-unlimited accumulation.
  - [shaders/resident_dat.metal](shaders/resident_dat.metal): Device-resident Divide & Truncate (DAT) bounding boxes, atomic float-as-uint min clipping, displacement budget enforcement, and atomic refresh signaling.
- **Native Blood loaders, CPU BVH, incremental persistence, and software rasterizer** (using only Blood `std`):
  - [src/safetensors.blood](src/safetensors.blood) & [src/shaders.blood](src/shaders.blood): Bounded, overflow-checked checkpoint parser validating all 24 FP32 tensors, plus executable-relative (`std.os.argv0_bytes()`) and `--assets-dir` / `--checkpoint` discovery so `nedo-metal-blood` runs from any working directory.
  - [src/npy_npz.blood](src/npy_npz.blood): Native ZIP/NPZ reader (`std.compress.deflate.inflate_raw`), bounded NPY reader/writer, SHA-256 verification (`std.crypto.sha256` + `std.enc.hex_32`), and injection-safe scene fetcher (`curl`/`tar` via positional args + temp-dir cleanup).
  - [src/two_layers.blood](src/two_layers.blood): Preallocates `positions.npy` and streams each saved frame incrementally to disk via `write_at` + ordered `sync`, rejecting existing `--rollout-dir` by default unless `--overwrite` is passed.
  - [src/body_bvh.blood](src/body_bvh.blood): Native Blood CPU BVH builder, per-step `simd<f32, 4>` bottom-up refit, `f64` watertight ambiguous-ray CPU fallback, and moving-body contact plane assembly.
  - [src/render.blood](src/render.blood): Native Blood Z-buffered triangle rasterizer piping raw RGB24 frames to `ffmpeg` via linear `std.sys.PipeChild`.

## Full 4,040-Step Two-Layers Verification & CGAL Audit (Apple M3 Max)

Recorded in [benchmarks/two-layers-m3max.json](benchmarks/two-layers-m3max.json) with `safe_math = true` across all 6 Metal shader libraries, 5 iterations/step, 405 saved frames (stride 10), and audited independently with [../benchmarks/audit_two_layers.py](../benchmarks/audit_two_layers.py) (`libigl` CGAL):

| Metric | Python/MLX/Warp (M3 Max) | Native Blood (`v0.0.28`) + Metal |
|---|---:|---:|
| Simulation time (4,040 steps, 5 iters) | 282.06 s | **132.03 s** (**6.12 effective FPS**) |
| Contact refreshes | 10,035 | **9,718** |
| CGAL self-intersection frames (of 405) | 0 (mean 0.0, max 0) | **0 (mean 0.0, max 0)** |
| CGAL inter-layer frames (of 405) | 0 (mean 0.0, max 0) | **0 (mean 0.0, max 0)** |
| CGAL body-intersection frames (of 405) | 28 (mean 1.48, max 77) | **15 (mean 0.533, max 46)** |

*Note: Multi-layer cloth contact trajectories over 4,040 steps exhibit single-run chaotic sensitivity to FP16 rounding; both runs maintain 0 self and 0 inter-layer intersections and comparable low body-contact counts.*

## Prerequisites

- Apple Silicon Mac running macOS 14+ (tested on Apple M3 Max, macOS 27.3)
- Blood `v0.0.28` (`export PATH="$HOME/.blood/bin:$PATH"`)
- `ffmpeg` (for MP4 encoding; omit with `--no-render` if only writing rollouts) and `curl`/`tar` (for first-run scene fetch)

## Build, Test, Parity, Demo & Benchmark Commands

All commands below assume `export PATH="$HOME/.blood/bin:$PATH"`.

### Check, lint, native test suite, and release build

```sh
cd blood
blood check
blood lint
blood test --engine native --timeout 90
blood build --opt 3 -o nedo-metal-blood
```

### Executable numerical parity suite (vs Python/MLX/Warp)

```sh
uv run --locked --python 3.12 --extra garments --extra intersections --extra verify \
  python blood/scripts/verify_parity.py --regenerate
```

Verifies: (1) all 24 checkpoint tensor SHA-256 hashes + CWD-independent discovery from `/tmp`, (2) hanging-cloth 30 step-1 updates + both 16-iteration recurrent histories (free & two-pin, including zero-gradient step) at `atol=1e-6, rtol=1e-4` + 30-step rollout, (3) garment FP16 partial tiles (`131` & `8,193` verts) + 5 real step-1 inputs (`<= 4e-5 m`), (4) independent Warp moving-body query & `f64` fallback parity across refits, (5) real-scene initial VT/EE pair counts and exact ordering (`66,094` VT / `191,503` EE), (6) all 15 `(kind, gap)` `resident_dat` cases + trust-budget-without-pairs vs Warp (`0.0` max error), and (7) 30-step `two-layers` rollout parity, `--rollout-dir` overwrite guard, and real-input `bench network`.

### Run demos (from any working directory)

```sh
# Contact-free hanging cloth (17x17, 300 steps, 30 iterations/step)
./blood/nedo-metal-blood demo hanging-cloth --output outputs/blood-hanging-cloth.mp4

# Two-layers stair-climbing garment (23,059 verts, 45,411 tris; quick 30-step preview)
./blood/nedo-metal-blood demo two-layers \
  --data outputs/nedo-examples/two-layers \
  --output outputs/blood-two-layers-30.mp4 \
  --rollout-dir outputs/blood-two-layers-30-rollout \
  --steps 30 \
  --iterations 5

# Full 4,040-step two-layers rollout (add --no-render to skip MP4 encoding, --overwrite to replace existing dir)
./blood/nedo-metal-blood demo two-layers \
  --data outputs/nedo-examples/two-layers \
  --rollout-dir outputs/blood-two-layers-full-rollout \
  --output outputs/blood-two-layers.mp4 \
  --iterations 5
```

### Run benchmarks

```sh
# Pure CPU benchmarks (SIMD BVH refit, hanging-cloth elastic grad, 4K Morton sort)
(cd blood && blood bench)

# Instrumented GPU network benchmark (replays the 5 real step-1 inputs, std.perf.now_ns())
./blood/nedo-metal-blood bench network --data outputs/nedo-examples/two-layers --runs 10

# Instrumented GPU two-layers solver benchmark (std.perf.now_ns(), excludes loading/video)
./blood/nedo-metal-blood bench two-layers --data outputs/nedo-examples/two-layers --steps 100 --iterations 5
```

## Attribution

All algorithms, pretrained weights, and adapted Metal kernels retain the original Apache-2.0 and MIT attributions documented in [../NOTICE](../NOTICE) and [../LICENSE](../LICENSE).
