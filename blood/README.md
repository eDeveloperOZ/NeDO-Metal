# NeDO-Metal in Blood (`v0.0.28`)

A genuine, native **Blood** (`v0.0.28`) + Apple Silicon **Metal** port of [NeDO-Metal](../README.md) with **zero Python, MLX, PyTorch, or Warp dependencies at runtime**.

## Architecture

- **Thin, dumb Objective-C ARC Metal bridge** ([ffi/metal_bridge.m](ffi/metal_bridge.m)): Exposes only generic low-level Metal primitives via `extern service MetalBridge` (device/queue lifecycle, runtime `newLibraryWithSource` shader compilation with explicit `MTLMathModeSafe` support, pipeline creation, shared `MTLBuffer` allocation and typed `memcpy` transfers, and flat `@repr(C)` `DispatchCmd` compute/blit batch replay). Contains **zero** physics, neural-network, BVH, collision, or solver logic.
- **Typed Blood `Gpu` service & compile-time `linear` handles** ([src/gpu.blood](src/gpu.blood)):
  - `GpuLib`, `GpuPipe`, and `GpuBuf` are `linear struct` types — Blood's ownership checker enforces explicit destruction on every normal and error exit path (via `defer` / `errdefer`), preventing GPU leaks and double-frees at compile time.
  - All neural and solver orchestration declares `needs { Gpu } fails { GpuError }`, enabling fast, hardware-free orchestration tests via the in-memory `FakeGpu` / `FakeGpuInspect` layer (`provide { FakeGpu }`) alongside native Metal hardware tests (`blood test --engine native`).
- **Standalone Metal shaders** ([shaders/](shaders/)): All 11 `.metal` fragments and inline Python kernels extracted into 6 standalone, runtime-compiled `.metal` libraries with explicit constant parameter structs and packed 3-float position storage (12-byte stride):
  - [shaders/network_fp32.metal](shaders/network_fp32.metal): Hanging-cloth FP32 96-channel graph optimizer (RMS, exact SiLU, 2-region FP32 `erf` GELU, LayerNorm, neighbor mean, pooling, scale head).
  - [shaders/network_fp16.metal](shaders/network_fp16.metal): Two-layers FP16 hidden layers & direction head with **strict FP32 accumulation** via tiled `32×64` Apple Silicon `simdgroup_half8x8 -> simdgroup_float8x8` GEMM, MLX-matching SIMD LayerNorm (`#pragma clang fp reassociate(off)`), 8-part FP16 neighbor reduction, two-pass pooling (`N >= 8192`), and FP32 scale controller.
  - [shaders/body_query.metal](shaders/body_query.metal): Signed closest-point body BVH traversal (Warp 1.18.0 watertight ray test, `#pragma clang fp contract(off)`).
  - [shaders/cloth_search.metal](shaders/cloth_search.metal): Cloth Morton BVH leaf/level refit, right-first stackless VT/EE pair enumeration, parallel block prefix sum, and pair packing.
  - [shaders/elastic_forces.metal](shaders/elastic_forces.metal): Stretching & binary64-guarded Darwin-exact `atan2f` bending gradients, CSR gather, moving-body vertex contact/friction, cloth VT/EE contact linked-list scatter, and deterministic sorted valence-unlimited accumulation.
  - [shaders/resident_dat.metal](shaders/resident_dat.metal): Device-resident Divide & Truncate (DAT) bounding boxes, atomic float-as-uint min clipping, displacement budget enforcement, and atomic refresh signaling.
- **Native Blood loaders, CPU BVH, and software rasterizer** (using only Blood `std`):
  - [src/safetensors.blood](src/safetensors.blood): Bounded, overflow-checked native parser validating all 24 FP32 tensors in `checkpoints/nedo.safetensors`.
  - [src/npy_npz.blood](src/npy_npz.blood): Native ZIP/NPZ reader (`std.compress.deflate.inflate_raw`), bounded NPY reader/writer, SHA-256 verification (`std.crypto.sha256` + `std.enc.hex_32`), and scene fetcher (`curl`/`tar`).
  - [src/body_bvh.blood](src/body_bvh.blood): Native Blood CPU BVH builder, per-step `simd<f32, 4>` bottom-up refit, `f64` watertight ambiguous-ray CPU fallback, and moving-body contact plane assembly.
  - [src/render.blood](src/render.blood): Native Blood Z-buffered triangle rasterizer piping raw RGB24 frames to `ffmpeg` via linear `std.sys.PipeChild`.

## Prerequisites

- Apple Silicon Mac running macOS 15+ (tested on Apple M3 Max, macOS 27.3)
- Blood `v0.0.28` (`export PATH="$HOME/.blood/bin:$PATH"`)
- `ffmpeg` (for MP4 encoding) and `curl`/`tar` (for first-run scene fetch)

## Build, Test, Demo & Benchmark Commands

All commands below assume `export PATH="$HOME/.blood/bin:$PATH"`.

### Check, lint, test, and build

```sh
cd blood
blood check
blood lint
blood test --engine native
blood build --opt 3 -o nedo-metal-blood
```

### Run demos (from repository root)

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

# Full 4,040-step two-layers rollout
./blood/nedo-metal-blood demo two-layers \
  --data outputs/nedo-examples/two-layers \
  --output outputs/blood-two-layers.mp4 \
  --iterations 5
```

### Run benchmarks

```sh
# Pure CPU benchmarks (SIMD BVH refit, hanging-cloth elastic grad, 4K Morton sort)
(cd blood && blood bench)

# Instrumented GPU network benchmark (std.perf.now_ns(), excludes loading)
./blood/nedo-metal-blood bench network --data outputs/nedo-examples/two-layers --runs 10

# Instrumented GPU two-layers solver benchmark (std.perf.now_ns(), excludes loading/video)
./blood/nedo-metal-blood bench two-layers --data outputs/nedo-examples/two-layers --steps 100 --iterations 5
```

## Attribution

All algorithms, pretrained weights, and adapted Metal kernels retain the original Apache-2.0 and MIT attributions documented in [../NOTICE](../NOTICE) and [../LICENSE](../LICENSE).
