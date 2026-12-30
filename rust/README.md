# NeDO-Metal in Native Rust (`nedo-metal-rs`)

A genuine, native **Rust + Apple Silicon Metal** implementation of NeDO-Metal with **zero Python, MLX, PyTorch, or Warp runtime dependencies**.

## Architecture

| Path | Responsibility |
| :--- | :--- |
| `rust/src/gpu/mod.rs` | Safe typed `Buffer<T>`, `GpuDevice`, pipeline cache, and `CommandBatch` over `objc2-metal`. **All `unsafe` FFI code is isolated here** (7 small blocks, ~21 lines). Compiles standalone `.metal` shaders at runtime with `MTLMathMode::Safe`. |
| `rust/shaders/` | 7 standalone Metal Shading Language files (`network_fp32.metal`, `network_fp16.metal`, `elastic.metal`, `gpu_forces.metal`, `search.metal`, `resident_dat.metal`, `body_query.metal`) embedded into the binary via `include_str!`, preserving packed 3-float (12-byte stride) positions. |
| `rust/src/weights.rs` | Native `safetensors` checkpoint loader verifying all 24 tensor names, shapes, and F32 values in `checkpoints/nedo.safetensors`. |
| `rust/src/network.rs` | Fixed 96-channel, single-block graph neural optimizer on Metal: full FP32 path for hanging cloth and FP16-hidden / FP32-accumulate (`simdgroup_matrix`) / FP32-state & scale-controller path for two-layers garment. |
| `rust/src/hanging_cloth.rs` | Parameterized analytical stretching (`mu=10, bulk=30, density=0.2`) and signed-dihedral bending (`bend=0.001`) gradients + batched Metal implicit Euler solver. |
| `rust/src/body_bvh.rs` | Native Rust CPU median-split BVH build + per-step bottom-up refit for the 13,776-triangle moving body, Metal signed closest-point traversal, `f64` double-precision Woop watertight ray fallback on ambiguous edge hits, and Rayon-parallel contact-plane assembly. |
| `rust/src/two_layers.rs` | Persistent-buffer Metal two-layers solver: Morton BVH + stackless right-first VT/EE contact search (`MetalPairs`), Metal elastic + body + contact forces (`DeviceForces`), Metal Divide-and-Truncate projection (`ResidentDat`), and single-command-buffer per-iteration batching. |
| `rust/src/npy.rs` · `rust/src/scene.rs` | Zero-`unsafe` native `.npy`/`.npz` (ZIP) reader/writer, SHA-256 verification, and automatic `curl`/`tar` scene fetching. |
| `rust/src/render.rs` | Native Rust z-buffered software triangle rasterizer with Gouraud shading and bitmap HUD piping raw RGB24 frames directly to `ffmpeg`. |
| `rust/src/main.rs` | Single native binary (`nedo-metal-rs`) supporting `demo` and `bench` subcommands. |

## Build & Run

Requires an Apple Silicon Mac (macOS 14+), Rust (`rustc`/`cargo`), and `ffmpeg` in `PATH` (for MP4 encoding).

```sh
# Build optimized native binary
cargo build --release --manifest-path rust/Cargo.toml

# Hanging-cloth demo (300 steps, 30 iterations/step)
./rust/target/release/nedo-metal-rs demo hanging-cloth --output outputs/hanging-cloth.mp4

# Two-layers demo (auto-downloads & SHA-256 verifies scene data if absent)
./rust/target/release/nedo-metal-rs demo two-layers --steps 30 --output outputs/two-layers-preview.mp4
./rust/target/release/nedo-metal-rs demo two-layers --iterations 5 --output outputs/two-layers.mp4

# Benchmarks (clean solver / network wall time, no loading or video encoding)
./rust/target/release/nedo-metal-rs bench network --runs 50
./rust/target/release/nedo-metal-rs bench two-layers --steps 100 --iterations 5
./rust/target/release/nedo-metal-rs bench two-layers --iterations 5
```

## Tests & Numerical Parity

```sh
# Run the full native Rust + Metal test suite (zero Python required)
cargo test --release --manifest-path rust/Cargo.toml -- --nocapture

# Optional: run Python/MLX/Warp numerical parity suite (after generating fixtures in /tmp/nedo_parity_fixtures)
cargo test --release --manifest-path rust/Cargo.toml --test python_parity -- --ignored --nocapture
```

## Attribution

Follows the algorithms, shaders, and licenses documented in the root [NOTICE](../NOTICE) and [LICENSE](../LICENSE). The Metal `erff` minimax rational approximation in `network_fp32.metal` / `network_fp16.metal` uses the classic Sun Microsystems `fdlibm` / FreeBSD `msun` `erff` coefficients.
