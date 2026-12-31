# NeDO-Metal in Native Rust (`nedo-metal-rs`)

A genuine, native **Rust + Apple Silicon Metal** implementation of NeDO-Metal with **zero Python, MLX, PyTorch, or Warp runtime dependencies**.

## Architecture

| Path | Responsibility |
| :--- | :--- |
| `rust/src/gpu/mod.rs` | Sound, strictly synchronous Metal abstraction (`GpuDevice`, typed `Buffer<T>` on `StorageModeShared`, pipeline cache, RAII `CommandBatch` guaranteeing `endEncoding()` on error/unwind). **All `unsafe` FFI code is isolated here** (8 small blocks, ~25 lines; 0 `unsafe` elsewhere). Compiles standalone `.metal` shaders at runtime with `MTLMathMode::Safe` on macOS 15+ and automatic runtime selector fallback to `setFastMathEnabled(false)` on macOS 14. |
| `rust/shaders/` | 7 standalone Metal Shading Language files (`network_fp32.metal`, `network_fp16.metal`, `elastic.metal`, `gpu_forces.metal`, `search.metal`, `resident_dat.metal`, `body_query.metal`) embedded into the binary via `include_str!`, preserving packed 3-float (12-byte stride) positions. |
| `rust/src/weights.rs` | Native `safetensors` checkpoint loader verifying all 24 tensor names, shapes, and F32 values in `checkpoints/nedo.safetensors`. |
| `rust/src/network.rs` | Fixed 96-channel, single-block graph neural optimizer on Metal: full FP32 path for hanging cloth and FP16-hidden / FP32-accumulate (`simdgroup_matrix`) / FP32-state & scale-controller path for two-layers garment. |
| `rust/src/hanging_cloth.rs` | Parameterized analytical stretching (`mu=10, bulk=30, density=0.2`) and signed-dihedral bending (`bend=0.001`) gradients + batched Metal implicit Euler solver. |
| `rust/src/body_bvh.rs` | Native Rust CPU median-split BVH build + per-step bottom-up refit for the 13,776-triangle moving body, Metal signed closest-point traversal, `f64` double-precision Woop watertight ray fallback on ambiguous edge hits, and Rayon-parallel contact-plane assembly. |
| `rust/src/two_layers.rs` | Persistent-buffer Metal two-layers solver: Morton BVH + stackless right-first VT/EE contact search (`MetalPairs`), Metal elastic + body + contact forces (`DeviceForces`), Metal Divide-and-Truncate projection (`ResidentDat`), checked 32-bit shader indexing limits, atomic capacity growth, and single-command-buffer per-iteration batching. |
| `rust/src/npy.rs` · `rust/src/scene.rs` | Zero-`unsafe` native `.npy`/`.npz` (ZIP) reader/writer with preallocated streaming `positions.npy`, SHA-256 verification, automatic `curl`/`tar` scene fetching, first-encounter garment hinge order, and corner-major mass accumulation. |
| `rust/src/render.rs` | Native Rust z-buffered software triangle rasterizer with Gouraud shading and bitmap HUD piping raw RGB24 frames directly to `ffmpeg` (with RAII child/tempdir cleanup). |
| `rust/src/main.rs` | Single native binary (`nedo-metal-rs`) supporting `demo` and `bench` subcommands with early argument and `ffmpeg` validation. |

## Build & Run

Requires an Apple Silicon Mac (macOS 14+), Rust (`rustc`/`cargo`), and `ffmpeg` in `PATH` (for MP4 encoding).

```sh
# Build optimized native binary
cargo build --release --manifest-path rust/Cargo.toml

# Hanging-cloth demo (300 steps, 30 iterations/step)
./rust/target/release/nedo-metal-rs demo hanging-cloth --output outputs/hanging-cloth.mp4

# Two-layers demo (auto-downloads & SHA-256 verifies scene data if absent)
./rust/target/release/nedo-metal-rs demo two-layers --steps 30 --output outputs/two-layers-preview.mp4
./rust/target/release/nedo-metal-rs demo two-layers --iterations 5 --rollout-dir outputs/two-layers-rollout --output outputs/two-layers.mp4

# Benchmarks (clean solver / network wall time, excludes loading and video encoding)
./rust/target/release/nedo-metal-rs bench network --runs 50
./rust/target/release/nedo-metal-rs bench two-layers --steps 100 --iterations 5
./rust/target/release/nedo-metal-rs bench two-layers --iterations 5
```

Note: `--rollout-dir` rejects an existing directory by default (matching Python's `exist_ok=False`); pass `--overwrite` to reuse an existing rollout directory.

## Full 4,040-Step Rollout & Independent CGAL Audit (Apple M3 Max)

Recorded in [rust/benchmarks/two-layers-m3max.json](benchmarks/two-layers-m3max.json) (`nedo-metal-rs demo two-layers --iterations 5`, audited via `benchmarks/audit_two_layers.py`):

| Metric | Value |
| :--- | ---: |
| Total 4,040-step solve time | **67.90 s** (**11.90** effective FPS) |
| Cold first step (step 1) | **58.72 ms** (`0.0587 s`) |
| Steady-state mean (steps 2–4,040) | **16.80 ms/step** (overall mean `16.81 ms/step`) |
| Contact refreshes | **10,034** (Python M3 Max baseline: `10,035`) |
| CGAL self-intersections (405 saved frames) | **0 / 405** (mean `0.0`, max `0`) |
| CGAL inter-layer intersections (405 saved frames) | **0 / 405** (mean `0.0`, max `0`) |
| CGAL cloth–body intersections (405 saved frames) | **20 / 405** frames (mean `0.758`, max `43`; Python M3 Max baseline: `28 / 405`, mean `1.48`, max `77`) |
| `positions.npy` SHA-256 | `bf9875fe617d6fc24a667d4aea5f0f97b2e8a2f6f71a38debb7f82fec3ce2e12` |

## Tests & Numerical Parity

```sh
# Run the full native Rust + Metal test suite (zero Python required; requires cached two-layers data
# under outputs/nedo-examples/two-layers unless NEDO_ALLOW_MISSING_DATASET=1 is set)
cargo test --release --manifest-path rust/Cargo.toml -- --nocapture

# Lint check
cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings

# Generate Python/MLX/Warp reference fixtures and run the full numerical parity suite
uv run --locked --python 3.12 --extra garments \
    python rust/scripts/generate_parity_fixtures.py \
    --data outputs/nedo-examples/two-layers \
    --output /tmp/nedo_parity_fixtures
cargo test --release --manifest-path rust/Cargo.toml --test python_parity -- --ignored --nocapture
```

## Attribution

Follows the algorithms, shaders, and licenses documented in the root [NOTICE](../NOTICE) and [LICENSE](../LICENSE). The Metal `erff` minimax rational approximation in `network_fp32.metal` / `network_fp16.metal` uses the classic Sun Microsystems `fdlibm` / FreeBSD `msun` `erff` coefficients.
