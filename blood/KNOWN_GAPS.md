# Blood `v0.0.28` Pre-Alpha Findings & Known Gaps

This document tracks compiler, stdlib, and tooling limitations encountered while porting NeDO-Metal to Blood `v0.0.28` on Apple Silicon macOS, together with the clean workarounds used in `blood/`.

## 1. `blood bench` rejects functions with `needs` / `fails`
- **Observation:** `blood bench` requires pure `pub fn bench_*(mut b: std.perf.Bencher) -> u64` signatures and exits with `unsupported_service_needs` if any benchmark declares `needs { ... }` or `fails { ... }`.
- **Workaround:** Pure CPU hot paths (`bench_body_bvh_refit_simd`, `bench_hanging_cloth_elastic_grad_cpu`, `bench_morton_order_4k`) live in `src/bench.blood` for `blood bench`, while Metal GPU benchmarks (`bench network`, `bench two-layers`) are exposed as instrumented CLI subcommands using `std.perf.now_ns()` (which requires no `.Clock` capability).

## 2. Offline `metal` CLI compiler absent; `pkg/gpu` has no hardware Metal backend
- **Observation:** Blood's `pkg/gpu` currently provides a simulator backend only, `pkg/objc` is workspace-only, and macOS hosts without full Xcode Metal toolchain lack the offline `metal` CLI.
- **Workaround:** Implemented a minimal, zero-logic Objective-C ARC bridge (`blood/ffi/metal_bridge.m`, linked via `Ffi.macos` with `-fobjc-arc` and `Foundation`/`Metal`) that compiles standalone `.metal` shaders at runtime via `newLibraryWithSource` (`MTLMathModeSafe` on macOS 15+ / `fastMathEnabled = NO` on macOS 14) and replays flat `@repr(C)` `DispatchCmd` slices from Blood with full live-handle and bounds validation.

## 3. Layer body grammar restrictions
- **Observation:** Inside a `layer` block (`src/gpu.blood`), only typed `let name: Type = ...` bindings, `defer`/`errdefer`, and `fn` implementations are permitted; arbitrary control flow (such as `if ctx == 0u64 { fail ... }`) is rejected at parse time (`expected fn, found if`), and `let` bindings must carry explicit type annotations.
- **Workaround:** Extracted `priv fn init_metal_ctx() -> u64 needs { MetalBridge } fails { GpuError }` and bound `let ctx: u64 = init_metal_ctx()?` in `layer MetalGpu`.

## 4. `Shared.with_mutex` closures and `fail` propagation
- **Observation:** When using `fail GpuError` inside a `state.with_mutex { mut s => ... }` closure in `layer FakeGpu` and applying `?` to the `with_mutex` call, `blood check` rejected `?` with `type_mismatch: ? needs a call that can fail` when the closure's failure type wasn't explicitly inferred on `with_mutex`.
- **Workaround:** Returned `Result<T, GpuError>` from the `with_mutex` closure and propagated with `?` immediately outside the lock, which also ensures the mutex is released before error propagation.

## 5. Multi-error `catch` with enum error types
- **Observation:** Struct-style wildcard patterns like `GpuError { .. }` are rejected for `enum` error types (`unsupported_pattern`), requiring either listing every variant with `|`, catching a single error type with a binder `e => ...`, or splitting fallible calls across separate `catch` blocks.
- **Workaround:** Split CLI steps into per-call concrete `catch` handlers in `src/main.blood` so every error prints its exact variant, Metal shader compiler log, checksum mismatch, or failing step number while passing `blood lint` with 0 `silent_catch` findings.

## 6. Linear values with `errdefer` + later move (`PipeChild`, `Vec.push_linear`, `Option<Fd>`)
- **Observation:**
  - Registering `errdefer` on a linear value (`PipeChild` or `GpuBuf`) and later consuming it via `close_exit()` or `Vec.push_linear(move buf)` triggers `use_after_move`, because `errdefer` stays armed if a subsequent expression in the same scope fails.
  - Reassigning a mutable `Option<std.os.Fd>` (`pos_fd_opt = .Some(move fd)`) triggers `linear_not_consumed` on the overwritten `.None` value.
- **Workaround:** Handle `PipeChild` errors inline before `close_exit()?`; push linear `GpuBuf`s into a `defer Vec.drain_with`-managed linear `Vec` immediately upon creation (`src/bench.blood`); bind `let pos_fd_opt: Option<std.os.Fd> = if ... { .Some(move fd) } else { .None }` in a single expression (`src/two_layers.blood`). In all three cases, the ownership checker caught real subtle leak/double-free edge cases at compile time.

## 7. No `bitcast` / slice-reinterpretation from `[f32]` to `[u8]` in `std`
- **Observation:** Without a zero-copy `[f32] -> [u8]` view cast in `std`, uploading/downloading large vertex arrays via byte slices initially required element-by-element `Bytes.push_u32_le` / `Reader.u32_le` loops, adding noticeable per-step host overhead.
- **Workaround:** Exposed generic typed slice `memcpy` helpers (`nedo_metal_upload_{f32,i32,u32}`, `nedo_metal_download_{f32,i32,u32}`) on `MetalBridge` and `Gpu`, keeping the bridge 100% generic while achieving single-`memcpy` transfers over Apple Silicon unified memory.

## 8. `blood build --opt 3` compilation time & default 30s test timeout
- **Observation:** Full `--opt 3` LLVM optimization of the 13-module Blood package takes ~3 minutes on M3 Max (whereas `blood check` and `blood lint` finish in < 2 seconds). Under `blood test --engine native`, parallel runtime Metal shader compilation across 18 native tests can occasionally exceed the default 30-second per-test timeout under load.
- **Workaround:** Use `blood check && blood lint && blood test --engine native --timeout 90` for verification and `blood build --opt 3 -o nedo-metal-blood` for release builds.
