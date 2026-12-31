//! Safe Metal GPU abstraction isolating all Objective-C / Metal FFI `unsafe` code.
//!
//! # Soundness Model
//! - All GPU work executes strictly synchronously via crate-internal [`submit_sync`], which
//!   encodes a [`CommandBatch`], commits it, and blocks on `waitUntilCompleted()` before returning.
//! - Low-level shader compilation and untyped Metal command encoding (`compile_library`, `pipeline`,
//!   `CommandBatch`, `submit_sync`) are `pub(crate)`, so external safe code can only invoke vetted
//!   crate shaders through typed APIs that require `&mut Buffer<T>` for every GPU-written output.
//! - Inside the crate, [`CommandBatch`] separates read-only [`CommandBatch::set_buffer_read`]
//!   (`&Buffer<T>`) from writable [`CommandBatch::set_buffer_write`] (`&mut Buffer<T>`), so Rust's
//!   borrow checker statically prevents aliasing a live CPU slice (`Buffer::as_slice`) with a
//!   GPU write.
//! - [`CommandBatch`] retains strong references to every bound `MTLBuffer` until after GPU
//!   completion, and its [`Drop`] impl guarantees `endEncoding()` is always called even on
//!   early error returns or unwinds.
//!
//! ```compile_fail
//! use nedo_metal_rs::gpu::GpuDevice;
//! use nedo_metal_rs::network::{Fp32Network, GpuGraph, GpuHistory};
//! use nedo_metal_rs::weights::{CheckpointWeights, default_checkpoint_path};
//!
//! # fn main() -> anyhow::Result<()> {
//! let mut gpu = GpuDevice::new()?;
//! let weights = CheckpointWeights::load(&default_checkpoint_path()?)?;
//! let mut net = Fp32Network::new(&mut gpu, &weights, 2)?;
//! let graph = GpuGraph::from_edges(&gpu, &[[0, 1]], 2)?;
//! let hist = GpuHistory::initial(&gpu, 2)?;
//! let grad = gpu.alloc_zeroed::<f32>(6)?;
//! let pinned = gpu.alloc_zeroed::<u8>(2)?;
//! let mut update_out = gpu.alloc_zeroed::<f32>(6)?;
//! let mut raw_out = gpu.alloc_zeroed::<f32>(6)?;
//! let mut ls_out = gpu.alloc_zeroed::<f32>(3)?;
//!
//! // Holding a live CPU slice view across a GPU write is rejected at compile time:
//! let view = update_out.as_slice();
//! net.forward_sync(
//!     &gpu, &grad, &hist.prev_grad, &hist.prev_update, &hist.log_scale,
//!     &pinned, &graph, &mut update_out, &mut raw_out, &mut ls_out,
//! )?;
//! println!("{:?}", view);
//! # Ok(())
//! # }
//! ```

use std::collections::HashMap;
use std::marker::PhantomData;
use std::ptr::NonNull;

use anyhow::{Context, Result, anyhow, bail, ensure};
use bytemuck::Pod;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{msg_send, sel};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLLibrary, MTLMathMode, MTLResourceOptions, MTLSize,
};

/// Owns the default Apple Silicon Metal device and its command queue.
pub struct GpuDevice {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipelines: HashMap<(String, String), Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    libraries: HashMap<String, Retained<ProtocolObject<dyn MTLLibrary>>>,
}

impl GpuDevice {
    /// Acquire the system default Metal GPU and create a command queue.
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| anyhow!("No Metal GPU device available on this system"))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| anyhow!("Failed to create Metal command queue"))?;
        Ok(Self {
            device,
            queue,
            pipelines: HashMap::new(),
            libraries: HashMap::new(),
        })
    }

    /// Return the Metal GPU device name (e.g. "Apple M3 Max").
    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    /// Compile all 7 bundled NeDO-Metal shader libraries under explicit safe math mode.
    pub fn compile_all_bundled_shaders(&mut self) -> Result<()> {
        self.compile_library("network_fp32", crate::network::NETWORK_FP32_SHADER)?;
        self.compile_library("network_fp16", crate::network::NETWORK_FP16_SHADER)?;
        self.compile_library("elastic", crate::hanging_cloth::ELASTIC_SHADER)?;
        self.compile_library("gpu_forces", crate::two_layers::GPU_FORCES_SHADER)?;
        self.compile_library("search", crate::two_layers::SEARCH_SHADER)?;
        self.compile_library("resident_dat", crate::two_layers::RESIDENT_DAT_SHADER)?;
        self.compile_library("body_query", crate::body_bvh::BODY_QUERY_SHADER)?;
        Ok(())
    }

    /// Compile a Metal Shading Language source string at runtime with explicit safe math mode
    /// (`MTLMathMode::Safe` on macOS 15+, falling back to `fastMathEnabled = false` on macOS 14)
    /// and register it under `lib_name`.
    pub(crate) fn compile_library(&mut self, lib_name: &str, source: &str) -> Result<()> {
        if self.libraries.contains_key(lib_name) {
            return Ok(());
        }
        let lib = objc2::rc::autoreleasepool(|_| -> Result<_> {
            let ns_source = NSString::from_str(source);
            let options = MTLCompileOptions::new();
            // Runtime check so macOS 14 (which lacks `setMathMode:`) falls back cleanly
            // to `setFastMathEnabled(false)`, while macOS 15+ uses `MTLMathMode::Safe`.
            // SAFETY: `options` is a valid `MTLCompileOptions` NSObject; `respondsToSelector:`
            // is a standard read-only NSObject query.
            let has_math_mode: bool =
                unsafe { msg_send![&*options, respondsToSelector: sel!(setMathMode:)] };
            if has_math_mode {
                options.setMathMode(MTLMathMode::Safe);
            } else {
                #[allow(deprecated)]
                options.setFastMathEnabled(false);
            }
            self.device
                .newLibraryWithSource_options_error(&ns_source, Some(&options))
                .map_err(|err| anyhow!("Metal shader compile failed ({lib_name}): {err:?}"))
        })?;
        self.libraries.insert(lib_name.to_string(), lib);
        Ok(())
    }

    /// Retrieve (or build and cache) a compute pipeline state for `fn_name` inside `lib_name`.
    pub(crate) fn pipeline(&mut self, lib_name: &str, fn_name: &str) -> Result<Pipeline> {
        let key = (lib_name.to_string(), fn_name.to_string());
        if !self.pipelines.contains_key(&key) {
            let lib = self
                .libraries
                .get(lib_name)
                .ok_or_else(|| anyhow!("Metal library '{lib_name}' not compiled"))?;
            let pso = objc2::rc::autoreleasepool(|_| -> Result<_> {
                let ns_fn = NSString::from_str(fn_name);
                let func = lib.newFunctionWithName(&ns_fn).ok_or_else(|| {
                    anyhow!("Metal kernel function '{fn_name}' not found in '{lib_name}'")
                })?;
                self.device
                    .newComputePipelineStateWithFunction_error(&func)
                    .map_err(|err| {
                        anyhow!(
                            "Failed to create compute pipeline '{lib_name}::{fn_name}': {err:?}"
                        )
                    })
            })?;
            self.pipelines.insert(key.clone(), pso);
        }
        Ok(Pipeline {
            pso: self.pipelines[&key].clone(),
        })
    }

    /// Allocate a zero-initialized shared-memory GPU buffer for `len` elements of `T`.
    /// Allocates at least 4 bytes so zero-length slices still hold a valid Metal buffer.
    pub fn alloc_zeroed<T: Pod>(&self, len: usize) -> Result<Buffer<T>> {
        let elem_size = std::mem::size_of::<T>();
        ensure!(elem_size > 0, "Zero-sized GPU buffers are not supported");
        let byte_len = len
            .checked_mul(elem_size)
            .ok_or_else(|| anyhow!("GPU buffer byte size overflow (len={len}, elem={elem_size})"))?;
        ensure!(
            byte_len <= isize::MAX as usize,
            "GPU buffer byte size {byte_len} exceeds Rust slice limit"
        );
        let alloc_bytes = byte_len.max(4);
        let max_len = self.device.maxBufferLength();
        if max_len > 0 && alloc_bytes > max_len {
            bail!(
                "Requested GPU buffer size {alloc_bytes} exceeds device maxBufferLength {max_len}"
            );
        }
        let raw = self
            .device
            .newBufferWithLength_options(alloc_bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| anyhow!("Failed to allocate Metal buffer of {alloc_bytes} bytes"))?;
        let ptr_addr = raw.contents().as_ptr() as usize;
        ensure!(
            ptr_addr.is_multiple_of(std::mem::align_of::<T>()),
            "Metal buffer pointer {ptr_addr:#x} is not aligned to {}",
            std::mem::align_of::<T>()
        );
        // SAFETY: `StorageModeShared` buffer is CPU-accessible, freshly allocated with no other
        // references, and has `alloc_bytes` writable bytes.
        unsafe {
            std::ptr::write_bytes(raw.contents().as_ptr() as *mut u8, 0, alloc_bytes);
        }
        Ok(Buffer {
            raw,
            len,
            cap: len,
            alloc_bytes,
            _marker: PhantomData,
        })
    }

    /// Allocate a shared-memory GPU buffer initialized from a host slice.
    pub fn buffer_from_slice<T: Pod>(&self, data: &[T]) -> Result<Buffer<T>> {
        let mut buf = self.alloc_zeroed::<T>(data.len())?;
        buf.write_slice(data);
        Ok(buf)
    }

    fn begin_batch(&self) -> Result<CommandBatch> {
        let cmd = self
            .queue
            .commandBuffer()
            .ok_or_else(|| anyhow!("Failed to create Metal command buffer"))?;
        let encoder = cmd
            .computeCommandEncoder()
            .ok_or_else(|| anyhow!("Failed to create Metal compute command encoder"))?;
        Ok(CommandBatch {
            cmd,
            encoder,
            retained_buffers: Vec::new(),
            ended: false,
        })
    }
}

/// Handle to a compiled Metal compute pipeline state.
#[derive(Clone)]
pub(crate) struct Pipeline {
    pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

/// Safe typed wrapper around a `StorageModeShared` Metal buffer.
pub struct Buffer<T: Pod> {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
    cap: usize,
    alloc_bytes: usize,
    _marker: PhantomData<T>,
}

impl<T: Pod> Buffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn byte_len(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }

    /// Ensure capacity is at least `new_len` (atomically reallocating if needed) and set logical length.
    /// If allocation fails, `self` is left completely unchanged.
    pub fn ensure_len(&mut self, gpu: &GpuDevice, new_len: usize) -> Result<()> {
        if new_len > self.cap {
            let replacement = gpu.alloc_zeroed::<T>(new_len)?;
            *self = replacement;
        } else {
            self.len = new_len;
        }
        Ok(())
    }

    /// View buffer contents on CPU (sound because all GPU writes require `&mut Buffer<T>` and run synchronously).
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            return &[];
        }
        let bytes = self.byte_len();
        assert!(self.len <= self.cap && bytes <= self.alloc_bytes);
        let ptr = self.raw.contents().as_ptr() as *const T;
        assert!((ptr as usize).is_multiple_of(std::mem::align_of::<T>()));
        // SAFETY: Buffer is `StorageModeShared`, no GPU command buffer is in flight, pointer is
        // aligned for `T: Pod`, and `self.len * size_of::<T>() <= self.alloc_bytes <= isize::MAX`.
        unsafe { std::slice::from_raw_parts(ptr, self.len) }
    }

    /// Mutable CPU view of buffer contents (sound because all GPU execution is synchronous).
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            return &mut [];
        }
        let bytes = self.byte_len();
        assert!(self.len <= self.cap && bytes <= self.alloc_bytes);
        let ptr = self.raw.contents().as_ptr() as *mut T;
        assert!((ptr as usize).is_multiple_of(std::mem::align_of::<T>()));
        // SAFETY: Buffer is `StorageModeShared`, uniquely borrowed via `&mut self`, no GPU command
        // buffer is in flight, pointer is aligned for `T: Pod`, and byte range is in bounds.
        unsafe { std::slice::from_raw_parts_mut(ptr, self.len) }
    }

    /// Copy host slice into buffer (panics if lengths differ).
    pub fn write_slice(&mut self, data: &[T]) {
        assert_eq!(data.len(), self.len, "Buffer::write_slice length mismatch");
        if !data.is_empty() {
            self.as_mut_slice().copy_from_slice(data);
        }
    }

    /// Copy buffer contents to a new `Vec<T>`.
    pub fn read_vec(&self) -> Vec<T> {
        self.as_slice().to_vec()
    }

    /// Fill buffer with zero bytes.
    pub fn fill_zero(&mut self) {
        if self.len == 0 {
            return;
        }
        let bytes = self.byte_len();
        assert!(bytes <= self.alloc_bytes);
        // SAFETY: Uniquely borrowed shared buffer, no GPU work in flight, `bytes <= self.alloc_bytes`.
        unsafe {
            std::ptr::write_bytes(self.raw.contents().as_ptr() as *mut u8, 0, bytes);
        }
    }

    /// Fill every element with `val`.
    pub fn fill(&mut self, val: T) {
        self.as_mut_slice().fill(val);
    }
}

/// Command batch encoding one or more Metal compute dispatches into a single command buffer.
/// Crate-internal and created exclusively inside [`submit_sync`]; guarantees `endEncoding()` via `Drop`.
pub(crate) struct CommandBatch {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    retained_buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    ended: bool,
}

impl Drop for CommandBatch {
    fn drop(&mut self) {
        if !self.ended {
            self.encoder.endEncoding();
            self.ended = true;
        }
    }
}

impl CommandBatch {
    pub(crate) fn set_pipeline(&mut self, pipeline: &Pipeline) {
        self.encoder.setComputePipelineState(&pipeline.pso);
    }

    /// Bind a read-only GPU buffer at `index` (offset 0).
    pub(crate) fn set_buffer_read<T: Pod>(&mut self, index: usize, buffer: &Buffer<T>) {
        self.retained_buffers.push(buffer.raw.clone());
        // SAFETY: `buffer.raw` is retained until GPU completion and offset 0 is always valid.
        unsafe {
            self.encoder
                .setBuffer_offset_atIndex(Some(&buffer.raw), 0, index);
        }
    }

    /// Bind a writable GPU buffer at `index` (offset 0). Taking `&mut Buffer<T>` ensures
    /// Rust's borrow checker statically forbids any live CPU slice alias during the GPU write.
    pub(crate) fn set_buffer_write<T: Pod>(&mut self, index: usize, buffer: &mut Buffer<T>) {
        self.retained_buffers.push(buffer.raw.clone());
        // SAFETY: `buffer.raw` is uniquely borrowed and retained until GPU completion.
        unsafe {
            self.encoder
                .setBuffer_offset_atIndex(Some(&buffer.raw), 0, index);
        }
    }

    /// Bind a read-only GPU buffer at a validated non-empty, aligned byte offset (`byte_offset < byte_len`).
    #[allow(dead_code)]
    pub(crate) fn set_buffer_offset_read<T: Pod>(
        &mut self,
        index: usize,
        buffer: &Buffer<T>,
        byte_offset: usize,
    ) -> Result<()> {
        let byte_len = buffer.byte_len();
        ensure!(
            byte_offset < byte_len,
            "Buffer offset {byte_offset} out of bounds for buffer of {byte_len} bytes"
        );
        ensure!(
            byte_offset.is_multiple_of(std::mem::align_of::<T>()),
            "Buffer offset {byte_offset} is not aligned to {}",
            std::mem::align_of::<T>()
        );
        self.retained_buffers.push(buffer.raw.clone());
        // SAFETY: `buffer.raw` is retained until GPU completion and `byte_offset < byte_len`.
        unsafe {
            self.encoder
                .setBuffer_offset_atIndex(Some(&buffer.raw), byte_offset, index);
        }
        Ok(())
    }

    /// Bind a writable GPU buffer at a validated non-empty, aligned byte offset (`byte_offset < byte_len`).
    #[allow(dead_code)]
    pub(crate) fn set_buffer_offset_write<T: Pod>(
        &mut self,
        index: usize,
        buffer: &mut Buffer<T>,
        byte_offset: usize,
    ) -> Result<()> {
        let byte_len = buffer.byte_len();
        ensure!(
            byte_offset < byte_len,
            "Buffer offset {byte_offset} out of bounds for buffer of {byte_len} bytes"
        );
        ensure!(
            byte_offset.is_multiple_of(std::mem::align_of::<T>()),
            "Buffer offset {byte_offset} is not aligned to {}",
            std::mem::align_of::<T>()
        );
        self.retained_buffers.push(buffer.raw.clone());
        // SAFETY: `buffer.raw` is uniquely borrowed, retained until GPU completion, and offset is valid.
        unsafe {
            self.encoder
                .setBuffer_offset_atIndex(Some(&buffer.raw), byte_offset, index);
        }
        Ok(())
    }

    pub(crate) fn set_bytes<T: Pod>(&mut self, index: usize, value: &T) {
        let bytes = bytemuck::bytes_of(value);
        assert!(
            bytes.len() <= 4096,
            "Metal setBytes payload ({} bytes) exceeds 4 KiB limit",
            bytes.len()
        );
        let ptr = NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void)
            .expect("stack value pointer is non-null");
        // SAFETY: Metal copies `bytes.len()` bytes immediately during encoding.
        unsafe {
            self.encoder.setBytes_length_atIndex(ptr, bytes.len(), index);
        }
    }

    /// Dispatch a 1D non-uniform grid of `threads` threads with threadgroup size `tg_size`.
    pub(crate) fn dispatch_1d(&mut self, threads: usize, tg_size: usize) {
        if threads == 0 {
            return;
        }
        let grid = MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        };
        let tg = MTLSize {
            width: tg_size.min(threads).max(1),
            height: 1,
            depth: 1,
        };
        self.encoder.dispatchThreads_threadsPerThreadgroup(grid, tg);
    }

    /// Dispatch explicit threadgroups `(gx, gy, gz)` of size `(tx, ty, tz)`.
    pub(crate) fn dispatch_threadgroups(
        &mut self,
        groups: (usize, usize, usize),
        threads_per_group: (usize, usize, usize),
    ) {
        if groups.0 == 0 || groups.1 == 0 || groups.2 == 0 {
            return;
        }
        let grid = MTLSize {
            width: groups.0,
            height: groups.1,
            depth: groups.2,
        };
        let tg = MTLSize {
            width: threads_per_group.0,
            height: threads_per_group.1,
            depth: threads_per_group.2,
        };
        self.encoder
            .dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
    }

    fn commit_and_wait(mut self) -> Result<()> {
        self.encoder.endEncoding();
        self.ended = true;
        self.cmd.commit();
        self.cmd.waitUntilCompleted();
        if let Some(err) = self.cmd.error() {
            return Err(anyhow!("Metal command buffer execution failed: {err:?}"));
        }
        Ok(())
    }
}

/// Encode a compute batch, commit it, and block until GPU completion inside an autorelease pool.
/// If `encode` returns an error or panics, [`CommandBatch::drop`] ends the encoder cleanly
/// without committing.
pub(crate) fn submit_sync<F>(gpu: &GpuDevice, encode: F) -> Result<()>
where
    F: FnOnce(&mut CommandBatch) -> Result<()>,
{
    objc2::rc::autoreleasepool(|_| {
        let mut batch = gpu.begin_batch().context("begin Metal command batch")?;
        encode(&mut batch)?;
        batch.commit_and_wait()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_buffer_offset_rejects_end_and_misaligned_and_drop_ends_encoder() {
        let gpu = GpuDevice::new().expect("Metal device required");
        let mut buf = gpu.alloc_zeroed::<f32>(4).unwrap(); // 16 bytes
        let empty = gpu.alloc_zeroed::<f32>(0).unwrap();

        // Early error inside submit_sync must end encoding cleanly via Drop without aborting.
        let res = submit_sync(&gpu, |batch| {
            // offset == byte_len must be rejected
            assert!(batch.set_buffer_offset_read(0, &buf, 16).is_err());
            assert!(batch.set_buffer_offset_write(0, &mut buf, 16).is_err());
            // misaligned offset must be rejected
            assert!(batch.set_buffer_offset_read(0, &buf, 2).is_err());
            // empty buffer has byte_len == 0, so even offset 0 is rejected for offset binding
            assert!(batch.set_buffer_offset_read(0, &empty, 0).is_err());
            // valid in-bounds aligned offset succeeds
            assert!(batch.set_buffer_offset_read(0, &buf, 12).is_ok());
            assert!(batch.set_buffer_offset_write(1, &mut buf, 4).is_ok());
            bail!("intentional error to test CommandBatch::drop")
        });
        assert!(res.is_err());
    }
}
