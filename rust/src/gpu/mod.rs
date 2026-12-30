//! Safe Metal GPU abstraction isolating all Objective-C / Metal FFI `unsafe` code.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::ptr::NonNull;

use anyhow::{Context, Result, anyhow};
use bytemuck::Pod;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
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

    /// Compile a Metal Shading Language source string at runtime with explicit safe math mode
    /// (`MTLMathMode::Safe`, disabling fast-math reassociation) and register it under `lib_name`.
    pub fn compile_library(&mut self, lib_name: &str, source: &str) -> Result<()> {
        if self.libraries.contains_key(lib_name) {
            return Ok(());
        }
        let lib = objc2::rc::autoreleasepool(|_| -> Result<_> {
            let ns_source = NSString::from_str(source);
            let options = MTLCompileOptions::new();
            // Explicitly disable fast-math / reassociation where kernels depend on op order.
            options.setMathMode(MTLMathMode::Safe);
            self.device
                .newLibraryWithSource_options_error(&ns_source, Some(&options))
                .map_err(|err| anyhow!("Metal shader compile failed ({lib_name}): {err:?}"))
        })?;
        self.libraries.insert(lib_name.to_string(), lib);
        Ok(())
    }

    /// Retrieve (or build and cache) a compute pipeline state for `fn_name` inside `lib_name`.
    pub fn pipeline(&mut self, lib_name: &str, fn_name: &str) -> Result<Pipeline> {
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
    /// Note: allocates at least 4 bytes so zero-length slices still have a valid Metal buffer.
    pub fn alloc_zeroed<T: Pod>(&self, len: usize) -> Result<Buffer<T>> {
        let byte_len = len.saturating_mul(std::mem::size_of::<T>());
        let alloc_bytes = byte_len.max(4);
        let raw = self
            .device
            .newBufferWithLength_options(alloc_bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| anyhow!("Failed to allocate Metal buffer of {alloc_bytes} bytes"))?;
        // SAFETY: `StorageModeShared` buffer is CPU-accessible and has at least `alloc_bytes` valid bytes.
        unsafe {
            let ptr = raw.contents().as_ptr() as *mut u8;
            std::ptr::write_bytes(ptr, 0, alloc_bytes);
        }
        Ok(Buffer {
            raw,
            len,
            cap: len,
            _marker: PhantomData,
        })
    }

    /// Allocate a shared-memory GPU buffer initialized from a host slice.
    pub fn buffer_from_slice<T: Pod>(&self, data: &[T]) -> Result<Buffer<T>> {
        let mut buf = self.alloc_zeroed::<T>(data.len())?;
        buf.write_slice(data);
        Ok(buf)
    }

    /// Begin a new Metal command batch (command buffer + compute command encoder).
    pub fn begin_batch(&self) -> Result<CommandBatch> {
        let cmd = self
            .queue
            .commandBuffer()
            .ok_or_else(|| anyhow!("Failed to create Metal command buffer"))?;
        let encoder = cmd
            .computeCommandEncoder()
            .ok_or_else(|| anyhow!("Failed to create Metal compute command encoder"))?;
        Ok(CommandBatch { cmd, encoder })
    }

    /// Execute a closure within an Objective-C autorelease pool (keeps temporary Cocoa objects bounded).
    pub fn with_autorelease_pool<R>(&self, f: impl FnOnce() -> R) -> R {
        objc2::rc::autoreleasepool(|_| f())
    }
}

/// Handle to a compiled Metal compute pipeline state.
#[derive(Clone)]
pub struct Pipeline {
    pso: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl Pipeline {
    pub fn max_total_threads_per_threadgroup(&self) -> usize {
        self.pso.maxTotalThreadsPerThreadgroup()
    }

    pub fn thread_execution_width(&self) -> usize {
        self.pso.threadExecutionWidth()
    }
}

/// Safe typed wrapper around a `StorageModeShared` Metal buffer.
pub struct Buffer<T: Pod> {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
    cap: usize,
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

    /// Ensure capacity is at least `new_len` (reallocating if needed) and set logical length.
    pub fn ensure_len(&mut self, gpu: &GpuDevice, new_len: usize) -> Result<()> {
        if new_len > self.cap {
            *self = gpu.alloc_zeroed::<T>(new_len)?;
        } else {
            self.len = new_len;
        }
        Ok(())
    }

    /// View buffer contents on CPU (caller must ensure no GPU work is currently writing to it).
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: Buffer is `StorageModeShared`, aligned to page boundary (4096+ bytes) >= align_of::<T>(),
        // and contains `self.len` initialized `Pod` elements.
        unsafe {
            let ptr = self.raw.contents().as_ptr() as *const T;
            std::slice::from_raw_parts(ptr, self.len)
        }
    }

    /// Mutable CPU view of buffer contents (caller must ensure no GPU work is accessing it).
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: Buffer is `StorageModeShared`, uniquely borrowed via `&mut self`, aligned, and `T: Pod`.
        unsafe {
            let ptr = self.raw.contents().as_ptr() as *mut T;
            std::slice::from_raw_parts_mut(ptr, self.len)
        }
    }

    /// Copy host slice into buffer (panics if lengths differ).
    pub fn write_slice(&mut self, data: &[T]) {
        assert_eq!(data.len(), self.len, "Buffer::write_slice length mismatch");
        if !data.is_empty() {
            self.as_mut_slice().copy_from_slice(data);
        }
    }

    /// Copy buffer contents to a new Vec<T>.
    pub fn read_vec(&self) -> Vec<T> {
        self.as_slice().to_vec()
    }

    /// Fill buffer with zero bytes.
    pub fn fill_zero(&mut self) {
        if self.len == 0 {
            return;
        }
        // SAFETY: Uniquely borrowed shared buffer with `self.byte_len()` valid bytes.
        unsafe {
            let ptr = self.raw.contents().as_ptr() as *mut u8;
            std::ptr::write_bytes(ptr, 0, self.byte_len());
        }
    }

    /// Fill every element with `val`.
    pub fn fill(&mut self, val: T) {
        self.as_mut_slice().fill(val);
    }
}

/// Safe command batch encoding one or more Metal compute dispatches into a single command buffer.
pub struct CommandBatch {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
}

impl CommandBatch {
    pub fn set_pipeline(&self, pipeline: &Pipeline) {
        self.encoder.setComputePipelineState(&pipeline.pso);
    }

    pub fn set_buffer<T: Pod>(&self, index: usize, buffer: &Buffer<T>) {
        self.set_buffer_offset(index, buffer, 0);
    }

    pub fn set_buffer_offset<T: Pod>(&self, index: usize, buffer: &Buffer<T>, byte_offset: usize) {
        // SAFETY: `buffer.raw` is a valid Metal buffer kept alive until `commit_and_wait`.
        unsafe {
            self.encoder
                .setBuffer_offset_atIndex(Some(&buffer.raw), byte_offset, index);
        }
    }

    pub fn set_bytes<T: Pod>(&self, index: usize, value: &T) {
        let bytes = bytemuck::bytes_of(value);
        let ptr = NonNull::new(bytes.as_ptr() as *mut std::ffi::c_void)
            .expect("stack value pointer is non-null");
        // SAFETY: Metal copies `bytes.len()` bytes immediately during encoding.
        unsafe {
            self.encoder.setBytes_length_atIndex(ptr, bytes.len(), index);
        }
    }

    pub fn set_threadgroup_memory_length(&self, index: usize, byte_len: usize) {
        // SAFETY: Valid threadgroup memory binding for current pipeline.
        unsafe {
            self.encoder
                .setThreadgroupMemoryLength_atIndex(byte_len, index);
        }
    }

    /// Dispatch a 1D non-uniform grid of `threads` threads with threadgroup size `tg_size`.
    pub fn dispatch_1d(&self, threads: usize, tg_size: usize) {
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
    pub fn dispatch_threadgroups(
        &self,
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

    /// Insert a memory barrier between dependent compute dispatches within the same encoder.
    pub fn memory_barrier_buffers(&self) {
        self.encoder
            .memoryBarrierWithScope(objc2_metal::MTLBarrierScope::Buffers);
    }

    /// End encoding, commit the command buffer, and wait until the GPU completes.
    pub fn commit_and_wait(self) -> Result<()> {
        self.encoder.endEncoding();
        self.cmd.commit();
        self.cmd.waitUntilCompleted();
        if let Some(err) = self.cmd.error() {
            return Err(anyhow!("Metal command buffer execution failed: {err:?}"));
        }
        Ok(())
    }

    /// End encoding and commit asynchronously without waiting (for pipelining).
    pub fn commit(self) -> PendingCommand {
        self.encoder.endEncoding();
        self.cmd.commit();
        PendingCommand { cmd: self.cmd }
    }
}

/// Handle to an in-flight Metal command buffer.
pub struct PendingCommand {
    cmd: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

impl PendingCommand {
    pub fn wait(self) -> Result<()> {
        self.cmd.waitUntilCompleted();
        if let Some(err) = self.cmd.error() {
            return Err(anyhow!("Metal command buffer execution failed: {err:?}"));
        }
        Ok(())
    }
}

/// Helper to create a compute command batch, run encoding, commit, and wait inside an autorelease pool.
pub fn submit_sync<F>(gpu: &GpuDevice, encode: F) -> Result<()>
where
    F: FnOnce(&CommandBatch) -> Result<()>,
{
    objc2::rc::autoreleasepool(|_| {
        let batch = gpu.begin_batch().context("begin Metal command batch")?;
        encode(&batch)?;
        batch.commit_and_wait()
    })
}
