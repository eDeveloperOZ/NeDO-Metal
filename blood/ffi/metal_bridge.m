// Thin, generic Objective-C ARC Metal bridge for NeDO-Metal (Blood).
// Contains ZERO physics, neural-network, BVH, collision, or solver logic.
// Exposes only low-level Metal device, library, pipeline, buffer, and batched
// synchronous compute/blit command replay primitives with monotonic never-reused
// handle IDs, live-handle checks, and strict bounds validation.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef struct {
    uint64_t pipeline;
    uint64_t buffers[12];
    uint64_t offsets[12];
    uint64_t blit_size;
    uint32_t op;               // 0 = compute, 1 = blit_fill_u8, 2 = blit_copy
    uint32_t num_buffers;
    uint32_t grid_x;
    uint32_t grid_y;
    uint32_t grid_z;
    uint32_t tg_x;
    uint32_t tg_y;
    uint32_t tg_z;
    uint32_t inline_len;
    uint32_t tg_mem_bytes;
    uint32_t use_threadgroups; // 0 = dispatchThreads, 1 = dispatchThreadgroups
    uint32_t fill_byte;
    uint8_t  inline_bytes[64];
} NedoDispatchCmd;

@interface NedoMetalContext : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) NSLock *registryLock;
@property (nonatomic, assign) uint64_t nextHandleId;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, id<MTLLibrary>> *libraries;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *pipelines;
@property (nonatomic, strong) NSMutableDictionary<NSNumber *, id<MTLBuffer>> *buffers;
@end

@implementation NedoMetalContext
@end

static void write_err(char *err_buf, size_t err_cap, NSString *msg) {
    if (!err_buf || err_cap == 0) return;
    const char *utf8 = msg ? [msg UTF8String] : "unknown Metal error";
    if (!utf8) utf8 = "unknown Metal error";
    size_t len = strlen(utf8);
    if (len >= err_cap) len = err_cap - 1;
    memcpy(err_buf, utf8, len);
    err_buf[len] = '\0';
}

uint64_t nedo_metal_init(char *err_buf, size_t err_cap) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            write_err(err_buf, err_cap, @"MTLCreateSystemDefaultDevice returned nil");
            return 0;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            write_err(err_buf, err_cap, @"newCommandQueue returned nil");
            return 0;
        }
        NedoMetalContext *ctx = [[NedoMetalContext alloc] init];
        ctx.device = device;
        ctx.queue = queue;
        ctx.registryLock = [[NSLock alloc] init];
        ctx.nextHandleId = 1;
        ctx.libraries = [NSMutableDictionary dictionary];
        ctx.pipelines = [NSMutableDictionary dictionary];
        ctx.buffers = [NSMutableDictionary dictionary];
        return (uint64_t)(uintptr_t)CFBridgingRetain(ctx);
    }
}

void nedo_metal_destroy(uint64_t ctx_handle) {
    if (!ctx_handle) return;
    @autoreleasepool {
        NedoMetalContext *ctx = CFBridgingRelease((void *)(uintptr_t)ctx_handle);
        [ctx.registryLock lock];
        [ctx.buffers removeAllObjects];
        [ctx.pipelines removeAllObjects];
        [ctx.libraries removeAllObjects];
        [ctx.registryLock unlock];
        ctx.queue = nil;
        ctx.device = nil;
    }
}

size_t nedo_metal_device_name(uint64_t ctx_handle, char *out_buf, size_t out_cap) {
    if (!ctx_handle || !out_buf || out_cap == 0) return 0;
    @autoreleasepool {
        NedoMetalContext *ctx = (__bridge NedoMetalContext *)(void *)(uintptr_t)ctx_handle;
        const char *utf8 = [ctx.device.name UTF8String];
        if (!utf8) return 0;
        size_t len = strlen(utf8);
        if (len >= out_cap) len = out_cap - 1;
        memcpy(out_buf, utf8, len);
        out_buf[len] = '\0';
        return len;
    }
}

uint64_t nedo_metal_compile_library(
    uint64_t ctx_handle,
    const uint8_t *src,
    size_t src_len,
    uint32_t safe_math,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_handle || !src || src_len == 0) {
        write_err(err_buf, err_cap, @"invalid arguments to compile_library");
        return 0;
    }
    @autoreleasepool {
        NedoMetalContext *ctx = (__bridge NedoMetalContext *)(void *)(uintptr_t)ctx_handle;
        NSString *source = [[NSString alloc] initWithBytes:src
                                                    length:src_len
                                                  encoding:NSUTF8StringEncoding];
        if (!source) {
            write_err(err_buf, err_cap, @"shader source is not valid UTF-8");
            return 0;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (safe_math) {
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
        }
        NSError *error = nil;
        id<MTLLibrary> lib = [ctx.device newLibraryWithSource:source options:opts error:&error];
        if (!lib) {
            NSString *msg = error ? [error localizedDescription] : @"newLibraryWithSource failed";
            write_err(err_buf, err_cap, msg);
            return 0;
        }
        [ctx.registryLock lock];
        uint64_t handle = ctx.nextHandleId++;
        ctx.libraries[@(handle)] = lib;
        [ctx.registryLock unlock];
        return handle;
    }
}

void nedo_metal_destroy_library(uint64_t ctx_handle, uint64_t lib_handle) {
    if (!ctx_handle || !lib_handle) return;
    @autoreleasepool {
        NedoMetalContext *ctx = (__bridge NedoMetalContext *)(void *)(uintptr_t)ctx_handle;
        [ctx.registryLock lock];
        [ctx.libraries removeObjectForKey:@(lib_handle)];
        [ctx.registryLock unlock];
    }
}

uint64_t nedo_metal_create_pipeline(
    uint64_t ctx_handle,
    uint64_t lib_handle,
    const uint8_t *fn_name,
    size_t fn_len,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_handle || !lib_handle || !fn_name || fn_len == 0) {
        write_err(err_buf, err_cap, @"invalid arguments to create_pipeline");
        return 0;
    }
    @autoreleasepool {
        NedoMetalContext *ctx = (__bridge NedoMetalContext *)(void *)(uintptr_t)ctx_handle;
        [ctx.registryLock lock];
        id<MTLLibrary> lib = ctx.libraries[@(lib_handle)];
        [ctx.registryLock unlock];
        if (!lib) {
            write_err(err_buf, err_cap, @"invalid or destroyed library handle");
            return 0;
        }
        NSString *name = [[NSString alloc] initWithBytes:fn_name
                                                  length:fn_len
                                                encoding:NSUTF8StringEncoding];
        if (!name) {
            write_err(err_buf, err_cap, @"function name is not valid UTF-8");
            return 0;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            write_err(err_buf, err_cap, [NSString stringWithFormat:@"Metal function not found: %@", name]);
            return 0;
        }
        NSError *error = nil;
        id<MTLComputePipelineState> pipe = [ctx.device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipe) {
            NSString *msg = error ? [error localizedDescription] : @"newComputePipelineStateWithFunction failed";
            write_err(err_buf, err_cap, msg);
            return 0;
        }
        [ctx.registryLock lock];
        uint64_t handle = ctx.nextHandleId++;
        ctx.pipelines[@(handle)] = pipe;
        [ctx.registryLock unlock];
        return handle;
    }
}

void nedo_metal_destroy_pipeline(uint64_t ctx_handle, uint64_t pipe_handle) {
    if (!ctx_handle || !pipe_handle) return;
    @autoreleasepool {
        NedoMetalContext *ctx = (__bridge NedoMetalContext *)(void *)(uintptr_t)ctx_handle;
        [ctx.registryLock lock];
        [ctx.pipelines removeObjectForKey:@(pipe_handle)];
        [ctx.registryLock unlock];
    }
}

uint64_t nedo_metal_create_buffer(uint64_t ctx_handle, size_t size_bytes) {
    if (!ctx_handle) return 0;
    @autoreleasepool {
        NedoMetalContext *ctx = (__bridge NedoMetalContext *)(void *)(uintptr_t)ctx_handle;
        size_t alloc_size = size_bytes < 16 ? 16 : size_bytes;
        id<MTLBuffer> buf = [ctx.device newBufferWithLength:alloc_size
                                                    options:MTLResourceStorageModeShared];
        if (!buf) return 0;
        memset([buf contents], 0, alloc_size);
        [ctx.registryLock lock];
        uint64_t handle = ctx.nextHandleId++;
        ctx.buffers[@(handle)] = buf;
        [ctx.registryLock unlock];
        return handle;
    }
}

int32_t nedo_metal_upload_buffer(
    uint64_t ctx_handle,
    uint64_t buf_handle,
    size_t dst_offset,
    const uint8_t *data,
    size_t len
) {
    if (!ctx_handle || !buf_handle) return -1;
    if (len > 0 && !data) return -1;
    @autoreleasepool {
        NedoMetalContext *ctx = (__bridge NedoMetalContext *)(void *)(uintptr_t)ctx_handle;
        [ctx.registryLock lock];
        id<MTLBuffer> buf = ctx.buffers[@(buf_handle)];
        [ctx.registryLock unlock];
        if (!buf) return -4;
        if (dst_offset > buf.length || len > buf.length - dst_offset) return -2;
        if (len > 0) {
            memcpy((uint8_t *)[buf contents] + dst_offset, data, len);
        }
        return 0;
    }
}

int32_t nedo_metal_download_buffer(
    uint64_t ctx_handle,
    uint64_t buf_handle,
    size_t src_offset,
    uint8_t *data,
    size_t len
) {
    if (!ctx_handle || !buf_handle) return -1;
    if (len > 0 && !data) return -1;
    @autoreleasepool {
        NedoMetalContext *ctx = (__bridge NedoMetalContext *)(void *)(uintptr_t)ctx_handle;
        [ctx.registryLock lock];
        id<MTLBuffer> buf = ctx.buffers[@(buf_handle)];
        [ctx.registryLock unlock];
        if (!buf) return -4;
        if (src_offset > buf.length || len > buf.length - src_offset) return -2;
        if (len > 0) {
            memcpy(data, (const uint8_t *)[buf contents] + src_offset, len);
        }
        return 0;
    }
}

int32_t nedo_metal_upload_f32(uint64_t ctx, uint64_t buf, size_t dst_offset, const float *data, size_t count) {
    if (count > SIZE_MAX / sizeof(float)) return -2;
    return nedo_metal_upload_buffer(ctx, buf, dst_offset, (const uint8_t *)data, count * sizeof(float));
}

int32_t nedo_metal_download_f32(uint64_t ctx, uint64_t buf, size_t src_offset, float *data, size_t count) {
    if (count > SIZE_MAX / sizeof(float)) return -2;
    return nedo_metal_download_buffer(ctx, buf, src_offset, (uint8_t *)data, count * sizeof(float));
}

int32_t nedo_metal_upload_i32(uint64_t ctx, uint64_t buf, size_t dst_offset, const int32_t *data, size_t count) {
    if (count > SIZE_MAX / sizeof(int32_t)) return -2;
    return nedo_metal_upload_buffer(ctx, buf, dst_offset, (const uint8_t *)data, count * sizeof(int32_t));
}

int32_t nedo_metal_download_i32(uint64_t ctx, uint64_t buf, size_t src_offset, int32_t *data, size_t count) {
    if (count > SIZE_MAX / sizeof(int32_t)) return -2;
    return nedo_metal_download_buffer(ctx, buf, src_offset, (uint8_t *)data, count * sizeof(int32_t));
}

int32_t nedo_metal_upload_u32(uint64_t ctx, uint64_t buf, size_t dst_offset, const uint32_t *data, size_t count) {
    if (count > SIZE_MAX / sizeof(uint32_t)) return -2;
    return nedo_metal_upload_buffer(ctx, buf, dst_offset, (const uint8_t *)data, count * sizeof(uint32_t));
}

int32_t nedo_metal_download_u32(uint64_t ctx, uint64_t buf, size_t src_offset, uint32_t *data, size_t count) {
    if (count > SIZE_MAX / sizeof(uint32_t)) return -2;
    return nedo_metal_download_buffer(ctx, buf, src_offset, (uint8_t *)data, count * sizeof(uint32_t));
}

void nedo_metal_destroy_buffer(uint64_t ctx_handle, uint64_t buf_handle) {
    if (!ctx_handle || !buf_handle) return;
    @autoreleasepool {
        NedoMetalContext *ctx = (__bridge NedoMetalContext *)(void *)(uintptr_t)ctx_handle;
        [ctx.registryLock lock];
        [ctx.buffers removeObjectForKey:@(buf_handle)];
        [ctx.registryLock unlock];
    }
}

int32_t nedo_metal_submit_batch(
    uint64_t ctx_handle,
    const NedoDispatchCmd *cmds,
    size_t count,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_handle) {
        write_err(err_buf, err_cap, @"null context");
        return -1;
    }
    if (count == 0) {
        return 0;
    }
    if (!cmds) {
        write_err(err_buf, err_cap, @"null command slice");
        return -1;
    }
    @autoreleasepool {
        NedoMetalContext *ctx = (__bridge NedoMetalContext *)(void *)(uintptr_t)ctx_handle;

        // Resolve and validate every handle, dimension, and byte range under lock BEFORE encoding.
        NSMutableArray *resolvedPipes = [NSMutableArray arrayWithCapacity:count];
        NSMutableArray *resolvedBufs = [NSMutableArray arrayWithCapacity:count];

        [ctx.registryLock lock];
        int32_t val_err = 0;
        NSString *val_msg = nil;

        for (size_t i = 0; i < count; ++i) {
            const NedoDispatchCmd *c = &cmds[i];
            if (c->op == 0) {
                if (c->num_buffers > 12) {
                    val_err = -6;
                    val_msg = @"compute dispatch exceeds 12-buffer limit";
                    break;
                }
                if (c->inline_len > 64) {
                    val_err = -7;
                    val_msg = @"compute dispatch inline payload exceeds 64-byte limit";
                    break;
                }
                if (c->grid_x == 0 || c->grid_y == 0 || c->grid_z == 0 ||
                    c->tg_x == 0 || c->tg_y == 0 || c->tg_z == 0) {
                    val_err = -8;
                    val_msg = @"compute dispatch has zero grid or threadgroup dimension";
                    break;
                }
                id<MTLComputePipelineState> pipe = ctx.pipelines[@(c->pipeline)];
                if (!pipe) {
                    val_err = -4;
                    val_msg = @"invalid or destroyed pipeline handle in compute dispatch";
                    break;
                }
                NSMutableArray *cmdBufs = [NSMutableArray arrayWithCapacity:c->num_buffers];
                for (uint32_t b = 0; b < c->num_buffers; ++b) {
                    id<MTLBuffer> buf = ctx.buffers[@(c->buffers[b])];
                    if (!buf) {
                        val_err = -4;
                        val_msg = @"invalid or destroyed buffer handle in compute dispatch";
                        break;
                    }
                    if (c->offsets[b] >= buf.length) {
                        val_err = -2;
                        val_msg = @"buffer offset must be strictly less than buffer length";
                        break;
                    }
                    [cmdBufs addObject:buf];
                }
                if (val_err != 0) break;
                [resolvedPipes addObject:pipe];
                [resolvedBufs addObject:cmdBufs];
            } else if (c->op == 1) {
                id<MTLBuffer> dst = ctx.buffers[@(c->buffers[0])];
                if (!dst) {
                    val_err = -4;
                    val_msg = @"invalid or destroyed buffer handle in blit_fill";
                    break;
                }
                if (c->offsets[0] >= dst.length || c->blit_size > dst.length - c->offsets[0]) {
                    val_err = -2;
                    val_msg = @"blit_fill byte range out of bounds";
                    break;
                }
                [resolvedPipes addObject:[NSNull null]];
                [resolvedBufs addObject:@[dst]];
            } else if (c->op == 2) {
                id<MTLBuffer> src = ctx.buffers[@(c->buffers[0])];
                id<MTLBuffer> dst = ctx.buffers[@(c->buffers[1])];
                if (!src || !dst) {
                    val_err = -4;
                    val_msg = @"invalid or destroyed buffer handle in blit_copy";
                    break;
                }
                if (c->offsets[0] >= src.length || c->blit_size > src.length - c->offsets[0]) {
                    val_err = -2;
                    val_msg = @"blit_copy source byte range out of bounds";
                    break;
                }
                if (c->offsets[1] >= dst.length || c->blit_size > dst.length - c->offsets[1]) {
                    val_err = -2;
                    val_msg = @"blit_copy destination byte range out of bounds";
                    break;
                }
                [resolvedPipes addObject:[NSNull null]];
                [resolvedBufs addObject:@[src, dst]];
            } else {
                val_err = -5;
                val_msg = @"unknown dispatch op";
                break;
            }
        }
        [ctx.registryLock unlock];

        if (val_err != 0) {
            write_err(err_buf, err_cap, val_msg);
            return val_err;
        }

        id<MTLCommandBuffer> cmdBuf = [ctx.queue commandBuffer];
        if (!cmdBuf) {
            write_err(err_buf, err_cap, @"commandBuffer returned nil");
            return -2;
        }
        id<MTLComputeCommandEncoder> compEnc = nil;
        id<MTLBlitCommandEncoder> blitEnc = nil;

        for (size_t i = 0; i < count; ++i) {
            const NedoDispatchCmd *c = &cmds[i];
            if (c->op == 0) {
                if (blitEnc) {
                    [blitEnc endEncoding];
                    blitEnc = nil;
                }
                if (!compEnc) {
                    compEnc = [cmdBuf computeCommandEncoder];
                    if (!compEnc) {
                        write_err(err_buf, err_cap, @"computeCommandEncoder returned nil");
                        return -2;
                    }
                }
                id<MTLComputePipelineState> pipe = resolvedPipes[i];
                NSArray *cmdBufs = resolvedBufs[i];
                [compEnc setComputePipelineState:pipe];
                for (uint32_t b = 0; b < c->num_buffers; ++b) {
                    id<MTLBuffer> buf = cmdBufs[b];
                    [compEnc setBuffer:buf offset:(NSUInteger)c->offsets[b] atIndex:(NSUInteger)b];
                }
                if (c->inline_len > 0) {
                    [compEnc setBytes:c->inline_bytes length:(NSUInteger)c->inline_len atIndex:(NSUInteger)c->num_buffers];
                }
                if (c->tg_mem_bytes > 0) {
                    [compEnc setThreadgroupMemoryLength:(NSUInteger)c->tg_mem_bytes atIndex:0];
                }
                MTLSize grid = MTLSizeMake(c->grid_x, c->grid_y, c->grid_z);
                MTLSize tg = MTLSizeMake(c->tg_x, c->tg_y, c->tg_z);
                if (c->use_threadgroups) {
                    [compEnc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                } else {
                    [compEnc dispatchThreads:grid threadsPerThreadgroup:tg];
                }
            } else {
                if (compEnc) {
                    [compEnc endEncoding];
                    compEnc = nil;
                }
                if (!blitEnc) {
                    blitEnc = [cmdBuf blitCommandEncoder];
                    if (!blitEnc) {
                        write_err(err_buf, err_cap, @"blitCommandEncoder returned nil");
                        return -2;
                    }
                }
                NSArray *cmdBufs = resolvedBufs[i];
                if (c->op == 1) {
                    id<MTLBuffer> dst = cmdBufs[0];
                    if (c->blit_size > 0) {
                        [blitEnc fillBuffer:dst
                                      range:NSMakeRange((NSUInteger)c->offsets[0], (NSUInteger)c->blit_size)
                                      value:(uint8_t)(c->fill_byte & 0xFFu)];
                    }
                } else {
                    id<MTLBuffer> src = cmdBufs[0];
                    id<MTLBuffer> dst = cmdBufs[1];
                    if (c->blit_size > 0) {
                        [blitEnc copyFromBuffer:src
                                   sourceOffset:(NSUInteger)c->offsets[0]
                                       toBuffer:dst
                              destinationOffset:(NSUInteger)c->offsets[1]
                                           size:(NSUInteger)c->blit_size];
                    }
                }
            }
        }
        if (compEnc) [compEnc endEncoding];
        if (blitEnc) [blitEnc endEncoding];

        // Synchronous-only submission: guarantees all GPU reads/writes complete before returning.
        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
        if (cmdBuf.error) {
            write_err(err_buf, err_cap, [cmdBuf.error localizedDescription]);
            return -3;
        }
        return 0;
    }
}
