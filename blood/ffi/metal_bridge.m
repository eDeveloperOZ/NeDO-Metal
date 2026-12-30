// Thin, generic Objective-C ARC Metal bridge for NeDO-Metal (Blood).
// Contains ZERO physics, neural-network, BVH, collision, or solver logic.
// Exposes only low-level Metal device, library, pipeline, buffer, and batched
// compute/blit command replay primitives.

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
@property (nonatomic, strong) id<MTLCommandBuffer> lastCmd;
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
        ctx.lastCmd = nil;
        return (uint64_t)(uintptr_t)CFBridgingRetain(ctx);
    }
}

void nedo_metal_destroy(uint64_t ctx_handle) {
    if (!ctx_handle) return;
    @autoreleasepool {
        NedoMetalContext *ctx = CFBridgingRelease((void *)(uintptr_t)ctx_handle);
        if (ctx.lastCmd) {
            [ctx.lastCmd waitUntilCompleted];
            ctx.lastCmd = nil;
        }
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
        return (uint64_t)(uintptr_t)CFBridgingRetain(lib);
    }
}

void nedo_metal_destroy_library(uint64_t lib_handle) {
    if (!lib_handle) return;
    @autoreleasepool {
        id<MTLLibrary> lib = CFBridgingRelease((void *)(uintptr_t)lib_handle);
        (void)lib;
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
        id<MTLLibrary> lib = (__bridge id<MTLLibrary>)(void *)(uintptr_t)lib_handle;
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
        return (uint64_t)(uintptr_t)CFBridgingRetain(pipe);
    }
}

void nedo_metal_destroy_pipeline(uint64_t pipe_handle) {
    if (!pipe_handle) return;
    @autoreleasepool {
        id<MTLComputePipelineState> pipe = CFBridgingRelease((void *)(uintptr_t)pipe_handle);
        (void)pipe;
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
        return (uint64_t)(uintptr_t)CFBridgingRetain(buf);
    }
}

int32_t nedo_metal_upload_buffer(
    uint64_t buf_handle,
    size_t dst_offset,
    const uint8_t *data,
    size_t len
) {
    if (!buf_handle) return -1;
    if (len == 0) return 0;
    if (!data) return -1;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void *)(uintptr_t)buf_handle;
        if (dst_offset > buf.length || len > buf.length - dst_offset) return -2;
        memcpy((uint8_t *)[buf contents] + dst_offset, data, len);
        return 0;
    }
}

int32_t nedo_metal_download_buffer(
    uint64_t buf_handle,
    size_t src_offset,
    uint8_t *data,
    size_t len
) {
    if (!buf_handle) return -1;
    if (len == 0) return 0;
    if (!data) return -1;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void *)(uintptr_t)buf_handle;
        if (src_offset > buf.length || len > buf.length - src_offset) return -2;
        memcpy(data, (const uint8_t *)[buf contents] + src_offset, len);
        return 0;
    }
}

int32_t nedo_metal_upload_f32(uint64_t buf_handle, size_t dst_offset, const float *data, size_t count) {
    return nedo_metal_upload_buffer(buf_handle, dst_offset, (const uint8_t *)data, count * sizeof(float));
}

int32_t nedo_metal_download_f32(uint64_t buf_handle, size_t src_offset, float *data, size_t count) {
    return nedo_metal_download_buffer(buf_handle, src_offset, (uint8_t *)data, count * sizeof(float));
}

int32_t nedo_metal_upload_i32(uint64_t buf_handle, size_t dst_offset, const int32_t *data, size_t count) {
    return nedo_metal_upload_buffer(buf_handle, dst_offset, (const uint8_t *)data, count * sizeof(int32_t));
}

int32_t nedo_metal_download_i32(uint64_t buf_handle, size_t src_offset, int32_t *data, size_t count) {
    return nedo_metal_download_buffer(buf_handle, src_offset, (uint8_t *)data, count * sizeof(int32_t));
}

int32_t nedo_metal_upload_u32(uint64_t buf_handle, size_t dst_offset, const uint32_t *data, size_t count) {
    return nedo_metal_upload_buffer(buf_handle, dst_offset, (const uint8_t *)data, count * sizeof(uint32_t));
}

int32_t nedo_metal_download_u32(uint64_t buf_handle, size_t src_offset, uint32_t *data, size_t count) {
    return nedo_metal_download_buffer(buf_handle, src_offset, (uint8_t *)data, count * sizeof(uint32_t));
}

void nedo_metal_destroy_buffer(uint64_t buf_handle) {
    if (!buf_handle) return;
    @autoreleasepool {
        id<MTLBuffer> buf = CFBridgingRelease((void *)(uintptr_t)buf_handle);
        (void)buf;
    }
}

int32_t nedo_metal_submit_batch(
    uint64_t ctx_handle,
    const NedoDispatchCmd *cmds,
    size_t count,
    uint32_t wait_complete,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_handle) {
        write_err(err_buf, err_cap, @"null context");
        return -1;
    }
    if (count == 0) {
        if (wait_complete) {
            @autoreleasepool {
                NedoMetalContext *ctx = (__bridge NedoMetalContext *)(void *)(uintptr_t)ctx_handle;
                if (ctx.lastCmd) {
                    [ctx.lastCmd waitUntilCompleted];
                    if (ctx.lastCmd.error) {
                        write_err(err_buf, err_cap, [ctx.lastCmd.error localizedDescription]);
                        ctx.lastCmd = nil;
                        return -3;
                    }
                    ctx.lastCmd = nil;
                }
            }
        }
        return 0;
    }
    if (!cmds) {
        write_err(err_buf, err_cap, @"null command slice");
        return -1;
    }
    @autoreleasepool {
        NedoMetalContext *ctx = (__bridge NedoMetalContext *)(void *)(uintptr_t)ctx_handle;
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
                if (!c->pipeline) {
                    [compEnc endEncoding];
                    write_err(err_buf, err_cap, @"null pipeline in compute dispatch");
                    return -4;
                }
                id<MTLComputePipelineState> pipe =
                    (__bridge id<MTLComputePipelineState>)(void *)(uintptr_t)c->pipeline;
                [compEnc setComputePipelineState:pipe];
                uint32_t nb = c->num_buffers > 12 ? 12 : c->num_buffers;
                for (uint32_t b = 0; b < nb; ++b) {
                    if (c->buffers[b]) {
                        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void *)(uintptr_t)c->buffers[b];
                        [compEnc setBuffer:buf offset:(NSUInteger)c->offsets[b] atIndex:(NSUInteger)b];
                    }
                }
                if (c->inline_len > 0) {
                    uint32_t ilen = c->inline_len > 64 ? 64 : c->inline_len;
                    [compEnc setBytes:c->inline_bytes length:(NSUInteger)ilen atIndex:(NSUInteger)nb];
                }
                if (c->tg_mem_bytes > 0) {
                    [compEnc setThreadgroupMemoryLength:(NSUInteger)c->tg_mem_bytes atIndex:0];
                }
                MTLSize grid = MTLSizeMake(
                    c->grid_x ? c->grid_x : 1,
                    c->grid_y ? c->grid_y : 1,
                    c->grid_z ? c->grid_z : 1
                );
                MTLSize tg = MTLSizeMake(
                    c->tg_x ? c->tg_x : 1,
                    c->tg_y ? c->tg_y : 1,
                    c->tg_z ? c->tg_z : 1
                );
                if (c->use_threadgroups) {
                    [compEnc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                } else {
                    [compEnc dispatchThreads:grid threadsPerThreadgroup:tg];
                }
            } else if (c->op == 1 || c->op == 2) {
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
                if (c->op == 1) {
                    if (!c->buffers[0]) {
                        [blitEnc endEncoding];
                        write_err(err_buf, err_cap, @"null buffer in blit_fill");
                        return -4;
                    }
                    id<MTLBuffer> dst = (__bridge id<MTLBuffer>)(void *)(uintptr_t)c->buffers[0];
                    if (c->blit_size > 0) {
                        [blitEnc fillBuffer:dst
                                      range:NSMakeRange((NSUInteger)c->offsets[0], (NSUInteger)c->blit_size)
                                      value:(uint8_t)(c->fill_byte & 0xFFu)];
                    }
                } else {
                    if (!c->buffers[0] || !c->buffers[1]) {
                        [blitEnc endEncoding];
                        write_err(err_buf, err_cap, @"null buffer in blit_copy");
                        return -4;
                    }
                    id<MTLBuffer> src = (__bridge id<MTLBuffer>)(void *)(uintptr_t)c->buffers[0];
                    id<MTLBuffer> dst = (__bridge id<MTLBuffer>)(void *)(uintptr_t)c->buffers[1];
                    if (c->blit_size > 0) {
                        [blitEnc copyFromBuffer:src
                                   sourceOffset:(NSUInteger)c->offsets[0]
                                       toBuffer:dst
                              destinationOffset:(NSUInteger)c->offsets[1]
                                           size:(NSUInteger)c->blit_size];
                    }
                }
            } else {
                if (compEnc) [compEnc endEncoding];
                if (blitEnc) [blitEnc endEncoding];
                write_err(err_buf, err_cap, @"unknown dispatch op");
                return -5;
            }
        }
        if (compEnc) [compEnc endEncoding];
        if (blitEnc) [blitEnc endEncoding];

        [cmdBuf commit];
        if (wait_complete) {
            [cmdBuf waitUntilCompleted];
            ctx.lastCmd = nil;
            if (cmdBuf.error) {
                write_err(err_buf, err_cap, [cmdBuf.error localizedDescription]);
                return -3;
            }
        } else {
            ctx.lastCmd = cmdBuf;
        }
        return 0;
    }
}
