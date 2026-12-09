/*
 * Minimal macOS Metal Compute Host Bridge for tiger-tla (ttla).
 * Zero Xcode project required; compiles cleanly on macOS with:
 *   clang -c -fobjc-arc src/metal_host.m -Iinclude
 * and links with:
 *   -framework Metal -framework Foundation
 */

#include "ttla_metal.h"

#ifdef __APPLE__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdlib.h>
#include <string.h>

#if __has_feature(objc_arc)
#define TTLA_BRIDGE_RETAIN(x)   ((__bridge_retained void *)(x))
#define TTLA_BRIDGE_RELEASE(x)  ((void)(__bridge_transfer id)(x))
#define TTLA_BRIDGE_OBJ(T, x)   ((__bridge T)(x))
#else
#define TTLA_BRIDGE_RETAIN(x)   ((void *)[(x) retain])
#define TTLA_BRIDGE_RELEASE(x)  ([(id)(x) release])
#define TTLA_BRIDGE_OBJ(T, x)   ((T)(x))
#endif

struct ttla_metal_ctx {
    void *device;
    void *queue;
    void *pipeline;
    void *claim_pipeline;
    void *finalize_pipeline;
    uint32_t max_threads_per_tg;
};

struct ttla_metal_buf {
    void *buffer;
    void *contents;
    size_t length;
};

static void copy_err_str(char *dst, size_t cap, NSString *msg) {
    if (!dst || cap == 0) return;
    const char *utf8 = msg ? [msg UTF8String] : "unknown Metal error";
    if (!utf8) utf8 = "unknown Metal error";
    size_t n = strlen(utf8);
    if (n >= cap) n = cap - 1;
    memcpy(dst, utf8, n);
    dst[n] = '\0';
}

int ttla_metal_is_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev != nil ? 1 : 0;
    }
}

int ttla_metal_device_name(char *buf, size_t cap) {
    if (!buf || cap == 0) return TTLA_METAL_ERR_INVALID;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            buf[0] = '\0';
            return TTLA_METAL_ERR_NO_DEVICE;
        }
        copy_err_str(buf, cap, [dev name]);
        return TTLA_METAL_OK;
    }
}

int ttla_metal_create(
    const char *msl_source,
    size_t msl_len,
    const char *kernel_name,
    char *err_buf,
    size_t err_cap,
    ttla_metal_ctx_t **out_ctx
) {
    if (!msl_source || msl_len == 0 || !kernel_name || !out_ctx) {
        return TTLA_METAL_ERR_INVALID;
    }
    *out_ctx = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            copy_err_str(err_buf, err_cap, @"no Metal GPU device available");
            return TTLA_METAL_ERR_NO_DEVICE;
        }
        NSString *src = [[NSString alloc] initWithBytes:msl_source
                                                 length:msl_len
                                               encoding:NSUTF8StringEncoding];
        if (!src) {
            copy_err_str(err_buf, err_cap, @"invalid UTF-8 in MSL source");
            return TTLA_METAL_ERR_INVALID;
        }
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_1;

        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            copy_err_str(err_buf, err_cap, err ? [err localizedDescription] : @"MSL compile failed");
            return TTLA_METAL_ERR_COMPILE;
        }
        NSString *fn_name = [NSString stringWithUTF8String:kernel_name];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (!fn) {
            copy_err_str(err_buf, err_cap, @"Metal kernel function not found");
            return TTLA_METAL_ERR_PIPELINE;
        }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            copy_err_str(err_buf, err_cap, err ? [err localizedDescription] : @"PSO creation failed");
            return TTLA_METAL_ERR_PIPELINE;
        }
        id<MTLComputePipelineState> claim_pso = nil;
        id<MTLComputePipelineState> fin_pso = nil;
        id<MTLFunction> claim_fn = [lib newFunctionWithName:@"commit_claim"];
        id<MTLFunction> fin_fn = [lib newFunctionWithName:@"commit_finalize"];
        if (claim_fn && fin_fn) {
            claim_pso = [dev newComputePipelineStateWithFunction:claim_fn error:&err];
            if (!claim_pso) {
                copy_err_str(err_buf, err_cap, err ? [err localizedDescription] : @"claim PSO failed");
                return TTLA_METAL_ERR_PIPELINE;
            }
            fin_pso = [dev newComputePipelineStateWithFunction:fin_fn error:&err];
            if (!fin_pso) {
                copy_err_str(err_buf, err_cap, err ? [err localizedDescription] : @"finalize PSO failed");
                return TTLA_METAL_ERR_PIPELINE;
            }
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            copy_err_str(err_buf, err_cap, @"failed to create MTLCommandQueue");
            return TTLA_METAL_ERR_PIPELINE;
        }
        ttla_metal_ctx_t *ctx = (ttla_metal_ctx_t *)calloc(1, sizeof(ttla_metal_ctx_t));
        if (!ctx) return TTLA_METAL_ERR_ALLOC;
        ctx->device = TTLA_BRIDGE_RETAIN(dev);
        ctx->queue = TTLA_BRIDGE_RETAIN(queue);
        ctx->pipeline = TTLA_BRIDGE_RETAIN(pso);
        ctx->claim_pipeline = claim_pso ? TTLA_BRIDGE_RETAIN(claim_pso) : NULL;
        ctx->finalize_pipeline = fin_pso ? TTLA_BRIDGE_RETAIN(fin_pso) : NULL;
        NSUInteger max_tg = [pso maxTotalThreadsPerThreadgroup];
        ctx->max_threads_per_tg = (max_tg > 256) ? 256u : (uint32_t)max_tg;
        if (ctx->max_threads_per_tg == 0) ctx->max_threads_per_tg = 64u;
        *out_ctx = ctx;
        return TTLA_METAL_OK;
    }
}

void ttla_metal_destroy(ttla_metal_ctx_t *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->finalize_pipeline) TTLA_BRIDGE_RELEASE(ctx->finalize_pipeline);
        if (ctx->claim_pipeline) TTLA_BRIDGE_RELEASE(ctx->claim_pipeline);
        if (ctx->pipeline) TTLA_BRIDGE_RELEASE(ctx->pipeline);
        if (ctx->queue) TTLA_BRIDGE_RELEASE(ctx->queue);
        if (ctx->device) TTLA_BRIDGE_RELEASE(ctx->device);
    }
    free(ctx);
}

int ttla_metal_alloc_shared(
    ttla_metal_ctx_t *ctx,
    size_t byte_len,
    ttla_metal_buf_t **out_buf
) {
    if (!ctx || byte_len == 0 || !out_buf) return TTLA_METAL_ERR_INVALID;
    *out_buf = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = TTLA_BRIDGE_OBJ(id<MTLDevice>, ctx->device);
        id<MTLBuffer> mb = [dev newBufferWithLength:byte_len
                                            options:MTLResourceStorageModeShared];
        if (!mb) return TTLA_METAL_ERR_ALLOC;
        ttla_metal_buf_t *b = (ttla_metal_buf_t *)calloc(1, sizeof(ttla_metal_buf_t));
        if (!b) return TTLA_METAL_ERR_ALLOC;
        b->buffer = TTLA_BRIDGE_RETAIN(mb);
        b->contents = [mb contents];
        b->length = byte_len;
        *out_buf = b;
        return TTLA_METAL_OK;
    }
}

void *ttla_metal_buf_contents(ttla_metal_buf_t *buf) {
    return buf ? buf->contents : NULL;
}

size_t ttla_metal_buf_length(const ttla_metal_buf_t *buf) {
    return buf ? buf->length : 0;
}

void ttla_metal_buf_free(ttla_metal_buf_t *buf) {
    if (!buf) return;
    @autoreleasepool {
        if (buf->buffer) TTLA_BRIDGE_RELEASE(buf->buffer);
    }
    free(buf);
}

int ttla_metal_dispatch_wave(
    ttla_metal_ctx_t *ctx,
    const ttla_metal_wave_args_t *args
) {
    if (!ctx || !args || !args->frontier_in || !args->frontier_out ||
        !args->out_count || !args->generated_count || !args->violation_flag ||
        !args->violation_out || !args->visited_primary || !args->visited_slots) {
        return TTLA_METAL_ERR_INVALID;
    }
    if (args->params.frontier_in_len == 0) return TTLA_METAL_OK;

    @autoreleasepool {
        id<MTLCommandQueue> queue = TTLA_BRIDGE_OBJ(id<MTLCommandQueue>, ctx->queue);
        id<MTLComputePipelineState> pso =
            TTLA_BRIDGE_OBJ(id<MTLComputePipelineState>, ctx->pipeline);
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        if (!cmd) return TTLA_METAL_ERR_DISPATCH;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return TTLA_METAL_ERR_DISPATCH;

        [enc setComputePipelineState:pso];
        [enc setBytes:&args->params length:sizeof(args->params) atIndex:0];
        [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->frontier_in->buffer) offset:0 atIndex:1];
        [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->frontier_out->buffer) offset:0 atIndex:2];
        [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->out_count->buffer) offset:0 atIndex:3];
        [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->generated_count->buffer) offset:0 atIndex:4];
        [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->violation_flag->buffer) offset:0 atIndex:5];
        [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->violation_out->buffer) offset:0 atIndex:6];
        [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->visited_primary->buffer) offset:0 atIndex:7];
        [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->visited_slots->buffer) offset:0 atIndex:8];

        uint32_t tg = args->threadgroup_size ? args->threadgroup_size : ctx->max_threads_per_tg;
        if (tg > ctx->max_threads_per_tg) tg = ctx->max_threads_per_tg;
        if (tg > 256u) tg = 256u;
        uint32_t n = args->params.frontier_in_len;
        /* Round grid up to a multiple of threadgroup size so threadgroup_barrier is uniform. */
        uint32_t grid = ((n + tg - 1u) / tg) * tg;
        MTLSize grid_sz = MTLSizeMake(grid, 1, 1);
        MTLSize tg_sz = MTLSizeMake(tg, 1, 1);
        [enc dispatchThreads:grid_sz threadsPerThreadgroup:tg_sz];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            return TTLA_METAL_ERR_DISPATCH;
        }
        return TTLA_METAL_OK;
    }
}

static void bind_commit_buffers(
    id<MTLComputeCommandEncoder> enc,
    const ttla_metal_commit_args_t *args
) {
    [enc setBytes:&args->params length:sizeof(args->params) atIndex:0];
    [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->cand->buffer) offset:0 atIndex:1];
    [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->cand_slot->buffer) offset:0 atIndex:2];
    [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->active_in->buffer) offset:0 atIndex:3];
    [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->active_out->buffer) offset:0 atIndex:4];
    [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->residual_count->buffer) offset:0 atIndex:5];
    [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->frontier_out->buffer) offset:0 atIndex:6];
    [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->out_count->buffer) offset:0 atIndex:7];
    [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->violation_flag->buffer) offset:0 atIndex:8];
    [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->violation_out->buffer) offset:0 atIndex:9];
    [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->visited_primary->buffer) offset:0 atIndex:10];
    [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->visited_slots->buffer) offset:0 atIndex:11];
}

int ttla_metal_commit_round(
    ttla_metal_ctx_t *ctx,
    const ttla_metal_commit_args_t *args
) {
    if (!ctx || !ctx->claim_pipeline || !ctx->finalize_pipeline || !args ||
        !args->cand || !args->cand_slot || !args->active_in || !args->active_out ||
        !args->residual_count || !args->frontier_out || !args->out_count ||
        !args->violation_flag || !args->violation_out ||
        !args->visited_primary || !args->visited_slots) {
        return TTLA_METAL_ERR_INVALID;
    }
    if (args->params.active_len == 0) return TTLA_METAL_OK;

    @autoreleasepool {
        id<MTLCommandQueue> queue = TTLA_BRIDGE_OBJ(id<MTLCommandQueue>, ctx->queue);
        id<MTLComputePipelineState> claim_pso =
            TTLA_BRIDGE_OBJ(id<MTLComputePipelineState>, ctx->claim_pipeline);
        id<MTLComputePipelineState> fin_pso =
            TTLA_BRIDGE_OBJ(id<MTLComputePipelineState>, ctx->finalize_pipeline);
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        if (!cmd) return TTLA_METAL_ERR_DISPATCH;

        uint32_t tg = args->threadgroup_size ? args->threadgroup_size : ctx->max_threads_per_tg;
        if (tg > ctx->max_threads_per_tg) tg = ctx->max_threads_per_tg;
        if (tg > 256u) tg = 256u;
        uint32_t n = args->params.active_len;
        MTLSize grid_sz = MTLSizeMake(n, 1, 1);
        MTLSize tg_sz = MTLSizeMake(tg, 1, 1);

        /* Encoder 1: claim empty slots and write wide StateWord payloads. */
        id<MTLComputeCommandEncoder> enc1 = [cmd computeCommandEncoder];
        if (!enc1) return TTLA_METAL_ERR_DISPATCH;
        [enc1 setComputePipelineState:claim_pso];
        bind_commit_buffers(enc1, args);
        [enc1 dispatchThreads:grid_sz threadsPerThreadgroup:tg_sz];
        [enc1 endEncoding];

        /* Encoder 2 (implicit full device memory barrier between compute encoders in Metal):
         * finalize claimed tags to ready, emit unique states, and compact collisions. */
        id<MTLComputeCommandEncoder> enc2 = [cmd computeCommandEncoder];
        if (!enc2) return TTLA_METAL_ERR_DISPATCH;
        [enc2 setComputePipelineState:fin_pso];
        bind_commit_buffers(enc2, args);
        [enc2 dispatchThreads:grid_sz threadsPerThreadgroup:tg_sz];
        [enc2 endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            return TTLA_METAL_ERR_DISPATCH;
        }
        return TTLA_METAL_OK;
    }
}
#endif
