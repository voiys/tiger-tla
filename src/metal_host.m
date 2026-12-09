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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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
    void *rehash_pipeline;
    uint32_t max_threads_per_tg;
    int cache_status;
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

/* Per-create MTLBinaryArchive bookkeeping (all counters, no ObjC ownership). */
typedef struct archive_tally {
    int requested; /* pipelines built while an archive was attached */
    int hits;      /* pipelines served by the archive (FailOnBinaryArchiveMiss succeeded) */
    int added;     /* pipelines compiled fresh and recorded into the archive */
    int add_failed;
    int rebuilt;   /* an existing archive file failed to load and was replaced */
} archive_tally_t;

/* Opens `path` as an MTLBinaryArchive; an unreadable/corrupt file yields a fresh, empty one. */
static id<MTLBinaryArchive> open_archive(id<MTLDevice> dev, NSString *path, archive_tally_t *t) {
    MTLBinaryArchiveDescriptor *desc = [[MTLBinaryArchiveDescriptor alloc] init];
    NSError *err = nil;
    if ([[NSFileManager defaultManager] fileExistsAtPath:path]) {
        desc.url = [NSURL fileURLWithPath:path];
        id<MTLBinaryArchive> loaded = [dev newBinaryArchiveWithDescriptor:desc error:&err];
        if (loaded) return loaded;
        t->rebuilt = 1;
        desc.url = nil;
        err = nil;
    }
    return [dev newBinaryArchiveWithDescriptor:desc error:&err];
}

static void log_cmd_error(const char *op, id<MTLCommandBuffer> cmd) {
    NSError *err = [cmd error];
    const char *msg = (err && [err localizedDescription])
        ? [[err localizedDescription] UTF8String]
        : "unknown GPU command-buffer error";
    fprintf(stderr, "ttla-metal: %s failed (status=%ld): %s\n",
            op, (long)[cmd status], msg ? msg : "unknown");
}

/* Serializes the archive to `<path>.tmp.<pid>` and atomically rename(2)s it into place. */
static int save_archive(id<MTLBinaryArchive> archive, NSString *path) {
    NSError *err = nil;
    NSString *dir = [path stringByDeletingLastPathComponent];
    if ([dir length] > 0) {
        if (![[NSFileManager defaultManager] createDirectoryAtPath:dir
                                       withIntermediateDirectories:YES
                                                        attributes:nil
                                                             error:&err]) {
            return 0;
        }
    }
    NSString *tmp = [NSString stringWithFormat:@"%@.tmp.%d", path, (int)getpid()];
    if (![archive serializeToURL:[NSURL fileURLWithPath:tmp] error:&err]) {
        unlink([tmp fileSystemRepresentation]);
        return 0;
    }
    if (rename([tmp fileSystemRepresentation], [path fileSystemRepresentation]) != 0) {
        unlink([tmp fileSystemRepresentation]);
        return 0;
    }
    return 1;
}

/* Builds one compute PSO, preferring the binary archive and recording misses into it. */
static id<MTLComputePipelineState> build_pso(
    id<MTLDevice> dev,
    id<MTLFunction> fn,
    id<MTLBinaryArchive> archive,
    archive_tally_t *t,
    NSError **err
) {
    MTLComputePipelineDescriptor *pd = [[MTLComputePipelineDescriptor alloc] init];
    pd.computeFunction = fn;
    if (archive) {
        t->requested += 1;
        pd.binaryArchives = @[ archive ];
        NSError *miss = nil;
        id<MTLComputePipelineState> hit =
            [dev newComputePipelineStateWithDescriptor:pd
                                               options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                            reflection:nil
                                                 error:&miss];
        if (hit) {
            t->hits += 1;
            return hit;
        }
        NSError *add_err = nil;
        if ([archive addComputePipelineFunctionsWithDescriptor:pd error:&add_err]) {
            t->added += 1;
        } else {
            t->add_failed += 1;
            pd.binaryArchives = nil;
        }
    }
    return [dev newComputePipelineStateWithDescriptor:pd
                                              options:MTLPipelineOptionNone
                                           reflection:nil
                                                error:err];
}

/* Builds the optional named PSO; returns 1 when absent, 0 on build failure. */
static int build_optional_pso(
    id<MTLDevice> dev,
    id<MTLLibrary> lib,
    NSString *name,
    id<MTLBinaryArchive> archive,
    archive_tally_t *t,
    id<MTLComputePipelineState> __strong *out,
    NSError **err
) {
    *out = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) return 1;
    *out = build_pso(dev, fn, archive, t, err);
    return *out != nil ? 1 : 0;
}

static int finish_cache_status(id<MTLBinaryArchive> archive, NSString *path, archive_tally_t *t) {
    if (!archive || !path) return TTLA_METAL_CACHE_DISABLED;
    if (t->requested > 0 && t->hits == t->requested) return TTLA_METAL_CACHE_HIT;
    if (t->add_failed > 0 || t->added == 0) return TTLA_METAL_CACHE_WRITE_FAILED;
    if (!save_archive(archive, path)) return TTLA_METAL_CACHE_WRITE_FAILED;
    return t->rebuilt ? TTLA_METAL_CACHE_REBUILT : TTLA_METAL_CACHE_WRITTEN;
}

int ttla_metal_create(
    const char *msl_source,
    size_t msl_len,
    const char *kernel_name,
    const char *archive_path,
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
        NSString *apath = (archive_path && archive_path[0] != '\0')
            ? [NSString stringWithUTF8String:archive_path]
            : nil;
        archive_tally_t tally = {0, 0, 0, 0, 0};
        id<MTLBinaryArchive> archive = apath ? open_archive(dev, apath, &tally) : nil;
        id<MTLComputePipelineState> pso = build_pso(dev, fn, archive, &tally, &err);
        if (!pso) {
            copy_err_str(err_buf, err_cap, err ? [err localizedDescription] : @"PSO creation failed");
            return TTLA_METAL_ERR_PIPELINE;
        }
        id<MTLComputePipelineState> claim_pso = nil;
        id<MTLComputePipelineState> fin_pso = nil;
        id<MTLComputePipelineState> rehash_pso = nil;
        if (!build_optional_pso(dev, lib, @"commit_claim", archive, &tally, &claim_pso, &err) ||
            !build_optional_pso(dev, lib, @"commit_finalize", archive, &tally, &fin_pso, &err) ||
            !build_optional_pso(dev, lib, @"rehash_table", archive, &tally, &rehash_pso, &err)) {
            copy_err_str(err_buf, err_cap, err ? [err localizedDescription] : @"aux PSO failed");
            return TTLA_METAL_ERR_PIPELINE;
        }
        if ((claim_pso == nil) != (fin_pso == nil)) {
            copy_err_str(err_buf, err_cap, @"commit_claim/commit_finalize must come as a pair");
            return TTLA_METAL_ERR_PIPELINE;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            copy_err_str(err_buf, err_cap, @"failed to create MTLCommandQueue");
            return TTLA_METAL_ERR_PIPELINE;
        }
        ttla_metal_ctx_t *ctx = (ttla_metal_ctx_t *)calloc(1, sizeof(ttla_metal_ctx_t));
        if (!ctx) return TTLA_METAL_ERR_ALLOC;
        ctx->cache_status = finish_cache_status(archive, apath, &tally);
        ctx->device = TTLA_BRIDGE_RETAIN(dev);
        ctx->queue = TTLA_BRIDGE_RETAIN(queue);
        ctx->pipeline = TTLA_BRIDGE_RETAIN(pso);
        ctx->claim_pipeline = claim_pso ? TTLA_BRIDGE_RETAIN(claim_pso) : NULL;
        ctx->finalize_pipeline = fin_pso ? TTLA_BRIDGE_RETAIN(fin_pso) : NULL;
        ctx->rehash_pipeline = rehash_pso ? TTLA_BRIDGE_RETAIN(rehash_pso) : NULL;
        NSUInteger max_tg = [pso maxTotalThreadsPerThreadgroup];
        if (claim_pso && [claim_pso maxTotalThreadsPerThreadgroup] < max_tg) {
            max_tg = [claim_pso maxTotalThreadsPerThreadgroup];
        }
        if (fin_pso && [fin_pso maxTotalThreadsPerThreadgroup] < max_tg) {
            max_tg = [fin_pso maxTotalThreadsPerThreadgroup];
        }
        if (rehash_pso && [rehash_pso maxTotalThreadsPerThreadgroup] < max_tg) {
            max_tg = [rehash_pso maxTotalThreadsPerThreadgroup];
        }
        ctx->max_threads_per_tg = (max_tg > 256) ? 256u : (uint32_t)max_tg;
        if (ctx->max_threads_per_tg == 0) ctx->max_threads_per_tg = 64u;
        *out_ctx = ctx;
        return TTLA_METAL_OK;
    }
}

int ttla_metal_cache_status(const ttla_metal_ctx_t *ctx) {
    return ctx ? ctx->cache_status : TTLA_METAL_CACHE_DISABLED;
}

void ttla_metal_destroy(ttla_metal_ctx_t *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->rehash_pipeline) TTLA_BRIDGE_RELEASE(ctx->rehash_pipeline);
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
    if (args->frontier_in_offset >= args->frontier_in->length) return TTLA_METAL_ERR_INVALID;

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
        [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->frontier_in->buffer)
                offset:(NSUInteger)args->frontier_in_offset
               atIndex:1];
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
        uint64_t grid = (((uint64_t)n + tg - 1ull) / tg) * tg;
        MTLSize grid_sz = MTLSizeMake((NSUInteger)grid, 1, 1);
        MTLSize tg_sz = MTLSizeMake(tg, 1, 1);
        [enc dispatchThreads:grid_sz threadsPerThreadgroup:tg_sz];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            log_cmd_error("dispatch_wave", cmd);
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
            log_cmd_error("commit_round", cmd);
            return TTLA_METAL_ERR_DISPATCH;
        }
        return TTLA_METAL_OK;
    }
}

static uint32_t clamp_tg(const ttla_metal_ctx_t *ctx, uint32_t requested) {
    uint32_t tg = requested ? requested : ctx->max_threads_per_tg;
    if (tg > ctx->max_threads_per_tg) tg = ctx->max_threads_per_tg;
    if (tg > 256u) tg = 256u;
    return tg ? tg : 1u;
}

int ttla_metal_fill(ttla_metal_ctx_t *ctx, ttla_metal_buf_t *buf, uint32_t byte) {
    if (!ctx || !buf || !buf->buffer || buf->length == 0 || byte > 0xFFu) {
        return TTLA_METAL_ERR_INVALID;
    }
    @autoreleasepool {
        id<MTLCommandQueue> queue = TTLA_BRIDGE_OBJ(id<MTLCommandQueue>, ctx->queue);
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        if (!cmd) return TTLA_METAL_ERR_DISPATCH;
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        if (!blit) return TTLA_METAL_ERR_DISPATCH;
        [blit fillBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, buf->buffer)
                   range:NSMakeRange(0, buf->length)
                   value:(uint8_t)byte];
        [blit endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            log_cmd_error("fill", cmd);
            return TTLA_METAL_ERR_DISPATCH;
        }
        return TTLA_METAL_OK;
    }
}

int ttla_metal_rehash(
    ttla_metal_ctx_t *ctx,
    const ttla_metal_rehash_args_t *args
) {
    if (!ctx || !ctx->rehash_pipeline || !args || !args->old_primary || !args->old_slots ||
        !args->new_primary || !args->new_slots || !args->counters ||
        args->counters->length < 8 || args->empty_byte > 0xFFu) {
        return TTLA_METAL_ERR_INVALID;
    }
    @autoreleasepool {
        id<MTLCommandQueue> queue = TTLA_BRIDGE_OBJ(id<MTLCommandQueue>, ctx->queue);
        id<MTLComputePipelineState> pso =
            TTLA_BRIDGE_OBJ(id<MTLComputePipelineState>, ctx->rehash_pipeline);
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        if (!cmd) return TTLA_METAL_ERR_DISPATCH;

        /* Blit pass: clear the new table and counters (tracked hazards order it before compute). */
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        if (!blit) return TTLA_METAL_ERR_DISPATCH;
        [blit fillBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->new_primary->buffer)
                   range:NSMakeRange(0, args->new_primary->length)
                   value:(uint8_t)args->empty_byte];
        [blit fillBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->counters->buffer)
                   range:NSMakeRange(0, args->counters->length)
                   value:0];
        [blit endEncoding];

        if (args->params.old_cap > 0) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) return TTLA_METAL_ERR_DISPATCH;
            [enc setComputePipelineState:pso];
            [enc setBytes:&args->params length:sizeof(args->params) atIndex:0];
            [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->old_primary->buffer) offset:0 atIndex:1];
            [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->old_slots->buffer) offset:0 atIndex:2];
            [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->new_primary->buffer) offset:0 atIndex:3];
            [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->new_slots->buffer) offset:0 atIndex:4];
            [enc setBuffer:TTLA_BRIDGE_OBJ(id<MTLBuffer>, args->counters->buffer) offset:0 atIndex:5];
            uint32_t tg = clamp_tg(ctx, 0);
            [enc dispatchThreads:MTLSizeMake(args->params.old_cap, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [enc endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            log_cmd_error("rehash", cmd);
            return TTLA_METAL_ERR_DISPATCH;
        }
        return TTLA_METAL_OK;
    }
}
#endif
