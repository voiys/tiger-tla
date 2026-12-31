#ifndef TTLA_METAL_H
#define TTLA_METAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ttla_metal_ctx ttla_metal_ctx_t;
typedef struct ttla_metal_buf ttla_metal_buf_t;

typedef enum ttla_metal_status {
    TTLA_METAL_OK = 0,
    TTLA_METAL_ERR_NO_DEVICE = 1,
    TTLA_METAL_ERR_COMPILE = 2,
    TTLA_METAL_ERR_PIPELINE = 3,
    TTLA_METAL_ERR_ALLOC = 4,
    TTLA_METAL_ERR_DISPATCH = 5,
    TTLA_METAL_ERR_INVALID = 6
} ttla_metal_status_t;

/* Matches `struct BfsParams` emitted by `src/gpu_msl.zig` (24 bytes). */
typedef struct ttla_metal_bfs_params {
    uint32_t frontier_in_len;
    uint32_t frontier_out_cap;
    uint32_t table_mask;
    uint32_t check_deadlock;
    uint32_t max_probe;
    uint32_t _pad0;
} ttla_metal_bfs_params_t;

/* Matches the 9 Metal compute kernel bindings `[[buffer(0)]]..[[buffer(8)]]`. */
typedef struct ttla_metal_wave_args {
    ttla_metal_bfs_params_t params;
    ttla_metal_buf_t *frontier_in;     /* buffer(1) */
    ttla_metal_buf_t *frontier_out;    /* buffer(2) */
    ttla_metal_buf_t *out_count;       /* buffer(3) */
    ttla_metal_buf_t *generated_count; /* buffer(4) */
    ttla_metal_buf_t *violation_flag;  /* buffer(5) */
    ttla_metal_buf_t *violation_out;   /* buffer(6) */
    ttla_metal_buf_t *visited_primary; /* buffer(7) */
    ttla_metal_buf_t *visited_slots;   /* buffer(8) */
    uint32_t threadgroup_size;         /* 0 => auto (min(maxTotalThreads, 256)) */
    uint64_t frontier_in_offset;       /* byte offset into frontier_in (frontier chunking) */
} ttla_metal_wave_args_t;

/* Runtime Apple Silicon hardware profile returned by `ttla_metal_hw_profile`. */
typedef struct ttla_metal_hw_profile {
    uint32_t apple_family;            /* 7=M1, 8=M2, 9=M3/M4, 10=M5, 0=non-Apple */
    uint32_t has_unified_memory;      /* 1 on unified-memory Apple Silicon GPUs */
    uint32_t max_table_pow2_4b;       /* dynamic max log2 table cap for 4 B/slot tables (27..29) */
    uint32_t max_table_pow2_wide;     /* dynamic max log2 table cap for wide tables (26..28) */
    uint64_t recommended_working_set; /* [device recommendedMaxWorkingSetSize] */
    uint64_t max_buffer_length;       /* [device maxBufferLength] */
} ttla_metal_hw_profile_t;

/* Per-context GPU hardware timestamp & call profile (`TTLA_GPU_PROFILE=1`). */
typedef struct ttla_metal_profile {
    uint64_t compile_ns;
    uint64_t fill_gpu_ns;
    uint64_t bfs_gpu_ns;
    uint64_t commit_gpu_ns;
    uint64_t rehash_gpu_ns;
    uint64_t trace_gpu_ns;
    uint32_t fill_calls;
    uint32_t bfs_calls;
    uint32_t commit_calls;
    uint32_t rehash_calls;
    uint32_t trace_calls;
    uint32_t _pad0;
} ttla_metal_profile_t;

/* Queries the default Metal GPU's runtime hardware profile. Returns 0 on success. */
int ttla_metal_hw_profile(ttla_metal_hw_profile_t *out);

/* Copies accumulated per-phase GPU timings and call counts from `ctx`. */
void ttla_metal_get_profile(const ttla_metal_ctx_t *ctx, ttla_metal_profile_t *out);

/* Resets accumulated phase timings and call counts (preserving compile_ns). */
void ttla_metal_reset_profile(ttla_metal_ctx_t *ctx);

/* Returns 1 if a default Apple Metal GPU device is available, else 0. */
int ttla_metal_is_available(void);

/* Copies the default Metal device name into `buf` (NUL-terminated). Returns 0 on success. */
int ttla_metal_device_name(char *buf, size_t cap);

/* Outcome of the optional MTLBinaryArchive pipeline cache (`ttla_metal_cache_status`). */
typedef enum ttla_metal_cache_status {
    TTLA_METAL_CACHE_DISABLED = 0,     /* archive_path == NULL (e.g. TTLA_NO_GPU_CACHE=1) */
    TTLA_METAL_CACHE_HIT = 1,          /* every pipeline loaded from the archive */
    TTLA_METAL_CACHE_WRITTEN = 2,      /* miss: compiled fresh, archive serialized atomically */
    TTLA_METAL_CACHE_REBUILT = 3,      /* corrupt/incompatible archive replaced by a fresh one */
    TTLA_METAL_CACHE_WRITE_FAILED = 4  /* compiled fresh, but archive could not be written */
} ttla_metal_cache_status_t;

/*
 * Compiles MSL 3.1 source at runtime and creates a compute pipeline for `kernel_name`
 * (plus the optional indirect BFS, wide commit, and `rehash_table` kernels when present).
 * `archive_path` (nullable) names an MTLBinaryArchive file used to skip GPU backend
 * compilation on a hit; on a miss it is serialized via temp file + rename(2).
 */
int ttla_metal_create(
    const char *msl_source,
    size_t msl_len,
    const char *kernel_name,
    const char *archive_path,
    char *err_buf,
    size_t err_cap,
    ttla_metal_ctx_t **out_ctx
);

/* Returns the `ttla_metal_cache_status_t` recorded by `ttla_metal_create`. */
int ttla_metal_cache_status(const ttla_metal_ctx_t *ctx);

/* Releases the Metal pipeline, command queue, and device context. */
void ttla_metal_destroy(ttla_metal_ctx_t *ctx);

/* Allocates a zero-copy Apple Silicon unified-memory (MTLResourceStorageModeShared) buffer. */
int ttla_metal_alloc_shared(
    ttla_metal_ctx_t *ctx,
    size_t byte_len,
    ttla_metal_buf_t **out_buf
);

/* Returns the CPU-accessible pointer to a shared Metal buffer's contents. */
void *ttla_metal_buf_contents(ttla_metal_buf_t *buf);

/* Returns the allocated byte length of a shared Metal buffer. */
size_t ttla_metal_buf_length(const ttla_metal_buf_t *buf);

/* Frees a Metal buffer wrapper and releases its underlying MTLBuffer. */
void ttla_metal_buf_free(ttla_metal_buf_t *buf);

/* Matches `struct CommitParams` emitted by `src/gpu_msl.zig` for wide MSL tables (24 bytes). */
typedef struct ttla_metal_commit_params {
    uint32_t active_len;
    uint32_t frontier_out_cap;
    uint32_t table_mask;
    uint32_t max_probe;
    uint32_t use_active;
    uint32_t _pad0;
} ttla_metal_commit_params_t;

/* Matches the 12 Metal bindings `[[buffer(0)]]..[[buffer(11)]]` of commit_claim_indirect/commit_finalize_indirect. */
typedef struct ttla_metal_commit_args {
    ttla_metal_commit_params_t params;
    ttla_metal_buf_t *cand;            /* buffer(1) */
    ttla_metal_buf_t *cand_slot;       /* buffer(2) */
    ttla_metal_buf_t *active_in;       /* buffer(3) */
    ttla_metal_buf_t *active_out;      /* buffer(4) */
    ttla_metal_buf_t *residual_count;  /* buffer(5) */
    ttla_metal_buf_t *frontier_out;    /* buffer(6) */
    ttla_metal_buf_t *out_count;       /* buffer(7) */
    ttla_metal_buf_t *violation_flag;  /* buffer(8) */
    ttla_metal_buf_t *violation_out;   /* buffer(9) */
    ttla_metal_buf_t *visited_primary; /* buffer(10) */
    ttla_metal_buf_t *visited_slots;   /* buffer(11) */
    uint32_t threadgroup_size;         /* 0 => auto */
} ttla_metal_commit_args_t;

/* Encodes and executes one synchronous BFS frontier expansion wave on the Metal GPU. */
int ttla_metal_dispatch_wave(
    ttla_metal_ctx_t *ctx,
    const ttla_metal_wave_args_t *args
);

/* Matches `struct RehashParams` emitted by `src/gpu_msl.zig` (16 bytes). */
typedef struct ttla_metal_rehash_params {
    uint32_t old_cap;
    uint32_t new_mask;
    uint32_t max_probe;
    uint32_t _pad0;
} ttla_metal_rehash_params_t;

/* Bindings `[[buffer(0)]]..[[buffer(5)]]` of the `rehash_table` kernel. */
typedef struct ttla_metal_rehash_args {
    ttla_metal_rehash_params_t params;
    ttla_metal_buf_t *old_primary;     /* buffer(1) */
    ttla_metal_buf_t *old_slots;       /* buffer(2) */
    ttla_metal_buf_t *new_primary;     /* buffer(3): blit-filled with `empty_byte` first */
    ttla_metal_buf_t *new_slots;       /* buffer(4) */
    ttla_metal_buf_t *counters;        /* buffer(5): u32[2] {moved, failed}, zeroed first */
    uint32_t empty_byte;               /* 0xFF (exact_u32 sentinel) or 0x00 (wide tags) */
} ttla_metal_rehash_args_t;

/* Fills the whole buffer with `byte` on the GPU (blit encoder) and waits for completion. */
int ttla_metal_fill(ttla_metal_ctx_t *ctx, ttla_metal_buf_t *buf, uint32_t byte);

/* Blit-clears the new table + counters, then re-inserts every old key in parallel. */
int ttla_metal_rehash(
    ttla_metal_ctx_t *ctx,
    const ttla_metal_rehash_args_t *args
);

/* Matches `struct CommitIndirectState` emitted by `src/gpu_msl.zig` (32 bytes). */
typedef struct ttla_metal_commit_indirect_state {
    uint32_t tg_x;
    uint32_t tg_y;
    uint32_t tg_z;
    uint32_t active_len;
    uint32_t use_active;
    uint32_t rounds_done;
    uint32_t tg_size;
    uint32_t _pad0;
} ttla_metal_commit_indirect_state_t;

/* Batches up to `max_rounds` claim/finalize/step rounds into one command buffer. */
int ttla_metal_commit_batch(
    ttla_metal_ctx_t *ctx,
    const ttla_metal_commit_args_t *args,
    ttla_metal_buf_t *indirect_buf,
    uint32_t max_rounds
);

/* Matches `struct BfsIndirectState` emitted by `src/gpu_msl.zig` (48 bytes). */
typedef struct ttla_metal_bfs_indirect_state {
    uint32_t tg_x;
    uint32_t tg_y;
    uint32_t tg_z;
    uint32_t frontier_in_len;
    uint32_t waves_done;
    uint32_t peak_frontier;
    uint32_t tg_size;
    uint32_t grow_thresh;
    uint32_t table_grow_lo;
    uint32_t table_grow_hi;
    uint32_t distinct_lo;
    uint32_t distinct_hi;
} ttla_metal_bfs_indirect_state_t;

/* Batches up to `max_waves` non-wide BFS waves (ping-ponging frontier_in/frontier_out)
 * inside one command buffer with GPU indirect dispatch and zero per-wave CPU sync. */
int ttla_metal_bfs_batch(
    ttla_metal_ctx_t *ctx,
    const ttla_metal_wave_args_t *args,
    ttla_metal_buf_t *indirect_buf,
    uint32_t max_waves
);

#ifdef __cplusplus
}
#endif

#endif
