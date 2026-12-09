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
} ttla_metal_wave_args_t;

/* Returns 1 if a default Apple Metal GPU device is available, else 0. */
int ttla_metal_is_available(void);

/* Copies the default Metal device name into `buf` (NUL-terminated). Returns 0 on success. */
int ttla_metal_device_name(char *buf, size_t cap);

/* Compiles MSL 3.1 source at runtime and creates a compute pipeline for `kernel_name`. */
int ttla_metal_create(
    const char *msl_source,
    size_t msl_len,
    const char *kernel_name,
    char *err_buf,
    size_t err_cap,
    ttla_metal_ctx_t **out_ctx
);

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

/* Matches the 12 Metal bindings `[[buffer(0)]]..[[buffer(11)]]` of commit_claim/commit_finalize. */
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

/* Encodes commit_claim + encoder memory barrier + commit_finalize in one command buffer. */
int ttla_metal_commit_round(
    ttla_metal_ctx_t *ctx,
    const ttla_metal_commit_args_t *args
);

#ifdef __cplusplus
}
#endif

#endif
