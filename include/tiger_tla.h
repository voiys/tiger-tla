#ifndef TIGER_TLA_H
#define TIGER_TLA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum tiger_tla_mode {
    TIGER_TLA_MODE_AUTO = 0,
    TIGER_TLA_MODE_FORCE_GENERAL = 1,
    TIGER_TLA_MODE_FORCE_BITPACK = 2,
    TIGER_TLA_MODE_COMPARE_TIERS = 3,
} tiger_tla_mode_t;

typedef struct tiger_tla_c_result {
    uint8_t status;
    uint8_t exit_code;
    uint8_t used_bitpack;
    uint8_t tier_mismatch;
    uint32_t depth;
    uint64_t generated;
    uint64_t distinct;
    uint64_t init_generated;
    uint64_t init_distinct;
    char violated_name[128];
    char error_message[256];
} tiger_tla_c_result_t;

int tiger_tla_check_buffers(
    const char *tla_ptr,
    size_t tla_len,
    const char *cfg_ptr,
    size_t cfg_len,
    uint32_t mode_flags,
    uint32_t workers,
    tiger_tla_c_result_t *out_result
);

#define TIGER_TLA_TRACE_REQUIRE_ALL_ACTIONS 0x01u
#define TIGER_TLA_TRACE_REQUIRE_ALL_FIELDS  0x02u
#define TIGER_TLA_TRACE_SKIP_INVARIANTS     0x04u
#define TIGER_TLA_TRACE_SKIP_CONSTRAINTS    0x08u

typedef struct tiger_tla_trace_result {
    uint8_t status;
    uint8_t exit_code;
    uint8_t reserved[2];
    uint32_t lines_processed;
    uint32_t states_matched;
    uint32_t hidden_steps_used;
    uint32_t stutter_count;
    uint32_t diverged_line;
    char violated_invariant[128];
    char message[256];
} tiger_tla_trace_result_t;

int tiger_tla_validate_trace(
    const char *tla_ptr,
    size_t tla_len,
    const char *cfg_ptr,
    size_t cfg_len,
    const char *ndjson_ptr,
    size_t ndjson_len,
    uint32_t max_hidden_steps,
    uint32_t flags,
    tiger_tla_trace_result_t *out_result
);

#ifdef __cplusplus
}
#endif

#endif
