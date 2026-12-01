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

#ifdef __cplusplus
}
#endif

#endif
