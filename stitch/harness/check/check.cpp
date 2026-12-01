#include "../objects.hpp"

static size_t bounded_strnlen(const char* buf, size_t cap) {
    size_t n = 0;
    while (n < cap && buf[n] != '\0') n++;
    return n;
}

static uint32_t mode_from_choice(int idx) {
    switch (idx) {
        case 0: return TIGER_TLA_MODE_AUTO;
        case 1: return TIGER_TLA_MODE_FORCE_GENERAL;
        case 2: return TIGER_TLA_MODE_FORCE_BITPACK;
        default: return TIGER_TLA_MODE_COMPARE_TIERS;
    }
}

New<SpecHandle> make_structured_spec(stitch::Val<ValidSpec, 4096> val) {
    return new SpecPair{val->tla, val->cfg};
}
STITCH_ENDPOINT(make_structured_spec);

New<SpecHandle> make_raw_spec(Str<8192, TlaText> tla, Str<2048, CfgText> cfg) {
    return new SpecPair{std::string(tla.c_str(), tla.size()),
                        std::string(cfg.c_str(), cfg.size())};
}
STITCH_ENDPOINT(make_raw_spec);

void check_compare_tiers(Borrow<SpecHandle> spec, OneOf<1, 2, 4> workers) {
    tiger_tla_c_result_t res{};
    int rc = tiger_tla_check_buffers(
        spec->tla.data(), spec->tla.size(),
        spec->cfg.data(), spec->cfg.size(),
        TIGER_TLA_MODE_COMPARE_TIERS, (uint32_t)workers, &res);
    stitch::require(rc == 0, "rejected buffer");
    stitch::check(res.tier_mismatch == 0, "general vs bitpack tier disagreed");
    stitch::check(bounded_strnlen(res.violated_name, sizeof(res.violated_name)) <
                  sizeof(res.violated_name), "violated_name not terminated");
    stitch::check(bounded_strnlen(res.error_message, sizeof(res.error_message)) <
                  sizeof(res.error_message), "error_message not terminated");
}
STITCH_ENDPOINT(check_compare_tiers);

void check_worker_parity(
    Borrow<SpecHandle> spec,
    OneOf<0, 1, 2, 3> mode_idx,
    OneOf<2, 4> workers
) {
    uint32_t mode = mode_from_choice(mode_idx);
    tiger_tla_c_result_t r1{};
    tiger_tla_c_result_t rw{};
    int rc1 = tiger_tla_check_buffers(
        spec->tla.data(), spec->tla.size(),
        spec->cfg.data(), spec->cfg.size(),
        mode, 1, &r1);
    int rcw = tiger_tla_check_buffers(
        spec->tla.data(), spec->tla.size(),
        spec->cfg.data(), spec->cfg.size(),
        mode, (uint32_t)workers, &rw);
    stitch::require(rc1 == 0 && rcw == 0, "rejected buffer");
    stitch::check(r1.tier_mismatch == 0 && rw.tier_mismatch == 0, "tier mismatch");
    if (r1.status == 0) {
        stitch::check(rw.status == 0, "multi-worker status diverged from w=1 ok");
        stitch::check(r1.generated == rw.generated && r1.distinct == rw.distinct &&
                      r1.depth == rw.depth,
                      "multi-worker state counts diverged on passing spec");
    } else if (rw.status == 0) {
        stitch::check(false, "multi-worker passed while w=1 failed");
    }
}
STITCH_ENDPOINT(check_worker_parity);

void toggle_deadlock_cfg(Borrow<SpecHandle> spec, Bool enabled) {
    const std::string line = enabled ? "\nCHECK_DEADLOCK TRUE\n" : "\nCHECK_DEADLOCK FALSE\n";
    if (spec->cfg.size() + line.size() <= 4096) spec->cfg += line;
}
STITCH_ENDPOINT(toggle_deadlock_cfg);

void check_bad_abi_args(U32 bad_mode, U32 bad_workers) {
    tiger_tla_c_result_t res{};
    if (bad_mode > TIGER_TLA_MODE_COMPARE_TIERS) {
        int rc = tiger_tla_check_buffers("x", 1, "", 0, bad_mode, 1, &res);
        stitch::check(rc < 0, "invalid mode must fail negatively");
        stitch::check(res.exit_code == 255, "invalid mode must set exit 255");
    }
    if (bad_workers > 1024) {
        int rc = tiger_tla_check_buffers("x", 1, "", 0, TIGER_TLA_MODE_AUTO, bad_workers, &res);
        stitch::check(rc < 0, "excess workers must fail negatively");
        stitch::check(res.exit_code == 255, "excess workers must set exit 255");
    }
    int rc_null_buf = tiger_tla_check_buffers(nullptr, 4, "", 0, TIGER_TLA_MODE_AUTO, 1, &res);
    stitch::check(rc_null_buf < 0, "null tla buffer with non-zero length must fail");
    int rc_null_res = tiger_tla_check_buffers("x", 1, "", 0, TIGER_TLA_MODE_AUTO, 1, nullptr);
    stitch::check(rc_null_res < 0, "null result pointer must fail");
}
STITCH_ENDPOINT(check_bad_abi_args);
