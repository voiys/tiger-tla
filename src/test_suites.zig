//! Comptime-partitioned unit test suites for fast subsystem iteration.
//!
//! Imports `internal.zig` directly inside the root `src/` module so Zig discovers
//! `test` blocks only for the selected suite without duplicating `@import(...)` lines.
//! A comptime assertion guarantees every module in `internal.zig` is assigned to a suite.

const std = @import("std");
const opts = @import("test_options");
const internal = @import("internal.zig");

const Suite = enum { parser, eval, bfs, gpu, jit, core, tools, all };

const parser_mods = [_][]const u8{
    "mem_util",
    "intern",
    "types",
    "ast",
    "ast_kids",
    "lexer",
    "parser",
    "cfg_parser",
    "bundled",
    "module_loader",
    "pcal",
};

const eval_mods = [_][]const u8{
    "value",
    "cbor",
    "community",
    "apalache_ops",
    "stdlib",
    "eval",
    "test_support",
};

const bfs_mods = [_][]const u8{
    "spin_barrier",
    "general_ir",
    "por",
    "auto_symmetry",
    "general_bfs",
    "packed_row",
    "liveness",
    "simulate",
    "dump",
    "disk_store",
    "cache",
};

const gpu_mods = [_][]const u8{
    "bitpack_ir",
    "gpu_ir",
    "gpu_dom_infer",
    "gpu_lower",
    "gpu_lower_rules",
    "gpu_msl",
    "gpu_sim",
    "gpu_metal",
    "gpu_host_rt",
};

const jit_mods = [_][]const u8{
    "x64_asm",
    "a64_asm",
    "jit_rt",
    "jit_arch",
    "jit_mac_a64",
    "jit_mac_x64",
    "jit_common",
    "jit_lower_load",
    "jit_lower_tos",
    "jit_lower_cold",
    "jit_lower_ops",
    "jit_lower_call",
    "jit_lower_fused_br",
    "jit_lower_fused_packed",
    "jit_lower_dom",
    "jit_lower_member",
    "jit_lower_ev",
    "jit_lower_assign",
    "jit_lower_choice",
    "jit_lower_loop",
    "jit_x64",
    "jit_x64_lower_tests",
    "jit_a64",
    "gpu_jit_rt",
    "gpu_jit_arch",
    "gpu_jit_mac_a64",
    "gpu_jit_mac_x64",
    "gpu_jit_common",
    "gpu_jit_lower_tape",
    "gpu_jit_lower_fused",
    "gpu_jit_lower_ops",
    "gpu_jit_lower_read",
    "gpu_jit_lower_write",
    "gpu_jit_lower_rules",
    "gpu_jit_lower_seq",
    "gpu_jit_lower_sym",
    "gpu_jit_x64",
    "gpu_jit_a64",
    "gpu_jit_tests_ops",
    "gpu_jit_tests_e2e",
    "gpu_jit_tests_x64",
    "aot",
};

const core_mods = parser_mods ++ eval_mods ++ bfs_mods ++ gpu_mods ++ jit_mods ++
    [_][]const u8{
        "pipeline",
        "pipeline_gpu_tests",
        "pipeline_por_tests",
        "pipeline_jit_tests",
        "pipeline_check_tests",
    };

const tools_mods = [_][]const u8{
    "smt",
    "symbolic",
    "btor2",
    "portfolio",
    "trace",
    "conform",
    "itf",
    "typecheck",
    "api",
    "json_v1",
    "json_doc",
    "json_parse",
    "jsonrpc",
    "lsp_text",
    "lsp_lex",
    "lsp_catalog",
    "lsp_analyze_ast",
    "lsp_analyze",
    "lsp_features",
    "lsp",
    "error_codes",
    "unicode_norm",
    "mutate",
    "vacuity",
    "suite",
    "trace_viz",
    "dap",
};

const all_mods = core_mods ++ tools_mods;

comptime {
    std.debug.assert(all_mods.len == std.meta.declarations(internal).len);
}

test {
    const suite = comptime std.meta.stringToEnum(Suite, opts.suite) orelse
        @compileError("unknown test suite: " ++ opts.suite);
    const mods = comptime switch (suite) {
        .parser => &parser_mods,
        .eval => &eval_mods,
        .bfs => &bfs_mods,
        .gpu => &gpu_mods,
        .jit => &jit_mods,
        .core => &core_mods,
        .tools => &tools_mods,
        .all => &all_mods,
    };
    inline for (mods) |name| {
        _ = @field(internal, name);
    }
}
