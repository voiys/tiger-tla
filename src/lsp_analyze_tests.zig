//! Unit tests for `lsp_analyze.zig`.
const lsp_an = @import("lsp_analyze.zig");
const lsp_catalog = @import("lsp_catalog.zig");
const std = @import("std");

const testing = std.testing;
const DocAnalysis = lsp_an.DocAnalysis;

test "analyze catches arity errors, missing UNCHANGED, and coupled cfg errors" {
    const gpa = testing.allocator;
    var cat = lsp_catalog.ModuleCatalog.init(gpa);
    defer cat.deinit();
    var tla = DocAnalysis.init(gpa);
    defer tla.deinit();
    var cfg = DocAnalysis.init(gpa);
    defer cfg.deinit();

    const tla_src =
        \\---- MODULE Test ----
        \\EXTENDS Sequences
        \\CONSTANT Nodes
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Step == x' = x + 1 /\ Len(x, y) = 2
        \\Next == Step
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Nxt\n";
    try lsp_an.analyze_tla(tla_src, &cat, &tla);
    try lsp_an.analyze_cfg(cfg_src, &cfg);
    try lsp_an.couple_workspace(&tla, &cfg, &cat);

    var saw_arity = false;
    var saw_unchanged = false;
    var saw_unassigned = false;
    var saw_cfg_undef = false;
    for (tla.diags.items) |d| {
        if (std.mem.eql(u8, d.code, "arity-mismatch")) saw_arity = true;
        if (std.mem.eql(u8, d.code, "missing-unchanged")) saw_unchanged = true;
    }
    for (tla.coupling_diags.items) |d| {
        if (std.mem.eql(u8, d.code, "unassigned-constant")) saw_unassigned = true;
    }
    for (cfg.coupling_diags.items) |d| {
        if (std.mem.eql(u8, d.code, "cfg-undefined-ref")) saw_cfg_undef = true;
    }
    try testing.expect(saw_arity);
    try testing.expect(saw_unchanged);
    try testing.expect(saw_unassigned);
    try testing.expect(saw_cfg_undef);
}
