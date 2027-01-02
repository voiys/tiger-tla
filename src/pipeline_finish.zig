//! General-tier post-search steps: postconditions, the Stage 2 cache snapshot, the
//! state-graph export, the state-graph dump file, and the compare-tier verdict check.
//!
//! Extracted from `pipeline.zig` as a lower-level sibling module (never imports `pipeline.zig`).
//! No function here calls itself.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const cache = @import("cache.zig");
const dump = @import("dump.zig");
const eval = @import("eval.zig");
const pipe_base = @import("pipeline_base.zig");
const pipe_lowered = @import("pipeline_lowered.zig");
const simulate = @import("simulate.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const OomError = pipe_base.OomError;
const set_failure = pipe_base.set_failure;
const Run = pipe_lowered.Run;

/// Stage 2 caches row-encoded reachable states for invariant re-checks (bounded by row cap
/// and the 256 MiB encoded payload ceiling in `store_cache_after_search`).
pub const cache_stage2_row_cap: u64 = 200_000;

pub fn finish_general_post(
    run: Run,
    graph: *types.CsrGraph,
    rows: []const ValueId,
    r_in: types.CheckResult,
) OomError!types.CheckResult {
    var r = r_in;
    errdefer r.deinit(run.gpa);
    assert(run.env.frozen);
    assert(run.opts.workers >= 1);
    if (r.status == .ok and run.env.live_props.items.len > 0) {
        if (try simulate.check_postconditions(run.gpa, run.env)) |pf_in| {
            var pf = pf_in;
            pf.generated = r.generated;
            pf.distinct = r.distinct;
            pf.queue = r.queue;
            pf.depth = r.depth;
            pf.init_generated = r.init_generated;
            pf.init_distinct = r.init_distinct;
            r.deinit(run.gpa);
            r = pf;
        }
    }
    if (run.stage2_out != null and !run.opts.record_graph and r.status == .ok) {
        try capture_stage2_general(run, rows, &r);
    }
    if (run.opts.capture_graph_max > 0 and graph.state_count > 0) {
        r.graph_export = try capture_graph_export(
            run.gpa,
            run.env,
            graph,
            rows,
            run.opts.capture_graph_max,
        );
    }
    return r;
}

/// Captures a row-encoded Stage 2 cache snapshot from the general tier.
fn capture_stage2_general(
    run: Run,
    rows: []const ValueId,
    r: *const types.CheckResult,
) OomError!void {
    const out_ptr = run.stage2_out.?;
    assert(out_ptr.* == null);
    assert(r.status == .ok);
    const n = run.env.var_count();
    if (n == 0 or r.distinct > cache_stage2_row_cap) return;
    const distinct_usize: usize = @intCast(r.distinct);
    const expect_len = std.math.mul(usize, distinct_usize, n) catch return;
    if (rows.len != expect_len) return;
    const meta: cache.Stage2Meta = .{
        .generated = r.generated,
        .distinct = r.distinct,
        .depth = r.depth,
        .init_generated = r.init_generated,
        .init_distinct = r.init_distinct,
        .outdegree = r.outdegree,
    };
    out_ptr.* = try cache.Stage2Entry.from_rows(run.gpa, run.env, meta, rows, &.{});
}

pub fn capture_graph_export(
    gpa: Allocator,
    env: *eval.ModelEnv,
    graph: *types.CsrGraph,
    rows: []const ValueId,
    cap: u32,
) OomError!*types.GraphExport {
    assert(cap > 0);
    assert(graph.state_count > 0);
    const ge = try gpa.create(types.GraphExport);
    ge.* = .{};
    errdefer {
        ge.deinit(gpa);
        gpa.destroy(ge);
    }
    ge.level_counts = try count_graph_levels(gpa, graph.level[0..graph.state_count]);
    ge.vars = try copy_var_names(gpa, env);
    if (graph.state_count <= cap) {
        const states_text = if (env.var_count() == 0)
            try dump.empty_states(gpa, graph.state_count)
        else
            try dump.format_general_states(gpa, env, rows);
        errdefer dump.free_texts(gpa, states_text);
        const actions = try dump.general_action_names(gpa, env);
        ge.states_text = states_text;
        ge.actions = actions;
        ge.graph = graph.*;
        graph.* = types.CsrGraph.init_empty();
    }
    return ge;
}

fn count_graph_levels(gpa: Allocator, levels: []const u32) OomError![]u32 {
    assert(levels.len > 0);
    var max_lvl: u32 = 0;
    for (levels) |lvl| {
        if (lvl > max_lvl) max_lvl = lvl;
    }
    assert(max_lvl > 0);
    const counts = try gpa.alloc(u32, max_lvl);
    @memset(counts, 0);
    for (levels) |lvl| {
        if (lvl > 0 and lvl <= max_lvl) counts[lvl - 1] += 1;
    }
    return counts;
}

fn copy_var_names(gpa: Allocator, env: *const eval.ModelEnv) OomError![][]u8 {
    const n = env.vars.items.len;
    assert(n < std.math.maxInt(u32));
    if (n == 0) return &.{};
    const out = try gpa.alloc([]u8, n);
    var done: usize = 0;
    errdefer {
        for (out[0..done]) |s| gpa.free(s);
        gpa.free(out);
    }
    while (done < n) : (done += 1) {
        out[done] = try gpa.dupe(u8, env.name_text(env.vars.items[done]));
    }
    assert(done == n);
    return out;
}

pub fn write_dump(
    run: Run,
    path: []const u8,
    graph: *const types.CsrGraph,
    rows: []const ValueId,
    r: *types.CheckResult,
) OomError!void {
    assert(path.len > 0);
    assert(run.opts.record_graph);
    const fail_on_err = r.status == .ok;
    if (comptime builtin.target.os.tag == .freestanding) {
        if (fail_on_err) return set_failure(
            run.gpa,
            r,
            .runtime_error,
            "State dump is unavailable here.",
            .{},
        );
        return;
    }
    const base = std.fs.path.basename(path);
    if (base.len == 0) {
        if (fail_on_err) return set_failure(
            run.gpa,
            r,
            .runtime_error,
            "Invalid dump path: {s}",
            .{path},
        );
        return;
    }
    const states = if (run.env.var_count() == 0 and graph.state_count > 0)
        try dump.empty_states(run.gpa, graph.state_count)
    else
        try dump.format_general_states(run.gpa, run.env, rows);
    defer dump.free_texts(run.gpa, states);
    const acts = try dump.general_action_names(run.gpa, run.env);
    defer dump.free_texts(run.gpa, acts);
    const fmt: dump.DumpFormat = if (run.opts.dump_dot) .dot else .tlc_text;
    const dir_path = std.fs.path.dirname(path) orelse ".";
    var dir = (if (std.fs.path.isAbsolute(dir_path))
        std.Io.Dir.openDirAbsolute(run.io, dir_path, .{})
    else
        std.Io.Dir.cwd().openDir(run.io, dir_path, .{})) catch |err| {
        if (!fail_on_err) return;
        return set_failure(run.gpa, r, .runtime_error, "Cannot open dump directory {s}: {s}", .{
            dir_path, @errorName(err),
        });
    };
    defer dir.close(run.io);
    dump.write_to_file(run.io, dir, base, fmt, graph, states, acts) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (!fail_on_err) return;
        return set_failure(run.gpa, r, .runtime_error, "Cannot write dump file {s}: {s}", .{
            path, @errorName(err),
        });
    };
}

pub fn report_tier_mismatch(
    gpa: Allocator,
    general_res: *types.CheckResult,
    fast: *const types.CheckResult,
) OomError!void {
    assert(general_res != fast);
    assert(!tiers_agree(general_res, fast));
    try set_failure(gpa, general_res, .runtime_error, "Tier mismatch: general {s} " ++
        "{d}/{d}/depth {d}, bitpack {s} {d}/{d}/depth {d}.", .{
        general_res.status.label(), general_res.generated, general_res.distinct,
        general_res.depth,          fast.status.label(),   fast.generated,
        fast.distinct,              fast.depth,
    });
}

pub fn tiers_agree(a: *const types.CheckResult, b: *const types.CheckResult) bool {
    assert(a.distinct <= a.generated or a.status != .ok);
    assert(b.distinct <= b.generated or b.status != .ok);
    if (a.status != b.status) return false;
    if (a.generated != b.generated) return false;
    if (a.distinct != b.distinct) return false;
    return a.depth == b.depth;
}
