//! The `-json` result line and the `--perf-report` text writer.

const build_options = @import("build_options");
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const version = build_options.version;
const cli_env = @import("cli_env.zig");
const cli_opts = @import("cli_opts.zig");

const RunEnv = cli_env.RunEnv;
const CliOptions = cli_opts.CliOptions;

// ---- JSON output ----

pub const write_json_string = tiger_tla.json_doc.write_json_string;

/// The single `-json` result line. `loop_to` is also emitted as `loopTo`, the key the fuzz
/// harness (`tlc-runner.mjs`) reads.
pub fn write_json(w: *std.Io.Writer, res: *const types.CheckResult) std.Io.Writer.Error!void {
    assert(res.outdegree.min <= res.outdegree.max);
    assert(res.distinct <= res.generated or res.generated == 0);
    return write_json_opts(w, res, false, res.elapsed_ms);
}

pub fn write_json_opts(
    w: *std.Io.Writer,
    res: *const types.CheckResult,
    include_perf: bool,
    elapsed_ms: u64,
) std.Io.Writer.Error!void {
    assert(res.outdegree.min <= res.outdegree.max);
    assert(res.distinct <= res.generated or res.generated == 0);
    try w.writeAll("{\"status\":");
    try write_json_string(w, res.status.label());
    if (res.violated_name) |n| {
        try w.writeAll(",\"name\":");
        try write_json_string(w, n);
    }
    if (res.message) |m| {
        try w.writeAll(",\"message\":");
        try write_json_string(w, m);
    }
    try w.print(",\"generated\":{d},\"distinct\":{d},\"queue\":{d},\"depth\":{d}", .{
        res.generated, res.distinct, res.queue, res.depth,
    });
    try w.print(",\"init_generated\":{d},\"init_distinct\":{d}", .{
        res.init_generated, res.init_distinct,
    });
    const o = res.outdegree;
    try w.print(",\"outdegree\":{{\"min\":{d},\"avg\":{d},\"p95\":{d},\"max\":{d}}}", .{
        o.min, o.avg, o.p95, o.max,
    });
    if (res.simulated) {
        try w.print(",\"traces\":{d},\"avg_depth\":{d},\"seed\":{d}", .{
            res.sim_traces, res.sim_avg_depth, @as(i64, @bitCast(res.sim_seed)),
        });
    }
    if (res.loop_to) |l| try w.print(",\"loop_to\":{d},\"loopTo\":{d}", .{ l, l });
    if (res.por_active) {
        try w.print(
            ",\"por_active\":true,\"por_components\":{d},\"por_invisible\":{d}," ++
                "\"por_ample_commits\":{d}",
            .{ res.por_components, res.por_invisible, res.por_ample_commits },
        );
    } else if (res.por_fallback_reason) |why| {
        try w.writeAll(",\"por_active\":false,\"por_fallback\":");
        try write_json_string(w, why);
    }
    if (res.symbolic_active) {
        try w.print(
            ",\"symbolic_active\":true,\"symbolic_proved\":{s},\"symbolic_k\":{d}",
            .{ if (res.symbolic_proved) "true" else "false", res.symbolic_k },
        );
    }
    if (res.auto_sym_active) {
        try w.print(
            ",\"auto_sym_active\":true,\"auto_sym_blocks\":{d},\"auto_sym_elems\":{d}",
            .{ res.auto_sym_blocks, res.auto_sym_elems },
        );
    } else if (res.auto_sym_fallback_reason) |why| {
        try w.writeAll(",\"auto_sym_active\":false,\"auto_sym_fallback\":");
        try write_json_string(w, why);
    }
    try tiger_tla.error_codes.write_check_json_fields(w, res);
    if (include_perf) try write_json_perf(w, res, elapsed_ms);
    try w.writeAll("}\n");
}

fn write_json_perf(
    w: *std.Io.Writer,
    res: *const types.CheckResult,
    elapsed_ms: u64,
) std.Io.Writer.Error!void {
    assert(res.distinct <= res.generated or res.generated == 0);
    const p = res.perf;
    const eff_ms: u64 = if (elapsed_ms > 0) elapsed_ms else res.elapsed_ms;
    const non_init_gen = res.generated -| res.init_generated;
    const fanout: f64 = if (res.distinct > 0)
        @as(f64, @floatFromInt(non_init_gen)) / @as(f64, @floatFromInt(res.distinct))
    else
        0.0;
    const subtier: types.SubTier = if (p.subtier != .unknown)
        p.subtier
    else if (res.symbolic_active) .symbolic else if (res.simulated) .simulate else .unknown;
    const is_gpu = subtier == .gpu_metal_dense or subtier == .gpu_metal_hash or
        subtier == .gpu_hip_dense or subtier == .gpu_hip_hash or subtier == .gpu_sim;
    const tier: []const u8 = if (is_gpu)
        "gpu"
    else if (res.used_jit)
        "jit"
    else if (res.used_bitpack)
        "bitpack"
    else if (res.symbolic_active)
        "symbolic"
    else if (res.simulated)
        "simulate"
    else
        "general";
    assert(tier.len > 0);
    try w.print(
        ",\"perf\":{{\"build_mode\":\"{s}\",\"target\":\"{s}-{s}\"," ++
            "\"tier\":\"{s}\",\"subtier\":\"{s}\",\"elapsed_ms\":{d}," ++
            "\"candidate_fanout\":{d:.2},\"jit_decline\":",
        .{
            @tagName(builtin.mode),          @tagName(builtin.target.cpu.arch),
            @tagName(builtin.target.os.tag), tier,
            subtier.label(),                 eff_ms,
            fanout,
        },
    );
    if (res.jit_decline_reason) |why| try write_json_string(w, why) else try w.writeAll("null");
    const b_view: []const u8 = if (p.ir_view_compiled) "true" else "false";
    const b_jit: []const u8 = if (p.packed_jit_active) "true" else "false";
    const b_par: []const u8 = if (p.parallel_safe) "true" else "false";
    try w.print(
        ",\"ir_actions_compiled\":{d},\"ir_actions_total\":{d}," ++
            "\"ir_guards_compiled\":{d},\"ir_preds_compiled\":{d}," ++
            "\"ir_preds_total\":{d},\"ir_view_compiled\":{s}," ++
            "\"packed_jit_active\":{s},\"parallel_safe\":{s}," ++
            "\"direct_sym_mode\":\"{s}\",\"eval_fallbacks\":{d}," ++
            "\"vm_interp_steps\":{d},\"table_grows\":{d}," ++
            "\"peak_table_bytes\":{d},\"metal_compile_ms\":{d}," ++
            "\"metal_exec_ms\":{d},\"metal_cache_status\":{d}}}",
        .{
            p.ir_actions_compiled, p.ir_actions_total, p.ir_guards_compiled,
            p.ir_preds_compiled,   p.ir_preds_total,   b_view,
            b_jit,                 b_par,              p.direct_sym_mode.label(),
            p.eval_fallbacks,      p.vm_interp_steps,  p.table_grows,
            p.peak_table_bytes,    p.metal_compile_ms, p.metal_exec_ms,
            p.metal_cache_status,
        },
    );
}

fn write_url_encoded(w: *std.Io.Writer, text: []const u8) std.Io.Writer.Error!void {
    assert(text.len < 65536);
    assert(text.len > 0 or text.len == 0);
    for (text) |c| {
        const safe = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or
            (c >= '0' and c <= '9') or c == '-' or c == '_' or c == '.' or c == '~';
        if (safe) {
            try w.writeByte(c);
        } else if (c == ' ') {
            try w.writeByte('+');
        } else {
            try w.print("%{X:0>2}", .{c});
        }
    }
}

/// Prints a sanitized, zero-network local performance summary + pre-filled GitHub issue URL.
/// Never includes spec source, filenames, variable names, or user identifiers.
pub fn write_perf_report(
    w: *std.Io.Writer,
    opts: CliOptions,
    env: RunEnv,
    res: *const types.CheckResult,
    elapsed_ms: u64,
) std.Io.Writer.Error!void {
    assert(env.cpu_count >= 1);
    assert(res.distinct <= res.generated or res.generated == 0);
    const tier = if (res.used_jit) "jit" else if (res.used_bitpack) "bitpack" else "general";
    var sps_buf: [32]u8 = undefined;
    const sps_text: []const u8 = if (elapsed_ms > 0)
        std.fmt.bufPrint(&sps_buf, "{d}", .{(res.generated * 1000) / elapsed_ms}) catch "0"
    else
        "n/a (<1ms)";
    const jit_fb = res.jit_decline_reason orelse "none";
    const por_fb = res.por_fallback_reason orelse "none";
    const sym_fb = res.auto_sym_fallback_reason orelse "none";
    const arch = @tagName(builtin.target.cpu.arch);
    const os = @tagName(builtin.target.os.tag);
    const opt = @tagName(builtin.mode);
    var body_buf: [1024]u8 = undefined;
    var bw = std.Io.Writer.fixed(&body_buf);
    bw.print(
        "version: ttla {s} ({s}-{s}, {s})\n" ++
            "engine: tier={s} workers={d}/{d} status={s}\n" ++
            "throughput: generated={d} distinct={d} depth={d} " ++
            "elapsed_ms={d} states_per_sec={s}\n" ++
            "outdegree: min={d} avg={d} p95={d} max={d}\n" ++
            "fallbacks: jit={s} por={s} auto_sym={s}\n" ++
            "\n(0 telemetry; paste minimal reproducer below if shareable)\n",
        .{
            version,           arch,              os,                opt,
            tier,              opts.workers,      env.cpu_count,     res.status.label(),
            res.generated,     res.distinct,      res.depth,         elapsed_ms,
            sps_text,          res.outdegree.min, res.outdegree.avg, res.outdegree.p95,
            res.outdegree.max, jit_fb,            por_fb,            sym_fb,
        },
    ) catch |err| switch (err) {
        error.WriteFailed => {},
    };
    const body = bw.buffered();
    assert(body.len > 0);
    try w.writeAll(
        "\n--- tiger-tla perf report (local only; 0 network calls, 0 spec source) ---\n",
    );
    try w.writeAll(body);
    try w.writeAll(
        "issue_url: https://github.com/voiys/tiger-tla/issues/new?labels=performance&title=",
    );
    try write_url_encoded(w, "perf: bottleneck report");
    try w.writeAll("&body=");
    try write_url_encoded(w, body);
    try w.writeByte('\n');
}
