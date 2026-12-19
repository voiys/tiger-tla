//! External IC3/PDR solver detection, invocation and verdict interpretation.
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const eval = @import("eval.zig");
const types = @import("types.zig");
const simulate = @import("simulate.zig");
const btor2_types = @import("btor2_types.zig");
const btor2_compiler = @import("btor2_compiler.zig");
const btor2_decode = @import("btor2_decode.zig");
const btor2_limits = @import("btor2_limits.zig");
const btor2_loaded = @import("btor2_loaded.zig");
const btor2_witness = @import("btor2_witness.zig");

const Allocator = std.mem.Allocator;
const BtorError = btor2_types.BtorError;
const ExportedModel = btor2_types.ExportedModel;
const Ic3Options = btor2_types.Ic3Options;
const LoadedSpec = btor2_loaded.LoadedSpec;
const ModelEnv = eval.ModelEnv;
const ParsedWitness = btor2_witness.ParsedWitness;
const decode_and_verify_witness = btor2_decode.decode_and_verify_witness;
const export_model = btor2_compiler.export_model;
const invalid = intern.invalid_id;
const max_solver_output = btor2_limits.max_solver_output;
const parse_witness = btor2_witness.parse_witness;
const solver_timeout_s = btor2_limits.solver_timeout_s;

// ==================================================================== External IC3/PDR runner

pub const SolverKind = enum(u8) { ric3, pono, btormc, avr, bitwuzla, generic };

pub const DetectedSolver = struct {
    path: []u8,
    kind: SolverKind,

    pub fn deinit(self: *DetectedSolver, gpa: Allocator) void {
        assert(self.path.len > 0);
        assert(@backingInt(self.kind) <= @backingInt(SolverKind.generic));
        gpa.free(self.path);
        self.* = undefined;
    }
};

pub fn classify_solver(path: []const u8) SolverKind {
    assert(path.len > 0);
    const base = std.fs.path.basename(path);
    assert(base.len > 0);
    if (std.ascii.eqlIgnoreCase(base, "ric3")) return .ric3;
    if (std.ascii.eqlIgnoreCase(base, "pono")) return .pono;
    if (std.ascii.eqlIgnoreCase(base, "btormc")) return .btormc;
    if (std.ascii.eqlIgnoreCase(base, "avr")) return .avr;
    if (std.ascii.eqlIgnoreCase(base, "bitwuzla")) return .bitwuzla;
    return .generic;
}

pub fn detect_solver(
    gpa: Allocator,
    io: std.Io,
    explicit_path: ?[]const u8,
    path_env: ?[]const u8,
) BtorError!?DetectedSolver {
    if (comptime builtin.target.os.tag == .freestanding) return null;
    if (explicit_path) |p| {
        assert(p.len > 0);
        return .{ .path = try gpa.dupe(u8, p), .kind = classify_solver(p) };
    }
    const candidates = [_][]const u8{ "rIC3", "ric3", "pono", "bitwuzla", "avr", "btormc" };
    const dirs = path_env orelse "/usr/local/bin:/usr/bin:/bin";
    const sep: u8 = if (comptime builtin.target.os.tag == .windows) ';' else ':';
    for (candidates) |name| {
        var it = std.mem.splitScalar(u8, dirs, sep);
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const full = try std.fs.path.join(gpa, &.{ dir, name });
            const ok = if (std.Io.Dir.cwd().access(io, full, .{})) true else |_| false;
            if (ok) return .{ .path = full, .kind = classify_solver(name) };
            gpa.free(full);
        }
    }
    return null;
}

pub fn run_ic3(
    gpa: Allocator,
    io: std.Io,
    env: *ModelEnv,
    opts: Ic3Options,
) BtorError!types.CheckResult {
    assert(env.frozen);
    assert(opts.max_depth >= 1);
    if (comptime builtin.target.os.tag == .freestanding) {
        return .{
            .status = .runtime_error,
            .message = try gpa.dupe(u8, "External IC3/BTOR2 solvers are unavailable on wasm32."),
        };
    }
    if (try simulate.check_assumptions_failure(gpa, env)) |res| return res;
    const solver_opt = try detect_solver(gpa, io, opts.solver_path, opts.path_env);
    var solver = solver_opt orelse return .{
        .status = .runtime_error,
        .message = try gpa.dupe(
            u8,
            "No BTOR2/IC3 solver found on PATH (tried rIC3, pono, bitwuzla, avr, btormc). " ++
                "Pass --ic3-solver PATH.",
        ),
    };
    defer solver.deinit(gpa);
    const res = try run_ic3_with_solver(gpa, io, env, &solver, opts);
    return guard_ic3_proof(gpa, env, res);
}

fn run_ic3_with_solver(
    gpa: Allocator,
    io: std.Io,
    env: *ModelEnv,
    solver: *const DetectedSolver,
    opts: Ic3Options,
) BtorError!types.CheckResult {
    assert(env.frozen);
    assert(solver.path.len > 0);
    var exp_opts = opts.export_opts;
    exp_opts.check_deadlock = opts.check_deadlock and env.check_deadlock;
    var exported = export_model(gpa, env, exp_opts) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .{
            .status = .runtime_error,
            .message = try std.fmt.allocPrint(gpa, "BTOR2 export failed: {s}", .{@errorName(err)}),
        };
    };
    defer exported.deinit(gpa);

    if (exported.bads.len == 0) {
        if (exp_opts.check_deadlock and !exported.deadlock_encoded) {
            return ic3_incomplete(gpa, deadlock_unencoded_reason);
        }
        return .{ .status = .ok, .symbolic_active = true, .symbolic_proved = true };
    }
    return invoke_ic3_solver(gpa, io, env, &exported, solver, opts);
}

const deadlock_unencoded_reason =
    "deadlock checking is not encodable in BTOR2 (actions use nondeterministic inputs)";

/// The first configured obligation the BTOR2 encoding never checks, or null. BTOR2 bads cover
/// INVARIANTs and (when encodable) deadlock only; CONSTRAINT/ACTION_CONSTRAINT are encoded
/// as exploration gates and ASSUMEs are evaluated up front by `run_ic3`.
pub fn unencoded_obligation(env: *const ModelEnv) ?[]const u8 {
    assert(env.frozen);
    assert(env.possible.items.len == env.possible_is_action.items.len);
    if (env.live_props.items.len > 0) {
        return "temporal PROPERTY obligations are not encoded in BTOR2";
    }
    if (env.implied_actions.items.len > 0) {
        return "action PROPERTY obligations ([][A]_v) are not encoded in BTOR2";
    }
    if (env.implied_inits.items.len > 0) {
        return "initial-state PROPERTY obligations are not encoded in BTOR2";
    }
    if (env.postconditions.items.len > 0) return "POSTCONDITIONs are not encoded in BTOR2";
    if (env.possible.items.len > 0) return "POSSIBLE obligations are not encoded in BTOR2";
    return null;
}

/// Why `--symbolic=ic3` cannot discharge every configured obligation of `env`, or null. The
/// CLI then hands the spec to the explicit engine instead of claiming a proof it cannot back.
pub fn ic3_fallback_reason(
    gpa: Allocator,
    env: *ModelEnv,
    check_deadlock: bool,
) BtorError!?[]const u8 {
    assert(env.frozen);
    assert(env.var_count() < invalid);
    if (unencoded_obligation(env)) |why| return why;
    if (!check_deadlock or !env.check_deadlock) return null;
    var exported = export_model(gpa, env, .{ .check_deadlock = true }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        // `run_ic3` reports the export failure itself.
        else => return null,
    };
    defer exported.deinit(gpa);
    if (!exported.deadlock_encoded) return deadlock_unencoded_reason;
    return null;
}

/// File-based `ic3_fallback_reason` for the CLI. A spec that fails to load yields null so that
/// `run_ic3_file` reports the load error itself.
pub fn ic3_fallback_reason_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path: ?[]const u8,
    library_dirs: []const []const u8,
    check_deadlock: bool,
) !?[]const u8 {
    assert(spec_path.len > 0);
    assert(library_dirs.len < invalid);
    if (comptime builtin.target.os.tag == .freestanding) return null;
    const spec = try LoadedSpec.create(gpa);
    defer spec.destroy(gpa);
    if (try spec.load_file(gpa, io, spec_path, cfg_path, library_dirs)) |err_msg| {
        gpa.free(err_msg);
        return null;
    }
    return ic3_fallback_reason(gpa, &spec.env, check_deadlock);
}

/// Never report `symbolic_proved` (exit 0) while an obligation went unchecked: a passing
/// verdict is demoted to an explicit incomplete result. Real violations pass through.
fn guard_ic3_proof(
    gpa: Allocator,
    env: *const ModelEnv,
    res: types.CheckResult,
) BtorError!types.CheckResult {
    assert(env.frozen);
    assert(!res.symbolic_proved or res.status == .ok);
    if (res.status != .ok) return res;
    const why = unencoded_obligation(env) orelse return res;
    var dropped = res;
    dropped.deinit(gpa);
    return ic3_incomplete(gpa, why);
}

fn ic3_incomplete(gpa: Allocator, why: []const u8) BtorError!types.CheckResult {
    assert(why.len > 0);
    const msg = try std.fmt.allocPrint(
        gpa,
        "IC3 (--symbolic=ic3) is incomplete for this spec: {s}. No proof is claimed; " ++
            "run without --symbolic=ic3 to check every obligation.",
        .{why},
    );
    assert(msg.len > why.len);
    return .{ .status = .runtime_error, .message = msg, .symbolic_active = true };
}

fn btor2_temp_path(gpa: Allocator, tag_u64: u64) Allocator.Error![]u8 {
    assert(builtin.target.os.tag != .freestanding);
    const prefix = if (comptime builtin.target.os.tag == .windows)
        "ttla_btor2_"
    else
        "/tmp/ttla_btor2_";
    assert(prefix.len > 0);
    return std.fmt.allocPrint(gpa, "{s}{x}.btor2", .{ prefix, tag_u64 });
}

fn invoke_ic3_solver(
    gpa: Allocator,
    io: std.Io,
    env: *ModelEnv,
    exported: *const ExportedModel,
    solver: *const DetectedSolver,
    opts: Ic3Options,
) BtorError!types.CheckResult {
    if (comptime builtin.target.os.tag == .freestanding) return error.SolverNotFound;
    assert(solver.path.len > 0);
    assert(exported.btor2_text.len > 0);
    const ts = std.Io.Timestamp.now(io, .awake).nanoseconds;
    const tag_u64: u64 = @truncate(@as(u96, @bitCast(ts)));
    const tmp_path = try btor2_temp_path(gpa, tag_u64);
    defer gpa.free(tmp_path);
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp_path, .data = exported.btor2_text }) catch
        return error.SolverFailed;
    defer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};

    if (solver.kind == .ric3) {
        return invoke_ric3_all_props(gpa, env, exported, solver, tmp_path, opts);
    }
    var kbuf: [32]u8 = undefined;
    const kstr = std.fmt.bufPrint(&kbuf, "{d}", .{opts.max_depth}) catch "32";
    var argv_buf: [10][]const u8 = undefined;
    const argv = build_solver_argv(&argv_buf, solver, tmp_path, kstr, null);
    return run_and_interpret_argv(
        gpa,
        env,
        exported,
        solver.path,
        argv,
        @intCast(exported.bads.len),
        opts,
    );
}

fn invoke_ric3_all_props(
    gpa: Allocator,
    env: *ModelEnv,
    exported: *const ExportedModel,
    solver: *const DetectedSolver,
    btor_path: []const u8,
    opts: Ic3Options,
) BtorError!types.CheckResult {
    assert(solver.kind == .ric3);
    assert(exported.bads.len > 0);
    var pbuf: [16]u8 = undefined;
    var argv_buf: [10][]const u8 = undefined;
    for (0..exported.bads.len) |prop_idx| {
        const pstr = std.fmt.bufPrint(&pbuf, "{d}", .{prop_idx}) catch "0";
        const argv = build_solver_argv(&argv_buf, solver, btor_path, "0", pstr);
        var res = try run_and_interpret_argv(gpa, env, exported, solver.path, argv, 1, opts);
        if (res.status != .ok or !res.symbolic_proved) return res;
        if (prop_idx + 1 < exported.bads.len) res.deinit(gpa) else return res;
    }
    unreachable;
}

fn run_and_interpret_argv(
    gpa: Allocator,
    env: *ModelEnv,
    exported: *const ExportedModel,
    solver_path: []const u8,
    argv: []const []const u8,
    expect_bads: u32,
    opts: Ic3Options,
) BtorError!types.CheckResult {
    if (comptime builtin.target.os.tag == .freestanding) return error.SolverNotFound;
    assert(argv.len >= 2);
    assert(expect_bads >= 1);
    var proc_io = std.Io.Threaded.init(gpa, .{ .async_limit = .nothing });
    defer proc_io.deinit();
    const run = std.process.run(gpa, proc_io.io(), .{
        .argv = argv,
        .stdout_limit = .limited(max_solver_output),
        .stderr_limit = .limited(1024 * 1024),
        .timeout = .{ .duration = .{ .raw = .fromSeconds(solver_timeout_s), .clock = .awake } },
    }) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .{
            .status = .runtime_error,
            .message = try std.fmt.allocPrint(
                gpa,
                "Failed to invoke IC3 solver '{s}'.",
                .{solver_path},
            ),
        };
    };
    defer gpa.free(run.stdout);
    defer gpa.free(run.stderr);

    var parsed = parse_witness(gpa, run.stdout, expect_bads) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .{
            .status = .runtime_error,
            .message = try std.fmt.allocPrint(
                gpa,
                "Failed to parse BTOR2 output from '{s}'.",
                .{solver_path},
            ),
        };
    };
    defer parsed.deinit(gpa);
    return interpret_solver_verdict(gpa, env, exported, &parsed, solver_path, opts);
}

fn build_solver_argv(
    buf: *[10][]const u8,
    solver: *const DetectedSolver,
    btor_path: []const u8,
    kstr: []const u8,
    prop_str: ?[]const u8,
) []const []const u8 {
    assert(solver.path.len > 0);
    assert(btor_path.len > 0);
    switch (solver.kind) {
        .btormc => {
            buf[0] = solver.path;
            buf[1] = "--kind";
            buf[2] = "--simple-path";
            buf[3] = "--trace-gen-full";
            buf[4] = "-kmax";
            buf[5] = kstr;
            buf[6] = btor_path;
            return buf[0..7];
        },
        .pono => {
            buf[0] = solver.path;
            buf[1] = "-e";
            buf[2] = "ic3bits";
            buf[3] = "--witness";
            buf[4] = btor_path;
            return buf[0..5];
        },
        .ric3 => {
            buf[0] = solver.path;
            buf[1] = "check";
            buf[2] = "--cex";
            buf[3] = "--ui";
            buf[4] = "false";
            buf[5] = btor_path;
            buf[6] = "ic3";
            if (prop_str) |ps| {
                buf[7] = "--prop";
                buf[8] = ps;
                return buf[0..9];
            }
            return buf[0..7];
        },
        .avr, .bitwuzla, .generic => {
            buf[0] = solver.path;
            buf[1] = btor_path;
            return buf[0..2];
        },
    }
}

fn interpret_solver_verdict(
    gpa: Allocator,
    env: *ModelEnv,
    exported: *const ExportedModel,
    parsed: *const ParsedWitness,
    solver_path: []const u8,
    opts: Ic3Options,
) BtorError!types.CheckResult {
    assert(solver_path.len > 0);
    assert(exported.bads.len > 0);
    switch (parsed.verdict) {
        .sat => {
            return decode_and_verify_witness(
                gpa,
                env,
                exported,
                parsed,
                opts.diff_trace,
            ) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return .{
                    .status = .runtime_error,
                    .message = try std.fmt.allocPrint(
                        gpa,
                        "BTOR2 witness from '{s}' failed replay verification: {s}",
                        .{ solver_path, @errorName(err) },
                    ),
                };
            };
        },
        .unsat => {
            if (!exported.exact_domains) {
                return .{
                    .status = .runtime_error,
                    .message = try gpa.dupe(
                        u8,
                        "BTOR2 solver reported UNSAT on heuristic bounds; add TypeOK for " ++
                            "sound unbounded proof.",
                    ),
                };
            }
            if (opts.check_deadlock and env.check_deadlock and !exported.deadlock_encoded) {
                return .{
                    .status = .runtime_error,
                    .message = try gpa.dupe(
                        u8,
                        "BTOR2 safety invariants proved UNSAT, but deadlock checking requires " ++
                            "-deadlock when actions use nondeterministic inputs.",
                    ),
                };
            }
            return .{
                .status = .ok,
                .symbolic_active = true,
                .symbolic_proved = true,
                .symbolic_k = opts.max_depth,
            };
        },
        .unknown => return .{
            .status = .runtime_error,
            .message = try std.fmt.allocPrint(
                gpa,
                "BTOR2 solver '{s}' returned unknown (bound {d} exhausted without proof).",
                .{ solver_path, opts.max_depth },
            ),
        },
    }
}
