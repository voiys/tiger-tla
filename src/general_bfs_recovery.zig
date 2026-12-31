//! Diagnostic replay runs only after a committed failure. Borrow the visited prefix, but
//! never enqueue a state, overwrite the primary diagnostic, or repeat an external effect.
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const registry = @import("op_registry.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const Checker = @import("general_bfs_checker.zig").Checker;
const Failure = @import("general_bfs_sym_util.zig").Failure;
const ValueId = value.ValueId;
const limit = 1 << 16;

/// Inspect all referenced names, including higher-order arguments and LET bodies. A shadowed
/// name can conservatively decline replay. Constant cacheability does not imply purity.
pub fn pure(env: *const eval.ModelEnv) bool {
    assert(env.frozen);
    assert(env.cells.items.len >= env.cells_frozen);
    for (env.store.nodes.items) |expr| {
        const name = switch (expr) {
            .ident => |i| i.name,
            .apply => |a| a.op_name,
            else => continue,
        };
        const text = env.name_text(name);
        for (&registry.specs) |*spec| {
            if (spec.flags.pure) continue;
            if (std.mem.eql(u8, spec.name, text)) return false;
        }
    }
    return true;
}

const Init = struct {
    ck: *Checker,
    seen: std.AutoHashMapUnmanaged(value.Fp128, void) = .empty,
    generated: u64 = 0,
    forcing: bool = false,

    fn check(self: *Init, row: []const ValueId) value.Error!bool {
        const ck = self.ck;
        const env = ck.env;
        assert(ck.head == 0);
        assert(row.len == ck.n);
        self.generated += 1;
        var which: usize = 0;
        const excluded = try ck.first_false(env.constraints.items, row, null, &which);
        if (!excluded and (env.loaded_trace_len == 0 or try env.loaded_trace_matches(1, row))) {
            self.forcing = true;
            const key = try ck.fingerprint_full(row, 0);
            self.forcing = false;
            // Reconstruct the already visited prefix even for the compact ID table,
            // whose keys are not in ck.fps. Only a new suffix key enters the tableau.
            const entry = try self.seen.getOrPut(ck.gpa, key.fp);
            if (self.generated > ck.init_generated and !entry.found_existing) {
                const hooks = ck.hooks.?;
                if (hooks.replay_init_fn) |probe| try probe(hooks.ctx, row);
            }
        }
        // forceChecks applies even to a duplicate or an out-of-model state.
        for ([_][]const eval.Pred{ env.invariants.items, env.implied_inits.items }) |preds| {
            const violated = try ck.first_false(preds, row, null, &which);
            if (violated and !ck.opts.continue_on_error) return false;
        }
        return true;
    }

    fn run(self: *Init) value.Error!types.Recovery {
        const ck = self.ck;
        const env = ck.env;
        assert(ck.n > 0);
        assert(ck.hooks != null);
        if (ck.seed_rows) |rows| {
            var i: usize = 0;
            while (i < rows.len) : (i += ck.n) {
                if (self.generated == limit or ck.is_cancelled()) return .unavailable;
                if (!try self.check(rows[i..][0..ck.n])) break;
            }
            return .returned;
        }
        if (env.init_preds.items.len == 0) return .unavailable;
        // A streaming Init can still be suspended below the failed temporal predicate.
        env.abort();
        env.reset_scratch();
        ck.perm_memo.clear();
        const row = try ck.gpa.alloc(ValueId, ck.n);
        defer ck.gpa.free(row);
        try env.start_init();
        defer env.abort();
        while (self.generated < limit and !ck.is_cancelled()) {
            if (!try env.next_init(row)) return .returned;
            if (!try self.check(row)) return .returned;
            if (ck.has_symmetry()) ck.perm_memo.clear();
        }
        return .unavailable;
    }
};

pub fn initial(ck: *Checker, f: *Failure) error{OutOfMemory}!void {
    assert(ck.head == 0);
    assert(f.fault.phase == .init_tableau);
    f.fault.recovery = .unavailable;
    if (ck.disk_fp != null or ck.exact_keys_active() or !pure(ck.env)) return;
    const budget = ck.env.step_budget;
    ck.env.step_budget = limit * 16;
    defer ck.env.step_budget = budget;
    var replay: Init = .{ .ck = ck };
    defer replay.seen.deinit(ck.gpa);
    f.fault.recovery = replay.run() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => if (replay.forcing) .fingerprint else .nested,
    };
    if (ck.env.step_budget == 0) f.fault.recovery = .unavailable;
    if (f.fault.recovery == .unavailable) return;
    if (replay.generated >= ck.init_distinct) {
        f.replay_generated = replay.generated;
        f.replay_distinct = @intCast(replay.seen.count() -| ck.init_distinct);
    }
    if (f.fault.recovery == .nested or f.fault.recovery == .fingerprint) {
        f.status = .runtime_error;
        f.eval_code = types.eval_code_spec;
    }
}

/// Materialize one action at a time as CallStackTool does. The failing successor has
/// already been inserted. Its invariant is skipped on replay, so a later action may throw.
/// A suspended stream cannot be re-entered. Never reuse a new row from a previous action.
pub fn invariant(ck: *Checker, at: Checker.Succ) error{OutOfMemory}!types.Recovery {
    const env = ck.env;
    assert(at.s.len == ck.n);
    assert(at.t.len == ck.n);
    if (env.frames.items.len != 0 or !pure(env)) return .unavailable;
    if (env.implied_actions.items.len > 0 or env.action_constraints.items.len > 0) {
        return .unavailable;
    }
    if (ck.disk_fp != null) return .unavailable;
    if (!ck.fast_fps_active and ck.fps.groups.len == 0) return .unavailable;
    const saved = env.step_budget;
    env.step_budget = limit;
    defer env.step_budget = saved;
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(env.gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(env.gpa);
    for (env.actions.items, 0..) |_, ai| {
        if (ck.is_cancelled()) return .unavailable;
        rows.clearRetainingCapacity();
        acts.clearRetainingCapacity();
        env.eval_next_one(@intCast(ai), at.s, &rows, &acts) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (env.step_budget == 0) return .unavailable;
            if (env.pool.fault_wrapper == .fingerprint) return .fingerprint;
            return if (env.pool.fault_origin == .module) .module else .nested;
        };
        // Earlier actions have passed all checks. Stop if replay would require checks
        // on a previously unvisited suffix that cannot be certified from this prefix.
        if (ai < at.ai) continue;
        for (0..acts.items.len) |i| {
            const row = rows.items[i * ck.n ..][0..ck.n];
            if (std.mem.eql(ValueId, row, at.t)) continue;
            const key = ck.fingerprint_full(row, 0) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return .fingerprint;
            };
            const seen = if (ck.fast_fps_active)
                ck.fast_fps.contains(key.fp)
            else
                ck.fps.get(key.fp) != null;
            if (!seen) return .unavailable;
        }
    }
    return .returned;
}
