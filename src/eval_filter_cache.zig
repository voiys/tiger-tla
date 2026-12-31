//! Completed, ordered selections. Both phases use the same immutable root
//! environment. We reject nested binders in the key instead of guessing at
//! shadowing. Definitions called from the predicate get a full scoped walk.
const std = @import("std");
const assert = std.debug.assert;

const invalid = @import("intern.zig").invalid_id;
const et = @import("eval_types.zig");
const levels = @import("eval_levels.zig");
const value = @import("value.zig");
const Env = @import("eval.zig").ModelEnv;

pub const Entry = struct {
    domain: value.ValueId,
    env: u32,
    slot: u32,
    pred: et.NodeId,
    hash: u64,
    offset: u32,
};

const Shape = struct {
    tokens: [256]u64 = undefined,
    len: usize = 0,

    fn emit(s: *Shape, token: u64) void {
        assert(s.len < s.tokens.len);
        s.tokens[s.len] = token;
        s.len += 1;
    }

    // Prefix encoding with explicit arities. Equal free names at the same
    // frozen root have identical resolution, including qualified overrides.
    fn encode(s: *Shape, m: *Env, root: u32, slot: u32) ?[]const u64 {
        assert(root != invalid);
        assert(slot != invalid);
        var work: [64]u32 = undefined;
        var count: usize = 1;
        work[0] = root;
        var found = false;
        while (count > 0) {
            if (s.len + 4 > s.tokens.len) return null;
            count -= 1;
            const e = m.node(work[count]);
            s.emit(@backingInt(e));
            var args: []const u32 = &.{};
            var child: u32 = invalid;
            switch (e) {
                .ident => |i| {
                    const local = i.module_alias == invalid and i.name == slot;
                    s.emit(if (local) invalid else i.name);
                    s.emit(i.module_alias);
                    found = found or local;
                },
                .bool_lit => |b| s.emit(@intFromBool(b)),
                .int_lit => |i| s.emit(@bitCast(i)),
                .str_lit => |id| s.emit(id),
                .op => |o| {
                    s.emit(@backingInt(o.kind));
                    args = m.node_ids(o.args);
                },
                .apply => |a| {
                    if (a.module_alias == invalid and a.op_name == slot) return null;
                    s.emit(a.op_name);
                    s.emit(a.module_alias);
                    args = m.node_ids(a.args);
                },
                .fcn_apply => |a| {
                    child = a.fcn;
                    args = m.node_ids(a.args);
                },
                .field_access => |a| {
                    s.emit(a.field);
                    child = a.rec;
                },
                else => return null,
            }
            s.emit(args.len);
            if (count + args.len + @as(usize, @intFromBool(child != invalid)) > work.len)
                return null;
            @memcpy(work[count..][0..args.len], args);
            count += args.len;
            if (child != invalid) {
                work[count] = child;
                count += 1;
            }
        }
        return if (found) s.tokens[0..s.len] else null;
    }
};

pub fn clear(m: *Env) void {
    assert(!m.is_worker);
    m.selections.clearRetainingCapacity();
    m.selection_bits.clearRetainingCapacity();
}

// Derive the bits from the retained subsequence, before any normalization
// can change rank. Neither equality nor fingerprinting is needed here.
pub fn record(m: *Env, f: et.Frame, bound: et.Bound, pred: u32) value.Error!void {
    assert(f.x == 0);
    assert(f.b == m.pool.elem_count(f.a));
    if (!m.record_filters or f.env >= m.cells_frozen or f.filter_epoch != m.nonpure_calls or
        m.step_budget != null or
        bound.is_tuple or bound.names.len != 1 or m.selections.items.len >= 64 or
        value.ValuePool.is_scratch(f.a) or !m.pool.is_sorted_set(f.a) or
        m.pool.has_lazy(f.a) or f.b == 0) return;
    const words = (f.b + 63) / 64;
    const start = m.selection_bits.items.len;
    if (start + words > (2 << 20) / @sizeOf(u64)) return;
    const slot = m.str_ids(bound.names)[0];
    var shape: Shape = .{};
    const key = shape.encode(m, pred, slot) orelse return;
    if (!try levels.cacheable_body(m, pred, f.env, &.{slot})) return;
    try m.selection_bits.resize(m.gpa, start + words);
    const bits = m.selection_bits.items[start..];
    @memset(bits, 0);
    const kept = m.aux.items[f.abase..];
    var j: usize = 0;
    for (0..f.b) |i| {
        if (j == kept.len) break;
        if (kept[j] != m.pool.elem_at(f.a, @intCast(i))) continue;
        bits[i / 64] |= @as(u64, 1) << @intCast(i % 64);
        j += 1;
    }
    assert(j == kept.len);
    try m.selections.append(m.gpa, .{
        .domain = f.a,
        .env = f.env,
        .slot = slot,
        .pred = pred,
        .hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(key)),
        .offset = @intCast(start),
    });
}

const GoalItem = struct { node: u32, env: u32 };

fn push_goal_item(work: *[64]GoalItem, sp: *usize, node: u32, env: u32) bool {
    assert(node != invalid);
    if (sp.* >= work.len) return false;
    work[sp.*] = .{ .node = node, .env = env };
    sp.* += 1;
    return true;
}

/// Rejects goals that can split into multiple relational choice points (`\/`, `\E`,
/// or definitions expanding to them) when later `Init` variables remain unassigned.
fn is_single_branch_goal(m: *Env, root: u32, env0: u32) value.Error!bool {
    assert(root != invalid);
    assert(env0 < m.cells.items.len);
    const mark = m.mark_scratch();
    defer m.restore_scratch_env(mark);
    var work: [64]GoalItem = undefined;
    var sp: usize = 1;
    work[0] = .{ .node = root, .env = env0 };
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        const cur = work[sp];
        switch (m.node(cur.node)) {
            .op => |o| switch (o.kind) {
                .and_op, .conj_list => {
                    for (m.node_ids(o.args)) |a| {
                        if (!push_goal_item(&work, &sp, a, cur.env)) return false;
                    }
                },
                .or_op, .disj_list => return false,
                .imp => {
                    const args = m.node_ids(o.args);
                    if (args.len != 2) return false;
                    if (!push_goal_item(&work, &sp, args[1], cur.env)) return false;
                },
                else => {},
            },
            .if_expr => |ie| {
                if (!push_goal_item(&work, &sp, ie.then_br, cur.env) or
                    !push_goal_item(&work, &sp, ie.else_br, cur.env)) return false;
            },
            .case_expr => |ce| {
                const arms = m.store.case_arms.items[ce.arms.start..][0..ce.arms.len];
                for (arms) |arm| {
                    if (!push_goal_item(&work, &sp, arm.body, cur.env)) return false;
                }
                if (ce.other != invalid and !push_goal_item(&work, &sp, ce.other, cur.env)) {
                    return false;
                }
            },
            .label => |lb| if (!push_goal_item(&work, &sp, lb.body, cur.env)) return false,
            .quant => |q| {
                if (!q.is_forall or !push_goal_item(&work, &sp, q.body, cur.env)) return false;
            },
            .ident, .apply => {
                const exp = (m.expand_goal(cur.node, cur.env) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return false,
                }) orelse continue;
                if (!push_goal_item(&work, &sp, exp.node, exp.env)) return false;
            },
            .let_in, .subexpr, .apply_expr, .fcn_apply => return false,
            else => {},
        }
    }
    return sp == 0;
}

pub fn lookup(m: *Env, di: u32, variable: u32, domain: u32) value.Error!u32 {
    assert(di < m.drivers.items.len);
    const d = m.drv(di);
    if (d.mode != .init or !m.assumptions_checked or d.goals == invalid or
        m.step_budget != null) return invalid;
    const g = m.goals.items[d.goals];
    if (g.kind != .expr or g.env != d.pg_env or g.env >= m.cells_frozen) return invalid;
    if (d.n_assigned + 1 < m.var_count() and
        !try is_single_branch_goal(m, g.node, g.env)) return invalid;
    const slot = m.vars.items[variable];
    const res = try m.resolve_ref(slot, invalid, g.env, &.{});
    if (res.kind != .sym or res.sym.kind != .variable or res.name != slot) return invalid;
    var shape: Shape = .{};
    const key = shape.encode(m, g.node, slot) orelse return invalid;
    const hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(key));
    for (m.selections.items) |entry| {
        if (domain != entry.domain or g.env != entry.env or hash != entry.hash) continue;
        var other: Shape = .{};
        const match = other.encode(m, entry.pred, entry.slot) orelse continue;
        if (!std.mem.eql(u64, key, match)) continue;
        if (!try levels.cacheable_body(m, g.node, g.env, &.{slot})) continue;
        assert(entry.offset < m.selection_bits.items.len);
        m.drv(di).goals = g.next;
        return entry.offset;
    }
    return invalid;
}

pub fn next(m: *const Env, offset: u32, start: u32, end: u32) u32 {
    assert(start <= end);
    if (offset == invalid or start == end) return start;
    assert(offset < m.selection_bits.items.len);
    const bits = m.selection_bits.items[offset..];
    var i = start / 64;
    var word = bits[i] & (@as(u64, std.math.maxInt(u64)) << @as(u6, @intCast(start % 64)));
    while (word == 0) {
        i += 1;
        if (i * 64 >= end) return end;
        word = bits[i];
    }
    return i * 64 + @as(u32, @ctz(word));
}
