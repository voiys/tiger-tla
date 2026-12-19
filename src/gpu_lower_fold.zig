//! Constant folding, guard hoisting, and fast predicate compilation for `gpu_lower.zig`.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const lower = @import("gpu_lower.zig");
const rules = @import("gpu_lower_rules.zig");

const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const GpuOp = gpu_ir.GpuOp;
const Err = lower.Err;
const ExtCompiler = lower.ExtCompiler;
const FoldMatch = ExtCompiler.FoldMatch;
const GuardMerge = ExtCompiler.GuardMerge;
const FoldVal = ExtCompiler.FoldVal;
const PredTask = ExtCompiler.PredTask;
const max_work = lower.max_work;

pub fn field_code_for_val(f: ir.Field, code: u64) ?u64 {
    assert(f.width <= 64);
    assert(f.max_code <= ir.mask64(f.width));
    if (f.int_base) |base| {
        const signed: i64 = @bitCast(code);
        const dist = signed - base;
        if (dist < 0 or dist > f.max_code) return null;
        return @intCast(dist);
    }
    if (code > f.max_code) return null;
    return code;
}

pub fn fold_gpu_op(self: *const ExtCompiler, op: GpuOp, stack: *[16]FoldVal, sp: *u8) bool {
    assert(sp.* <= stack.len);
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    const push_val: ?FoldVal = switch (op) {
        .push => |v| .{ .constant = v },
        .read_bit => |bit| if (bit < self.total_bits)
            .{ .field = .{ .offset = bit, .width = 1, .max_code = 1 } }
        else
            return false,
        .read_field => |rd| if (rd.source != .current)
            return false
        else if (rd.field.width == 0)
            .{ .constant = if (rd.field.int_base) |b| ir.int_value(b) else 0 }
        else
            .{ .field = rd.field },
        .seq_len => |rd| blk: {
            if (rd.source != .current) return false;
            var f = self.tables.sequences.items[rd.layout].len;
            f.int_base = 0;
            break :blk if (f.width == 0) .{ .constant = 0 } else .{ .field = f };
        },
        .test_mask_none => |m| .{ .word_mask = .{ .mask = m, .value = gpu_ir.word_zero } },
        .test_mask_all => |m| .{ .word_mask = .{ .mask = m, .value = m } },
        .test_mask_any => |m| .{
            .word_mask = .{ .mask = m, .value = gpu_ir.word_zero, .negate = true },
        },
        else => null,
    };
    if (push_val) |pv| {
        if (sp.* >= stack.len) return false;
        stack[sp.*] = pv;
        sp.* += 1;
        return true;
    }
    switch (op) {
        .bool_not => {
            if (sp.* < 1) return false;
            stack[sp.* - 1] = fold_not_val(stack[sp.* - 1]) orelse return false;
        },
        .eq, .int_cmp, .set_inter, .set_bit_test => {
            if (sp.* < 2) return false;
            const res = fold_binary_val(op, stack[sp.* - 2], stack[sp.* - 1]) orelse
                return false;
            sp.* -= 1;
            stack[sp.* - 1] = res;
        },
        .int_in_range, .int_in_bit_mask, .int_in_slice => {
            if (sp.* < 1) return false;
            stack[sp.* - 1] = fold_int_in_op(self, op, stack[sp.* - 1]) orelse return false;
        },
        else => return false,
    }
    return true;
}

pub fn fold_int_in_op(self: *const ExtCompiler, op: GpuOp, x: FoldVal) ?FoldVal {
    assert(op == .int_in_range or op == .int_in_bit_mask or op == .int_in_slice);
    if (x == .constant) return fold_int_in_const(self, op, x.constant);
    if (x != .field) return null;
    const f = x.field;
    assert(f.width > 0);
    assert(f.width <= 64);
    switch (op) {
        .int_in_slice => |r| {
            if (f.width > 6 or f.max_code >= 64) return null;
            var codes: u64 = 0;
            for (self.tables.values.items[r.start..][0..r.len]) |v| {
                const raw = field_code_for_val(f, v) orelse continue;
                codes |= @as(u64, 1) << @intCast(raw);
            }
            return .{ .membership = .{ .field = f, .codes = codes } };
        },
        .int_in_bit_mask => |m| {
            const base = f.int_base orelse return null;
            if (f.width > 6 or f.max_code >= 64) return null;
            var codes: u64 = 0;
            for (0..@as(usize, @intCast(f.max_code)) + 1) |c| {
                const v: i64 = @as(i64, base) + @as(i64, @intCast(c));
                const d = v - m.base;
                if (d >= 0 and d < 64 and ((m.mask >> @intCast(d)) & 1) != 0) {
                    codes |= @as(u64, 1) << @intCast(c);
                }
            }
            return .{ .membership = .{ .field = f, .codes = codes } };
        },
        .int_in_range => |r| {
            const base = f.int_base orelse return null;
            const fhi: i64 = @as(i64, base) + @as(i64, @intCast(f.max_code));
            if (r.lo <= base and r.hi >= fhi) return .{ .constant = 1 };
            if (r.hi < base or r.lo > fhi) return .{ .constant = 0 };
            if (r.lo <= base) {
                return fold_cmp_val(.le, x, .{ .constant = ir.int_value(r.hi) });
            }
            if (r.hi >= fhi) {
                return fold_cmp_val(.ge, x, .{ .constant = ir.int_value(r.lo) });
            }
            if (f.width > 6 or f.max_code >= 64) return null;
            var codes: u64 = 0;
            for (0..@as(usize, @intCast(f.max_code)) + 1) |c| {
                const v: i64 = @as(i64, base) + @as(i64, @intCast(c));
                if (v >= r.lo and v <= r.hi) codes |= @as(u64, 1) << @intCast(c);
            }
            return .{ .membership = .{ .field = f, .codes = codes } };
        },
        else => unreachable,
    }
}

pub fn fold_int_in_const(self: *const ExtCompiler, op: GpuOp, raw: u64) ?FoldVal {
    assert(op == .int_in_range or op == .int_in_bit_mask or op == .int_in_slice);
    const iv = std.math.cast(i32, @as(i64, @bitCast(raw))) orelse return null;
    assert(self.tables.values.items.len <= max_work);
    return switch (op) {
        .int_in_range => |r| .{ .constant = @intFromBool(iv >= r.lo and iv <= r.hi) },
        .int_in_bit_mask => |m| blk: {
            const d = @as(i64, iv) - m.base;
            const hit = d >= 0 and d < 64 and ((m.mask >> @intCast(d)) & 1) != 0;
            break :blk .{ .constant = @intFromBool(hit) };
        },
        .int_in_slice => |r| blk: {
            for (self.tables.values.items[r.start..][0..r.len]) |v| {
                const cv = std.math.cast(i32, @as(i64, @bitCast(v))) orelse return null;
                if (iv == cv) break :blk .{ .constant = 1 };
            }
            break :blk .{ .constant = 0 };
        },
        else => unreachable,
    };
}

pub fn negate_int_cmp(cmp: ir.IntCmp) ir.IntCmp {
    return switch (cmp) {
        .eq => .ne,
        .ne => .eq,
        .lt => .ge,
        .le => .gt,
        .gt => .le,
        .ge => .lt,
    };
}

pub fn fold_not_val(x: FoldVal) ?FoldVal {
    assert(x != .match or (x.match.raw & ~x.match.mask) == 0);
    assert(x != .membership or x.membership.field.max_code < 64);
    switch (x) {
        .constant => |c| return if (c <= 1) .{ .constant = c ^ 1 } else null,
        .word_mask => |wm| {
            var out = wm;
            out.negate = !out.negate;
            return .{ .word_mask = out };
        },
        .relation => |rel| return .{ .relation = .{
            .lhs = rel.lhs,
            .rhs = rel.rhs,
            .cmp = negate_int_cmp(rel.cmp),
        } },
        .membership => |mem| {
            var out = mem;
            out.negate = !out.negate;
            return .{ .membership = out };
        },
        .limit => |lim| {
            var out = lim;
            out.lower = !out.lower;
            return .{ .limit = out };
        },
        .match => |m| {
            if (m.mask == 0) return .{ .constant = @intFromBool(m.negate) };
            var out = m;
            out.negate = !out.negate;
            return .{ .match = out };
        },
        .field => |f| {
            if (f.width == 1 and f.int_base == null) {
                return .{ .match = .{ .field = f, .mask = 1, .raw = 1, .negate = true } };
            }
            return null;
        },
        else => return null,
    }
}

pub fn fold_binary_val(op: GpuOp, a: FoldVal, b: FoldVal) ?FoldVal {
    assert(op == .eq or op == .int_cmp or op == .set_inter or op == .set_bit_test);
    if (a == .field and b == .field and (op == .eq or op == .int_cmp)) {
        if ((a.field.int_base == null) != (b.field.int_base == null)) return null;
        if (op == .int_cmp and a.field.int_base == null) return null;
        return .{ .relation = .{
            .lhs = a.field,
            .rhs = b.field,
            .cmp = if (op == .eq) .eq else op.int_cmp,
        } };
    }
    if (op == .int_cmp) return fold_cmp_val(op.int_cmp, a, b);
    if (a == .constant and b == .constant) {
        return .{ .constant = switch (op) {
            .eq => @intFromBool(a.constant == b.constant),
            .set_inter => a.constant & b.constant,
            .set_bit_test => |dom| blk: {
                const sv: i64 = @bitCast(b.constant);
                const hit = sv >= dom.lo and sv <= dom.hi and
                    (a.constant & (@as(u64, 1) << @intCast(sv - dom.lo))) != 0;
                break :blk @intFromBool(hit);
            },
            else => unreachable,
        } };
    }
    const c, const x = if (b == .constant) .{ b.constant, a } else blk: {
        if (a != .constant or op == .set_bit_test) return null;
        break :blk .{ a.constant, b };
    };
    assert(x != .constant);
    if (op == .eq and x == .intersection) {
        const f = x.intersection.field;
        const mask = x.intersection.mask;
        if ((c & ~mask) != 0) return .{ .constant = 0 };
        return .{ .match = .{ .field = f, .mask = mask, .raw = c } };
    }
    if (x != .field) return null;
    const f = x.field;
    const mask = ir.mask64(f.width);
    if (op == .eq) {
        const raw = field_code_for_val(f, c) orelse return .{ .constant = 0 };
        return .{ .match = .{ .field = f, .mask = mask, .raw = raw } };
    }
    if (f.int_base != null or f.max_code != mask) return null;
    if (op == .set_inter) return .{ .intersection = .{ .field = f, .mask = c & mask } };
    const dom = op.set_bit_test;
    const sv: i64 = @bitCast(c);
    if (sv < dom.lo or sv > dom.hi) return .{ .constant = 0 };
    const bit = @as(u64, 1) << @intCast(sv - dom.lo);
    if ((bit & mask) == 0) return .{ .constant = 0 };
    return .{ .match = .{ .field = f, .mask = bit, .raw = bit } };
}

pub fn fold_cmp_val(cmp: ir.IntCmp, a: FoldVal, b: FoldVal) ?FoldVal {
    assert(@backingInt(cmp) <= @backingInt(ir.IntCmp.ge));
    if (a == .constant and b == .constant) {
        const la = std.math.cast(i32, @as(i64, @bitCast(a.constant))) orelse return null;
        const lb = std.math.cast(i32, @as(i64, @bitCast(b.constant))) orelse return null;
        const res = switch (cmp) {
            .eq => la == lb,
            .ne => la != lb,
            .lt => la < lb,
            .le => la <= lb,
            .gt => la > lb,
            .ge => la >= lb,
        };
        return .{ .constant = @intFromBool(res) };
    }
    if ((a != .field and b != .field) or (a != .constant and b != .constant)) return null;
    const field = if (a == .field) a.field else b.field;
    const base = field.int_base orelse return null;
    const raw_lim: i64 = @bitCast(if (a == .constant) a.constant else b.constant);
    const lim = std.math.cast(i32, raw_lim) orelse return null;
    if (cmp == .eq or cmp == .ne) {
        const raw = field_code_for_val(field, ir.int_value(lim)) orelse
            return .{ .constant = @intFromBool(cmp == .ne) };
        return .{ .match = .{
            .field = field,
            .mask = ir.mask64(field.width),
            .raw = raw,
            .negate = cmp == .ne,
        } };
    }
    const inclusive, const is_lower = switch (cmp) {
        .lt => .{ b == .field, a == .field },
        .le => .{ a == .field, a == .field },
        .gt => .{ a == .field, b == .field },
        .ge => .{ b == .field, b == .field },
        else => unreachable,
    };
    const cutoff = @as(i64, lim) - base + @intFromBool(inclusive);
    assert(field.max_code <= ir.mask64(field.width));
    if (cutoff <= 0) return .{ .constant = @intFromBool(!is_lower) };
    if (cutoff > field.max_code) return .{ .constant = @intFromBool(is_lower) };
    const split: u64 = @intCast(cutoff);
    if (!std.math.isPowerOfTwo(split)) {
        return .{ .limit = .{ .field = field, .cutoff = split, .lower = is_lower } };
    }
    return .{ .match = .{
        .field = field,
        .mask = ir.mask64(field.width) & ~(split - 1),
        .raw = 0,
        .negate = !is_lower,
    } };
}

pub fn fold_val_to_mask_test(kind: WordKind, x: FoldVal) ?gpu_ir.GpuMaskTest {
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    const m: FoldMatch = switch (x) {
        .word_mask => |wm| return wm,
        .match => |mm| mm,
        .field => |f| if (f.width == 1 and f.int_base == null)
            .{ .field = f, .mask = 1, .raw = 1 }
        else
            return null,
        else => return null,
    };
    assert((m.raw & ~m.mask) == 0);
    const f = m.field;
    const wm = gpu_ir.word_set_field(kind, gpu_ir.word_zero, f.offset, f.width, m.mask);
    const wv = gpu_ir.word_set_field(kind, gpu_ir.word_zero, f.offset, f.width, m.raw);
    return .{ .mask = wm, .value = wv, .negate = m.negate };
}

pub fn fold_val_to_pred_op(kind: WordKind, x: FoldVal) ?gpu_ir.GpuPredOp {
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    assert(x != .membership or x.membership.field.width <= 6);
    switch (x) {
        .constant => |c| return if (c <= 1) .{ .constant = c == 1 } else null,
        .limit => |lim| return .{ .test_ = .{ .limit = lim } },
        .relation => |rel| return .{ .test_ = .{ .relation = rel } },
        .membership => |mem| return .{ .test_ = .{ .membership = mem } },
        else => {
            const mt = fold_val_to_mask_test(kind, x) orelse return null;
            return .{ .test_ = .{ .mask = mt } };
        },
    }
}

pub fn to_compact_guard_val(x: FoldVal) ?ir.CompactGuard {
    assert(x != .limit or x.limit.cutoff <= x.limit.field.max_code);
    assert(x != .membership or x.membership.field.max_code < 64);
    return switch (x) {
        .membership => |m| rules.compact_membership(m),
        .limit => |l| rules.compact_limit(l),
        .relation => |r| rules.compact_relation(r),
        else => null,
    };
}

pub fn fold_mask_into_guard(
    kind: WordKind,
    gm: *WordVal,
    gv: *WordVal,
    mt: gpu_ir.GpuMaskTest,
) GuardMerge {
    assert(gpu_ir.word_eql(kind, gpu_ir.word_and(kind, mt.mask, mt.value), mt.value));
    var val = mt.value;
    if (mt.negate) {
        if (gpu_ir.word_popcount(kind, mt.mask, mt.mask) != 1) return .unsupported;
        val = gpu_ir.word_and(kind, gpu_ir.word_not(kind, val), mt.mask);
    }
    const overlap = gpu_ir.word_and(kind, gm.*, mt.mask);
    const cur_ov = gpu_ir.word_and(kind, gv.*, overlap);
    const new_ov = gpu_ir.word_and(kind, val, overlap);
    if (!gpu_ir.word_eql(kind, cur_ov, new_ov)) return .conflict;
    gm.* = gpu_ir.word_or(kind, gm.*, mt.mask);
    gv.* = gpu_ir.word_or(kind, gv.*, val);
    assert(gpu_ir.word_eql(kind, gpu_ir.word_and(kind, gm.*, gv.*), gv.*));
    return .merged;
}

pub fn has_backward_jump_before(ops: []const GpuOp, entry: u32) bool {
    assert(entry <= ops.len);
    assert(ops.len <= max_work);
    for (ops[entry..]) |op| {
        const tgt: ?u32 = switch (op) {
            .jump => |t| t,
            .jump_if_false => |t| t,
            .jump_if_true => |t| t,
            .loop_int => |l| l.end,
            .loop_idx => |l| l.loop.end,
            .loop_set_bit => |l| l.loop.end,
            else => null,
        };
        if (tgt) |t| if (t < entry) return true;
    }
    return false;
}

pub fn try_hoist_one_guard(
    self: *ExtCompiler,
    x: FoldVal,
    gm: *WordVal,
    gv: *WordVal,
    c_start: u32,
) Err!GuardMerge {
    assert(c_start <= self.compact_guards.items.len);
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    if (x == .constant) {
        if (x.constant == 0) return .conflict;
        return if (x.constant == 1) .merged else .unsupported;
    }
    if (fold_val_to_mask_test(self.word_kind, x)) |mt| {
        const res = fold_mask_into_guard(self.word_kind, gm, gv, mt);
        if (res != .unsupported) return res;
    }
    if (self.compact_guards.items.len - c_start >= 255) return .unsupported;
    const cg = to_compact_guard_val(x) orelse return .unsupported;
    if (cg.kind == .membership and cg.imm == 0) return .conflict;
    try self.compact_guards.append(self.ctx.gpa, cg);
    return .merged;
}

/// Hoists leading pure guards from `act.ops` into `guard_mask`/`guard_val` and
/// `compact_guards`, advancing `act.entry`. Returns `false` if statically unsatisfiable.
pub fn hoist_action_guards(self: *ExtCompiler, act: *gpu_ir.GpuAction) Err!bool {
    const ops = self.ops.items[act.ops.start..][0..act.ops.len];
    assert(ops.len > 0);
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    var stack: [16]FoldVal = undefined;
    var sp: u8 = 0;
    var gm = gpu_ir.word_zero;
    var gv = gpu_ir.word_zero;
    const c_start: u32 = @intCast(self.compact_guards.items.len);
    var entry: u32 = 0;

    for (ops, 0..) |op, i| {
        if (op == .guard_bail_if_false) {
            if (sp != 1) break;
            sp = 0;
            switch (try try_hoist_one_guard(self, stack[0], &gm, &gv, c_start)) {
                .merged => {
                    entry = @intCast(i + 1);
                    continue;
                },
                .conflict => {
                    self.compact_guards.shrinkRetainingCapacity(c_start);
                    return false;
                },
                .unsupported => break,
            }
        }
        if (!fold_gpu_op(self, op, &stack, &sp)) break;
    }
    if (entry == 0 or has_backward_jump_before(ops, entry)) {
        self.compact_guards.shrinkRetainingCapacity(c_start);
        return true;
    }
    act.entry = entry;
    act.guard_mask = gm;
    act.guard_val = gv;
    act.has_guard_mask = !gpu_ir.word_eql(self.word_kind, gm, gpu_ir.word_zero);
    act.compact_start = c_start;
    act.compact_len = @intCast(self.compact_guards.items.len - c_start);
    return true;
}

pub fn verify_pred_ops_stack(ops: []const gpu_ir.GpuPredOp) bool {
    assert(ops.len <= 64);
    if (ops.len == 0) return false;
    var depth: i32 = 0;
    for (ops) |op| {
        switch (op) {
            .test_, .constant => depth += 1,
            .not => if (depth < 1) return false,
            .and_, .or_, .implies => {
                if (depth < 2) return false;
                depth -= 1;
            },
        }
        if (depth <= 0 or depth > 60) return false;
    }
    assert(depth <= 60);
    return depth == 1;
}

pub fn try_fold_fast_pred(self: *ExtCompiler, tape: []const GpuOp) Err!?gpu_ir.GpuFastPred {
    assert(tape.len <= max_work);
    if (tape.len == 0) return null;
    var work: std.ArrayList(PredTask) = .empty;
    defer work.deinit(self.ctx.gpa);
    var out: std.ArrayList(gpu_ir.GpuPredOp) = .empty;
    defer out.deinit(self.ctx.gpa);
    try work.append(self.ctx.gpa, .{ .slice = .{ .start = 0, .end = @intCast(tape.len) } });
    var steps: u32 = 0;
    while (work.pop()) |task| {
        steps += 1;
        if (steps > 256 or out.items.len > 64) return null;
        switch (task) {
            .emit_op => |po| {
                if (out.items.len >= 64) return null;
                try out.append(self.ctx.gpa, po);
            },
            .slice => |sl| {
                if (!try step_fold_pred_slice(self, tape, sl.start, sl.end, &work, &out)) {
                    return null;
                }
            },
        }
    }
    if (!verify_pred_ops_stack(out.items)) return null;
    assert(out.items.len >= 1);
    assert(out.items.len <= 64);
    if (out.items.len == 1) {
        return switch (out.items[0]) {
            .constant => |c| .{ .constant = c },
            .test_ => |t| .{ .test_ = t },
            else => null,
        };
    }
    const start: u32 = @intCast(self.pred_ops.items.len);
    try self.pred_ops.appendSlice(self.ctx.gpa, out.items);
    return .{ .program = .{ .start = start, .len = @intCast(out.items.len) } };
}

pub fn match_pred_junc_tail(
    self: *const ExtCompiler,
    tape: []const GpuOp,
    start: u32,
    end: u32,
    work: *std.ArrayList(PredTask),
) Err!bool {
    assert(start < end);
    assert(end <= tape.len);
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    if (end - start < 4 or tape[end - 1] != .push or tape[end - 2] != .jump or
        tape[end - 2].jump != end or tape[end - 3] != .push) return false;
    const a = tape[end - 3].push;
    const b = tape[end - 1].push;
    if (!((a == 1 and b == 0) or (a == 0 and b == 1))) return false;
    const is_all = a == 1;
    const tgt = end - 1;
    const body_end = end - 3;
    var arms: [64]struct { s: u32, e: u32 } = undefined;
    var n_arms: usize = 0;
    var cur = start;
    for (start..body_end) |idx| {
        const op = tape[idx];
        const hit = if (is_all)
            op == .jump_if_false and op.jump_if_false == tgt
        else
            op == .jump_if_true and op.jump_if_true == tgt;
        if (!hit) continue;
        if (idx == cur or n_arms >= arms.len) return false;
        arms[n_arms] = .{ .s = cur, .e = @intCast(idx) };
        n_arms += 1;
        cur = @intCast(idx + 1);
    }
    if (cur != body_end or n_arms == 0) return false;
    const comb: gpu_ir.GpuPredOp = if (is_all) .and_ else .or_;
    var k = n_arms;
    while (k > 1) {
        k -= 1;
        try work.append(self.ctx.gpa, .{ .emit_op = comb });
        try work.append(self.ctx.gpa, .{ .slice = .{ .start = arms[k].s, .end = arms[k].e } });
    }
    try work.append(self.ctx.gpa, .{ .slice = .{ .start = arms[0].s, .end = arms[0].e } });
    return true;
}

pub fn match_pred_imp_tail(
    self: *const ExtCompiler,
    tape: []const GpuOp,
    start: u32,
    end: u32,
    work: *std.ArrayList(PredTask),
) Err!bool {
    assert(start < end);
    assert(end <= tape.len);
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    if (end - start < 3 or tape[end - 1] != .push or tape[end - 1].push != 1 or
        tape[end - 2] != .jump or tape[end - 2].jump != end) return false;
    const tgt = end - 1;
    var split: ?u32 = null;
    for (start..end - 2) |idx| {
        if (tape[idx] == .jump_if_false and tape[idx].jump_if_false == tgt) {
            if (split != null) return false;
            split = @intCast(idx);
        }
    }
    const sp_idx = split orelse return false;
    if (sp_idx <= start or sp_idx + 1 >= end - 2) return false;
    try work.append(self.ctx.gpa, .{ .emit_op = .implies });
    try work.append(self.ctx.gpa, .{ .slice = .{ .start = sp_idx + 1, .end = end - 2 } });
    try work.append(self.ctx.gpa, .{ .slice = .{ .start = start, .end = sp_idx } });
    return true;
}

pub fn step_fold_pred_slice(
    self: *const ExtCompiler,
    tape: []const GpuOp,
    start: u32,
    end0: u32,
    work: *std.ArrayList(PredTask),
    out: *std.ArrayList(gpu_ir.GpuPredOp),
) Err!bool {
    assert(start <= end0);
    assert(end0 <= tape.len);
    var end = end0;
    while (end > start and tape[end - 1] == .bool_not) {
        try work.append(self.ctx.gpa, .{ .emit_op = .not });
        end -= 1;
    }
    if (end <= start) return false;
    if (try match_pred_junc_tail(self, tape, start, end, work)) return true;
    if (try match_pred_imp_tail(self, tape, start, end, work)) return true;
    var stack: [16]FoldVal = undefined;
    var sp: u8 = 0;
    for (tape[start..end]) |op| {
        if (!fold_gpu_op(self, op, &stack, &sp)) return false;
    }
    if (sp != 1 or out.items.len >= 64) return false;
    const po = fold_val_to_pred_op(self.word_kind, stack[0]) orelse return false;
    try out.append(self.ctx.gpa, po);
    assert(out.items.len <= 64);
    return true;
}
