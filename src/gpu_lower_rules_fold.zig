//! Post-pass folding of straight-line `GpuAction`s into `GpuBitRule`/`GpuDeltaRule`s.

const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const ir = @import("bitpack_ir.zig");
const kleene = @import("gpu_lower_rules_kleene.zig");
const lower = @import("gpu_lower.zig");
const std = @import("std");

const assert = std.debug.assert;
const none = intern.invalid_id;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const GpuOp = gpu_ir.GpuOp;
const Err = lower.Err;
const ExtCompiler = lower.ExtCompiler;
const VarLayoutInfo = lower.VarLayoutInfo;

pub fn vars_trusted(vars: []const VarLayoutInfo) bool {
    assert(vars.len > 0);
    assert(vars.len <= 64);
    for (vars) |v| if (v.speculative) return false;
    assert(vars[0].dom != none);
    return true;
}

// ---- Post-Pass Rule Folding (`GpuAction` -> `GpuBitRule` / `GpuDeltaRule`) ----

const rule_fold_max: usize = 16;

const BitmaskVal = struct { field: ir.Field, keep: u64, set: u64 };

/// Symbolic stack value tracked while walking a straight-line action tape.
const RuleFoldVal = union(enum) {
    constant: u64,
    field: ir.Field,
    bitmask: BitmaskVal,
    delta: struct { field: ir.Field, step: i8 },
    head: u32,
};

fn inv_may_error_domain(self: *const ExtCompiler, inv: gpu_ir.GpuInvariant) bool {
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    assert(inv.ops.start <= self.ops.items.len);
    if (!inv.may_error) return false;
    if (inv.ops.len == 0 or inv.ops.len > self.ops.items.len - inv.ops.start) return true;
    return kleene.tape_may_error_bounds(
        self.ctx.gpa,
        self.ops.items[inv.ops.start..][0..inv.ops.len],
        self.tables.functions.items,
        self.tables.values.items,
        self.total_bits,
        vars_trusted(self.vars),
    );
}

fn seq_fold_compatible(src: ir.Sequence, dst: ir.Sequence) bool {
    assert(src.len.width <= 64);
    assert(dst.len.width <= 64);
    if (src.first.width != dst.first.width or src.first.max_code != dst.first.max_code) {
        return false;
    }
    if (!std.meta.eql(src.first.int_base, dst.first.int_base)) return false;
    if (src.len.int_base != null or dst.len.int_base != null) return false;
    if (dst.capacity > ir.mask64(dst.len.width) or src.capacity > ir.mask64(src.len.width)) {
        return false;
    }
    return dst.len.max_code >= dst.capacity and src.len.max_code >= src.capacity;
}

const RuleFold = struct {
    comp: *const ExtCompiler,
    assigned: WordVal = gpu_ir.word_zero,
    write_keep: WordVal,
    write_set: WordVal = gpu_ir.word_zero,
    dynamic: WordVal = gpu_ir.word_zero,
    stack: [rule_fold_max]RuleFoldVal = undefined,
    stack_len: u8 = 0,
    updates: [rule_fold_max]gpu_ir.GpuRuleUpdate = undefined,
    update_len: u8 = 0,
    emitted: bool = false,

    fn push(self: *RuleFold, v: RuleFoldVal) bool {
        assert(self.stack_len <= rule_fold_max);
        assert(!self.emitted);
        if (self.stack_len == rule_fold_max) return false;
        self.stack[self.stack_len] = v;
        self.stack_len += 1;
        return true;
    }

    fn pop(self: *RuleFold) ?RuleFoldVal {
        assert(self.stack_len <= rule_fold_max);
        assert(!self.emitted);
        if (self.stack_len == 0) return null;
        self.stack_len -= 1;
        return self.stack[self.stack_len];
    }

    fn overlap(self: *const RuleFold, which: WordVal, m: WordVal) WordVal {
        const wk = self.comp.word_kind;
        assert(self.comp.total_bits < gpu_ir.kind_bits(wk));
        assert(self.stack_len <= rule_fold_max);
        return gpu_ir.word_and(wk, which, m);
    }

    /// Mask lies inside the state and is untouched so far (plain, non-patch write).
    fn can_assign(self: *const RuleFold, m: WordVal) bool {
        const wk = self.comp.word_kind;
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        const inside = gpu_ir.word_eql(wk, self.overlap(self.comp.state_mask, m), m);
        return inside and gpu_ir.word_eql(wk, self.overlap(self.assigned, m), gpu_ir.word_zero);
    }

    /// Mask lies inside the state, is fully assigned, and holds no dynamic update.
    fn can_patch(self: *const RuleFold, m: WordVal) bool {
        const wk = self.comp.word_kind;
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        const inside = gpu_ir.word_eql(wk, self.overlap(self.comp.state_mask, m), m);
        const covered = gpu_ir.word_eql(wk, self.overlap(self.assigned, m), m);
        return inside and covered and
            gpu_ir.word_eql(wk, self.overlap(self.dynamic, m), gpu_ir.word_zero);
    }

    fn record(self: *RuleFold, m: WordVal, keep: bool, set_bits: WordVal) void {
        const wk = self.comp.word_kind;
        assert(!self.emitted);
        assert(gpu_ir.word_eql(wk, self.overlap(set_bits, m), set_bits));
        self.assigned = gpu_ir.word_or(wk, self.assigned, m);
        const kept_old = gpu_ir.word_and(wk, self.write_keep, gpu_ir.word_not(wk, m));
        self.write_keep = if (keep) gpu_ir.word_or(wk, kept_old, m) else kept_old;
        const set_old = gpu_ir.word_and(wk, self.write_set, gpu_ir.word_not(wk, m));
        self.write_set = gpu_ir.word_or(wk, set_old, set_bits);
    }

    fn field_ok(self: *const RuleFold, f: ir.Field) bool {
        assert(self.comp.total_bits < gpu_ir.kind_bits(self.comp.word_kind));
        assert(self.stack_len <= rule_fold_max);
        return f.width <= 64 and @as(u32, f.offset) + f.width <= self.comp.total_bits;
    }

    fn step(self: *RuleFold, op: GpuOp) bool {
        assert(!self.emitted);
        assert(self.stack_len <= rule_fold_max);
        return switch (op) {
            .push,
            .read_field,
            .read_bit,
            .read_next_bit,
            .int_add,
            .int_sub,
            .set_union,
            .set_diff,
            .set_inter,
            .seq_head,
            => self.step_value(op),
            .unchanged, .copy_unchanged, .write_zero_mask => self.step_mask(op),
            .or_bit, .clear_bit, .patch_bit_set, .patch_bit_clear => self.step_bit(op),
            .assign_field, .patch_field => self.step_field(op),
            .seq_tail, .seq_append => self.step_seq(op),
            .mark_assigned => true,
            .emit_state => self.finish(),
            else => false,
        };
    }

    fn finish(self: *RuleFold) bool {
        const wk = self.comp.word_kind;
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        if (self.stack_len != 0) return false;
        if (!gpu_ir.word_eql(wk, self.assigned, self.comp.state_mask)) return false;
        self.emitted = true;
        return true;
    }

    fn step_value(self: *RuleFold, op: GpuOp) bool {
        assert(!self.emitted);
        assert(self.stack_len <= rule_fold_max);
        switch (op) {
            .push => |c| return self.push(.{ .constant = c }),
            .read_bit => |b| {
                if (b >= self.comp.total_bits) return false;
                return self.push(.{ .field = .{ .offset = b, .width = 1, .max_code = 1 } });
            },
            .read_next_bit => |b| {
                if (b >= self.comp.total_bits) return false;
                return self.push_next_field(.{ .offset = b, .width = 1, .max_code = 1 });
            },
            .read_field => |rd| {
                if (rd.field.width == 0 or !self.field_ok(rd.field)) return false;
                return if (rd.source == .current)
                    self.push(.{ .field = rd.field })
                else
                    self.push_next_field(rd.field);
            },
            .seq_head => |rd| {
                if (rd.source != .current) return false;
                return self.push(.{ .head = rd.layout });
            },
            .int_add, .int_sub => return self.step_int(op == .int_add),
            .set_union, .set_diff, .set_inter => return self.step_set(op),
            else => return false,
        }
    }

    fn push_next_field(self: *RuleFold, f: ir.Field) bool {
        const wk = self.comp.word_kind;
        assert(f.width > 0);
        assert(self.field_ok(f));
        const fm = self.comp.field_word_mask(f);
        if (!self.can_patch(fm)) return false;
        const kept = self.overlap(self.write_keep, fm);
        const set_w = self.overlap(self.write_set, fm);
        if (gpu_ir.word_eql(wk, kept, fm) and gpu_ir.word_eql(wk, set_w, gpu_ir.word_zero)) {
            return self.push(.{ .field = f });
        }
        if (gpu_ir.word_eql(wk, kept, gpu_ir.word_zero)) {
            const raw = gpu_ir.word_get_field(wk, self.write_set, f.offset, f.width);
            if (raw > f.max_code) return false;
            const val: u64 = if (f.int_base) |base| blk: {
                if (raw > std.math.maxInt(u32)) return false;
                const s: i64 = @as(i64, base) + @as(i64, @intCast(raw));
                const iv = std.math.cast(i32, s) orelse return false;
                break :blk ir.int_value(iv);
            } else raw;
            return self.push(.{ .constant = val });
        }
        if (f.int_base == null and f.max_code == ir.mask64(f.width)) {
            const keep_m = gpu_ir.word_get_field(wk, self.write_keep, f.offset, f.width);
            const set_m = gpu_ir.word_get_field(wk, self.write_set, f.offset, f.width);
            if ((keep_m & set_m) == 0) {
                return self.push(.{ .bitmask = .{ .field = f, .keep = keep_m, .set = set_m } });
            }
        }
        return false;
    }

    fn as_bitmask(v: RuleFoldVal) ?BitmaskVal {
        return switch (v) {
            .bitmask => |bm| bm,
            .field => |f| if (f.int_base == null and f.width > 0 and
                f.max_code == ir.mask64(f.width))
                .{ .field = f, .keep = ir.mask64(f.width), .set = 0 }
            else
                null,
            else => null,
        };
    }

    fn step_set(self: *RuleFold, op: GpuOp) bool {
        assert(!self.emitted);
        assert(op == .set_union or op == .set_diff or op == .set_inter);
        const rhs = self.pop() orelse return false;
        const lhs = self.pop() orelse return false;
        if (lhs == .constant and rhs == .constant) {
            const res: u64 = switch (op) {
                .set_union => lhs.constant | rhs.constant,
                .set_diff => lhs.constant & ~rhs.constant,
                .set_inter => lhs.constant & rhs.constant,
                else => unreachable,
            };
            return self.push(.{ .constant = res });
        }
        var bm: BitmaskVal, const c: u64 = if (as_bitmask(lhs)) |lbm| switch (rhs) {
            .constant => |cv| .{ lbm, cv },
            else => return false,
        } else if (op != .set_diff and lhs == .constant) blk: {
            const rbm = as_bitmask(rhs) orelse return false;
            break :blk .{ rbm, lhs.constant };
        } else return false;
        const wmask = ir.mask64(bm.field.width);
        switch (op) {
            .set_union => {
                if ((c & ~wmask) != 0) return false;
                bm.keep &= ~c;
                bm.set |= c;
            },
            .set_diff => {
                bm.keep &= ~c;
                bm.set &= ~c;
            },
            .set_inter => {
                bm.keep &= c;
                bm.set &= c;
            },
            else => unreachable,
        }
        assert((bm.keep & bm.set) == 0);
        assert(((bm.keep | bm.set) & ~wmask) == 0);
        if (bm.keep == 0) return self.push(.{ .constant = bm.set });
        return self.push(.{ .bitmask = bm });
    }

    /// `field +/- constant` becomes a symbolic delta; anything else cannot fold.
    fn step_int(self: *RuleFold, add: bool) bool {
        assert(!self.emitted);
        assert(self.stack_len <= rule_fold_max);
        const rhs = self.pop() orelse return false;
        const lhs = self.pop() orelse return false;
        const f: ir.Field, const raw: u64, const field_left: bool = switch (lhs) {
            .field => |lf| switch (rhs) {
                .constant => |c| .{ lf, c, true },
                else => return false,
            },
            .constant => |c| switch (rhs) {
                .field => |rf| .{ rf, c, false },
                else => return false,
            },
            else => return false,
        };
        if (!add and !field_left) return false;
        if (f.int_base == null or f.width == 0) return false;
        const n = ir.as_int(raw) catch |err| switch (err) {
            error.Bail => return false,
        };
        if (!add and n == std.math.minInt(i32)) return false;
        const signed: i32 = if (add) n else -n;
        const step_i8 = std.math.cast(i8, signed) orelse return false;
        return self.push(.{ .delta = .{ .field = f, .step = step_i8 } });
    }

    fn step_mask(self: *RuleFold, op: GpuOp) bool {
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        const m: WordVal = switch (op) {
            .unchanged => |m| m,
            .copy_unchanged => |c| c.mask,
            .write_zero_mask => |m| m,
            else => return false,
        };
        if (!self.can_assign(m)) return false;
        self.record(m, op != .write_zero_mask, gpu_ir.word_zero);
        return true;
    }

    fn step_bit(self: *RuleFold, op: GpuOp) bool {
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        const b: u16 = switch (op) {
            .or_bit, .clear_bit, .patch_bit_set, .patch_bit_clear => |b| b,
            else => return false,
        };
        if (b >= self.comp.total_bits) return false;
        const m = gpu_ir.word_set_bit(self.comp.word_kind, gpu_ir.word_zero, b);
        const patch = op == .patch_bit_set or op == .patch_bit_clear;
        if (patch) {
            if (!self.can_patch(m)) return false;
        } else if (!self.can_assign(m)) return false;
        const set = op == .or_bit or op == .patch_bit_set;
        self.record(m, false, if (set) m else gpu_ir.word_zero);
        return true;
    }

    fn add_update(self: *RuleFold, m: WordVal, upd: gpu_ir.GpuRuleUpdate) bool {
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        if (self.update_len == rule_fold_max) return false;
        self.updates[self.update_len] = upd;
        self.update_len += 1;
        self.record(m, false, gpu_ir.word_zero);
        self.dynamic = gpu_ir.word_or(self.comp.word_kind, self.dynamic, m);
        return true;
    }

    fn step_field(self: *RuleFold, op: GpuOp) bool {
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        const f: ir.Field = switch (op) {
            .assign_field, .patch_field => |f| f,
            else => return false,
        };
        if (!self.field_ok(f)) return false;
        const fm = self.comp.field_word_mask(f);
        const ok = if (op == .patch_field) self.can_patch(fm) else self.can_assign(fm);
        if (!ok) return false;
        const v = self.pop() orelse return false;
        const dyn_ok = f.width > 0 and f.max_code <= ir.mask64(f.width);
        switch (v) {
            .constant => |c| {
                const code = f.encode(c) catch |err| switch (err) {
                    error.Bail => return false,
                };
                const bits = gpu_ir.word_set_field(
                    self.comp.word_kind,
                    gpu_ir.word_zero,
                    f.offset,
                    f.width,
                    code,
                );
                self.record(fm, false, bits);
                return true;
            },
            .bitmask => |bm| {
                if (!std.meta.eql(bm.field, f)) return false;
                const wk = self.comp.word_kind;
                assert((bm.keep & bm.set) == 0);
                self.assigned = gpu_ir.word_or(wk, self.assigned, fm);
                self.write_keep = gpu_ir.word_set_field(
                    wk,
                    self.write_keep,
                    f.offset,
                    f.width,
                    bm.keep,
                );
                self.write_set = gpu_ir.word_set_field(
                    wk,
                    self.write_set,
                    f.offset,
                    f.width,
                    bm.set,
                );
                return true;
            },
            .delta => |d| {
                if (!dyn_ok or !std.meta.eql(d.field, f)) return false;
                const yes: ir.UpdateValue = .{ .delta = .{ .source = d.field, .step = d.step } };
                return self.add_update(fm, .{ .field = .{ .field = f, .yes = yes } });
            },
            .field => |src| {
                if (!dyn_ok or src.width != f.width) return false;
                if (!std.meta.eql(src.int_base, f.int_base)) return false;
                if (std.meta.eql(src, f) and
                    (f.max_code == ir.mask64(f.width) or vars_trusted(self.comp.vars)))
                {
                    self.record(fm, true, gpu_ir.word_zero);
                    return true;
                }
                return self.add_update(fm, .{ .field = .{ .field = f, .yes = .{ .copy = src } } });
            },
            .head => return false,
        }
    }

    fn step_seq(self: *RuleFold, op: GpuOp) bool {
        assert(!self.emitted);
        assert(self.update_len <= rule_fold_max);
        const w: ir.SequenceWrite = switch (op) {
            .seq_tail, .seq_append => |w| w,
            else => return false,
        };
        const seqs = self.comp.tables.sequences.items;
        if (w.from.source != .current or w.patch) return false;
        if (w.to >= seqs.len or w.from.layout >= seqs.len) return false;
        if (!seq_fold_compatible(seqs[w.from.layout], seqs[w.to])) return false;
        const sm = self.comp.seq_layout_mask(w.to);
        if (!self.can_assign(sm)) return false;
        const Operation = @FieldType(ir.SequenceUpdate, "operation");
        const operation: Operation = if (op == .seq_tail) .tail else switch (self.pop() orelse
            return false) {
            .constant => |c| .{ .append_constant = c },
            .head => |layout| blk: {
                if (layout >= seqs.len) return false;
                break :blk .{ .append_head = layout };
            },
            else => return false,
        };
        return self.add_update(sm, .{ .sequence = .{ .write = w, .operation = operation } });
    }
};

/// Post-pass: folds straight-line pure-write actions into flat `GpuBitRule`s and
/// `GpuDeltaRule`s. Any action that is not provably a total, conflict-free write set
/// (per `RuleFold`) is left untouched in `actions`.
pub fn fold_bit_and_delta_rules(self: *ExtCompiler, invs: []const gpu_ir.GpuInvariant) Err!void {
    assert(self.actions.items.len > 0);
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    if (invs.len > 64) return;
    const trusted = vars_trusted(self.vars);
    var kept: usize = 0;
    for (self.actions.items) |act_in| {
        if (try fold_action(self, act_in, invs)) continue;
        var act = act_in;
        if (trusted and act.has_write_mask and act.except_layout == null and act.pop_grid == null) {
            act.inv_mask = prune_action_invs(self, act, invs);
        }
        self.actions.items[kept] = act;
        kept += 1;
    }
    self.actions.shrinkRetainingCapacity(kept);
}

const ExtraGuards = struct {
    entry: u32,
    gm: WordVal,
    gv: WordVal,
    has_gm: bool,
    cgs: [8]ir.CompactGuard = undefined,
    cg_len: u16 = 0,
};

fn field_code_of(f: ir.Field, c: u64) ?u64 {
    assert(f.width > 0);
    assert(f.width <= 64);
    if (f.int_base) |base| {
        const lim = @min(f.max_code, ir.mask64(f.width));
        if (@as(i64, base) + @as(i64, @intCast(@min(lim, std.math.maxInt(u32)))) >
            std.math.maxInt(i32)) return null;
        const dist = @as(i64, @bitCast(c)) - @as(i64, base);
        if (dist < 0 or dist > f.max_code) return null;
        return @intCast(dist);
    }
    return if (c <= f.max_code) c else null;
}

fn merge_guard_bits(wk: WordKind, gm: *WordVal, gv: *WordVal, m: WordVal, v: WordVal) bool {
    assert(gpu_ir.word_eql(wk, gpu_ir.word_and(wk, m, v), v));
    const ov = gpu_ir.word_and(wk, gm.*, m);
    if (!gpu_ir.word_eql(wk, gpu_ir.word_and(wk, gv.*, ov), gpu_ir.word_and(wk, v, ov))) {
        return false;
    }
    gm.* = gpu_ir.word_or(wk, gm.*, m);
    gv.* = gpu_ir.word_or(wk, gv.*, v);
    return true;
}

fn try_hoist_neq_guard(
    self: *const ExtCompiler,
    ops: []const GpuOp,
    pos: u32,
    out: *ExtraGuards,
) ?u32 {
    assert(pos <= ops.len);
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    if (pos + 5 > ops.len) return null;
    if (ops[pos + 2] != .eq or ops[pos + 3] != .bool_not or
        ops[pos + 4] != .guard_bail_if_false) return null;
    const rd: ir.FieldRead, const c: u64 = if (ops[pos] == .read_field and ops[pos + 1] == .push)
        .{ ops[pos].read_field, ops[pos + 1].push }
    else if (ops[pos] == .push and ops[pos + 1] == .read_field)
        .{ ops[pos + 1].read_field, ops[pos].push }
    else
        return null;
    const f = rd.field;
    if (rd.source != .current or f.width == 0 or f.width > 64) return null;
    if (@as(u32, f.offset) + f.width > self.total_bits) return null;
    if (f.max_code < ir.mask64(f.width) and !vars_trusted(self.vars)) return null;
    if (f.int_base != null and f.max_code > std.math.maxInt(u32)) return null;
    const raw = field_code_of(f, c) orelse return pos + 5;
    if (f.width == 1) {
        const wk = self.word_kind;
        const m = gpu_ir.word_set_bit(wk, gpu_ir.word_zero, f.offset);
        const v = if (raw == 0) m else gpu_ir.word_zero;
        if (!merge_guard_bits(wk, &out.gm, &out.gv, m, v)) return null;
        out.has_gm = true;
        return pos + 5;
    }
    if (out.cg_len >= out.cgs.len) return null;
    if (raw == 0) {
        out.cgs[out.cg_len] = .{
            .kind = .limit_ge,
            .off_a = f.offset,
            .width_a = f.width,
            .imm = 1,
        };
    } else if (raw == f.max_code) {
        out.cgs[out.cg_len] = .{
            .kind = .limit_lt,
            .off_a = f.offset,
            .width_a = f.width,
            .imm = f.max_code,
        };
    } else if (f.width <= 6 and f.max_code < 64) {
        const full = ir.mask64(@intCast(f.max_code + 1));
        out.cgs[out.cg_len] = .{
            .kind = .membership,
            .off_a = f.offset,
            .width_a = f.width,
            .imm = full & ~(@as(u64, 1) << @intCast(raw)),
        };
    } else return null;
    out.cg_len += 1;
    return pos + 5;
}

fn hoist_fold_guards(self: *const ExtCompiler, act: gpu_ir.GpuAction) ExtraGuards {
    const ops = self.ops.items[act.ops.start..][0..act.ops.len];
    assert(act.entry <= ops.len);
    var out: ExtraGuards = .{
        .entry = act.entry,
        .gm = if (act.has_guard_mask) act.guard_mask else gpu_ir.word_zero,
        .gv = if (act.has_guard_mask) act.guard_val else gpu_ir.word_zero,
        .has_gm = act.has_guard_mask,
    };
    var pos = act.entry;
    while (pos < ops.len) {
        if (try_hoist_neq_guard(self, ops, pos, &out)) |nxt| {
            pos = nxt;
            continue;
        }
        break;
    }
    out.entry = pos;
    return out;
}

fn fold_action(
    self: *ExtCompiler,
    act: gpu_ir.GpuAction,
    invs: []const gpu_ir.GpuInvariant,
) Err!bool {
    assert(act.ops.start + act.ops.len <= self.ops.items.len);
    assert(invs.len <= 64);
    if (act.pop_grid != null or act.slow_guard != null) return false;
    if (act.except_layout != null or act.except_inv_mask != 0) return false;
    if (act.entry >= act.ops.len) return false;
    const eg = hoist_fold_guards(self, act);
    if (eg.entry >= act.ops.len) return false;
    const ops = self.ops.items[act.ops.start..][eg.entry..act.ops.len];
    var fold: RuleFold = .{ .comp = self, .write_keep = self.state_mask };
    for (ops, 0..) |op, i| {
        if (op == .emit_state and i + 1 != ops.len) return false;
        if (!fold.step(op)) return false;
    }
    if (!fold.emitted) return false;
    try emit_folded(self, act, &eg, &fold, invs);
    return true;
}

fn emit_folded(
    self: *ExtCompiler,
    act: gpu_ir.GpuAction,
    eg: *const ExtraGuards,
    fold: *const RuleFold,
    invs: []const gpu_ir.GpuInvariant,
) Err!void {
    assert(fold.emitted);
    assert(fold.update_len <= rule_fold_max);
    const gpa = self.ctx.gpa;
    var rule: gpu_ir.GpuBitRule = .{
        .guard_mask = if (eg.has_gm) eg.gm else gpu_ir.word_zero,
        .guard_val = if (eg.has_gm) eg.gv else gpu_ir.word_zero,
        .write_keep = fold.write_keep,
        .write_set = fold.write_set,
        .check_inv_mask = act.inv_mask,
        .action_id = act.action_id,
    };
    if (vars_trusted(self.vars)) {
        rule.check_inv_mask = prune_proven_invs(self, rule, fold.dynamic, invs);
    }
    var c_start = act.compact_start;
    var c_len = act.compact_len;
    if (eg.cg_len > 0) {
        if (c_len == 0) {
            c_start = @intCast(self.compact_guards.items.len);
        } else if (c_start + c_len != self.compact_guards.items.len) {
            const old_start = c_start;
            c_start = @intCast(self.compact_guards.items.len);
            try self.compact_guards.ensureUnusedCapacity(gpa, c_len + eg.cg_len);
            self.compact_guards.appendSliceAssumeCapacity(
                self.compact_guards.items[old_start..][0..c_len],
            );
        }
        try self.compact_guards.appendSlice(gpa, eg.cgs[0..eg.cg_len]);
        c_len += eg.cg_len;
    }
    if (fold.update_len == 0 and c_len == 0) {
        try self.bit_rules.append(gpa, rule);
        return;
    }
    const start: u32 = @intCast(self.rule_updates.items.len);
    try self.rule_updates.appendSlice(gpa, fold.updates[0..fold.update_len]);
    try self.delta_rules.append(gpa, .{
        .rule = rule,
        .compact_start = c_start,
        .compact_len = c_len,
        .update_start = start,
        .update_len = fold.update_len,
    });
}

fn prune_mask_with_post(
    self: *const ExtCompiler,
    init_mask: u64,
    post_mask: WordVal,
    post_val: WordVal,
    write_mask: WordVal,
    invs: []const gpu_ir.GpuInvariant,
) u64 {
    assert(invs.len <= 64);
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    const wk = self.word_kind;
    var mask = init_mask;
    var bits = mask;
    while (bits != 0) {
        const i: usize = @ctz(bits);
        bits &= bits - 1;
        if (i >= invs.len or inv_may_error_domain(self, invs[i])) continue;
        if (invs[i].has_read_mask and
            gpu_ir.word_eql(
                wk,
                gpu_ir.word_and(wk, invs[i].read_mask, write_mask),
                gpu_ir.word_zero,
            ))
        {
            mask &= ~(@as(u64, 1) << @intCast(i));
            continue;
        }
        const fast = invs[i].fast orelse continue;
        if (!kleene.fast_proven_by_post_frame(
            wk,
            self.total_bits,
            true,
            fast,
            post_mask,
            post_val,
            write_mask,
            self.pred_ops.items,
            self.pattern_masks.items,
            self.pattern_values.items,
        )) continue;
        mask &= ~(@as(u64, 1) << @intCast(i));
    }
    return mask;
}

fn prune_action_invs(
    self: *const ExtCompiler,
    act: gpu_ir.GpuAction,
    invs: []const gpu_ir.GpuInvariant,
) u64 {
    assert(act.has_write_mask);
    assert(invs.len <= 64);
    const wk = self.word_kind;
    const post_mask = if (act.has_guard_mask)
        gpu_ir.word_and(wk, act.guard_mask, gpu_ir.word_not(wk, act.write_mask))
    else
        gpu_ir.word_zero;
    const post_val = if (act.has_guard_mask)
        gpu_ir.word_and(wk, act.guard_val, post_mask)
    else
        gpu_ir.word_zero;
    return prune_mask_with_post(self, act.inv_mask, post_mask, post_val, act.write_mask, invs);
}

/// Clears invariant bits proven true by the rule's static post-state and frame preservation.
fn prune_proven_invs(
    self: *const ExtCompiler,
    rule: gpu_ir.GpuBitRule,
    dynamic: WordVal,
    invs: []const gpu_ir.GpuInvariant,
) u64 {
    assert(invs.len <= 64);
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    const post = kleene.compute_rule_post(self.word_kind, self.state_mask, rule, dynamic);
    return prune_mask_with_post(
        self,
        rule.check_inv_mask,
        post.post_mask,
        post.post_val,
        post.write_mask,
        invs,
    );
}

test "gpu_lower_rules_fold: bitwise set_union/set_diff, next-read, and neq-guard fold to rules" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE FoldBitwiseNext ----
        \\EXTENDS Naturals
        \\VARIABLES tx, snap, written
        \\T == {1, 2}
        \\K == {1, 2}
        \\V == 0..2
        \\Init ==
        \\  /\ tx = {}
        \\  /\ snap = [t \in T |-> 0]
        \\  /\ written = [t \in T |-> {}]
        \\Open(t) ==
        \\  /\ t \notin tx
        \\  /\ tx' = tx \cup {t}
        \\  /\ UNCHANGED <<snap, written>>
        \\Add(t, v) ==
        \\  /\ t \in tx
        \\  /\ snap[t] = 0
        \\  /\ snap' = [snap EXCEPT ![t] = v]
        \\  /\ written' = [written EXCEPT ![t] = @ \cup {1}]
        \\  /\ UNCHANGED tx
        \\Rem(t) ==
        \\  /\ t \in tx
        \\  /\ snap[t] /= 0
        \\  /\ snap' = [snap EXCEPT ![t] = 0]
        \\  /\ written' = [written EXCEPT ![t] = @ \cup {2}]
        \\  /\ UNCHANGED tx
        \\Close(t) ==
        \\  /\ t \in tx
        \\  /\ tx' = tx \ {t}
        \\  /\ snap' = [snap EXCEPT ![t] = 0]
        \\  /\ written' = [written EXCEPT ![t] = {}]
        \\Next == \E t \in T : Open(t) \/ Add(t, 1) \/ Add(t, 2) \/ Rem(t) \/ Close(t)
        \\TypeOK ==
        \\  /\ tx \in SUBSET T
        \\  /\ snap \in [T -> V]
        \\  /\ written \in [T -> SUBSET K]
        \\====
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try lower.try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    // All 10 actions (2 Open + 4 Add + 2 Rem + 2 Close) fold into bit_rules / delta_rules!
    try testing.expectEqual(@as(usize, 0), prog.actions.len);
    try testing.expect(prog.bit_rules.len >= 8);
    try testing.expect(prog.delta_rules.len >= 2);
}

test {
    _ = kleene;
}
