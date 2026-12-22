//! Post-pass folding of straight-line `GpuAction`s into `GpuBitRule`/`GpuDeltaRule`s.

const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const ir = @import("bitpack_ir.zig");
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

/// Symbolic stack value tracked while walking a straight-line action tape.
const RuleFoldVal = union(enum) {
    constant: u64,
    field: ir.Field,
    delta: struct { field: ir.Field, step: i8 },
    head: u32,
};

fn fast_proven_by_post(
    wk: WordKind,
    fast: gpu_ir.GpuFastPred,
    post_mask: WordVal,
    post_val: WordVal,
    pat_masks: []const WordVal,
    pat_vals: []const WordVal,
) bool {
    assert(gpu_ir.word_eql(wk, gpu_ir.word_and(wk, post_mask, post_val), post_val));
    assert(pat_masks.len == pat_vals.len);
    switch (fast) {
        .constant => |c| return c,
        .reject_patterns => |rg| {
            const masks = pat_masks[rg.start..][0..rg.len];
            const vals = pat_vals[rg.start..][0..rg.len];
            const empty_w = gpu_ir.word_empty(wk);
            for (masks, vals) |pm, pv| {
                if (gpu_ir.word_eql(wk, pm, empty_w)) continue;
                const common = gpu_ir.word_and(wk, post_mask, pm);
                const lhs = gpu_ir.word_and(wk, post_val, common);
                const rhs = gpu_ir.word_and(wk, pv, common);
                if (gpu_ir.word_eql(wk, lhs, rhs)) return false;
            }
            return true;
        },
        .test_ => |t| {
            const m = switch (t) {
                .mask => |m| m,
                else => return false,
            };
            const common = gpu_ir.word_and(wk, post_mask, m.mask);
            if (m.negate) {
                const lhs = gpu_ir.word_and(wk, post_val, common);
                return !gpu_ir.word_eql(wk, lhs, gpu_ir.word_and(wk, m.value, common));
            }
            return gpu_ir.word_eql(wk, common, m.mask) and
                gpu_ir.word_eql(wk, gpu_ir.word_and(wk, post_val, m.mask), m.value);
        },
        else => return false,
    }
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
            .push, .read_field, .read_bit, .int_add, .int_sub, .seq_head => self.step_value(op),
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
                return self.push(.{ .field = .{ .offset = b, .width = 1 } });
            },
            .read_field => |rd| {
                if (rd.source != .current or rd.field.width == 0) return false;
                if (!self.field_ok(rd.field)) return false;
                return self.push(.{ .field = rd.field });
            },
            .seq_head => |rd| {
                if (rd.source != .current) return false;
                return self.push(.{ .head = rd.layout });
            },
            .int_add, .int_sub => return self.step_int(op == .int_add),
            else => return false,
        }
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
            .delta => |d| {
                if (!dyn_ok or !std.meta.eql(d.field, f)) return false;
                const yes: ir.UpdateValue = .{ .delta = .{ .source = d.field, .step = d.step } };
                return self.add_update(fm, .{ .field = .{ .field = f, .yes = yes } });
            },
            .field => |src| {
                if (!dyn_ok or src.width != f.width) return false;
                if (!std.meta.eql(src.int_base, f.int_base)) return false;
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
    var kept: usize = 0;
    for (self.actions.items) |act| {
        if (try fold_action(self, act, invs)) continue;
        self.actions.items[kept] = act;
        kept += 1;
    }
    self.actions.shrinkRetainingCapacity(kept);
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
    const ops = self.ops.items[act.ops.start..][act.entry..act.ops.len];
    var fold: RuleFold = .{ .comp = self, .write_keep = self.state_mask };
    for (ops, 0..) |op, i| {
        if (op == .emit_state and i + 1 != ops.len) return false;
        if (!fold.step(op)) return false;
    }
    if (!fold.emitted) return false;
    try emit_folded(self, act, &fold, invs);
    return true;
}

fn emit_folded(
    self: *ExtCompiler,
    act: gpu_ir.GpuAction,
    fold: *const RuleFold,
    invs: []const gpu_ir.GpuInvariant,
) Err!void {
    assert(fold.emitted);
    assert(fold.update_len <= rule_fold_max);
    const gpa = self.ctx.gpa;
    var rule: gpu_ir.GpuBitRule = .{
        .guard_mask = if (act.has_guard_mask) act.guard_mask else gpu_ir.word_zero,
        .guard_val = if (act.has_guard_mask) act.guard_val else gpu_ir.word_zero,
        .write_keep = fold.write_keep,
        .write_set = fold.write_set,
        .check_inv_mask = act.inv_mask,
        .action_id = act.action_id,
    };
    if (vars_trusted(self.vars)) {
        rule.check_inv_mask = prune_proven_invs(self, rule, fold.dynamic, invs);
    }
    if (fold.update_len == 0 and act.compact_len == 0) {
        try self.bit_rules.append(gpa, rule);
        return;
    }
    const start: u32 = @intCast(self.rule_updates.items.len);
    try self.rule_updates.appendSlice(gpa, fold.updates[0..fold.update_len]);
    try self.delta_rules.append(gpa, .{
        .rule = rule,
        .compact_start = act.compact_start,
        .compact_len = act.compact_len,
        .update_start = start,
        .update_len = fold.update_len,
    });
}

/// Clears invariant bits proven true by the rule's static post-state bits alone.
fn prune_proven_invs(
    self: *const ExtCompiler,
    rule: gpu_ir.GpuBitRule,
    dynamic: WordVal,
    invs: []const gpu_ir.GpuInvariant,
) u64 {
    assert(invs.len <= 64);
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    const wk = self.word_kind;
    const static_bits = gpu_ir.word_and(wk, self.state_mask, gpu_ir.word_not(wk, dynamic));
    const kept = gpu_ir.word_and(wk, rule.write_keep, gpu_ir.word_not(wk, rule.write_set));
    const preserved = gpu_ir.word_and(wk, kept, static_bits);
    const from_guard = gpu_ir.word_and(wk, rule.guard_mask, preserved);
    const written = gpu_ir.word_or(wk, gpu_ir.word_not(wk, rule.write_keep), rule.write_set);
    const from_write = gpu_ir.word_and(wk, written, static_bits);
    const post_mask = gpu_ir.word_or(wk, from_guard, from_write);
    const post_val = gpu_ir.word_or(
        wk,
        gpu_ir.word_and(wk, rule.guard_val, from_guard),
        gpu_ir.word_and(wk, rule.write_set, from_write),
    );
    var mask = rule.check_inv_mask;
    var bits = mask;
    while (bits != 0) {
        const i: usize = @ctz(bits);
        bits &= bits - 1;
        if (i >= invs.len or invs[i].may_error) continue;
        const fast = invs[i].fast orelse continue;
        if (!fast_proven_by_post(
            wk,
            fast,
            post_mask,
            post_val,
            self.pattern_masks.items,
            self.pattern_values.items,
        )) continue;
        mask &= ~(@as(u64, 1) << @intCast(i));
    }
    return mask;
}
