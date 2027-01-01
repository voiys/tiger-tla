//! 3-valued Kleene `GpuFastPred` static proof and domain-aware `tape_may_error` analysis.
//!
//! Used by `gpu_lower_rules_fold.zig` (to prune `inv_mask` on `GpuBitRule`, `GpuDeltaRule`, and
//! `GpuAction`), `gpu_jit_lower_rules.zig` (to prove `skip_cons = true` on `BitRule`/`DeltaRule`),
//! and `gpu_jit_inv_plan.zig` (to certify split invariant conjuncts error-free).
//! Zero `ast.zig` import, zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const rt_fields = @import("gpu_jit_rt_fields.zig");

const GpuOp = gpu_ir.GpuOp;
const GpuProgram = gpu_ir.GpuProgram;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;

pub const Tri = enum(u2) { false_, true_, unknown };

pub inline fn tri_not(a: Tri) Tri {
    assert(@backingInt(a) <= 2);
    assert(@sizeOf(Tri) == 1);
    return switch (a) {
        .false_ => .true_,
        .true_ => .false_,
        .unknown => .unknown,
    };
}

pub inline fn tri_and(a: Tri, b: Tri) Tri {
    assert(@backingInt(a) <= 2);
    assert(@backingInt(b) <= 2);
    if (a == .false_ or b == .false_) return .false_;
    if (a == .true_ and b == .true_) return .true_;
    return .unknown;
}

pub inline fn tri_or(a: Tri, b: Tri) Tri {
    assert(@backingInt(a) <= 2);
    assert(@backingInt(b) <= 2);
    if (a == .true_ or b == .true_) return .true_;
    if (a == .false_ and b == .false_) return .false_;
    return .unknown;
}

pub inline fn tri_implies(a: Tri, b: Tri) Tri {
    assert(@backingInt(a) <= 2);
    assert(@backingInt(b) <= 2);
    return tri_or(tri_not(a), b);
}

fn field_bounds_ok(f: ir.Field, total_bits: u32, trusted: bool) bool {
    assert(total_bits <= 512);
    if (f.width == 0 or f.width > 64) return false;
    if (@as(u32, f.offset) + f.width > total_bits) return false;
    const full = ir.mask64(f.width);
    if (!trusted and f.max_code < full) return false;
    if (f.int_base) |base| {
        const lim = @min(f.max_code, full);
        if (lim > std.math.maxInt(u32)) return false;
        const hi: i64 = @as(i64, base) + @as(i64, @intCast(lim));
        if (hi > std.math.maxInt(i32)) return false;
    }
    return true;
}

pub fn pred_test_may_error(pt: gpu_ir.GpuPredTest, trusted: bool, total_bits: u32) bool {
    assert(total_bits <= 512);
    assert(@backingInt(pt) <= 3);
    return switch (pt) {
        .mask => false,
        .limit => |lim| !field_bounds_ok(lim.field, total_bits, trusted),
        .relation => |rel| blk: {
            if ((rel.lhs.int_base == null) != (rel.rhs.int_base == null)) break :blk true;
            break :blk !field_bounds_ok(rel.lhs, total_bits, trusted) or
                !field_bounds_ok(rel.rhs, total_bits, trusted);
        },
        .membership => |mem| blk: {
            if (!field_bounds_ok(mem.field, total_bits, trusted)) break :blk true;
            const hi = @min(mem.field.max_code, ir.mask64(mem.field.width));
            break :blk hi >= 64;
        },
    };
}

pub fn add_field_bits(mask: *WordVal, f: ir.Field) bool {
    assert(mask.len == 8);
    if (f.width == 0) return true;
    if (f.width > 64 or @as(u32, f.offset) + f.width > 512) return false;
    rt_fields.set_mask_bits(mask, f.offset, f.width);
    assert(f.width <= 64);
    return true;
}

pub fn pred_test_read_mask(pt: gpu_ir.GpuPredTest) ?WordVal {
    assert(@backingInt(pt) <= 3);
    var m: WordVal = gpu_ir.word_zero;
    const ok = switch (pt) {
        .mask => |mt| blk: {
            m = mt.mask;
            break :blk true;
        },
        .limit => |lim| add_field_bits(&m, lim.field),
        .relation => |rel| add_field_bits(&m, rel.lhs) and add_field_bits(&m, rel.rhs),
        .membership => |mem| add_field_bits(&m, mem.field),
    };
    assert(ok or pt != .mask);
    return if (ok) m else null;
}

const FieldInterval = struct { lo: u64, hi: u64, exact: bool };

fn field_post_interval(
    wk: WordKind,
    f: ir.Field,
    post_mask: WordVal,
    post_val: WordVal,
    trusted: bool,
) FieldInterval {
    assert(f.width > 0);
    assert(f.width <= 64);
    const full = ir.mask64(f.width);
    const fm = gpu_ir.word_get_field(wk, post_mask, f.offset, f.width);
    const fv = gpu_ir.word_get_field(wk, post_val, f.offset, f.width);
    const lo = fv;
    const hi_raw = fv | (~fm & full);
    const hi = if (trusted) @min(hi_raw, f.max_code) else hi_raw;
    return .{ .lo = lo, .hi = @max(lo, hi), .exact = fm == full };
}

fn eval_relation_intervals(cmp: ir.IntCmp, al: i128, ah: i128, bl: i128, bh: i128) Tri {
    assert(al <= ah);
    assert(bl <= bh);
    return switch (cmp) {
        .eq => if (al == ah and bl == bh and al == bl)
            .true_
        else if (ah < bl or bh < al)
            .false_
        else
            .unknown,
        .ne => if (ah < bl or bh < al)
            .true_
        else if (al == ah and bl == bh and al == bl)
            .false_
        else
            .unknown,
        .lt => if (ah < bl) .true_ else if (al >= bh) .false_ else .unknown,
        .le => if (ah <= bl) .true_ else if (al > bh) .false_ else .unknown,
        .gt => if (al > bh) .true_ else if (ah <= bl) .false_ else .unknown,
        .ge => if (al >= bh) .true_ else if (ah < bl) .false_ else .unknown,
    };
}

pub fn eval_pred_test(
    wk: WordKind,
    pt: gpu_ir.GpuPredTest,
    post_mask: WordVal,
    post_val: WordVal,
    trusted: bool,
) Tri {
    assert(gpu_ir.word_eql(wk, gpu_ir.word_and(wk, post_mask, post_val), post_val));
    assert(@backingInt(pt) <= 3);
    switch (pt) {
        .mask => |m| {
            const common = gpu_ir.word_and(wk, post_mask, m.mask);
            const lhs = gpu_ir.word_and(wk, post_val, common);
            const rhs = gpu_ir.word_and(wk, m.value, common);
            if (!gpu_ir.word_eql(wk, lhs, rhs)) return if (m.negate) .true_ else .false_;
            if (gpu_ir.word_eql(wk, common, m.mask)) return if (m.negate) .false_ else .true_;
            return .unknown;
        },
        .limit => |lim| {
            if (lim.field.width == 0 or lim.field.width > 64) return .unknown;
            const iv = field_post_interval(wk, lim.field, post_mask, post_val, trusted);
            if (lim.lower) {
                if (iv.hi < lim.cutoff) return .true_;
                if (iv.lo >= lim.cutoff) return .false_;
            } else {
                if (iv.lo >= lim.cutoff) return .true_;
                if (iv.hi < lim.cutoff) return .false_;
            }
            return .unknown;
        },
        .relation => |rel| {
            if (rel.lhs.width == 0 or rel.rhs.width == 0) return .unknown;
            if ((rel.lhs.int_base == null) != (rel.rhs.int_base == null)) return .unknown;
            const li = field_post_interval(wk, rel.lhs, post_mask, post_val, trusted);
            const ri = field_post_interval(wk, rel.rhs, post_mask, post_val, trusted);
            const lb: i128 = if (rel.lhs.int_base) |b| b else 0;
            const rb: i128 = if (rel.rhs.int_base) |b| b else 0;
            return eval_relation_intervals(
                rel.cmp,
                lb + @as(i128, li.lo),
                lb + @as(i128, li.hi),
                rb + @as(i128, ri.lo),
                rb + @as(i128, ri.hi),
            );
        },
        .membership => |mem| {
            if (mem.field.width == 0 or mem.field.width > 64) return .unknown;
            const iv = field_post_interval(wk, mem.field, post_mask, post_val, trusted);
            if (!iv.exact or iv.lo >= 64) return .unknown;
            const in_set = ((mem.codes >> @intCast(iv.lo)) & 1) != 0;
            return if (in_set != mem.negate) .true_ else .false_;
        },
    }
}

pub const RpnSlice = struct { lo: usize, hi: usize };

/// Splits a top-level RPN `.program` at outermost `.and_` operators (iterative, zero recursion).
pub fn split_rpn_conjuncts(
    ops: []const gpu_ir.GpuPredOp,
    out: *[64]RpnSlice,
) usize {
    assert(ops.len > 0);
    assert(out.len == 64);
    var work: [64]RpnSlice = undefined;
    var wsp: usize = 1;
    work[0] = .{ .lo = 0, .hi = ops.len };
    var count: usize = 0;
    while (wsp > 0) {
        wsp -= 1;
        const cur = work[wsp];
        if (cur.hi > cur.lo + 2 and ops[cur.hi - 1] == .and_ and count + wsp + 2 <= 64) {
            if (find_rpn_rhs_start(ops, cur.lo, cur.hi - 1)) |mid| {
                work[wsp] = .{ .lo = mid, .hi = cur.hi - 1 };
                work[wsp + 1] = .{ .lo = cur.lo, .hi = mid };
                wsp += 2;
                continue;
            }
        }
        out[count] = cur;
        count += 1;
    }
    assert(count >= 1);
    return count;
}

fn find_rpn_rhs_start(ops: []const gpu_ir.GpuPredOp, lo: usize, end: usize) ?usize {
    assert(lo < end);
    assert(end <= ops.len);
    var need: i32 = 1;
    var pos: usize = end;
    while (pos > lo) {
        pos -= 1;
        switch (ops[pos]) {
            .test_, .constant => need -= 1,
            .not => {},
            .and_, .or_, .implies => need += 1,
        }
        if (need == 0) return if (pos > lo) pos else null;
    }
    return null;
}

fn eval_rpn_slice(
    wk: WordKind,
    ops: []const gpu_ir.GpuPredOp,
    post_mask: WordVal,
    post_val: WordVal,
    trusted: bool,
) Tri {
    assert(ops.len > 0);
    var stk: [64]Tri = undefined;
    var sp: usize = 0;
    for (ops) |op| {
        switch (op) {
            .test_ => |pt| {
                if (sp >= stk.len) return .unknown;
                stk[sp] = eval_pred_test(wk, pt, post_mask, post_val, trusted);
                sp += 1;
            },
            .constant => |c| {
                if (sp >= stk.len) return .unknown;
                stk[sp] = if (c) .true_ else .false_;
                sp += 1;
            },
            .not => {
                if (sp < 1) return .unknown;
                stk[sp - 1] = tri_not(stk[sp - 1]);
            },
            .and_, .or_, .implies => {
                if (sp < 2) return .unknown;
                const b = stk[sp - 1];
                const a = stk[sp - 2];
                sp -= 1;
                stk[sp - 1] = switch (op) {
                    .and_ => tri_and(a, b),
                    .or_ => tri_or(a, b),
                    .implies => tri_implies(a, b),
                    else => unreachable,
                };
            },
        }
    }
    return if (sp == 1) stk[0] else .unknown;
}

fn rpn_slice_meta(
    wk: WordKind,
    ops: []const gpu_ir.GpuPredOp,
    trusted: bool,
    total_bits: u32,
) struct { read_mask: ?WordVal, may_error: bool } {
    assert(ops.len > 0);
    assert(total_bits <= 512);
    var rm = gpu_ir.word_zero;
    var has_rm = true;
    var may_err = false;
    for (ops) |op| {
        if (op != .test_) continue;
        if (pred_test_may_error(op.test_, trusted, total_bits)) may_err = true;
        if (pred_test_read_mask(op.test_)) |tm| {
            rm = gpu_ir.word_or(wk, rm, tm);
        } else {
            has_rm = false;
        }
    }
    return .{ .read_mask = if (has_rm) rm else null, .may_error = may_err };
}

fn word_disjoint(wk: WordKind, a: WordVal, b: WordVal) bool {
    assert(@backingInt(wk) <= @backingInt(WordKind.w512));
    assert(gpu_ir.kind_lanes(wk) <= 8);
    return gpu_ir.word_eql(wk, gpu_ir.word_and(wk, a, b), gpu_ir.word_zero);
}

/// Returns `true` when `fast` is mathematically guaranteed `TRUE` on the post-state.
/// When `write_mask` is non-null, assumes `fast` ALREADY held on `cur` (frame preservation
/// applies ONLY to top-level conjuncts that cannot error and are disjoint from `write_mask`).
pub fn fast_proven_by_post_frame(
    wk: WordKind,
    total_bits: u32,
    trusted: bool,
    fast: gpu_ir.GpuFastPred,
    post_mask: WordVal,
    post_val: WordVal,
    write_mask: ?WordVal,
    pred_ops: []const gpu_ir.GpuPredOp,
    pat_masks: []const WordVal,
    pat_vals: []const WordVal,
) bool {
    assert(gpu_ir.word_eql(wk, gpu_ir.word_and(wk, post_mask, post_val), post_val));
    assert(pat_masks.len == pat_vals.len);
    switch (fast) {
        .constant => |c| return c,
        .test_ => |pt| {
            if (pred_test_may_error(pt, trusted, total_bits)) return false;
            if (write_mask) |wm| {
                if (pred_test_read_mask(pt)) |rm| {
                    if (word_disjoint(wk, rm, wm)) return true;
                }
            }
            return eval_pred_test(wk, pt, post_mask, post_val, trusted) == .true_;
        },
        .reject_patterns => |rg| {
            const masks = pat_masks[rg.start..][0..rg.len];
            const vals = pat_vals[rg.start..][0..rg.len];
            const empty_w = gpu_ir.word_empty(wk);
            for (masks, vals) |pm, pv| {
                if (gpu_ir.word_eql(wk, pm, empty_w)) continue;
                if (write_mask) |wm| {
                    if (word_disjoint(wk, pm, wm)) continue;
                }
                const common = gpu_ir.word_and(wk, post_mask, pm);
                const lhs = gpu_ir.word_and(wk, post_val, common);
                const rhs = gpu_ir.word_and(wk, pv, common);
                if (gpu_ir.word_eql(wk, lhs, rhs)) return false;
            }
            return true;
        },
        .program => |rg| {
            if (rg.len == 0 or rg.start > pred_ops.len or rg.len > pred_ops.len - rg.start) {
                return false;
            }
            const slice = pred_ops[rg.start..][0..rg.len];
            var parts: [64]RpnSlice = undefined;
            const n = split_rpn_conjuncts(slice, &parts);
            for (parts[0..n]) |p| {
                const sub = slice[p.lo..p.hi];
                const meta = rpn_slice_meta(wk, sub, trusted, total_bits);
                if (meta.may_error) return false;
                if (write_mask) |wm| {
                    if (meta.read_mask) |rm| {
                        if (word_disjoint(wk, rm, wm)) continue;
                    }
                }
                if (eval_rpn_slice(wk, sub, post_mask, post_val, trusted) != .true_) return false;
            }
            return true;
        },
        .reject_table => return false,
    }
}

// ========================================================================= Rule Post-State & Cons

pub const RulePost = struct {
    post_mask: WordVal,
    post_val: WordVal,
    write_mask: WordVal,
};

pub fn compute_rule_post(
    wk: WordKind,
    state_mask: WordVal,
    rule: gpu_ir.GpuBitRule,
    dynamic: WordVal,
) RulePost {
    assert(@backingInt(wk) <= @backingInt(WordKind.w512));
    assert(gpu_ir.kind_lanes(wk) <= 8);
    const static_bits = gpu_ir.word_and(wk, state_mask, gpu_ir.word_not(wk, dynamic));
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
    const write_mask = gpu_ir.word_or(wk, gpu_ir.word_and(wk, written, state_mask), dynamic);
    return .{ .post_mask = post_mask, .post_val = post_val, .write_mask = write_mask };
}

pub fn delta_dynamic_mask(prog: *const GpuProgram, dr: gpu_ir.GpuDeltaRule) WordVal {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(dr.update_start <= prog.rule_updates.len);
    const wk = prog.word_kind;
    var dyn = gpu_ir.word_zero;
    if (dr.update_len > prog.rule_updates.len - dr.update_start) return prog.state_mask;
    for (prog.rule_updates[dr.update_start..][0..dr.update_len]) |u| {
        switch (u) {
            .field => |fu| {
                if (!add_field_bits(&dyn, fu.field)) return prog.state_mask;
            },
            .conditional => |cw| dyn = gpu_ir.word_or(wk, dyn, cw.mask),
            .sequence => |su| {
                if (su.write.to >= prog.sequences.len) return prog.state_mask;
                const sq = prog.sequences[su.write.to];
                if (!add_field_bits(&dyn, sq.len)) return prog.state_mask;
                const stride: u32 = if (sq.stride == 0) sq.first.width else sq.stride;
                for (0..sq.capacity) |i| {
                    var ef = sq.first;
                    ef.offset = std.math.cast(
                        u16,
                        @as(u64, sq.first.offset) + @as(u64, @intCast(i)) * stride,
                    ) orelse return prog.state_mask;
                    if (!add_field_bits(&dyn, ef)) return prog.state_mask;
                }
            },
        }
    }
    return dyn;
}

/// True when `rule` (with optional `dynamic` write mask) can soundly call `jit_emit_cand_fast_L`.
pub fn rule_can_skip_cons(
    gpa: std.mem.Allocator,
    prog: *const GpuProgram,
    rule: gpu_ir.GpuBitRule,
    dynamic: WordVal,
    cons_mask: ?WordVal,
) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    if (prog.implied_actions.len > 0) return false;
    if (!prog.trusted_domains and prog.state_domain != null) return false;
    if (prog.constraints == null and prog.constraints_fast == null) return true;
    const wk = prog.word_kind;
    const post = compute_rule_post(wk, prog.state_mask, rule, dynamic);
    if (prog.constraints_fast) |cf| {
        return fast_proven_by_post_frame(
            wk,
            prog.total_bits,
            prog.trusted_domains,
            cf,
            post.post_mask,
            post.post_val,
            post.write_mask,
            prog.pred_ops,
            prog.pattern_masks,
            prog.pattern_values,
        );
    }
    if (prog.constraints) |rg| {
        const cm = cons_mask orelse return false;
        if (!word_disjoint(wk, cm, post.write_mask)) return false;
        if (rg.start > prog.ops.len or rg.len > prog.ops.len - rg.start) return false;
        return !tape_may_error_bounds(
            gpa,
            prog.ops[rg.start..][0..rg.len],
            prog.functions,
            prog.values,
            prog.total_bits,
            prog.trusted_domains,
        );
    }
    return false;
}

pub fn any_bit_rule_skips_cons(
    gpa: std.mem.Allocator,
    prog: *const GpuProgram,
    cons_mask: ?WordVal,
) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    if (prog.constraints == null and prog.constraints_fast == null) return false;
    if (prog.implied_actions.len > 0) return false;
    if (!prog.trusted_domains and prog.state_domain != null) return false;
    for (prog.bit_rules) |r| {
        if (rule_can_skip_cons(gpa, prog, r, gpu_ir.word_zero, cons_mask)) return true;
    }
    return false;
}

// ========================================================================= Domain-Aware may_error

/// Abstract stack value: booleans are represented uniformly as `lo=0, hi=1` (`known=true`).
const AbsVal = struct {
    known: bool = false,
    lo: i32 = 0,
    hi: i32 = 0,

    const unknown: AbsVal = .{};
    const bool_range: AbsVal = .{ .known = true, .lo = 0, .hi = 1 };

    fn range(lo: i32, hi: i32) AbsVal {
        assert(lo <= hi);
        assert(@sizeOf(AbsVal) <= 16);
        return .{ .known = true, .lo = lo, .hi = hi };
    }
};

const abs_max_stack: usize = 32;

const AbsState = struct {
    valid: bool = false,
    sp: u8 = 0,
    vals: [abs_max_stack]AbsVal = @splat(AbsVal.unknown),
};

fn join_abs(a: AbsVal, b: AbsVal) AbsVal {
    assert(!a.known or a.lo <= a.hi);
    assert(!b.known or b.lo <= b.hi);
    if (!a.known or !b.known) return AbsVal.unknown;
    return AbsVal.range(@min(a.lo, b.lo), @max(a.hi, b.hi));
}

fn abs_is_bool(v: AbsVal) bool {
    assert(!v.known or v.lo <= v.hi);
    assert(@sizeOf(AbsVal) <= 16);
    return v.known and v.lo >= 0 and v.hi <= 1;
}

fn abs_of_field(f: ir.Field) AbsVal {
    assert(f.width > 0);
    assert(f.width <= 64);
    const lim = @min(f.max_code, ir.mask64(f.width));
    if (f.int_base) |base| {
        if (lim > std.math.maxInt(u32)) return AbsVal.unknown;
        const hi64: i64 = @as(i64, base) + @as(i64, @intCast(lim));
        if (hi64 > std.math.maxInt(i32)) return AbsVal.unknown;
        return AbsVal.range(base, @intCast(hi64));
    }
    if (lim <= std.math.maxInt(i32)) return AbsVal.range(0, @intCast(lim));
    return AbsVal.unknown;
}

fn merge_abs_state(dst: *AbsState, src: *const AbsState) bool {
    assert(src.valid);
    assert(src.sp <= abs_max_stack);
    if (!dst.valid) {
        dst.* = src.*;
        return true;
    }
    if (dst.sp != src.sp) return false;
    for (0..dst.sp) |k| dst.vals[k] = join_abs(dst.vals[k], src.vals[k]);
    return true;
}

fn fcn_safe_elem(
    fc: ir.Function,
    idx_v: AbsVal,
    total_bits: u32,
    trusted: bool,
) ?AbsVal {
    assert(total_bits <= 512);
    if (!trusted or fc.keys != null or fc.count == 0 or !idx_v.known) return null;
    const key_hi: i64 = @as(i64, fc.key_base) + @as(i64, @intCast(fc.count)) - 1;
    if (idx_v.lo < fc.key_base or idx_v.hi > key_hi) return null;
    const stride: u32 = if (fc.stride == 0) fc.first.width else fc.stride;
    const last_off = @as(u64, fc.first.offset) + @as(u64, fc.count - 1) * stride;
    if (last_off + fc.first.width > total_bits) return null;
    if (!field_bounds_ok(fc.first, total_bits, trusted)) return null;
    return abs_of_field(fc.first);
}

fn step_arith_abs(op: GpuOp, st: *AbsState) bool {
    assert(st.valid);
    assert(st.sp <= abs_max_stack);
    if (op == .int_neg) {
        if (st.sp < 1 or !st.vals[st.sp - 1].known) return false;
        const a = st.vals[st.sp - 1];
        const lo: i128 = -@as(i128, a.hi);
        const hi: i128 = -@as(i128, a.lo);
        if (lo < std.math.minInt(i32) or hi > std.math.maxInt(i32)) return false;
        st.vals[st.sp - 1] = AbsVal.range(@intCast(lo), @intCast(hi));
        return true;
    }
    if (st.sp < 2 or !st.vals[st.sp - 1].known or !st.vals[st.sp - 2].known) return false;
    const b = st.vals[st.sp - 1];
    const a = st.vals[st.sp - 2];
    const lo: i128, const hi: i128 = switch (op) {
        .int_add => .{ @as(i128, a.lo) + b.lo, @as(i128, a.hi) + b.hi },
        .int_sub => .{ @as(i128, a.lo) - b.hi, @as(i128, a.hi) - b.lo },
        .int_mul => blk: {
            const p0 = @as(i128, a.lo) * b.lo;
            const p1 = @as(i128, a.lo) * b.hi;
            const p2 = @as(i128, a.hi) * b.lo;
            const p3 = @as(i128, a.hi) * b.hi;
            break :blk .{ @min(@min(p0, p1), @min(p2, p3)), @max(@max(p0, p1), @max(p2, p3)) };
        },
        else => unreachable,
    };
    if (lo < std.math.minInt(i32) or hi > std.math.maxInt(i32)) return false;
    st.sp -= 1;
    st.vals[st.sp - 1] = AbsVal.range(@intCast(lo), @intCast(hi));
    return true;
}

fn step_set_or_slice(op: GpuOp, st: *AbsState, values: []const u64) bool {
    assert(st.valid);
    assert(st.sp <= abs_max_stack);
    switch (op) {
        .int_in_range, .int_in_bit_mask => {
            if (st.sp < 1 or !st.vals[st.sp - 1].known) return false;
            st.vals[st.sp - 1] = AbsVal.bool_range;
        },
        .int_in_slice => |rg| {
            if (st.sp < 1 or !st.vals[st.sp - 1].known) return false;
            if (rg.start > values.len or rg.len > values.len - rg.start) return false;
            for (values[rg.start..][0..rg.len]) |c| {
                _ = ir.as_int(c) catch |err| switch (err) {
                    error.Bail => return false,
                };
            }
            st.vals[st.sp - 1] = AbsVal.bool_range;
        },
        .set_union, .set_inter, .set_diff => {
            if (st.sp < 2) return false;
            const b = st.vals[st.sp - 1];
            const a = st.vals[st.sp - 2];
            st.sp -= 1;
            if (a.known and b.known and a.lo >= 0 and b.lo >= 0) {
                const hi: i32 = switch (op) {
                    .set_inter => @min(a.hi, b.hi),
                    .set_diff => a.hi,
                    .set_union => blk: {
                        const m: u32 = @intCast(@max(a.hi, b.hi));
                        const p2: u32 = std.math.ceilPowerOfTwo(u32, m +| 1) catch 0;
                        break :blk if (p2 > 0 and p2 - 1 <= std.math.maxInt(i32))
                            @intCast(p2 - 1)
                        else
                            -1;
                    },
                    else => unreachable,
                };
                st.vals[st.sp - 1] = if (hi >= 0) AbsVal.range(0, hi) else AbsVal.unknown;
            } else {
                st.vals[st.sp - 1] = AbsVal.unknown;
            }
        },
        .set_subseteq => {
            if (st.sp < 2) return false;
            st.sp -= 1;
            st.vals[st.sp - 1] = AbsVal.bool_range;
        },
        .set_card => {
            if (st.sp < 1) return false;
            st.vals[st.sp - 1] = AbsVal.range(0, 64);
        },
        .set_bit_test => |dom| {
            if (st.sp < 2 or !st.vals[st.sp - 1].known) return false;
            if (dom.lo > dom.hi or @as(i64, dom.hi) - dom.lo >= 64) return false;
            st.sp -= 1;
            st.vals[st.sp - 1] = AbsVal.bool_range;
        },
        else => return false,
    }
    return true;
}

fn step_stack_read_op(op: GpuOp, st: *AbsState, total_bits: u32, trusted: bool) ?bool {
    assert(st.valid);
    assert(total_bits <= 512);
    switch (op) {
        .push => |c| {
            if (st.sp >= abs_max_stack) return false;
            st.vals[st.sp] = if (ir.as_int(c)) |iv| AbsVal.range(iv, iv) else |_| AbsVal.unknown;
            st.sp += 1;
        },
        .drop => {
            if (st.sp < 1) return false;
            st.sp -= 1;
        },
        .dup => {
            if (st.sp < 1 or st.sp >= abs_max_stack) return false;
            st.vals[st.sp] = st.vals[st.sp - 1];
            st.sp += 1;
        },
        .read_bit => |b| {
            if (b >= total_bits or st.sp >= abs_max_stack) return false;
            st.vals[st.sp] = AbsVal.bool_range;
            st.sp += 1;
        },
        .read_field => |rd| {
            if (rd.source != .current or st.sp >= abs_max_stack) return false;
            if (!field_bounds_ok(rd.field, total_bits, trusted)) return false;
            st.vals[st.sp] = abs_of_field(rd.field);
            st.sp += 1;
        },
        .pop_count => {
            if (st.sp >= abs_max_stack) return false;
            st.vals[st.sp] = AbsVal.range(0, @intCast(total_bits));
            st.sp += 1;
        },
        .test_mask_any, .test_mask_all, .test_mask_none => {
            if (st.sp >= abs_max_stack) return false;
            st.vals[st.sp] = AbsVal.bool_range;
            st.sp += 1;
        },
        else => return null,
    }
    return true;
}

fn step_pure_op(
    op: GpuOp,
    st: *AbsState,
    functions: []const ir.Function,
    values: []const u64,
    total_bits: u32,
    trusted: bool,
) bool {
    assert(st.valid);
    assert(total_bits <= 512);
    if (step_stack_read_op(op, st, total_bits, trusted)) |ok| return ok;
    switch (op) {
        .eq => {
            if (st.sp < 2) return false;
            st.sp -= 1;
            st.vals[st.sp - 1] = AbsVal.bool_range;
        },
        .bool_not => {
            if (st.sp < 1 or !abs_is_bool(st.vals[st.sp - 1])) return false;
            st.vals[st.sp - 1] = AbsVal.bool_range;
        },
        .int_cmp => {
            if (st.sp < 2 or !st.vals[st.sp - 1].known or !st.vals[st.sp - 2].known) return false;
            st.sp -= 1;
            st.vals[st.sp - 1] = AbsVal.bool_range;
        },
        .int_add, .int_sub, .int_mul, .int_neg => return step_arith_abs(op, st),
        .fcn_index => |fr| {
            if (fr.source != .current or fr.layout >= functions.len or st.sp < 1) return false;
            const elem = fcn_safe_elem(
                functions[fr.layout],
                st.vals[st.sp - 1],
                total_bits,
                trusted,
            ) orelse return false;
            st.vals[st.sp - 1] = elem;
        },
        else => return step_set_or_slice(op, st, values),
    }
    return true;
}

/// Domain-aware abstract interpretation of predicate tape `ops`: returns `false` ONLY when
/// every reachable execution path is mathematically proven free of runtime bails/errors.
pub fn tape_may_error_bounds(
    gpa: std.mem.Allocator,
    ops: []const GpuOp,
    functions: []const ir.Function,
    values: []const u64,
    total_bits: u32,
    trusted: bool,
) bool {
    assert(total_bits <= 512);
    if (ops.len == 0 or ops.len > 4096) return true;
    const states = gpa.alloc(AbsState, ops.len + 1) catch return true;
    defer gpa.free(states);
    for (states) |*s| s.* = .{};
    states[0] = .{ .valid = true, .sp = 0 };
    for (ops, 0..) |op, i| {
        if (!states[i].valid) continue;
        var st = states[i];
        switch (op) {
            .jump => |tgt| {
                if (tgt <= i or tgt > ops.len) return true;
                if (!merge_abs_state(&states[tgt], &st)) return true;
            },
            .jump_if_false, .jump_if_true => |tgt| {
                if (tgt <= i or tgt > ops.len or st.sp < 1) return true;
                if (!abs_is_bool(st.vals[st.sp - 1])) return true;
                st.sp -= 1;
                if (!merge_abs_state(&states[tgt], &st)) return true;
                if (!merge_abs_state(&states[i + 1], &st)) return true;
            },
            else => {
                if (!step_pure_op(op, &st, functions, values, total_bits, trusted)) return true;
                if (!merge_abs_state(&states[i + 1], &st)) return true;
            },
        }
    }
    const end = states[ops.len];
    if (!end.valid or end.sp != 1 or !abs_is_bool(end.vals[0])) return true;
    return false;
}

test "gpu_lower_rules_kleene: Kleene program proof, frame preservation, and domain may_error" {
    const t = std.testing;
    // MutualExclusion-like 2-pair RPN: ~(pc0=7 /\ pc1=7) /\ ~(pc1=7 /\ pc2=7)
    const m0: gpu_ir.GpuPredTest = .{ .mask = .{
        .mask = .{ 0xf, 0, 0, 0, 0, 0, 0, 0 },
        .value = .{ 7, 0, 0, 0, 0, 0, 0, 0 },
    } };
    const m1: gpu_ir.GpuPredTest = .{ .mask = .{
        .mask = .{ 0xf0, 0, 0, 0, 0, 0, 0, 0 },
        .value = .{ 0x70, 0, 0, 0, 0, 0, 0, 0 },
    } };
    const m2: gpu_ir.GpuPredTest = .{ .mask = .{
        .mask = .{ 0xf00, 0, 0, 0, 0, 0, 0, 0 },
        .value = .{ 0x700, 0, 0, 0, 0, 0, 0, 0 },
    } };
    const pops = [_]gpu_ir.GpuPredOp{
        .{ .test_ = m0 }, .{ .test_ = m1 }, .and_, .not,
        .{ .test_ = m1 }, .{ .test_ = m2 }, .and_, .not,
        .and_,
    };
    const fp: gpu_ir.GpuFastPred = .{ .program = .{ .start = 0, .len = pops.len } };
    // Writing pc0 := 3 (!= 7): pair 0 proven by post-state, pair 1 preserved by frame!
    try t.expect(fast_proven_by_post_frame(
        .w64,
        16,
        true,
        fp,
        .{ 0xf, 0, 0, 0, 0, 0, 0, 0 },
        .{ 3, 0, 0, 0, 0, 0, 0, 0 },
        .{ 0xf, 0, 0, 0, 0, 0, 0, 0 },
        &pops,
        &.{},
        &.{},
    ));
    // Writing pc0 := 7 (== "cs"): MUST NOT be proven!
    try t.expect(!fast_proven_by_post_frame(
        .w64,
        16,
        true,
        fp,
        .{ 0xf, 0, 0, 0, 0, 0, 0, 0 },
        .{ 7, 0, 0, 0, 0, 0, 0, 0 },
        .{ 0xf, 0, 0, 0, 0, 0, 0, 0 },
        &pops,
        &.{},
        &.{},
    ));

    // Domain-aware tape_may_error: bounded max[j]+1 and in-domain fcn_index are error-free,
    // while int_div_floor and out-of-domain fcn_index MUST remain may_error=true.
    const fcns = [_]ir.Function{.{
        .first = .{ .offset = 8, .width = 2, .max_code = 3, .int_base = 0 },
        .count = 3,
        .key_base = 1,
        .stride = 2,
    }};
    const safe_ops = [_]GpuOp{
        .{ .read_field = .{ .field = .{ .offset = 0, .width = 2, .max_code = 2, .int_base = 1 } } },
        .{ .fcn_index = .{ .layout = 0 } },
        .{ .push = ir.int_value(1) },
        .int_add,
        .{ .push = ir.int_value(0) },
        .{ .int_cmp = .ge },
    };
    const gpa = t.allocator;
    try t.expect(!tape_may_error_bounds(gpa, &safe_ops, &fcns, &.{}, 20, true));
    try t.expect(tape_may_error_bounds(gpa, &safe_ops, &fcns, &.{}, 20, false));
    const oob_fcn_ops = [_]GpuOp{
        .{ .read_field = .{ .field = .{ .offset = 0, .width = 2, .max_code = 3, .int_base = 1 } } },
        .{ .fcn_index = .{ .layout = 0 } },
        .{ .push = ir.int_value(0) },
        .{ .int_cmp = .ge },
    };
    try t.expect(tape_may_error_bounds(gpa, &oob_fcn_ops, &fcns, &.{}, 20, true));
    const div_ops = [_]GpuOp{
        .{ .push = ir.int_value(1) },
        .{ .push = ir.int_value(0) },
        .int_div_floor,
        .{ .push = ir.int_value(0) },
        .{ .int_cmp = .eq },
    };
    try t.expect(tape_may_error_bounds(gpa, &div_ops, &fcns, &.{}, 20, true));
}
