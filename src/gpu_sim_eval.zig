//! Predicate, invariant, view, and symmetry evaluation for the GPU simulator.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const vm_mod = @import("gpu_sim_vm.zig");

const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;
const GpuFastPred = gpu_ir.GpuFastPred;
const GpuPredTest = gpu_ir.GpuPredTest;
const GpuVm = vm_mod.GpuVm;
const Transition = vm_mod.Transition;
const reject_emit = vm_mod.reject_emit;

const EvalErr = ir.Bail;

const as_bool = ir.as_bool;
const int_compare = ir.int_compare;
const slice_pool = ir.pool_slice;

fn eval_pred_test(kind: WordKind, pt: GpuPredTest, state: WordVal) bool {
    assert(!gpu_ir.word_eql(kind, state, gpu_ir.word_empty(kind)));
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    return switch (pt) {
        .mask => |m| gpu_ir.word_eql(kind, gpu_ir.word_and(kind, state, m.mask), m.value) !=
            m.negate,
        .limit => |lim| blk: {
            const raw = gpu_ir.word_get_field(kind, state, lim.field.offset, lim.field.width);
            break :blk (raw < lim.cutoff) == lim.lower;
        },
        .relation => |rel| blk: {
            const ra = gpu_ir.word_get_field(kind, state, rel.lhs.offset, rel.lhs.width);
            const rb = gpu_ir.word_get_field(kind, state, rel.rhs.offset, rel.rhs.width);
            if (rel.lhs.int_base) |ba| {
                const lhs = @as(i64, @intCast(ra)) + ba;
                const rhs = @as(i64, @intCast(rb)) + rel.rhs.int_base.?;
                break :blk int_compare(rel.cmp, lhs, rhs);
            }
            break :blk int_compare(rel.cmp, ra, rb);
        },
        .membership => |mem| blk: {
            const raw = gpu_ir.word_get_field(kind, state, mem.field.offset, mem.field.width);
            const hit = (mem.codes & (@as(u64, 1) << @as(u6, @intCast(raw)))) != 0;
            break :blk hit != mem.negate;
        },
    };
}

pub fn eval_fast_pred(prog: *const GpuProgram, fp: GpuFastPred, state: WordVal) EvalErr!bool {
    const kind = prog.word_kind;
    assert(!gpu_ir.word_eql(kind, state, gpu_ir.word_empty(kind)));
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    return switch (fp) {
        .constant => |c| c,
        .test_ => |t| eval_pred_test(kind, t, state),
        .program => |r| blk: {
            var stack: u64 = 0;
            for (prog.pred_ops[r.start..][0..r.len]) |op| {
                switch (op) {
                    .test_ => |t| {
                        const bit: u64 = @intFromBool(eval_pred_test(kind, t, state));
                        stack = (stack << 1) | bit;
                    },
                    .constant => |c| stack = (stack << 1) | @intFromBool(c),
                    .not => stack ^= 1,
                    .and_ => stack = (stack >> 1) & (stack | ~@as(u64, 1)),
                    .or_ => stack = (stack >> 1) | (stack & 1),
                    .implies => stack = ((stack >> 1) ^ 1) | (stack & 1),
                }
            }
            break :blk stack != 0;
        },
        .reject_patterns => |r| blk: {
            const masks = prog.pattern_masks[r.start..][0..r.len];
            const vals = prog.pattern_values[r.start..][0..r.len];
            for (masks, vals) |m, v| {
                if (gpu_ir.word_eql(kind, gpu_ir.word_and(kind, state, m), v)) break :blk false;
            }
            break :blk true;
        },
        .reject_table => |tbl| blk: {
            const raw = gpu_ir.word_get_field(kind, state, tbl.offset, tbl.width);
            const bit = @as(u64, 1) << @as(u6, @truncate(raw));
            const words = prog.reject_bits[tbl.rejects.start..][0..tbl.rejects.len];
            break :blk (words[@intCast(raw / 64)] & bit) == 0;
        },
    };
}

pub fn compact_guards_match(prog: *const GpuProgram, start: u32, len: u16, state: WordVal) bool {
    const kind = prog.word_kind;
    assert(@as(usize, start) + len <= prog.compact_guards.len);
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    for (prog.compact_guards[start..][0..len]) |cg| {
        const a = gpu_ir.word_get_field(kind, state, cg.off_a, cg.width_a);
        const ok = switch (cg.kind) {
            .membership => a < 64 and ((cg.imm >> @as(u6, @intCast(a))) & 1) != 0,
            .limit_lt => a < cg.imm,
            .limit_ge => a >= cg.imm,
            .rel_eq => a == gpu_ir.word_get_field(kind, state, cg.off_b, cg.width_b),
            .rel_ne => a != gpu_ir.word_get_field(kind, state, cg.off_b, cg.width_b),
            .rel_lt => a < gpu_ir.word_get_field(kind, state, cg.off_b, cg.width_b),
            .rel_le => a <= gpu_ir.word_get_field(kind, state, cg.off_b, cg.width_b),
        };
        if (!ok) return false;
    }
    return true;
}

fn eval_expr_value(prog: *const GpuProgram, state: WordVal, range: ir.Range) EvalErr!u64 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(!gpu_ir.word_eql(prog.word_kind, state, gpu_ir.word_empty(prog.word_kind)));
    var vm: GpuVm = .{
        .prog = prog,
        .tape = try slice_pool(GpuOp, prog.ops, range),
        .current = state,
    };
    try vm.run({}, reject_emit);
    if (vm.stack.len != 1) return error.Bail;
    return vm.stack.pop();
}

pub fn eval_predicate(prog: *const GpuProgram, state: WordVal, range: ir.Range) EvalErr!bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(range.len > 0);
    const raw = try eval_expr_value(prog, state, range);
    return as_bool(raw);
}

pub fn eval_action_predicate(
    prog: *const GpuProgram,
    cur: WordVal,
    nxt: WordVal,
    range: ir.Range,
) EvalErr!bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(!gpu_ir.word_eql(prog.word_kind, cur, gpu_ir.word_empty(prog.word_kind)));
    var vm: GpuVm = .{
        .prog = prog,
        .tape = try slice_pool(GpuOp, prog.ops, range),
        .current = cur,
        .output = .{
            .state = nxt,
            .assigned = prog.state_mask,
            .logical = prog.required_assignments,
        },
    };
    try vm.run({}, reject_emit);
    if (vm.stack.len != 1) return error.Bail;
    return as_bool(try vm.stack.pop());
}

fn eval_invariant(prog: *const GpuProgram, state: WordVal, idx: u32) EvalErr!bool {
    assert(idx < prog.invariants.len);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    const inv = prog.invariants[idx];
    if (inv.fast) |fp| return eval_fast_pred(prog, fp, state);
    return eval_predicate(prog, state, inv.ops);
}

pub fn check_init_invariants(prog: *const GpuProgram, state: WordVal) EvalErr!?u32 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(!gpu_ir.word_eql(prog.word_kind, state, gpu_ir.word_empty(prog.word_kind)));
    for (0..prog.invariants.len) |i| {
        if (!try eval_invariant(prog, state, @intCast(i))) return @intCast(i);
    }
    return null;
}

pub fn check_invariants(prog: *const GpuProgram, t: Transition, is_init: bool) EvalErr!?u32 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(!gpu_ir.word_eql(prog.word_kind, t.state, gpu_ir.word_empty(prog.word_kind)));
    if (t.except_viol_inv) |idx| return idx;
    if (is_init) return check_init_invariants(prog, t.state);
    if (t.inv_mask == 0) return null;
    if (prog.trusted_domains and t.inv_mask != gpu_ir.all_invariants) {
        var m = t.inv_mask;
        while (m != 0) : (m &= m - 1) {
            const idx: u32 = @ctz(m);
            if (idx >= prog.invariants.len) return error.Bail;
            if (!try eval_invariant(prog, t.state, idx)) return idx;
        }
        if (prog.invariants.len > 64) {
            for (64..prog.invariants.len) |i| {
                if (!try eval_invariant(prog, t.state, @intCast(i))) return @intCast(i);
            }
        }
        return null;
    }
    if (prog.action_inv_indices.len > 0 and t.action_id < prog.action_inv_indices.len) {
        const r = prog.action_inv_indices[t.action_id];
        for (prog.inv_indices[r.start..][0..r.len]) |idx| {
            if (t.inv_mask != gpu_ir.all_invariants and idx < 64 and
                (t.inv_mask & (@as(u64, 1) << @intCast(idx))) == 0) continue;
            if (!try eval_invariant(prog, t.state, idx)) return idx;
        }
        return null;
    }
    assert(prog.invariants.len <= std.math.maxInt(u32));
    for (0..prog.invariants.len) |i| {
        if (!try eval_invariant(prog, t.state, @intCast(i))) return @intCast(i);
    }
    return null;
}

pub fn check_constraints(prog: *const GpuProgram, state: WordVal) EvalErr!bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    if (prog.constraints_fast) |cf| return eval_fast_pred(prog, cf, state);
    if (prog.constraints) |cr| return eval_predicate(prog, state, cr);
    assert(prog.constraints == null);
    assert(prog.constraints_fast == null);
    return true;
}

fn eval_view(prog: *const GpuProgram, state: WordVal) EvalErr!WordVal {
    const kind = prog.word_kind;
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    const v = prog.view orelse return state;
    assert(v == .mask or v.parts.len > 0);
    return switch (v) {
        .mask => |m| gpu_ir.word_and(kind, state, m),
        .parts => |parts| blk: {
            var out = gpu_ir.word_zero;
            for (parts) |part| {
                const val = try eval_expr_value(prog, state, part.ops);
                const raw = try part.field.encode(val);
                out = gpu_ir.word_set_field(kind, out, part.field.offset, part.field.width, raw);
            }
            if (gpu_ir.word_eql(kind, out, gpu_ir.word_empty(kind))) return error.Bail;
            break :blk out;
        },
    };
}

pub fn canonicalize_key(prog: *const GpuProgram, state: WordVal) EvalErr!WordVal {
    const kind = prog.word_kind;
    const viewed = try eval_view(prog, state);
    const sym = prog.symmetry orelse return viewed;
    assert(sym.perm_count > 0);
    var best = viewed;
    for (0..sym.perm_count) |p| {
        const cand = try apply_sym_perm(kind, sym, @intCast(p), viewed);
        if (gpu_ir.word_less_than(kind, cand, best)) best = cand;
    }
    assert(!gpu_ir.word_eql(kind, best, gpu_ir.word_empty(kind)));
    return best;
}

fn apply_sym_perm(
    kind: WordKind,
    sym: gpu_ir.GpuSymmetrySpec,
    perm_idx: u32,
    state: WordVal,
) EvalErr!WordVal {
    assert(perm_idx < sym.perm_count);
    var out = gpu_ir.word_and(kind, state, sym.invariant_mask);
    for (sym.ops) |op| switch (op) {
        .enum_field => |ef| {
            const raw = gpu_ir.word_get_field(kind, state, ef.field.offset, ef.field.width);
            const base = ef.table_start + perm_idx * ef.domain_len;
            const mapped = try ir.remap_sym_val(.enum_val, sym.maps, base, ef.domain_len, raw);
            out = gpu_ir.word_set_field(kind, out, ef.field.offset, ef.field.width, mapped);
        },
        .subset_field => |sf| {
            const raw = gpu_ir.word_get_field(kind, state, sf.field.offset, sf.field.width);
            const base = sf.map_start + perm_idx * sf.len;
            const mapped = try ir.remap_sym_val(.subset_val, sym.maps, base, sf.len, raw);
            out = gpu_ir.word_set_field(kind, out, sf.field.offset, sf.field.width, mapped);
        },
        .fcn_permute => |fp| {
            const stride: u32 = fp.first.width;
            const kbase = fp.key_map_start + perm_idx * fp.count;
            const ebase = fp.elem_map_start + perm_idx * fp.elem_len;
            for (0..fp.count) |k| {
                const soff = @as(u32, fp.first.offset) + @as(u32, @intCast(k)) * stride;
                const raw = gpu_ir.word_get_field(kind, state, soff, stride);
                const ek = fp.elem_kind;
                const mapped = try ir.remap_sym_val(ek, sym.maps, ebase, fp.elem_len, raw);
                const dk = sym.maps[kbase + k];
                if (dk >= fp.count) return error.Bail;
                const doff = @as(u32, fp.first.offset) + @as(u32, dk) * stride;
                out = gpu_ir.word_set_field(kind, out, doff, stride, mapped);
            }
        },
        .seq_remap => |sr| {
            const len = gpu_ir.word_get_field(kind, state, sr.seq.len.offset, sr.seq.len.width);
            out = gpu_ir.word_set_field(kind, out, sr.seq.len.offset, sr.seq.len.width, len);
            const ebase = sr.elem_map_start + perm_idx * sr.elem_len;
            const stride: u32 = if (sr.seq.stride == 0) sr.seq.first.width else sr.seq.stride;
            for (0..sr.seq.capacity) |i| {
                const off = @as(u32, sr.seq.first.offset) + @as(u32, @intCast(i)) * stride;
                const raw = gpu_ir.word_get_field(kind, state, off, sr.seq.first.width);
                const m = if (i < len)
                    try ir.remap_sym_val(sr.elem_kind, sym.maps, ebase, sr.elem_len, raw)
                else
                    raw;
                out = gpu_ir.word_set_field(kind, out, off, sr.seq.first.width, m);
            }
        },
    };
    assert(!gpu_ir.word_eql(kind, out, gpu_ir.word_empty(kind)));
    return out;
}
