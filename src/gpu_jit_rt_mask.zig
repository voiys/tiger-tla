//! Static read/write bitmask analysis for `CONSTRAINT` fast-path candidate emission.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const GpuProgram = gpu_ir.GpuProgram;
const WordVal = gpu_ir.WordVal;
const rt_fields = @import("gpu_jit_rt_fields.zig");

const set_mask_bits = rt_fields.set_mask_bits;

fn add_field_mask(mask: *WordVal, f: ir.Field) bool {
    assert(mask.len == 8);
    if (f.width == 0) return true;
    if (f.width > 64 or @as(u32, f.offset) + f.width > 512) return false;
    set_mask_bits(mask, f.offset, f.width);
    assert(f.width <= 64);
    return true;
}

fn add_pred_test_mask(mask: *WordVal, pt: gpu_ir.GpuPredTest) bool {
    assert(mask.len == 8);
    const ok = switch (pt) {
        .mask => |m| blk: {
            for (0..8) |i| mask[i] |= m.mask[i];
            break :blk true;
        },
        .limit => |lim| add_field_mask(mask, lim.field),
        .relation => |rel| add_field_mask(mask, rel.lhs) and add_field_mask(mask, rel.rhs),
        .membership => |mem| add_field_mask(mask, mem.field),
    };
    assert(ok or pt != .mask);
    return ok;
}

fn fast_pred_read_mask(prog: *const GpuProgram, fp: gpu_ir.GpuFastPred) ?WordVal {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    var mask: WordVal = gpu_ir.word_zero;
    switch (fp) {
        .constant => {},
        .test_ => |pt| if (!add_pred_test_mask(&mask, pt)) return null,
        .program => |r| {
            if (r.start > prog.pred_ops.len or r.len > prog.pred_ops.len - r.start) return null;
            for (prog.pred_ops[r.start..][0..r.len]) |po| {
                if (po == .test_ and !add_pred_test_mask(&mask, po.test_)) return null;
            }
        },
        .reject_patterns => |r| {
            if (r.start > prog.pattern_masks.len or r.len > prog.pattern_masks.len - r.start) {
                return null;
            }
            for (prog.pattern_masks[r.start..][0..r.len]) |pm| {
                for (0..8) |i| mask[i] |= pm[i];
            }
        },
        .reject_table => |rt| {
            if (rt.width > 64 or @as(u32, rt.offset) + rt.width > 512) return null;
            if (rt.width > 0) set_mask_bits(&mask, rt.offset, rt.width);
        },
    }
    return mask;
}

fn tape_cons_read_mask(prog: *const GpuProgram, r: ir.Range) ?WordVal {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    if (r.start > prog.ops.len or r.len > prog.ops.len - r.start) return null;
    assert(r.start + r.len <= prog.ops.len);
    var mask: WordVal = gpu_ir.word_zero;
    for (prog.ops[r.start..][0..r.len]) |op| switch (op) {
        .read_bit => |b| {
            if (b >= 512) return null;
            set_mask_bits(&mask, b, 1);
        },
        .read_field => |fr| if (!add_field_mask(&mask, fr.field)) return null,
        .seq_len, .seq_head, .seq_index => |sr| {
            if (sr.layout >= prog.sequences.len) return null;
            const sq = prog.sequences[sr.layout];
            if (!add_field_mask(&mask, sq.len)) return null;
            const stride: u32 = if (sq.stride == 0) sq.first.width else sq.stride;
            for (0..sq.capacity) |i| {
                const off = @as(u64, sq.first.offset) + @as(u64, @intCast(i)) * stride;
                const off16 = std.math.cast(u16, off) orelse return null;
                var ef = sq.first;
                ef.offset = off16;
                if (!add_field_mask(&mask, ef)) return null;
            }
        },
        .fcn_index => |fr| {
            if (fr.layout >= prog.functions.len) return null;
            const fc = prog.functions[fr.layout];
            const stride: u32 = if (fc.stride == 0) fc.first.width else fc.stride;
            for (0..fc.count) |i| {
                const off = @as(u64, fc.first.offset) + @as(u64, @intCast(i)) * stride;
                const off16 = std.math.cast(u16, off) orelse return null;
                var ef = fc.first;
                ef.offset = off16;
                if (!add_field_mask(&mask, ef)) return null;
            }
        },
        .pop_count, .test_mask_any, .test_mask_all, .test_mask_none => |m| {
            for (0..8) |i| mask[i] |= m[i];
        },
        .pop_rule,
        .bool_pop_grid,
        .read_next_bit,
        .except_update,
        .host_eval_scalar,
        .host_write_place,
        => return null,
        else => {},
    };
    return mask;
}

/// Computes the exact state bitmask read by `CONSTRAINT` (`constraints_fast` or `constraints`),
/// or `null` if no constraint is active or its reads cannot be statically bounded.
pub fn cons_read_mask(prog: *const GpuProgram) ?WordVal {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    if (prog.constraints_fast) |fp| return fast_pred_read_mask(prog, fp);
    if (prog.constraints) |r| return tape_cons_read_mask(prog, r);
    return null;
}

/// Returns `true` when candidate emission needs no domain, constraint, or implied-action checks.
pub fn prog_no_cons(prog: *const GpuProgram) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    return prog.constraints == null and prog.constraints_fast == null and
        prog.implied_actions.len == 0 and (prog.trusted_domains or prog.state_domain == null);
}

/// Returns `true` when `act` can soundly use `jit_emit_cand_fast_L` even though `cons_fn != null`:
/// `dom_fn == null`, `impl_fns.len == 0`, and `act` never writes any bit read by `cons_fn`.
pub fn action_can_skip_cons(
    prog: *const GpuProgram,
    act: gpu_ir.GpuAction,
    cons_mask: ?WordVal,
) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    const cm = cons_mask orelse return false;
    if (prog.implied_actions.len > 0) return false;
    if (!prog.trusted_domains and prog.state_domain != null) return false;
    if (!act.has_write_mask) return false;
    const lanes = gpu_ir.kind_lanes(prog.word_kind);
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |i| {
        if ((act.write_mask[i] & cm[i]) != 0) return false;
    }
    return true;
}
