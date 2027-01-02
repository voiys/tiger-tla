//! Runtime O(n log n) multiset equality check for sequence-permutation membership (`0x60`).
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const ir_types = @import("general_ir_types.zig");
const ir_vm = @import("general_ir_vm.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Inst = ir_types.Inst;
const VmExec = ir_vm.VmExec;
const StepStatus = VmExec.StepStatus;

fn extract_uniform_tuple_keys(
    pool: *const ValuePool,
    tup: ValueId,
    want_tag: ?value.Tag,
    out: *[16]i64,
) ?value.Tag {
    const e = pool.get(tup);
    assert(e.tag == .tuple);
    assert(e.n <= out.len);
    var tag_opt = want_tag;
    const kids = pool.kids_slice(tup)[0..e.n];
    for (kids, 0..) |kid_id, i| {
        const ke = pool.get(kid_id);
        switch (ke.tag) {
            .int_v, .bool_v => {
                if (tag_opt) |wt| {
                    if (wt != ke.tag) return null;
                } else tag_opt = ke.tag;
                out[i] = ke.i;
            },
            .str_v => {
                if (tag_opt) |wt| {
                    if (wt != .str_v) return null;
                } else tag_opt = .str_v;
                out[i] = ke.a;
            },
            .model_v => {
                if (ke.b != 0) return null;
                if (tag_opt) |wt| {
                    if (wt != .model_v) return null;
                } else tag_opt = .model_v;
                out[i] = ke.a;
            },
            else => return null,
        }
    }
    return tag_opt orelse .int_v;
}

fn sort_i64_small(xs: []i64) void {
    assert(xs.len <= 16);
    assert(@sizeOf(i64) == 8);
    var i: usize = 1;
    while (i < xs.len) : (i += 1) {
        const v = xs[i];
        var j = i;
        while (j > 0 and xs[j - 1] > v) : (j -= 1) xs[j] = xs[j - 1];
        xs[j] = v;
    }
}

pub fn exec_seq_perm_in(
    self: *VmExec,
    inst: Inst,
    pool: *ValuePool,
    sp: *usize,
) StepStatus {
    assert(sp.* >= 2);
    assert((inst.flags & 0x60) == 0x60);
    const s = self.stack[sp.* - 1];
    const lhs = self.stack[sp.* - 2];
    const es = pool.get(s);
    const el = pool.get(lhs);
    if (es.tag != .tuple or el.tag != .tuple) return .fallback;
    const n = es.n;
    const total = value.sat_pow(n, n);
    const lim = pool.enum_limit(value.fcn_set_enum_max);
    if (total < 0 or @as(u64, @intCast(total)) > lim or n > 16 or el.n > 16) return .fallback;
    var a_keys: [16]i64 = undefined;
    var b_keys: [16]i64 = undefined;
    const s_tag = extract_uniform_tuple_keys(pool, s, null, &b_keys) orelse return .fallback;
    const want: ?value.Tag = if (n > 0) s_tag else null;
    _ = extract_uniform_tuple_keys(pool, lhs, want, &a_keys) orelse return .fallback;
    const is_perm: bool = if (el.n != n) false else blk: {
        if (n <= 1) break :blk n == 0 or a_keys[0] == b_keys[0];
        sort_i64_small(a_keys[0..n]);
        sort_i64_small(b_keys[0..n]);
        break :blk std.mem.eql(i64, a_keys[0..n], b_keys[0..n]);
    };
    const is_not_in = (inst.flags & 1) != 0;
    sp.* -= 1;
    self.stack[sp.* - 1] = @intFromBool(if (is_not_in) !is_perm else is_perm);
    return .ok;
}
