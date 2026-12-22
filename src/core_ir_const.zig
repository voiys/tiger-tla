//! Iterative cross-pool value deep-copy helpers for CoreIR's self-contained `const_pool`.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero mutation to `src` pool or `strings`.
//! Zero recursion: uses an explicit post-order heap worklist.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const value = @import("value.zig");

const StrId = intern.StrId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const invalid = intern.invalid_id;

pub const CopyError = error{ OutOfMemory, Unsupported, EvalFailed };

pub fn init_const_pool(
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
) CopyError!*ValuePool {
    assert(strings.buckets.items.len > 0);
    const cp = try gpa.create(ValuePool);
    errdefer gpa.destroy(cp);
    try cp.init_in_place(gpa, strings);
    return cp;
}

pub fn destroy_const_pool(gpa: std.mem.Allocator, cp: *ValuePool) void {
    assert(cp.consistent());
    cp.deinit();
    gpa.destroy(cp);
}

fn effective_src(src: *const ValuePool, v: ValueId) ValueId {
    assert(v != value.none);
    const e = src.get(v);
    if (e.tag == .filter_set or e.tag == .lazy_fcn or (e.tag == .set_enum and e.b != 0)) {
        const c = src.cached_enum(v);
        if (c != value.none) return c;
    }
    return v;
}

fn copy_str_id(dst: *ValuePool, src: *const ValuePool, sid: StrId) CopyError!StrId {
    assert(sid != invalid);
    if (dst.strings == src.strings) return sid;
    const text = src.strings.get(sid);
    if (dst.strings.lookup(text)) |existing| return existing;
    if (dst.strings.read_only) return error.Unsupported;
    return dst.strings.intern(dst.gpa, text);
}

fn push_src_kids(
    gpa: std.mem.Allocator,
    src: *const ValuePool,
    v: ValueId,
    kids: *std.ArrayList(ValueId),
) CopyError!void {
    assert(v != value.none);
    assert(src.consistent());
    const e = src.get(v);
    switch (e.tag) {
        .tuple, .set_enum, .cross, .union_set => {
            try kids.appendSlice(gpa, src.kids_slice(v));
        },
        .record, .rec_set, .fcn => {
            const r = ValuePool.value_kid_range(e);
            try kids.appendSlice(gpa, src.kids_slice(v)[r[0]..r[1]]);
        },
        .subset, .seq_set, .k_subset => try kids.append(gpa, e.a),
        .fcn_set, .cup, .cap, .diff => {
            try kids.append(gpa, e.a);
            try kids.append(gpa, e.b);
        },
        .filter_set, .lazy_fcn => return error.Unsupported,
        .undef => return error.Unsupported,
        else => {},
    }
}

fn build_copied_node(
    gpa: std.mem.Allocator,
    dst: *ValuePool,
    src: *const ValuePool,
    v: ValueId,
    map: *const std.AutoHashMapUnmanaged(ValueId, ValueId),
) CopyError!ValueId {
    assert(v != value.none);
    assert(dst.consistent());
    const e = src.get(v);
    const get = struct {
        fn one(
            s: *const ValuePool,
            m: *const std.AutoHashMapUnmanaged(ValueId, ValueId),
            old: ValueId,
        ) ValueId {
            return m.get(effective_src(s, old)) orelse unreachable;
        }
    }.one;
    return switch (e.tag) {
        .bool_v => dst.mk_bool(src.bool_of(v)),
        .int_v => dst.mk_int(src.int_of(v)),
        .str_v => dst.mk_str(try copy_str_id(dst, src, e.a)),
        .model_v => dst.mk_model(try copy_str_id(dst, src, e.a)),
        .inf_nat, .inf_int, .inf_real, .inf_string, .any_set => dst.mk_inf(e.tag),
        .interval => dst.mk_interval(e.i, src.interval_hi(v)),
        .subset => dst.mk_subset(get(src, map, e.a)),
        .seq_set => dst.mk_seq_set(get(src, map, e.a)),
        .k_subset => dst.mk_k_subset(e.b, get(src, map, e.a)),
        .fcn_set => dst.mk_fcn_set(get(src, map, e.a), get(src, map, e.b)),
        .cup, .cap, .diff => dst.mk_binary_set(e.tag, get(src, map, e.a), get(src, map, e.b)),
        .tuple, .set_enum, .cross, .union_set => build_flat(gpa, dst, src, v, e.tag, map),
        .record, .rec_set => build_rec(gpa, dst, src, v, e.tag, e.n, map),
        .fcn => build_fcn(gpa, dst, src, v, e.n, map),
        else => error.Unsupported,
    };
}

fn build_flat(
    gpa: std.mem.Allocator,
    dst: *ValuePool,
    src: *const ValuePool,
    v: ValueId,
    tag: value.Tag,
    map: *const std.AutoHashMapUnmanaged(ValueId, ValueId),
) CopyError!ValueId {
    assert(v != value.none);
    const sk = src.kids_slice(v);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, sk.len);
    for (sk) |k| out.appendAssumeCapacity(map.get(effective_src(src, k)).?);
    return switch (tag) {
        .tuple => dst.mk_tuple(out.items),
        .set_enum => dst.mk_set_raw(out.items),
        .cross => dst.mk_cross(out.items),
        .union_set => dst.mk_union_set(out.items),
        else => unreachable,
    };
}

fn build_rec(
    gpa: std.mem.Allocator,
    dst: *ValuePool,
    src: *const ValuePool,
    v: ValueId,
    tag: value.Tag,
    n: u32,
    map: *const std.AutoHashMapUnmanaged(ValueId, ValueId),
) CopyError!ValueId {
    assert(v != value.none);
    const sk = src.kids_slice(v);
    var names: std.ArrayList(StrId) = .empty;
    defer names.deinit(gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(gpa);
    try names.ensureTotalCapacity(gpa, n);
    try vals.ensureTotalCapacity(gpa, n);
    for (sk[0..n]) |sid| names.appendAssumeCapacity(try copy_str_id(dst, src, sid));
    for (sk[n .. n * 2]) |vid| vals.appendAssumeCapacity(map.get(effective_src(src, vid)).?);
    if (tag == .rec_set) {
        sort_fields_by_id(names.items, vals.items);
        return dst.mk_rec_set(names.items, vals.items);
    }
    return dst.mk_record(names.items, vals.items);
}

pub fn sort_fields_by_id(names: []StrId, vals: []ValueId) void {
    assert(names.len == vals.len);
    var i: usize = 1;
    while (i < names.len) : (i += 1) {
        const kn = names[i];
        const kv = vals[i];
        var j = i;
        while (j > 0 and names[j - 1] > kn) : (j -= 1) {
            names[j] = names[j - 1];
            vals[j] = vals[j - 1];
        }
        names[j] = kn;
        vals[j] = kv;
    }
}

fn build_fcn(
    gpa: std.mem.Allocator,
    dst: *ValuePool,
    src: *const ValuePool,
    v: ValueId,
    n: u32,
    map: *const std.AutoHashMapUnmanaged(ValueId, ValueId),
) CopyError!ValueId {
    assert(v != value.none);
    const sk = src.kids_slice(v);
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(gpa);
    try keys.ensureTotalCapacity(gpa, n);
    try vals.ensureTotalCapacity(gpa, n);
    for (sk[0..n]) |kid| keys.appendAssumeCapacity(map.get(effective_src(src, kid)).?);
    for (sk[n .. n * 2]) |vid| vals.appendAssumeCapacity(map.get(effective_src(src, vid)).?);
    return dst.mk_fcn_pairs(keys.items, vals.items);
}

pub fn copy_value_into(
    gpa: std.mem.Allocator,
    dst: *ValuePool,
    src: *const ValuePool,
    root_raw: ValueId,
) CopyError!ValueId {
    assert(root_raw != value.none);
    assert(dst.consistent());
    assert(src.consistent());
    if (dst == src) return root_raw;
    const root = effective_src(src, root_raw);
    if (ValuePool.is_bool(root)) return dst.mk_bool(src.bool_of(root));
    if (ValuePool.is_small_int(root)) return dst.mk_int(ValuePool.small_int_of(root));
    var map: std.AutoHashMapUnmanaged(ValueId, ValueId) = .empty;
    defer map.deinit(gpa);
    const Frame = struct { id: ValueId, post: bool };
    var stack: std.ArrayList(Frame) = .empty;
    defer stack.deinit(gpa);
    var kids: std.ArrayList(ValueId) = .empty;
    defer kids.deinit(gpa);
    try stack.append(gpa, .{ .id = root, .post = false });
    while (stack.pop()) |fr| {
        if (fr.post) {
            if (!map.contains(fr.id)) {
                const nv = try build_copied_node(gpa, dst, src, fr.id, &map);
                try map.put(gpa, fr.id, nv);
            }
            continue;
        }
        if (map.contains(fr.id)) continue;
        try stack.append(gpa, .{ .id = fr.id, .post = true });
        kids.clearRetainingCapacity();
        try push_src_kids(gpa, src, fr.id, &kids);
        var k = kids.items.len;
        while (k > 0) {
            k -= 1;
            const c = effective_src(src, kids.items[k]);
            if (!map.contains(c)) try stack.append(gpa, .{ .id = c, .post = false });
        }
    }
    return map.get(root).?;
}

pub fn clone_consts_pool(
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
    src_opt: ?*const ValuePool,
    src_consts: []const ValueId,
) CopyError!struct { pool: ?*ValuePool, consts: []ValueId } {
    assert(strings.buckets.items.len > 0);
    if (src_opt == null) {
        return .{ .pool = null, .consts = try gpa.dupe(ValueId, src_consts) };
    }
    const src = src_opt.?;
    const dst = try init_const_pool(gpa, strings);
    errdefer destroy_const_pool(gpa, dst);
    const out = try gpa.alloc(ValueId, src_consts.len);
    errdefer gpa.free(out);
    for (src_consts, 0..) |cv, i| out[i] = try copy_value_into(gpa, dst, src, cv);
    return .{ .pool = dst, .consts = out };
}
