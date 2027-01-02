//! Forward abstract-interpretation pass over GPU-IR tapes (T1700).
//! Propagates per-slot value facts (`bool_val <= int32 <= unknown`), definitely-defined locals
//! (`must_lm`), definitely-defined `@` (`must_at`), and definitely-range-checked `.current`
//! fields across the tape CFG (joining conservatively at every merge point and loop boundary).

const std = @import("std");
const assert = std.debug.assert;
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");

const Allocator = std.mem.Allocator;
const Error = common.Error;
const GpuOp = gpu_ir.GpuOp;
const LoopInfo = common.LoopInfo;
const max_stack = common.max_stack;
const no_tgt: u32 = std.math.maxInt(u32);
const max_checked_fields: usize = 64;

pub const ValFact = enum(u2) {
    unknown = 0,
    int32 = 1,
    bool_val = 2,

    pub inline fn is_int32(self: ValFact) bool {
        assert(@backingInt(self) <= 2);
        return self == .int32 or self == .bool_val;
    }

    pub inline fn join(a: ValFact, b: ValFact) ValFact {
        assert(@backingInt(a) <= 2);
        assert(@backingInt(b) <= 2);
        if (a == b) return a;
        if (a.is_int32() and b.is_int32()) return .int32;
        return .unknown;
    }
};

pub const PcFacts = packed struct(u8) {
    top0: ValFact = .unknown,
    top1: ValFact = .unknown,
    skip_lm: bool = false,
    skip_at: bool = false,
    skip_range: bool = false,
    _pad: u1 = 0,
};

pub const StaticFacts = struct {
    pc_facts: []PcFacts = &.{},

    pub fn deinit(self: *StaticFacts, gpa: Allocator) void {
        assert(self.pc_facts.len <= (1 << 24));
        if (self.pc_facts.len > 0) gpa.free(self.pc_facts);
        self.pc_facts = &.{};
        assert(self.pc_facts.len == 0);
    }

    pub inline fn top0_is_bool(self: *const StaticFacts, pc: usize) bool {
        assert(self.pc_facts.len <= (1 << 24));
        return pc < self.pc_facts.len and self.pc_facts[pc].top0 == .bool_val;
    }

    pub inline fn top0_is_int32(self: *const StaticFacts, pc: usize) bool {
        assert(self.pc_facts.len <= (1 << 24));
        return pc < self.pc_facts.len and self.pc_facts[pc].top0.is_int32();
    }

    pub inline fn top1_is_int32(self: *const StaticFacts, pc: usize) bool {
        assert(self.pc_facts.len <= (1 << 24));
        return pc < self.pc_facts.len and self.pc_facts[pc].top1.is_int32();
    }

    pub inline fn skip_lm(self: *const StaticFacts, pc: usize) bool {
        assert(self.pc_facts.len <= (1 << 24));
        return pc < self.pc_facts.len and self.pc_facts[pc].skip_lm;
    }

    pub inline fn skip_at(self: *const StaticFacts, pc: usize) bool {
        assert(self.pc_facts.len <= (1 << 24));
        return pc < self.pc_facts.len and self.pc_facts[pc].skip_at;
    }

    pub inline fn skip_range(self: *const StaticFacts, pc: usize) bool {
        assert(self.pc_facts.len <= (1 << 24));
        return pc < self.pc_facts.len and self.pc_facts[pc].skip_range;
    }
};

const FieldKey = struct {
    offset: u16,
    width: u8,
    max_code: u64,
};

const FieldTable = struct {
    items: [max_checked_fields]FieldKey = undefined,
    len: usize = 0,

    fn intern(self: *FieldTable, off: u16, wd: u8, max_code: u64) ?u6 {
        assert(wd <= 64);
        assert(self.len <= max_checked_fields);
        for (self.items[0..self.len], 0..) |it, idx| {
            if (it.offset == off and it.width == wd and it.max_code == max_code) {
                return @intCast(idx);
            }
        }
        if (self.len >= max_checked_fields) return null;
        const idx = self.len;
        self.items[idx] = .{ .offset = off, .width = wd, .max_code = max_code };
        self.len += 1;
        return @intCast(idx);
    }

    fn covers(self: *const FieldTable, mask: u64, off: u16, wd: u8, max_code: u64) bool {
        assert(wd <= 64);
        assert(self.len <= max_checked_fields);
        var m = mask;
        while (m != 0) : (m &= m - 1) {
            const bit: usize = @ctz(m);
            assert(bit < self.len);
            const it = self.items[bit];
            if (it.offset == off and it.width == wd and it.max_code <= max_code) return true;
        }
        return false;
    }
};

const FlowState = struct {
    seen: bool = false,
    stack: [max_stack]ValFact = @splat(.unknown),
    locals: [16]ValFact = @splat(.unknown),
    must_lm: u16 = 0,
    must_at: bool = false,
    at_fact: ValFact = .unknown,
    checked_fields: u64 = 0,
};

const LoopSaved = struct {
    pre: FlowState,
    end: u32,
    h0: u32,
    mode: ir.LoopMode,
};

pub fn val_fact_of_const(v: u64) ValFact {
    const sv: i64 = @bitCast(v);
    assert(sv == @as(i64, @bitCast(v)));
    if (v <= 1) return .bool_val;
    if (std.math.cast(i32, sv) != null) return .int32;
    return .unknown;
}

fn slice_vals_fact(prog: *const gpu_ir.GpuProgram, r: ir.Range) ValFact {
    assert(r.start <= prog.values.len);
    assert(r.len <= prog.values.len - r.start);
    if (r.len == 0 or r.len > 64) return .unknown;
    var acc = val_fact_of_const(prog.values[r.start]);
    for (prog.values[r.start + 1 ..][0 .. r.len - 1]) |v| {
        acc = acc.join(val_fact_of_const(v));
        if (acc == .unknown) return .unknown;
    }
    return acc;
}

pub fn field_result_fact(f: ir.Field) ValFact {
    assert(f.width <= 64);
    const hi_raw = @min(f.max_code, ir.mask64(f.width));
    assert(hi_raw <= ir.mask64(f.width));
    if (f.int_base) |base| {
        if (hi_raw <= std.math.maxInt(u32)) {
            const hi_v: i64 = @as(i64, base) + @as(i64, @intCast(hi_raw));
            if (base >= 0 and hi_v <= 1) return .bool_val;
            if (hi_v <= std.math.maxInt(i32)) return .int32;
        }
        return .unknown;
    }
    if (hi_raw <= 1) return .bool_val;
    if (hi_raw <= std.math.maxInt(i32)) return .int32;
    return .unknown;
}

fn join_flow(dst: *FlowState, src: *const FlowState, live_h: u32) void {
    assert(live_h <= max_stack);
    assert(src.seen);
    if (!dst.seen) {
        dst.* = src.*;
        return;
    }
    for (0..live_h) |s| dst.stack[s] = dst.stack[s].join(src.stack[s]);
    dst.must_lm &= src.must_lm;
    for (0..16) |l| {
        const bit: u16 = @as(u16, 1) << @intCast(l);
        dst.locals[l] = if ((dst.must_lm & bit) != 0)
            dst.locals[l].join(src.locals[l])
        else
            .unknown;
    }
    dst.must_at = dst.must_at and src.must_at;
    dst.at_fact = if (dst.must_at) dst.at_fact.join(src.at_fact) else .unknown;
    dst.checked_fields &= src.checked_fields;
}

fn build_target_map(
    gpa: Allocator,
    ops: []const GpuOp,
    in_h: []const i32,
    loops: []const LoopInfo,
    entry: u32,
) Error!struct { map: []u32, count: usize } {
    assert(ops.len > 0);
    assert(in_h.len == ops.len + 1);
    const map = try gpa.alloc(u32, ops.len + 1);
    @memset(map, no_tgt);
    var count: usize = 0;
    const mark = struct {
        fn put(m: []u32, c: *usize, idx: usize) void {
            assert(idx < m.len);
            if (m[idx] == no_tgt) {
                m[idx] = @intCast(c.*);
                c.* += 1;
            }
        }
    }.put;
    mark(map, &count, entry);
    mark(map, &count, ops.len);
    for (ops[entry..], entry..) |op, i| {
        if (in_h[i] < 0) continue;
        switch (op) {
            .jump, .jump_if_false, .jump_if_true => |tgt| if (tgt > i and tgt <= ops.len) {
                mark(map, &count, tgt);
            },
            else => {},
        }
    }
    for (loops) |l| {
        if (l.pc + 1 <= ops.len) mark(map, &count, l.pc + 1);
        if (l.end > 0 and l.end - 1 <= ops.len) mark(map, &count, l.end - 1);
        if (l.end <= ops.len) mark(map, &count, l.end);
    }
    return .{ .map = map, .count = count };
}

fn step_value_op(
    prog: *const gpu_ir.GpuProgram,
    ftab: *FieldTable,
    op: GpuOp,
    h: u32,
    flow: *FlowState,
    pf: *PcFacts,
) bool {
    assert(h <= max_stack);
    assert(flow.seen);
    const e = common.stack_effect(op);
    assert(h >= e.pop);
    const nh = h - e.pop + e.push;
    assert(nh <= max_stack);
    switch (op) {
        .push => |v| flow.stack[h] = val_fact_of_const(v),
        .drop => {},
        .dup => flow.stack[h] = flow.stack[h - 1],
        .load_local => |slot| {
            const bit = @as(u16, 1) << slot;
            if ((flow.must_lm & bit) != 0) pf.skip_lm = true;
            flow.stack[h] = if ((flow.must_lm & bit) != 0) flow.locals[slot] else .unknown;
            flow.must_lm |= bit;
        },
        .store_local => |slot| {
            flow.locals[slot] = flow.stack[h - 1];
            flow.must_lm |= @as(u16, 1) << slot;
        },
        .at => {
            if (flow.must_at) pf.skip_at = true;
            flow.stack[h] = if (flow.must_at) flow.at_fact else .unknown;
            flow.must_at = true;
        },
        .save_at => {
            flow.at_fact = flow.stack[h - 1];
            flow.must_at = true;
        },
        .read_bit, .read_next_bit => |bit| {
            if (bit >= prog.total_bits) return false;
            flow.stack[h] = .bool_val;
        },
        .read_field => |r| {
            const f = r.field;
            if (f.width > 64 or @as(u32, f.offset) + f.width > prog.total_bits) return false;
            if (r.source == .current and f.max_code < ir.mask64(f.width)) {
                if (ftab.covers(flow.checked_fields, f.offset, f.width, f.max_code)) {
                    pf.skip_range = true;
                } else if (ftab.intern(f.offset, f.width, f.max_code)) |id| {
                    flow.checked_fields |= @as(u64, 1) << id;
                }
            }
            flow.stack[h] = field_result_fact(f);
        },
        else => return step_ext_op(prog, op, h, flow),
    }
    return true;
}

fn step_ext_op(
    prog: *const gpu_ir.GpuProgram,
    op: GpuOp,
    h: u32,
    flow: *FlowState,
) bool {
    assert(h <= max_stack);
    assert(flow.seen);
    switch (op) {
        .eq,
        .bool_not,
        .int_cmp,
        .int_in_range,
        .int_in_bit_mask,
        .int_in_slice,
        .set_subseteq,
        .set_bit_test,
        .test_mask_any,
        .test_mask_all,
        .test_mask_none,
        => flow.stack[h - common.stack_effect(op).pop] = .bool_val,
        .pop_count,
        .set_card,
        .int_add,
        .int_sub,
        .int_mul,
        .int_div_floor,
        .int_mod,
        .int_neg,
        => flow.stack[h - common.stack_effect(op).pop] = .int32,
        .set_union, .set_inter, .set_diff, .set_add_int, .set_rem_int => {
            flow.stack[h - 2] = .unknown;
        },
        .seq_len => |r| {
            if (r.layout >= prog.sequences.len) return false;
            flow.stack[h] = .int32;
        },
        .seq_head, .seq_index => |r| {
            if (r.layout >= prog.sequences.len) return false;
            flow.stack[h - common.stack_effect(op).pop] =
                field_result_fact(prog.sequences[r.layout].first);
        },
        .fcn_index => |r| {
            if (r.layout >= prog.functions.len) return false;
            flow.stack[h - 1] = field_result_fact(prog.functions[r.layout].first);
        },
        .lut_lookup => |r| {
            if (r.len == 0 or r.start > prog.values.len or r.len > prog.values.len - r.start) {
                return false;
            }
            flow.stack[h - 1] = slice_vals_fact(prog, r);
        },
        .host_eval_scalar => {
            flow.stack[h] = .unknown;
            flow.checked_fields = 0;
        },
        .host_write_place => flow.checked_fields = 0,
        .bail, .pop_rule, .bool_pop_grid => return false,
        else => {},
    }
    return true;
}

fn loop_elem_fact(prog: *const gpu_ir.GpuProgram, l: LoopInfo) ValFact {
    assert(l.end > l.pc);
    assert(prog.total_bits > 0);
    return switch (l.kind) {
        .ints => .int32,
        .set => if (l.base <= std.math.maxInt(i32) - 63) .int32 else .unknown,
        .idx => blk: {
            const r = l.values;
            if (r.start > prog.values.len or r.len > prog.values.len - r.start) {
                break :blk .unknown;
            }
            break :blk slice_vals_fact(prog, r);
        },
    };
}

fn find_loop_by_pc(loops: []const LoopInfo, pc: u32) ?LoopInfo {
    assert(loops.len <= 1024);
    for (loops) |l| {
        if (l.pc == pc) return l;
    }
    assert(loops.len == 0 or loops[0].pc != pc);
    return null;
}

fn record_pc_stack(pf: *PcFacts, flow: *const FlowState, h: u32) void {
    assert(h <= max_stack);
    assert(flow.seen);
    if (h >= 1) pf.top0 = flow.stack[h - 1];
    if (h >= 2) pf.top1 = flow.stack[h - 2];
}

fn seed_leading_field(
    prog: *const gpu_ir.GpuProgram,
    ftab: *FieldTable,
    lg: common.LeadingGuard,
) u64 {
    assert(prog.total_bits > 0);
    assert(ftab.len == 0);
    const fe_opt: ?common.FieldEqGuard = switch (lg) {
        .field_eq => |fe| fe,
        .bit_test => |bt| bt.then_fe,
        else => null,
    };
    const fe = fe_opt orelse return 0;
    if (fe.width == 0 or fe.width > 64 or fe.max_code >= ir.mask64(fe.width)) return 0;
    if (@as(u32, fe.off) + fe.width > prog.total_bits) return 0;
    const id = ftab.intern(fe.off, fe.width, fe.max_code) orelse return 0;
    return @as(u64, 1) << id;
}

const AnalyzeState = struct {
    prog: *const gpu_ir.GpuProgram,
    ops: []const GpuOp,
    loops: []const LoopInfo,
    tgt_map: []const u32,
    joined: []FlowState,
    ftab: FieldTable = .{},
    cur: FlowState = .{},
    loop_stk: [common.max_loops]LoopSaved = undefined,
    depth: usize = 0,
};

fn step_loop_begin(st: *AnalyzeState, op: GpuOp, pc: u32, h: u32) void {
    assert(h <= max_stack);
    assert(st.depth < common.max_loops);
    const l = find_loop_by_pc(st.loops, pc) orelse {
        st.cur.seen = false;
        return;
    };
    const h0 = h - common.stack_effect(op).pop;
    const pre = st.cur;
    st.loop_stk[st.depth] = .{ .pre = pre, .end = l.end, .h0 = h0, .mode = l.mode };
    st.depth += 1;
    var exit_st = pre;
    if (l.mode != .emit) exit_st.stack[h0] = .bool_val;
    const ex_h = h0 + @intFromBool(l.mode != .emit);
    join_flow(&st.joined[st.tgt_map[l.end]], &exit_st, ex_h);
    var body_st = pre;
    body_st.must_lm |= @as(u16, 1) << l.slot;
    body_st.locals[l.slot] = loop_elem_fact(st.prog, l);
    join_flow(&st.joined[st.tgt_map[pc + 1]], &body_st, h0);
    st.cur.seen = false;
}

fn step_cfg_op(st: *AnalyzeState, pc: u32, h: u32, pf: *PcFacts) void {
    assert(pc < st.ops.len);
    assert(h <= max_stack);
    record_pc_stack(pf, &st.cur, h);
    const op = st.ops[pc];
    switch (op) {
        .jump => |tgt| {
            if (tgt > pc and tgt <= st.ops.len) {
                join_flow(&st.joined[st.tgt_map[tgt]], &st.cur, h);
            }
            st.cur.seen = false;
        },
        .jump_if_false, .jump_if_true => |tgt| {
            if (tgt > pc and tgt <= st.ops.len) {
                join_flow(&st.joined[st.tgt_map[tgt]], &st.cur, h - 1);
            }
        },
        .loop_int, .loop_idx, .loop_set_bit => step_loop_begin(st, op, pc, h),
        else => if (!step_value_op(st.prog, &st.ftab, op, h, &st.cur, pf)) {
            st.cur.seen = false;
        },
    }
}

/// Forward dataflow pass over `ops[entry..]`. Caller owns returned `StaticFacts`.
pub fn analyze_static_facts(
    gpa: Allocator,
    prog: *const gpu_ir.GpuProgram,
    ops: []const GpuOp,
    in_h: []const i32,
    bail_at: ?[]const bool,
    loops: []const LoopInfo,
    entry: u32,
    lg: common.LeadingGuard,
) Error!StaticFacts {
    assert(ops.len > 0);
    assert(in_h.len == ops.len + 1);
    assert(entry <= ops.len);
    const pc_facts = try gpa.alloc(PcFacts, ops.len + 1);
    errdefer gpa.free(pc_facts);
    @memset(pc_facts, .{});
    if (entry >= ops.len) return .{ .pc_facts = pc_facts };

    const tm = try build_target_map(gpa, ops, in_h, loops, entry);
    defer gpa.free(tm.map);
    const joined = try gpa.alloc(FlowState, tm.count);
    defer gpa.free(joined);
    @memset(joined, .{});

    var st: AnalyzeState = .{
        .prog = prog,
        .ops = ops,
        .loops = loops,
        .tgt_map = tm.map,
        .joined = joined,
    };
    joined[tm.map[entry]] = .{
        .seen = true,
        .checked_fields = seed_leading_field(prog, &st.ftab, lg),
    };
    for (entry..ops.len) |i| {
        const pc: u32 = @intCast(i);
        const ih = in_h[i];
        if (tm.map[i] != no_tgt) {
            if (st.cur.seen and ih >= 0) join_flow(&joined[tm.map[i]], &st.cur, @intCast(ih));
            st.cur = joined[tm.map[i]];
        }
        const is_end = ops[i] == .loop_end and st.depth > 0 and
            st.loop_stk[st.depth - 1].end == pc + 1;
        const dead = ih < 0 or !st.cur.seen or (bail_at != null and bail_at.?[i]);
        if (is_end) {
            st.depth -= 1;
            if (!dead) {
                const ls = st.loop_stk[st.depth];
                record_pc_stack(&pc_facts[i], &st.cur, @intCast(ih));
                var exit_st = ls.pre;
                if (ls.mode != .emit) exit_st.stack[ls.h0] = .bool_val;
                const exit_h = ls.h0 + @intFromBool(ls.mode != .emit);
                join_flow(&joined[tm.map[pc + 1]], &exit_st, exit_h);
            }
            st.cur.seen = false;
        } else if (dead) {
            st.cur.seen = false;
        } else {
            step_cfg_op(&st, pc, @intCast(ih), &pc_facts[i]);
        }
    }
    const end_h = in_h[ops.len];
    if (st.cur.seen and end_h >= 0) join_flow(&joined[tm.map[ops.len]], &st.cur, @intCast(end_h));
    if (end_h >= 0 and joined[tm.map[ops.len]].seen) {
        record_pc_stack(&pc_facts[ops.len], &joined[tm.map[ops.len]], @intCast(end_h));
    }
    return .{ .pc_facts = pc_facts };
}

test "gpu_jit_static_facts: proves bool/int/field-range/local facts and joins conservatively" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const dummy_vars = [_]gpu_ir.VarInfo{.{ .name = "x", .offset = 0, .width = 8 }};
    const f_4b: ir.Field = .{ .offset = 0, .width = 4, .max_code = 10 };

    // 1. Branch merge: one edge pushes bool (1), other pushes int32 (5) -> merge is int32.
    const merge_ops = [_]GpuOp{
        .{ .read_bit = 0 },
        .{ .jump_if_false = 4 },
        .{ .push = 1 },
        .{ .jump = 5 },
        .{ .push = 5 },
        .{ .jump_if_false = 7 }, // MUST NOT elide as_bool (top0 is int32, not bool)!
        .{ .push = 1 },
        .{ .push = 0 },
    };
    const in_h_m = [_]i32{ 0, 1, 0, 1, 0, 1, 0, 1, 2 };
    const prog_m = common.test_prog(
        "Merge",
        .w64,
        8,
        .{ 0xff, 0, 0, 0, 0, 0, 0, 0 },
        &dummy_vars,
        &merge_ops,
    );
    var sf_m = try analyze_static_facts(gpa, &prog_m, &merge_ops, &in_h_m, null, &.{}, 0, .none);
    defer sf_m.deinit(gpa);
    try testing.expect(sf_m.top0_is_bool(1)); // read_bit -> bool
    try testing.expect(!sf_m.top0_is_bool(5)); // join(bool, int32) -> int32 (NOT bool!)
    try testing.expect(sf_m.top0_is_int32(5)); // safe for as_int!

    // 2. Repeated read_field: first checks range, second skips range; branch-only does NOT skip!
    const fld_ops = [_]GpuOp{
        .{ .read_field = .{ .field = f_4b } }, // pc 0: checks range -> int32
        .{ .read_field = .{ .field = f_4b } }, // pc 1: skip_range == true!
        .{ .int_cmp = .lt }, // pc 2: both top0 & top1 are int32!
        .{ .jump_if_false = 5 }, // pc 3: top0 is bool!
        .{ .push = 1 },
        .{ .push = 0 },
    };
    const in_h_f = [_]i32{ 0, 1, 2, 1, 0, 1, 2 };
    var sf_f = try analyze_static_facts(gpa, &prog_m, &fld_ops, &in_h_f, null, &.{}, 0, .none);
    defer sf_f.deinit(gpa);
    try testing.expect(!sf_f.skip_range(0));
    try testing.expect(sf_f.skip_range(1));
    try testing.expect(sf_f.top0_is_int32(2));
    try testing.expect(sf_f.top1_is_int32(2));
    try testing.expect(sf_f.top0_is_bool(3));

    // 3. Field read in ONLY ONE branch must NOT skip range check after merge; same for load_local.
    const one_br_ops = [_]GpuOp{
        .{ .read_bit = 0 }, // pc 0
        .{ .jump_if_false = 5 }, // pc 1
        .{ .read_field = .{ .field = f_4b } }, // pc 2
        .{ .store_local = 0 }, // pc 3
        .{ .jump = 5 }, // pc 4
        .{ .read_field = .{ .field = f_4b } }, // pc 5: merge! MUST NOT skip range!
        .{ .load_local = 0 }, // pc 6: merge! MUST NOT skip lm!
        .eq,
    };
    const in_h_ob = [_]i32{ 0, 1, 0, 1, 0, 0, 1, 2, 1 };
    var sf_ob = try analyze_static_facts(gpa, &prog_m, &one_br_ops, &in_h_ob, null, &.{}, 0, .none);
    defer sf_ob.deinit(gpa);
    try testing.expect(!sf_ob.skip_range(2));
    try testing.expect(!sf_ob.skip_range(5));
    try testing.expect(!sf_ob.skip_lm(6));

    // 4. Unchecked huge push (1 << 40) stays unknown -> as_int & as_bool MUST NOT elide!
    const big_ops = [_]GpuOp{
        .{ .push = @as(u64, 1) << 40 },
        .{ .store_local = 1 },
        .{ .load_local = 1 },
        .{ .push = 0 },
        .{ .int_cmp = .eq },
    };
    const in_h_b = [_]i32{ 0, 1, 0, 1, 2, 1 };
    var sf_b = try analyze_static_facts(gpa, &prog_m, &big_ops, &in_h_b, null, &.{}, 0, .none);
    defer sf_b.deinit(gpa);
    try testing.expect(sf_b.skip_lm(2)); // local 1 definitely defined!
    try testing.expect(!sf_b.top1_is_int32(4)); // local 1 holds 1<<40 -> unknown!
    try testing.expect(sf_b.top0_is_int32(4)); // push 0 -> bool/int32!
    try testing.expect(sf_b.top0_is_bool(5)); // int_cmp -> bool!
}
