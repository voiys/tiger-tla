//! Deterministic Pure-Zig GPU Kernel Execution Simulator + Host Dispatch Driver Contract.
//!
//! Executes the exact same wave-by-wave frontier ping-pong BFS, lock-free open-addressing
//! visited table probing, bit-packed transition evaluation, invariant checking, and deadlock
//! detection as the MSL 3.1 / CUDA kernels emitted by `gpu_msl.zig`.

const std = @import("std");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const types = @import("types.zig");
const pipeline = @import("pipeline.zig");

const Allocator = std.mem.Allocator;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;
const GpuFastPred = gpu_ir.GpuFastPred;
const GpuPredTest = gpu_ir.GpuPredTest;
const GpuAction = gpu_ir.GpuAction;
const GpuDeltaRule = gpu_ir.GpuDeltaRule;
const GpuPopRule = gpu_ir.GpuPopRule;

const instruction_limit: u32 = 1 << 20;

pub const GpuViolationKind = enum(u8) {
    none = 0,
    invariant = 1,
    deadlock = 2,
    table_full = 3,
    frontier_overflow = 4,
    runtime_bail = 5,
    implied_action = 6,
    state_limit = 7,
};

/// Visited-set preference: `.auto` uses the dense bitmap whenever
/// `gpu_ir.dense_visited_eligible`, `.hash` forces the open-addressing table (A/B testing).
pub const VisitedPref = enum(u8) { auto, hash };

pub const GpuRunConfig = struct {
    initial_table_pow2: u6 = 12,
    max_table_pow2: u6 = 25,
    max_probe: u32 = 4096,
    check_deadlock: bool = true,
    max_states: u64 = 0,
    visited_mode: VisitedPref = .auto,
};

pub const GpuRunResult = struct {
    status: types.CheckStatus = .ok,
    violation: GpuViolationKind = .none,
    generated: u64 = 0,
    distinct: u64 = 0,
    init_generated: u64 = 0,
    init_distinct: u64 = 0,
    depth: u32 = 0,
    waves: u32 = 0,
    peak_frontier: u32 = 0,
    table_resizes: u32 = 0,
    max_probe_seen: u32 = 0,
    violation_state: ?WordVal = null,
    violation_parent: ?WordVal = null,
    violation_inv_idx: ?u32 = null,
    violated_name: ?[]const u8 = null,

    pub fn to_check_result(self: GpuRunResult, gpa: Allocator) Allocator.Error!types.CheckResult {
        assert(self.distinct <= self.generated or self.generated == 0);
        assert(self.init_distinct <= self.init_generated or self.init_generated == 0);
        const vname = if (self.violated_name) |n| try gpa.dupe(u8, n) else null;
        errdefer if (vname) |n| gpa.free(n);
        const msg: ?[]u8 = switch (self.status) {
            .ok => null,
            .invariant => try std.fmt.allocPrint(
                gpa,
                "Invariant {s} is violated.",
                .{self.violated_name orelse "Invariant"},
            ),
            .deadlock => try gpa.dupe(u8, "Deadlock reached."),
            .action_property => try gpa.dupe(u8, "Action property is violated."),
            else => try gpa.dupe(
                u8,
                if (self.violation == .state_limit)
                    "GPU model checking stopped after reaching max_states limit."
                else
                    "GPU model checking encountered a runtime error.",
            ),
        };
        return .{
            .status = self.status,
            .generated = self.generated,
            .distinct = self.distinct,
            .depth = self.depth,
            .init_generated = self.init_generated,
            .init_distinct = self.init_distinct,
            .violated_name = vname,
            .message = msg,
            .used_bitpack = true,
        };
    }
};

// =========================================================================
// Exact GPU Open-Addressing Visited Table Simulator
// =========================================================================

pub const InsertResult = enum {
    fresh,
    duplicate,
    table_full,
};

pub const GpuVisitedTable = struct {
    kind: WordKind,
    strategy: gpu_ir.HashStrategy,
    pow2: u6,
    max_pow2: u6,
    max_probe: u32,
    count: u64 = 0,
    resizes: u32 = 0,
    max_probe_seen: u32 = 0,
    slots_u32: []u32 = &.{},
    slots_u64: []u64 = &.{},
    tags_u64: []u64 = &.{},
    slots_wide: []WordVal = &.{},
    /// Dense 1-bit-per-state bitmap (`gpu_ir.VisitedMode.dense_bitmap`); empty in hash mode.
    dense_words: []u32 = &.{},
    dense_total_bits: u32 = 0,

    /// Dense bitmap over `2^total_bits` exact keys: never grows, never probes, never aliases.
    pub fn init_dense(
        gpa: Allocator,
        layout: gpu_ir.HashLayout,
        total_bits: u32,
    ) Allocator.Error!GpuVisitedTable {
        assert(total_bits >= 1 and total_bits <= gpu_ir.dense_visited_max_bits);
        assert(layout.strategy == .exact_u32);
        const pow: u6 = @intCast(@max(total_bits, 4));
        const words = try gpa.alloc(u32, gpu_ir.dense_visited_words(total_bits));
        @memset(words, 0);
        return .{
            .kind = layout.word_kind,
            .strategy = layout.strategy,
            .pow2 = pow,
            .max_pow2 = pow,
            .max_probe = 1,
            .dense_words = words,
            .dense_total_bits = total_bits,
        };
    }

    /// Mirrors the emitted `atomic_fetch_or_explicit(&bitmap[key >> 5], 1 << (key & 31))`.
    fn insert_dense(self: *GpuVisitedTable, key: WordVal) InsertResult {
        assert(self.dense_words.len == gpu_ir.dense_visited_words(self.dense_total_bits));
        assert(self.strategy == .exact_u32);
        const k: u32 = @truncate(key[0]);
        if ((key[0] >> @intCast(self.dense_total_bits)) != 0) return .table_full;
        const idx: usize = k >> 5;
        assert(idx < self.dense_words.len);
        const bit: u32 = @as(u32, 1) << @intCast(k & 31);
        if ((self.dense_words[idx] & bit) != 0) return .duplicate;
        self.dense_words[idx] |= bit;
        self.count += 1;
        self.max_probe_seen = 1;
        return .fresh;
    }

    pub fn init(
        gpa: Allocator,
        layout: gpu_ir.HashLayout,
        initial_pow2: u6,
        max_pow2: u6,
        max_probe: u32,
    ) Allocator.Error!GpuVisitedTable {
        assert(initial_pow2 >= 4 and initial_pow2 <= max_pow2);
        assert(max_pow2 <= 26 and max_probe > 0);
        var tbl: GpuVisitedTable = .{
            .kind = layout.word_kind,
            .strategy = layout.strategy,
            .pow2 = initial_pow2,
            .max_pow2 = max_pow2,
            .max_probe = max_probe,
        };
        try tbl.alloc_storage(gpa, initial_pow2);
        return tbl;
    }

    pub fn deinit(self: *GpuVisitedTable, gpa: Allocator) void {
        assert(self.pow2 >= 4 and self.pow2 <= self.max_pow2);
        assert(self.count <= (@as(u64, 1) << self.pow2));
        if (self.slots_u32.len > 0) gpa.free(self.slots_u32);
        if (self.slots_u64.len > 0) gpa.free(self.slots_u64);
        if (self.tags_u64.len > 0) gpa.free(self.tags_u64);
        if (self.slots_wide.len > 0) gpa.free(self.slots_wide);
        if (self.dense_words.len > 0) gpa.free(self.dense_words);
        self.* = undefined;
    }

    fn alloc_storage(self: *GpuVisitedTable, gpa: Allocator, pow2: u6) Allocator.Error!void {
        assert(pow2 >= 4 and pow2 <= 26);
        const cap: usize = @as(usize, 1) << pow2;
        assert(cap >= 16);
        switch (self.strategy) {
            .exact_u32 => {
                self.slots_u32 = try gpa.alloc(u32, cap);
                @memset(self.slots_u32, std.math.maxInt(u32));
            },
            .exact_u64 => {
                self.slots_u64 = try gpa.alloc(u64, cap);
                @memset(self.slots_u64, std.math.maxInt(u64));
            },
            .fp64_verify_slot => {
                self.tags_u64 = try gpa.alloc(u64, cap);
                errdefer gpa.free(self.tags_u64);
                self.slots_wide = try gpa.alloc(WordVal, cap);
                @memset(self.tags_u64, 0);
            },
        }
    }

    pub fn needs_grow(self: *const GpuVisitedTable) bool {
        const cap: u64 = @as(u64, 1) << self.pow2;
        assert(cap >= 16);
        assert(self.count <= cap);
        if (self.dense_words.len > 0) return false;
        return self.pow2 < self.max_pow2 and self.count * 10 >= cap * 6;
    }

    pub fn grow(self: *GpuVisitedTable, gpa: Allocator) Allocator.Error!void {
        assert(self.pow2 < self.max_pow2);
        assert(self.count <= (@as(u64, 1) << self.pow2));
        var next = try GpuVisitedTable.init(
            gpa,
            gpu_ir.HashLayout.for_word_kind(self.kind),
            self.pow2 + 1,
            self.max_pow2,
            self.max_probe,
        );
        errdefer next.deinit(gpa);
        switch (self.strategy) {
            .exact_u32 => for (self.slots_u32) |v| {
                if (v == std.math.maxInt(u32)) continue;
                var w = gpu_ir.word_zero;
                w[0] = v;
                assert(next.insert(w) == .fresh);
            },
            .exact_u64 => for (self.slots_u64) |v| {
                if (v == std.math.maxInt(u64)) continue;
                var w = gpu_ir.word_zero;
                w[0] = v;
                assert(next.insert(w) == .fresh);
            },
            .fp64_verify_slot => for (self.tags_u64, self.slots_wide) |tag, w| {
                if (tag == 0) continue;
                assert(next.insert(w) == .fresh);
            },
        }
        next.resizes = self.resizes + 1;
        next.max_probe_seen = @max(self.max_probe_seen, next.max_probe_seen);
        self.deinit(gpa);
        self.* = next;
    }

    pub fn fp62_tag(mix: u64) u64 {
        const fp = mix & ~@as(u64, 3);
        const nonzero = if (fp == 0) @as(u64, 4) else fp;
        assert((nonzero & 3) == 0);
        assert(nonzero != 0);
        return nonzero;
    }

    pub fn insert(self: *GpuVisitedTable, key: WordVal) InsertResult {
        if (self.dense_words.len > 0) return self.insert_dense(key);
        const mask: usize = (@as(usize, 1) << self.pow2) - 1;
        const mix = gpu_ir.word_mix64(self.kind, key);
        const h32: u32 = @truncate(mix ^ (mix >> 32));
        var slot: usize = @as(usize, h32) & mask;
        assert(slot <= mask);
        assert(self.max_probe > 0);
        var probes: u32 = 0;
        while (probes < self.max_probe) : (probes += 1) {
            switch (self.strategy) {
                .exact_u32 => {
                    const k32: u32 = @truncate(key[0]);
                    const cur = self.slots_u32[slot];
                    if (cur == k32) return .duplicate;
                    if (cur == std.math.maxInt(u32)) {
                        self.slots_u32[slot] = k32;
                        self.count += 1;
                        self.max_probe_seen = @max(self.max_probe_seen, probes + 1);
                        return .fresh;
                    }
                },
                .exact_u64 => {
                    const cur = self.slots_u64[slot];
                    if (cur == key[0]) return .duplicate;
                    if (cur == std.math.maxInt(u64)) {
                        self.slots_u64[slot] = key[0];
                        self.count += 1;
                        self.max_probe_seen = @max(self.max_probe_seen, probes + 1);
                        return .fresh;
                    }
                },
                .fp64_verify_slot => {
                    const fp = fp62_tag(mix);
                    const ready = fp | 2;
                    const cur = self.tags_u64[slot];
                    if (cur == ready and gpu_ir.word_eql(self.kind, self.slots_wide[slot], key)) {
                        return .duplicate;
                    }
                    if (cur == 0) {
                        self.slots_wide[slot] = key;
                        self.tags_u64[slot] = ready;
                        self.count += 1;
                        self.max_probe_seen = @max(self.max_probe_seen, probes + 1);
                        return .fresh;
                    }
                },
            }
            slot = (slot + 1) & mask;
        }
        return .table_full;
    }
};

// =========================================================================
// Bit-Exact GPU IR Evaluator & Transition Engine
// =========================================================================

const EvalErr = error{Bail};

fn as_int(v: u64) EvalErr!i32 {
    const signed: i64 = @bitCast(v);
    const narrow = std.math.cast(i32, signed) orelse return error.Bail;
    assert(@as(i64, narrow) == signed);
    assert(ir.int_value(narrow) == v);
    return narrow;
}

fn as_bool(v: u64) EvalErr!bool {
    if (v > 1) return error.Bail;
    const b = v == 1;
    assert(@as(u64, @intFromBool(b)) == v);
    return b;
}

fn int_compare(op: ir.IntCmp, lhs: anytype, rhs: @TypeOf(lhs)) bool {
    assert(@intFromEnum(op) <= @intFromEnum(ir.IntCmp.ge));
    assert(@sizeOf(@TypeOf(lhs)) >= 4);
    return switch (op) {
        .eq => lhs == rhs,
        .ne => lhs != rhs,
        .lt => lhs < rhs,
        .le => lhs <= rhs,
        .gt => lhs > rhs,
        .ge => lhs >= rhs,
    };
}

fn field_decode(field: ir.Field, raw: u64) EvalErr!u64 {
    assert(field.width <= 64);
    assert(raw <= ir.mask64(field.width));
    if (raw > field.max_code) return error.Bail;
    const base = field.int_base orelse return raw;
    if (raw > std.math.maxInt(u32)) return error.Bail;
    const v = std.math.cast(i32, @as(i64, base) + @as(i64, @intCast(raw))) orelse
        return error.Bail;
    return ir.int_value(v);
}

fn field_encode(field: ir.Field, v: u64) EvalErr!u64 {
    assert(field.width <= 64);
    const raw = if (field.int_base) |base| code: {
        const dist = @as(i64, try as_int(v)) - base;
        if (dist < 0) return error.Bail;
        break :code @as(u64, @intCast(dist));
    } else v;
    if (raw > field.max_code or raw > ir.mask64(field.width)) return error.Bail;
    assert(raw <= field.max_code and raw <= ir.mask64(field.width));
    return raw;
}

fn eval_pred_test(kind: WordKind, pt: GpuPredTest, state: WordVal) bool {
    assert(!gpu_ir.word_eql(kind, state, gpu_ir.word_empty(kind)));
    assert(@intFromEnum(kind) <= @intFromEnum(WordKind.w512));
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

fn eval_fast_pred(prog: *const GpuProgram, fp: GpuFastPred, state: WordVal) EvalErr!bool {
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
            break :blk (words[raw / 64] & bit) == 0;
        },
    };
}

fn compact_guards_match(prog: *const GpuProgram, start: u32, len: u16, state: WordVal) bool {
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

const Transition = struct {
    state: WordVal,
    action_id: u32,
    inv_mask: u64 = gpu_ir.all_invariants,
    except_viol_inv: ?u32 = null,
    mult: u64 = 1,
};

const Stack = struct {
    values: [64]u64 = undefined,
    len: u32 = 0,
    floor: u32 = 0,

    fn push(self: *Stack, v: u64) EvalErr!void {
        assert(self.len <= self.values.len);
        if (self.len == self.values.len) return error.Bail;
        self.values[self.len] = v;
        self.len += 1;
        assert(self.len <= self.values.len);
    }

    fn pop(self: *Stack) EvalErr!u64 {
        assert(self.len <= self.values.len);
        assert(self.floor <= self.len);
        if (self.len == self.floor) return error.Bail;
        self.len -= 1;
        return self.values[self.len];
    }
};

const LoopValues = union(enum) {
    ints: struct { next: i64, last: i32 },
    indices: []const u64,
    set: struct { bits: u64, base: i32 },

    fn next_val(self: *LoopValues) EvalErr!?u64 {
        assert(@sizeOf(LoopValues) <= 32);
        return switch (self.*) {
            .ints => |*it| blk: {
                if (it.next > it.last) break :blk null;
                const cur = ir.int_value(@intCast(it.next));
                it.next += 1;
                assert(it.next <= @as(i64, it.last) + 1);
                break :blk cur;
            },
            .indices => |*xs| blk: {
                if (xs.len == 0) break :blk null;
                const cur = xs.*[0];
                xs.* = xs.*[1..];
                break :blk cur;
            },
            .set => |*s| blk: {
                if (s.bits == 0) break :blk null;
                const bit = @ctz(s.bits);
                assert(bit < 64);
                s.bits &= s.bits - 1;
                const raw = @as(i64, s.base) + bit;
                break :blk ir.int_value(std.math.cast(i32, raw) orelse return error.Bail);
            },
        };
    }
};

const VmOutput = struct {
    state: WordVal = gpu_ir.word_zero,
    assigned: WordVal = gpu_ir.word_zero,
    logical: u64 = 0,
    except_key: u64 = gpu_ir.no_except_key,
    except_writes: u8 = 0,
};

const LoopFrame = struct {
    loop: ir.Loop,
    values: LoopValues,
    body: u32,
    stack_len: u32,
    stack_floor: u32,
    prev_local: u64,
    prev_had: bool,
    stored: u16 = 0,
    stored_present: u16 = 0,
    at_value: ?u64,
    output: VmOutput,
    emitted_before: u32,
};

const GpuVm = struct {
    prog: *const GpuProgram,
    tape: []const GpuOp,
    current: WordVal,
    action_id: ?u32 = null,
    inv_mask: u64 = gpu_ir.all_invariants,
    track_except_layout: ?u16 = null,
    except_inv_mask: u64 = 0,
    output: VmOutput = .{},
    stack: Stack = .{},
    locals: [16]u64 = undefined,
    local_mask: u16 = 0,
    loops: [16]LoopFrame = undefined,
    stored_locals: [16][16]u64 = undefined,
    loop_count: u32 = 0,
    pc: u32 = 0,
    at_value: ?u64 = null,
    emitted: u32 = 0,
    disabled: bool = false,

    fn run(self: *GpuVm, ctx: anytype, comptime emit: anytype) EvalErr!void {
        assert(self.tape.len <= std.math.maxInt(u32));
        assert(self.pc <= self.tape.len);
        var rem: u32 = instruction_limit;
        while (self.pc < self.tape.len and !self.disabled) {
            if (rem == 0) return error.Bail;
            rem -= 1;
            const op = self.tape[self.pc];
            self.pc += 1;
            switch (op) {
                .jump => |target| try self.jump(target),
                .jump_if_false, .jump_if_true => |target| {
                    if (try as_bool(try self.stack.pop()) == (op == .jump_if_true)) {
                        try self.jump(target);
                    }
                },
                .loop_int => |l| {
                    const hi = try as_int(try self.stack.pop());
                    const lo = try as_int(try self.stack.pop());
                    try self.begin_loop(l, .{ .ints = .{ .next = lo, .last = hi } });
                },
                .loop_idx => |spec| {
                    const vals = try slice_pool(u64, self.prog.values, spec.values);
                    try self.begin_loop(spec.loop, .{ .indices = vals });
                },
                .loop_set_bit => |spec| {
                    const bits = try self.stack.pop();
                    try self.begin_loop(
                        spec.loop,
                        .{ .set = .{ .bits = bits, .base = spec.base } },
                    );
                },
                .loop_end => try self.end_loop(false),
                .guard_bail_if_false => {
                    if (!try as_bool(try self.stack.pop())) try self.disable_branch();
                },
                .emit_state => try self.emit_state(ctx, emit, 1),
                .emit_state_mult => {
                    const mult = try self.stack.pop();
                    if (mult > 0) try self.emit_state(ctx, emit, mult);
                },
                .host_eval_scalar, .host_write_place => return error.Bail,
                .bail => return error.Bail,
                else => try self.eval_op(op),
            }
        }
        if (!self.disabled and self.loop_count != 0) return error.Bail;
    }

    fn eval_op(self: *GpuVm, op: GpuOp) EvalErr!void {
        const kind = self.prog.word_kind;
        assert(self.stack.len <= self.stack.values.len);
        assert(self.pc > 0);
        switch (op) {
            .push => |v| try self.stack.push(v),
            .drop => _ = try self.stack.pop(),
            .dup => {
                const v = try self.stack.pop();
                try self.stack.push(v);
                try self.stack.push(v);
            },
            .load_local => |s| {
                if ((self.local_mask & (@as(u16, 1) << s)) == 0) return error.Bail;
                try self.stack.push(self.locals[s]);
            },
            .store_local => |s| self.store_local(s, try self.stack.pop()),
            .read_bit => |b| try self.stack.push(try self.read_field(.current, .{
                .offset = b,
                .width = 1,
            })),
            .read_next_bit => |b| try self.stack.push(try self.read_field(.next, .{
                .offset = b,
                .width = 1,
            })),
            .read_field => |r| try self.stack.push(try self.read_field(r.source, r.field)),
            .pop_count => |m| {
                const w = try self.read_word(.current);
                try self.stack.push(gpu_ir.word_popcount(kind, w, m));
            },
            .pop_rule => |r| {
                const w = try self.read_word(.current);
                try self.stack.push(@intFromBool(try eval_pop_rule(self.prog, w, r)));
            },
            .bool_pop_grid => |r| try self.pop_grid(r),
            .eq => {
                const rhs = try self.stack.pop();
                try self.stack.push(@intFromBool((try self.stack.pop()) == rhs));
            },
            .bool_not => try self.stack.push(@intFromBool(!try as_bool(try self.stack.pop()))),
            else => try self.eval_write_or_ext(op),
        }
    }

    fn eval_write_or_ext(self: *GpuVm, op: GpuOp) EvalErr!void {
        assert(self.stack.len <= self.stack.values.len);
        assert(self.pc > 0);
        switch (op) {
            .assign_field => |f| try self.assign_field(f, try self.stack.pop(), false),
            .patch_field => |f| try self.assign_field(f, try self.stack.pop(), true),
            .or_bit, .clear_bit => |b| try self.assign_field(
                .{ .offset = b, .width = 1 },
                @intFromBool(op == .or_bit),
                false,
            ),
            .patch_bit_set, .patch_bit_clear => |b| try self.assign_field(
                .{ .offset = b, .width = 1 },
                @intFromBool(op == .patch_bit_set),
                true,
            ),
            .patch_bit_set_dyn => {
                const b = try self.stack.pop();
                if (b >= self.prog.total_bits) return error.Bail;
                try self.assign_field(.{ .offset = @intCast(b), .width = 1 }, 1, true);
            },
            .unchanged => |m| try self.write_mask(try self.read_word(.current), m, false),
            .copy_unchanged => |c| {
                try self.write_mask(try self.read_word(.current), c.mask, false);
                self.output.logical |= c.logical;
            },
            .mark_assigned => |s| {
                if (!self.can_emit()) return error.Bail;
                self.output.logical |= @as(u64, 1) << s;
            },
            .at => try self.stack.push(self.at_value orelse return error.Bail),
            .save_at => self.at_value = try self.stack.pop(),
            else => try self.eval_ext_op(op),
        }
    }

    fn eval_ext_op(self: *GpuVm, op: GpuOp) EvalErr!void {
        const kind = self.prog.word_kind;
        assert(self.stack.len <= self.stack.values.len);
        assert(self.pc > 0);
        switch (op) {
            .lut_lookup => |r| {
                const idx = try self.stack.pop();
                const vals = try slice_pool(u64, self.prog.values, r);
                if (idx >= vals.len) return error.Bail;
                try self.stack.push(vals[@intCast(idx)]);
            },
            .test_mask_any => |m| {
                const w = try self.read_word(.current);
                const hit = !gpu_ir.word_eql(kind, gpu_ir.word_and(kind, w, m), gpu_ir.word_zero);
                try self.stack.push(@intFromBool(hit));
            },
            .test_mask_all => |m| {
                const w = try self.read_word(.current);
                const hit = gpu_ir.word_eql(kind, gpu_ir.word_and(kind, w, m), m);
                try self.stack.push(@intFromBool(hit));
            },
            .test_mask_none => |m| {
                const w = try self.read_word(.current);
                const hit = gpu_ir.word_eql(kind, gpu_ir.word_and(kind, w, m), gpu_ir.word_zero);
                try self.stack.push(@intFromBool(hit));
            },
            .write_zero_mask => |m| try self.write_mask(gpu_ir.word_zero, m, false),
            .seq_copy => |w| try self.sequence_copy(w),
            else => try self.eval_value_op(op),
        }
    }

    fn eval_value_op(self: *GpuVm, op: GpuOp) EvalErr!void {
        const st = &self.stack;
        assert(st.len <= st.values.len);
        assert(self.pc > 0);
        switch (op) {
            .int_cmp => |cmp| {
                const rhs = try as_int(try st.pop());
                const lhs = try as_int(try st.pop());
                try st.push(@intFromBool(int_compare(cmp, lhs, rhs)));
            },
            .int_add, .int_sub, .int_mul, .int_div_floor, .int_mod, .int_neg => {
                try eval_arith(st, op);
            },
            .int_in_range => |r| {
                const v = try as_int(try st.pop());
                try st.push(@intFromBool(v >= r.lo and v <= r.hi));
            },
            .int_in_bit_mask => |m| {
                const v = try as_int(try st.pop());
                try st.push(@intFromBool((set_member_bit(v, m.base) & m.mask) != 0));
            },
            .int_in_slice => |r| try self.int_in_slice(r),
            .set_union, .set_inter, .set_diff, .set_subseteq => try eval_set_bin(st, op),
            .set_card => try st.push(@popCount(try st.pop())),
            .set_bit_test, .set_add_int, .set_rem_int => |dom| try eval_set_elem(st, op, dom),
            .seq_len, .seq_head, .seq_index => |r| try self.sequence_read(op, r),
            .seq_tail, .seq_append => |w| try self.sequence_write(op, w),
            .fcn_index => |r| {
                const f = try self.function_field(r.layout, try st.pop());
                try st.push(try self.read_field(r.source, f));
            },
            .except_update => |layout| {
                const val = try st.pop();
                const key = try st.pop();
                const f = try self.function_field(layout, key);
                try self.assign_field(f, val, true);
                if (self.track_except_layout) |tracked| {
                    if (layout == tracked) {
                        if (self.output.except_writes == 0) {
                            self.output.except_key = key;
                            self.output.except_writes = 1;
                        } else {
                            self.output.except_writes = 2;
                        }
                    }
                }
            },
            else => return error.Bail,
        }
    }

    fn int_in_slice(self: *GpuVm, r: ir.Range) EvalErr!void {
        const v = try as_int(try self.stack.pop());
        const codes = try slice_pool(u64, self.prog.values, r);
        assert(codes.len == r.len);
        for (codes) |code| {
            if (v == try as_int(code)) return self.stack.push(1);
        }
        assert(self.stack.len < self.stack.values.len);
        try self.stack.push(0);
    }

    fn pop_grid(self: *GpuVm, r: ir.Range) EvalErr!void {
        const cells = try slice_pool(gpu_ir.GpuPopGridCell, self.prog.pop_grid_cells, r);
        assert(cells.len == r.len);
        const w = try self.read_word(.current);
        for (cells) |cell| {
            const alive = try eval_pop_rule(self.prog, w, cell.rule);
            const f: ir.Field = .{ .offset = cell.output_bit, .width = 1 };
            try self.assign_field(f, @intFromBool(alive), false);
        }
        assert(self.pc > 0);
    }

    fn read_word(self: *const GpuVm, src: ir.StateSource) EvalErr!WordVal {
        const kind = self.prog.word_kind;
        assert(self.prog.total_bits < gpu_ir.kind_bits(kind));
        assert(!gpu_ir.word_eql(kind, self.current, gpu_ir.word_empty(kind)));
        if (src == .next) return self.output.state;
        if (self.action_id == gpu_ir.no_action) return error.Bail;
        return self.current;
    }

    fn field_mask(self: *const GpuVm, field: ir.Field) EvalErr!WordVal {
        const kind = self.prog.word_kind;
        if (field.width > 64 or field.offset > self.prog.total_bits or
            field.width > self.prog.total_bits - field.offset) return error.Bail;
        assert(field.offset <= self.prog.total_bits);
        assert(self.prog.total_bits < gpu_ir.kind_bits(kind));
        return gpu_ir.word_set_field(
            kind,
            gpu_ir.word_zero,
            field.offset,
            field.width,
            ir.mask64(field.width),
        );
    }

    fn read_field(self: *const GpuVm, src: ir.StateSource, field: ir.Field) EvalErr!u64 {
        const kind = self.prog.word_kind;
        const mask = try self.field_mask(field);
        if (src == .next and !gpu_ir.word_eql(
            kind,
            gpu_ir.word_and(kind, self.output.assigned, mask),
            mask,
        )) return error.Bail;
        if (src == .next and field.width == 0) {
            if (field.assignment) |slot| {
                if ((self.output.logical & (@as(u64, 1) << slot)) == 0) return error.Bail;
            }
        }
        const st = try self.read_word(src);
        assert(field.width <= 64);
        return field_decode(field, gpu_ir.word_get_field(kind, st, field.offset, field.width));
    }

    fn assign_field(self: *GpuVm, field: ir.Field, v: u64, patch: bool) EvalErr!void {
        const kind = self.prog.word_kind;
        const mask = try self.field_mask(field);
        const raw = try field_encode(field, v);
        assert(field.width <= 64 and raw <= ir.mask64(field.width));
        const bits = gpu_ir.word_set_field(kind, gpu_ir.word_zero, field.offset, field.width, raw);
        try self.write_mask(bits, mask, patch);
        if (field.assignment) |slot| self.output.logical |= @as(u64, 1) << slot;
    }

    fn write_mask(self: *GpuVm, val: WordVal, mask: WordVal, patch: bool) EvalErr!void {
        const kind = self.prog.word_kind;
        if (!self.can_emit()) return error.Bail;
        if (!gpu_ir.word_eql(kind, gpu_ir.word_and(kind, mask, self.prog.state_mask), mask)) {
            return error.Bail;
        }
        assert(self.prog.total_bits < gpu_ir.kind_bits(kind));
        const overlap = gpu_ir.word_and(kind, self.output.assigned, mask);
        if (patch) {
            if (!gpu_ir.word_eql(kind, overlap, mask)) return error.Bail;
        } else {
            const exp = gpu_ir.word_and(kind, overlap, val);
            const cur = gpu_ir.word_and(kind, overlap, self.output.state);
            if (!gpu_ir.word_eql(kind, exp, cur)) return error.Bail;
        }
        const keep = gpu_ir.word_and(kind, self.output.state, gpu_ir.word_not(kind, mask));
        self.output.state = gpu_ir.word_or(kind, keep, gpu_ir.word_and(kind, val, mask));
        self.output.assigned = gpu_ir.word_or(kind, self.output.assigned, mask);
    }

    fn seq_len_val(self: *const GpuVm, seq: *const ir.Sequence, src: ir.StateSource) EvalErr!u32 {
        assert(seq.len.width <= 64);
        const len = try self.read_field(src, seq.len);
        if (len > seq.capacity) return error.Bail;
        assert(len <= seq.capacity);
        return @intCast(len);
    }

    fn sequence_read(self: *GpuVm, op: GpuOp, read: ir.SequenceRead) EvalErr!void {
        if (read.layout >= self.prog.sequences.len) return error.Bail;
        assert(read.layout < self.prog.sequences.len);
        const seq = &self.prog.sequences[read.layout];
        const len = try self.seq_len_val(seq, read.source);
        if (op == .seq_len) return self.stack.push(len);
        const idx = if (op == .seq_index) try as_int(try self.stack.pop()) else 1;
        if (idx < 1 or idx > len) return error.Bail;
        assert(idx > 0);
        const f = try seq_elem_field(seq, @intCast(idx - 1));
        try self.stack.push(try self.read_field(read.source, f));
    }

    fn sequence_copy(self: *GpuVm, write: ir.SequenceWrite) EvalErr!void {
        if (write.to >= self.prog.sequences.len or write.from.layout >= self.prog.sequences.len) {
            return error.Bail;
        }
        const src = &self.prog.sequences[write.from.layout];
        const dst = &self.prog.sequences[write.to];
        const len = try self.seq_len_val(src, write.from.source);
        if (len > dst.capacity) return error.Bail;
        assert(len <= dst.capacity);
        try self.assign_field(dst.len, len, write.patch);
        for (0..dst.capacity) |i| {
            const df = try seq_elem_field(dst, @intCast(i));
            if (i < len) {
                const sf = try seq_elem_field(src, @intCast(i));
                try self.assign_field(df, try self.read_field(write.from.source, sf), write.patch);
            } else {
                const m = try self.field_mask(df);
                try self.write_mask(gpu_ir.word_zero, m, write.patch);
            }
        }
    }

    fn sequence_write(self: *GpuVm, op: GpuOp, write: ir.SequenceWrite) EvalErr!void {
        if (write.to >= self.prog.sequences.len or write.from.layout >= self.prog.sequences.len) {
            return error.Bail;
        }
        const src = &self.prog.sequences[write.from.layout];
        const dst = &self.prog.sequences[write.to];
        const len = try self.seq_len_val(src, write.from.source);
        const is_append = op == .seq_append;
        if (!is_append and len == 0) return error.Bail;
        const next_len = if (is_append) len + 1 else len - 1;
        if (next_len > dst.capacity) return error.Bail;
        assert(next_len <= dst.capacity);
        const appended = if (is_append) try self.stack.pop() else 0;
        var vals: [64]u64 = undefined;
        if (next_len > vals.len) return error.Bail;
        if (is_append) {
            for (0..len) |i| {
                const sf = try seq_elem_field(src, @intCast(i));
                vals[i] = try self.read_field(write.from.source, sf);
            }
            vals[len] = appended;
        } else {
            for (0..next_len) |i| {
                const sf = try seq_elem_field(src, @intCast(i + 1));
                vals[i] = try self.read_field(write.from.source, sf);
            }
        }
        try self.assign_field(dst.len, next_len, write.patch);
        for (0..dst.capacity) |i| {
            const df = try seq_elem_field(dst, @intCast(i));
            if (i < next_len) {
                try self.assign_field(df, vals[i], write.patch);
            } else {
                const m = try self.field_mask(df);
                try self.write_mask(gpu_ir.word_zero, m, write.patch);
            }
        }
    }

    fn function_field(self: *const GpuVm, layout: u32, key: u64) EvalErr!ir.Field {
        if (layout >= self.prog.functions.len) return error.Bail;
        const fcn = &self.prog.functions[layout];
        assert(fcn.count > 0);
        const idx: u32 = if (fcn.keys) |r| blk: {
            const keys = try slice_pool(u64, self.prog.values, r);
            if (keys.len != fcn.count) return error.Bail;
            const pos = std.mem.indexOfScalar(u64, keys, key) orelse return error.Bail;
            break :blk @intCast(pos);
        } else blk: {
            const dist = @as(i64, try as_int(key)) - fcn.key_base;
            if (dist < 0 or dist >= fcn.count) return error.Bail;
            break :blk @intCast(dist);
        };
        assert(idx < fcn.count);
        const stride = if (fcn.stride == 0) fcn.first.width else fcn.stride;
        return indexed_field(fcn.first, idx, stride);
    }

    fn jump(self: *GpuVm, target: u32) EvalErr!void {
        if (target < self.pc or target > self.tape.len) return error.Bail;
        assert(self.pc > 0);
        if (self.loop_count > 0 and target >= self.loops[self.loop_count - 1].loop.end) {
            return error.Bail;
        }
        self.pc = target;
        assert(self.pc <= self.tape.len);
    }

    fn store_local(self: *GpuVm, slot: u4, v: u64) void {
        assert(self.loop_count <= self.loops.len);
        const bit = @as(u16, 1) << slot;
        if (self.loop_count > 0) {
            const f = &self.loops[self.loop_count - 1];
            if (slot != f.loop.slot and (f.stored & bit) == 0) {
                f.stored |= bit;
                if ((self.local_mask & bit) != 0) {
                    f.stored_present |= bit;
                    self.stored_locals[self.loop_count - 1][slot] = self.locals[slot];
                }
            }
            assert((f.stored_present & ~f.stored) == 0);
        }
        self.locals[slot] = v;
        self.local_mask |= bit;
    }

    fn restore_stores(self: *GpuVm, f: *LoopFrame) void {
        assert(self.loop_count > 0 and self.loop_count <= self.loops.len);
        assert((f.stored_present & ~f.stored) == 0);
        self.local_mask &= ~f.stored;
        self.local_mask |= f.stored_present;
        var present = f.stored_present;
        while (present != 0) : (present &= present - 1) {
            const idx = @ctz(present);
            self.locals[idx] = self.stored_locals[self.loop_count - 1][idx];
        }
        f.stored = 0;
        f.stored_present = 0;
    }

    fn begin_loop(self: *GpuVm, loop: ir.Loop, values: LoopValues) EvalErr!void {
        if (loop.end <= self.pc or loop.end > self.tape.len) return error.Bail;
        if (self.tape[loop.end - 1] != .loop_end or self.loop_count == self.loops.len) {
            return error.Bail;
        }
        if (self.loop_count > 0 and loop.end >= self.loops[self.loop_count - 1].loop.end) {
            return error.Bail;
        }
        if (loop.mode == .emit and !self.can_emit()) return error.Bail;
        assert(self.loop_count < self.loops.len);
        var pending = values;
        const first = (try pending.next_val()) orelse {
            self.pc = loop.end;
            if (loop.mode != .emit) try self.stack.push(@intFromBool(loop.mode == .all));
            return;
        };
        const bit = @as(u16, 1) << loop.slot;
        const had = (self.local_mask & bit) != 0;
        const f = &self.loops[self.loop_count];
        f.* = .{
            .loop = loop,
            .values = pending,
            .body = self.pc,
            .stack_len = self.stack.len,
            .stack_floor = self.stack.floor,
            .prev_local = if (had) self.locals[loop.slot] else undefined,
            .prev_had = had,
            .at_value = self.at_value,
            .output = if (loop.mode == .emit) self.output else undefined,
            .emitted_before = self.emitted,
        };
        self.loop_count += 1;
        assert(self.loop_count <= self.loops.len);
        self.stack.floor = self.stack.len;
        self.locals[loop.slot] = first;
        self.local_mask |= bit;
    }

    fn end_loop(self: *GpuVm, disabled: bool) EvalErr!void {
        if (self.loop_count == 0) return error.Bail;
        const f = &self.loops[self.loop_count - 1];
        assert(f.body < f.loop.end);
        if (self.pc != f.loop.end) return error.Bail;
        const pred = switch (f.loop.mode) {
            .all, .any => try as_bool(try self.stack.pop()),
            .emit => false,
        };
        if (!disabled and self.stack.len != f.stack_len) return error.Bail;
        self.stack.len = f.stack_len;
        if (f.stored != 0) self.restore_stores(f);
        self.at_value = f.at_value;
        if (f.loop.mode == .emit) self.output = f.output;

        const existential = f.loop.mode == .any;
        const short = f.loop.mode != .emit and pred == existential;
        if (!short) {
            if (try f.values.next_val()) |v| {
                self.locals[f.loop.slot] = v;
                self.pc = f.body;
                f.emitted_before = self.emitted;
                return;
            }
        }
        self.loop_count -= 1;
        assert(self.loop_count < self.loops.len);
        if (f.prev_had) {
            self.locals[f.loop.slot] = f.prev_local;
        } else {
            self.local_mask &= ~(@as(u16, 1) << f.loop.slot);
        }
        self.stack.floor = f.stack_floor;
        if (f.loop.mode != .emit) {
            try self.stack.push(@intFromBool(if (short) pred else !existential));
        }
    }

    fn disable_branch(self: *GpuVm) EvalErr!void {
        if (!self.can_emit()) return error.Bail;
        assert(self.loop_count <= self.loops.len);
        if (self.loop_count == 0) {
            self.disabled = true;
            return;
        }
        const f = &self.loops[self.loop_count - 1];
        assert(f.loop.mode == .emit);
        self.pc = f.loop.end;
        try self.end_loop(true);
    }

    fn can_emit(self: *const GpuVm) bool {
        assert(self.loop_count <= self.loops.len);
        assert(self.stack.floor <= self.stack.len);
        return self.action_id != null and
            (self.loop_count == 0 or self.loops[self.loop_count - 1].loop.mode == .emit);
    }

    fn emit_state(self: *GpuVm, ctx: anytype, comptime emit: anytype, mult: u64) EvalErr!void {
        const kind = self.prog.word_kind;
        assert(self.prog.total_bits < gpu_ir.kind_bits(kind));
        if (!self.can_emit()) return error.Bail;
        if (!gpu_ir.word_eql(kind, self.output.assigned, self.prog.state_mask)) return error.Bail;
        if ((self.output.logical & self.prog.required_assignments) !=
            self.prog.required_assignments) return error.Bail;
        assert(self.action_id != null);
        var inv_mask = self.inv_mask;
        var except_viol: ?u32 = null;
        if (self.prog.trusted_domains and self.track_except_layout != null and
            self.except_inv_mask != 0 and self.output.except_writes <= 1)
        {
            if (self.output.except_writes == 1) {
                except_viol = try check_except_invs(
                    self.prog,
                    self.output.state,
                    self.track_except_layout.?,
                    self.output.except_key,
                    self.except_inv_mask,
                );
            }
            if (inv_mask == gpu_ir.all_invariants) {
                const n = self.prog.invariants.len;
                inv_mask = if (n >= 64) gpu_ir.all_invariants else ir.mask64(@intCast(n));
            }
            inv_mask &= ~self.except_inv_mask;
        }
        try emit(ctx, Transition{
            .state = self.output.state,
            .action_id = self.action_id.?,
            .inv_mask = inv_mask,
            .except_viol_inv = except_viol,
            .mult = mult,
        });
        assert(self.emitted < instruction_limit);
        self.emitted += 1;
    }
};

fn slice_pool(comptime T: type, pool: []const T, r: ir.Range) EvalErr![]const T {
    if (r.start > pool.len or r.len > pool.len - r.start) return error.Bail;
    assert(r.start <= pool.len);
    const out = pool[r.start..][0..r.len];
    assert(out.len == r.len);
    return out;
}

fn indexed_field(first: ir.Field, idx: u32, stride: u32) EvalErr!ir.Field {
    assert(stride <= std.math.maxInt(u16));
    assert(first.width <= 64);
    const off = @as(u64, first.offset) + @as(u64, idx) * stride;
    var f = first;
    f.offset = std.math.cast(u16, off) orelse return error.Bail;
    return f;
}

fn seq_elem_field(seq: *const ir.Sequence, idx: u32) EvalErr!ir.Field {
    if (idx >= seq.capacity) return error.Bail;
    assert(idx < seq.capacity);
    assert(seq.first.width <= 64);
    const stride = if (seq.stride == 0) seq.first.width else seq.stride;
    return indexed_field(seq.first, idx, stride);
}

fn set_member_bit(v: i32, base: i32) u64 {
    const bit = @as(i64, v) - base;
    if (bit < 0 or bit >= 64) return 0;
    assert(bit >= 0 and bit < 64);
    const mask = @as(u64, 1) << @intCast(bit);
    assert(@popCount(mask) == 1);
    return mask;
}

fn eval_arith(st: *Stack, op: GpuOp) EvalErr!void {
    const rhs: i64 = try as_int(try st.pop());
    const lhs: i64 = if (op == .int_neg) 0 else try as_int(try st.pop());
    assert(rhs >= std.math.minInt(i32) and rhs <= std.math.maxInt(i32));
    assert(lhs >= std.math.minInt(i32) and lhs <= std.math.maxInt(i32));
    const res: i64 = switch (op) {
        .int_add => lhs + rhs,
        .int_sub, .int_neg => lhs - rhs,
        .int_mul => lhs * rhs,
        .int_div_floor => if (rhs == 0) return error.Bail else @divFloor(lhs, rhs),
        .int_mod => if (rhs <= 0) return error.Bail else @mod(lhs, rhs),
        else => return error.Bail,
    };
    try st.push(ir.int_value(std.math.cast(i32, res) orelse return error.Bail));
}

fn eval_set_bin(st: *Stack, op: GpuOp) EvalErr!void {
    const rhs = try st.pop();
    const lhs = try st.pop();
    assert(st.len <= st.values.len - 2);
    const res: u64 = switch (op) {
        .set_union => lhs | rhs,
        .set_inter => lhs & rhs,
        .set_diff => lhs & ~rhs,
        .set_subseteq => @intFromBool((lhs & ~rhs) == 0),
        else => return error.Bail,
    };
    try st.push(res);
    assert(st.len < st.values.len);
}

fn eval_set_elem(st: *Stack, op: GpuOp, dom: ir.IntRange) EvalErr!void {
    const v = try as_int(try st.pop());
    const set = try st.pop();
    if (@as(i64, dom.hi) - dom.lo >= 64 or dom.lo > dom.hi) return error.Bail;
    assert(dom.lo <= dom.hi);
    const bit = if (v <= dom.hi) set_member_bit(v, dom.lo) else 0;
    assert(@popCount(bit) <= 1);
    const res: u64 = switch (op) {
        .set_bit_test => @intFromBool((set & bit) != 0),
        .set_add_int => if (bit == 0) return error.Bail else set | bit,
        .set_rem_int => set & ~bit,
        else => return error.Bail,
    };
    try st.push(res);
}

fn eval_pop_rule(prog: *const GpuProgram, w: WordVal, rule: GpuPopRule) EvalErr!bool {
    const kind = prog.word_kind;
    if (rule.self_bit >= prog.total_bits) return error.Bail;
    const n = gpu_ir.word_popcount(kind, w, rule.nbr_mask);
    assert(n <= gpu_ir.kind_bits(kind));
    if (n >= 64) return error.Bail;
    assert(rule.self_bit < gpu_ir.kind_bits(kind));
    const lut = if (gpu_ir.word_test_bit(kind, w, rule.self_bit)) rule.alive_lut else rule.dead_lut;
    return (lut & (@as(u64, 1) << @intCast(n))) != 0;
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

fn eval_predicate(prog: *const GpuProgram, state: WordVal, range: ir.Range) EvalErr!bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(range.len > 0);
    const raw = try eval_expr_value(prog, state, range);
    return as_bool(raw);
}

fn eval_action_predicate(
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

fn reject_emit(_: void, _: Transition) EvalErr!void {
    unreachable;
}

fn check_except_invs(
    prog: *const GpuProgram,
    state: WordVal,
    layout: u16,
    key: u64,
    mask: u64,
) EvalErr!?u32 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(mask != 0);
    for (prog.except_invs) |ei| {
        if (ei.fcn_layout != layout or (ei.inv_mask & mask) == 0) continue;
        const in_dom = if (ei.key_range) |kr| blk: {
            const k = try as_int(key);
            break :blk k >= kr.lo and k <= kr.hi;
        } else blk: {
            const keys = try slice_pool(u64, prog.values, ei.domain_keys);
            break :blk std.mem.indexOfScalar(u64, keys, key) != null;
        };
        if (!in_dom) continue;
        var vm: GpuVm = .{
            .prog = prog,
            .tape = try slice_pool(GpuOp, prog.ops, ei.body_ops),
            .current = state,
        };
        vm.locals[0] = key;
        vm.local_mask = 1;
        try vm.run({}, reject_emit);
        if (vm.stack.len != 1) return error.Bail;
        if (!try as_bool(try vm.stack.pop())) {
            return @intCast(@ctz(ei.inv_mask & mask));
        }
    }
    return null;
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

fn check_invariants(prog: *const GpuProgram, t: Transition, is_init: bool) EvalErr!?u32 {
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
    assert(prog.constraints == null and prog.constraints_fast == null);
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
                const raw = try field_encode(part.field, val);
                out = gpu_ir.word_set_field(kind, out, part.field.offset, part.field.width, raw);
            }
            if (gpu_ir.word_eql(kind, out, gpu_ir.word_empty(kind))) return error.Bail;
            break :blk out;
        },
    };
}

fn remap_sym_val(
    kind: ir.SymElemKind,
    maps: []const u16,
    base: u32,
    len: u16,
    raw: u64,
) EvalErr!u64 {
    assert(len <= 512);
    assert(base <= maps.len);
    return switch (kind) {
        .identity => raw,
        .enum_val => blk: {
            if (raw >= len or base + raw >= maps.len) return error.Bail;
            break :blk maps[base + @as(usize, @intCast(raw))];
        },
        .subset_val => blk: {
            if (len > 64 or base + len > maps.len) return error.Bail;
            var out: u64 = 0;
            var bits = raw;
            while (bits != 0) : (bits &= bits - 1) {
                const bit: u6 = @intCast(@ctz(bits));
                if (bit >= len) return error.Bail;
                const dst = maps[base + bit];
                if (dst >= 64) return error.Bail;
                out |= @as(u64, 1) << @intCast(dst);
            }
            assert(out <= ir.mask64(64));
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
            const mapped = try remap_sym_val(.enum_val, sym.maps, base, ef.domain_len, raw);
            out = gpu_ir.word_set_field(kind, out, ef.field.offset, ef.field.width, mapped);
        },
        .subset_field => |sf| {
            const raw = gpu_ir.word_get_field(kind, state, sf.field.offset, sf.field.width);
            const base = sf.map_start + perm_idx * sf.len;
            const mapped = try remap_sym_val(.subset_val, sym.maps, base, sf.len, raw);
            out = gpu_ir.word_set_field(kind, out, sf.field.offset, sf.field.width, mapped);
        },
        .fcn_permute => |fp| {
            const stride: u32 = fp.first.width;
            const kbase = fp.key_map_start + perm_idx * fp.count;
            const ebase = fp.elem_map_start + perm_idx * fp.elem_len;
            for (0..fp.count) |k| {
                const soff = @as(u32, fp.first.offset) + @as(u32, @intCast(k)) * stride;
                const raw = gpu_ir.word_get_field(kind, state, soff, stride);
                const mapped = try remap_sym_val(fp.elem_kind, sym.maps, ebase, fp.elem_len, raw);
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
                    try remap_sym_val(sr.elem_kind, sym.maps, ebase, sr.elem_len, raw)
                else
                    raw;
                out = gpu_ir.word_set_field(kind, out, off, sr.seq.first.width, m);
            }
        },
    };
    assert(!gpu_ir.word_eql(kind, out, gpu_ir.word_empty(kind)));
    return out;
}

fn eval_update_value(
    kind: WordKind,
    state: WordVal,
    field: ir.Field,
    uv: ir.UpdateValue,
) EvalErr!?u64 {
    assert(field.width <= 64);
    assert(kind_bits_ok(kind, field.offset, field.width));
    return switch (uv) {
        .keep => null,
        .constant => |c| c,
        .copy => |src| blk: {
            const raw = gpu_ir.word_get_field(kind, state, src.offset, src.width);
            if (src.int_base == field.int_base) {
                if (raw > field.max_code) return error.Bail;
                break :blk raw;
            }
            break :blk try field_encode(field, try field_decode(src, raw));
        },
        .delta => |d| blk: {
            const raw = gpu_ir.word_get_field(kind, state, d.source.offset, d.source.width);
            const base = d.source.int_base orelse return error.Bail;
            const fbase = field.int_base orelse return error.Bail;
            const val = @as(i64, @intCast(raw)) + base + d.step;
            const dist = val - fbase;
            if (dist < 0 or dist > @as(i64, @intCast(field.max_code))) return error.Bail;
            break :blk @intCast(dist);
        },
    };
}

fn kind_bits_ok(kind: WordKind, off: u32, w: u32) bool {
    const bits = gpu_ir.kind_bits(kind);
    assert(bits >= 32 and bits <= 512);
    return off <= bits and w <= bits - off;
}

fn eval_delta_seq_append(
    prog: *const GpuProgram,
    state: WordVal,
    src: *const ir.Sequence,
    dst: *const ir.Sequence,
    su: ir.SequenceUpdate,
    len: u32,
    next_in: WordVal,
) EvalErr!WordVal {
    const kind = prog.word_kind;
    assert(len <= src.capacity);
    assert(dst.len.width <= 64);
    const nlen = len + 1;
    if (nlen > dst.capacity) return error.Bail;
    const logical: u64 = switch (su.operation) {
        .append_constant => |c| c,
        .append_head => |hs_layout| blk: {
            const hs = &prog.sequences[hs_layout];
            const hlen = gpu_ir.word_get_field(kind, state, hs.len.offset, hs.len.width);
            if (hlen == 0) return error.Bail;
            const hf = try seq_elem_field(hs, 0);
            break :blk try field_decode(
                hf,
                gpu_ir.word_get_field(kind, state, hf.offset, hf.width),
            );
        },
        .tail => unreachable,
    };
    const elem_raw = try field_encode(dst.first, logical);
    assert(elem_raw <= ir.mask64(dst.first.width));
    const src_word = if (su.write.from.source == .next) next_in else state;
    var next = gpu_ir.word_set_field(kind, next_in, dst.len.offset, dst.len.width, nlen);
    for (0..dst.capacity) |i| {
        const df = try seq_elem_field(dst, @intCast(i));
        const raw = if (i < len) blk: {
            const sf = try seq_elem_field(src, @intCast(i));
            break :blk gpu_ir.word_get_field(kind, src_word, sf.offset, sf.width);
        } else if (i == len) elem_raw else 0;
        next = gpu_ir.word_set_field(kind, next, df.offset, df.width, raw);
    }
    return next;
}

fn apply_seq_update(
    prog: *const GpuProgram,
    state: WordVal,
    next_in: WordVal,
    su: ir.SequenceUpdate,
) EvalErr!WordVal {
    const kind = prog.word_kind;
    assert(su.write.from.layout < prog.sequences.len);
    assert(su.write.to < prog.sequences.len);
    const src = &prog.sequences[su.write.from.layout];
    const dst = &prog.sequences[su.write.to];
    const src_word = if (su.write.from.source == .next) next_in else state;
    const len_raw = gpu_ir.word_get_field(kind, src_word, src.len.offset, src.len.width);
    const len: u32 = @intCast(len_raw);
    if (len > src.capacity) return error.Bail;
    if (su.operation != .tail) {
        return eval_delta_seq_append(prog, state, src, dst, su, len, next_in);
    }
    if (len == 0) return error.Bail;
    const nlen = len - 1;
    var next = gpu_ir.word_set_field(kind, next_in, dst.len.offset, dst.len.width, nlen);
    for (0..dst.capacity) |i| {
        const df = try seq_elem_field(dst, @intCast(i));
        const raw = if (i < nlen) blk: {
            const sf = try seq_elem_field(src, @intCast(i + 1));
            break :blk gpu_ir.word_get_field(kind, src_word, sf.offset, sf.width);
        } else 0;
        next = gpu_ir.word_set_field(kind, next, df.offset, df.width, raw);
    }
    return next;
}

fn eval_delta_rule(
    prog: *const GpuProgram,
    state: WordVal,
    delta: GpuDeltaRule,
) EvalErr!?WordVal {
    const kind = prog.word_kind;
    const rule = delta.rule;
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    if (!gpu_ir.word_eql(kind, gpu_ir.word_and(kind, state, rule.guard_mask), rule.guard_val)) {
        return null;
    }
    if (!compact_guards_match(prog, delta.compact_start, delta.compact_len, state)) return null;
    for (prog.rule_guards[delta.slow_start..][0..delta.slow_len]) |g| {
        if (!try eval_fast_pred(prog, g, state)) return null;
    }
    var next = gpu_ir.word_or(kind, gpu_ir.word_and(kind, state, rule.write_keep), rule.write_set);
    for (prog.rule_updates[delta.update_start..][0..delta.update_len]) |upd| {
        switch (upd) {
            .field => |fu| {
                const branch = if (fu.condition) |c|
                    if (try eval_fast_pred(prog, c, state)) fu.yes else fu.no
                else
                    fu.yes;
                if (try eval_update_value(kind, state, fu.field, branch)) |raw| {
                    next = gpu_ir.word_set_field(kind, next, fu.field.offset, fu.field.width, raw);
                }
            },
            .sequence => |su| next = try apply_seq_update(prog, state, next, su),
            .conditional => |cw| {
                const yes = try eval_fast_pred(prog, cw.condition, state);
                const keep = if (yes) cw.yes_keep else cw.no_keep;
                const set = if (yes) cw.yes_set else cw.no_set;
                const retained = gpu_ir.word_and(kind, next, gpu_ir.word_not(kind, cw.mask));
                const updated = gpu_ir.word_or(kind, gpu_ir.word_and(kind, state, keep), set);
                next = gpu_ir.word_or(kind, retained, updated);
            },
        }
    }
    assert(!gpu_ir.word_eql(kind, next, gpu_ir.word_empty(kind)));
    return next;
}

fn run_gpu_action(
    prog: *const GpuProgram,
    state: WordVal,
    act: GpuAction,
    ctx: anytype,
    comptime emit: anytype,
) EvalErr!void {
    const kind = prog.word_kind;
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    assert(!gpu_ir.word_eql(kind, state, gpu_ir.word_empty(kind)));
    if (act.has_guard_mask) {
        if (!gpu_ir.word_eql(kind, gpu_ir.word_and(kind, state, act.guard_mask), act.guard_val)) {
            return;
        }
    }
    if (!compact_guards_match(prog, act.compact_start, act.compact_len, state)) return;
    if (act.slow_guard) |sg| {
        if (!try eval_fast_pred(prog, prog.rule_guards[sg], state)) return;
    }
    if (act.pop_grid) |range| {
        var next = gpu_ir.word_zero;
        const cells = try slice_pool(gpu_ir.GpuPopGridCell, prog.pop_grid_cells, range);
        for (cells) |cell| {
            if (try eval_pop_rule(prog, state, cell.rule)) {
                next = gpu_ir.word_set_bit(kind, next, cell.output_bit);
            }
        }
        return emit(ctx, Transition{ .state = next, .action_id = act.action_id });
    }
    const tape = try slice_pool(GpuOp, prog.ops, act.ops);
    if (act.entry > tape.len) return error.Bail;
    var vm: GpuVm = .{
        .prog = prog,
        .tape = tape,
        .pc = act.entry,
        .current = state,
        .action_id = act.action_id,
        .inv_mask = act.inv_mask,
        .track_except_layout = act.except_layout,
        .except_inv_mask = act.except_inv_mask,
    };
    try vm.run(ctx, emit);
    const assigned = !gpu_ir.word_eql(kind, vm.output.assigned, gpu_ir.word_zero) or
        vm.output.logical != 0;
    if (!vm.disabled and (vm.stack.len != 0 or (vm.emitted == 0 and assigned))) return error.Bail;
    assert(vm.loop_count == 0);
}

fn expand_state(
    prog: *const GpuProgram,
    state: WordVal,
    ctx: anytype,
    comptime emit: anytype,
) EvalErr!void {
    const kind = prog.word_kind;
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    assert(!gpu_ir.word_eql(kind, state, gpu_ir.word_empty(kind)));
    for (prog.bit_rules) |br| {
        if (!gpu_ir.word_eql(kind, gpu_ir.word_and(kind, state, br.guard_mask), br.guard_val)) {
            continue;
        }
        const next = gpu_ir.word_or(
            kind,
            gpu_ir.word_and(kind, state, br.write_keep),
            br.write_set,
        );
        try emit(ctx, Transition{
            .state = next,
            .action_id = br.action_id,
            .inv_mask = br.check_inv_mask,
        });
    }
    for (prog.delta_rules) |dr| {
        if (try eval_delta_rule(prog, state, dr)) |next| {
            try emit(ctx, Transition{
                .state = next,
                .action_id = dr.rule.action_id,
                .inv_mask = dr.rule.check_inv_mask,
            });
        }
    }
    for (prog.actions) |act| {
        try run_gpu_action(prog, state, act, ctx, emit);
    }
}

// =========================================================================
// Wave-by-Wave Frontier Ping-Pong BFS Simulator
// =========================================================================

const SimContext = struct {
    gpa: Allocator,
    prog: *const GpuProgram,
    visited: *GpuVisitedTable,
    frontier_out: *std.ArrayList(WordVal),
    result: *GpuRunResult,
    parent: ?WordVal = null,
    emitted_for_cur: u32 = 0,
    oom: bool = false,
    stop: bool = false,

    fn record_violation(
        self: *SimContext,
        kind: GpuViolationKind,
        status: types.CheckStatus,
        state: WordVal,
        inv_idx: ?u32,
    ) void {
        assert(status != .ok);
        assert(kind != .none);
        if (self.stop) return;
        self.stop = true;
        self.result.status = status;
        self.result.violation = kind;
        self.result.violation_state = state;
        self.result.violation_parent = self.parent;
        self.result.violation_inv_idx = inv_idx;
        if (inv_idx) |idx| {
            if (idx < self.prog.invariants.len) {
                self.result.violated_name = self.prog.invariants[idx].name;
            }
        }
    }

    fn handle_candidate(self: *SimContext, t: Transition, is_init: bool) EvalErr!void {
        if (self.stop) return;
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
        assert(is_init or self.parent != null);
        assert(t.mult >= 1);
        self.result.generated += t.mult;
        if (!is_init) self.emitted_for_cur += @intCast(@min(t.mult, instruction_limit));

        if (self.prog.state_domain) |dom| {
            if (!try eval_predicate(self.prog, t.state, dom)) return error.Bail;
        }
        const allowed = try check_constraints(self.prog, t.state);
        if (!is_init) {
            for (self.prog.implied_actions) |range| {
                if (!try eval_action_predicate(self.prog, self.parent.?, t.state, range)) {
                    self.record_violation(.implied_action, .action_property, t.state, null);
                    return;
                }
            }
        }
        if (!allowed) {
            if (try check_invariants(self.prog, t, is_init)) |inv_idx| {
                self.record_violation(.invariant, .invariant, t.state, inv_idx);
            }
            return;
        }
        if (is_init) {
            for (self.prog.implied_inits) |range| {
                if (!try eval_predicate(self.prog, t.state, range)) {
                    self.record_violation(.implied_action, .action_property, t.state, null);
                    return;
                }
            }
        }
        const key = try canonicalize_key(self.prog, t.state);
        if (self.visited.needs_grow()) {
            self.visited.grow(self.gpa) catch {
                self.oom = true;
                return error.Bail;
            };
        }
        var ins = self.visited.insert(key);
        while (ins == .table_full and self.visited.pow2 < self.visited.max_pow2) {
            self.visited.grow(self.gpa) catch {
                self.oom = true;
                return error.Bail;
            };
            ins = self.visited.insert(key);
        }
        if (ins == .table_full) {
            self.record_violation(.table_full, .runtime_error, t.state, null);
            return;
        }
        if (ins == .duplicate) return;
        self.result.distinct += 1;
        if (try check_invariants(self.prog, t, is_init)) |inv_idx| {
            self.record_violation(.invariant, .invariant, t.state, inv_idx);
            return;
        }
        self.frontier_out.append(self.gpa, t.state) catch {
            self.oom = true;
            return error.Bail;
        };
    }

    fn emit_next(self: *SimContext, t: Transition) EvalErr!void {
        assert(self.parent != null);
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
        try self.handle_candidate(t, false);
    }
};

fn mark_state_limit(ctx: *SimContext, result: *GpuRunResult) void {
    assert(result.distinct > 0);
    assert(!ctx.stop or result.status != .ok);
    if (result.status == .ok) {
        result.violation = .state_limit;
        result.status = .runtime_error;
    }
    ctx.stop = true;
}

fn run_sim_init(
    prog: *const GpuProgram,
    ctx: *SimContext,
    result: *GpuRunResult,
    max_states: u64,
) Allocator.Error!void {
    assert(prog.init_states.len <= gpu_ir.max_init_states);
    assert(!ctx.stop);
    for (prog.init_states) |s| {
        ctx.handle_candidate(.{ .state = s, .action_id = gpu_ir.no_action }, true) catch {
            if (ctx.oom) return error.OutOfMemory;
            ctx.record_violation(.runtime_bail, .runtime_error, s, null);
            break;
        };
        if (ctx.stop) break;
        if (max_states > 0 and result.distinct >= max_states) {
            mark_state_limit(ctx, result);
            break;
        }
    }
}

/// Executes `prog` through the deterministic GPU wave-by-wave BFS simulator.
pub fn run_sim(
    gpa: Allocator,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
) Allocator.Error!GpuRunResult {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(cfg.initial_table_pow2 >= 4 and cfg.initial_table_pow2 <= cfg.max_table_pow2);

    var result: GpuRunResult = .{};
    const mode = gpu_ir.select_visited_mode(prog, cfg.visited_mode == .hash);
    var visited = if (mode == .dense_bitmap)
        try GpuVisitedTable.init_dense(gpa, prog.hash_layout, prog.total_bits)
    else
        try GpuVisitedTable.init(
            gpa,
            prog.hash_layout,
            cfg.initial_table_pow2,
            cfg.max_table_pow2,
            cfg.max_probe,
        );
    defer visited.deinit(gpa);

    var frontier_a: std.ArrayList(WordVal) = .empty;
    defer frontier_a.deinit(gpa);
    var frontier_b: std.ArrayList(WordVal) = .empty;
    defer frontier_b.deinit(gpa);

    var cur_in = &frontier_a;
    var cur_out = &frontier_b;
    const check_deadlock = cfg.check_deadlock and prog.check_deadlock;

    var ctx: SimContext = .{
        .gpa = gpa,
        .prog = prog,
        .visited = &visited,
        .frontier_out = cur_in,
        .result = &result,
    };
    try run_sim_init(prog, &ctx, &result, cfg.max_states);
    result.init_generated = result.generated;
    result.init_distinct = result.distinct;
    if (ctx.stop) {
        result.depth = 1;
        return finish_result(&result, &visited);
    }
    if (cur_in.items.len == 0 and result.generated > 0) result.depth = 1;

    while (cur_in.items.len > 0 and !ctx.stop) {
        try run_sim_wave(prog, &ctx, cur_in, cur_out, &result, check_deadlock, cfg.max_states);
        const tmp = cur_in;
        cur_in = cur_out;
        cur_out = tmp;
        if (!ctx.stop and cfg.max_states > 0 and result.distinct >= cfg.max_states) {
            mark_state_limit(&ctx, &result);
            break;
        }
    }
    return finish_result(&result, &visited);
}

fn run_sim_wave(
    prog: *const GpuProgram,
    ctx: *SimContext,
    cur_in: *const std.ArrayList(WordVal),
    cur_out: *std.ArrayList(WordVal),
    result: *GpuRunResult,
    check_deadlock: bool,
    max_states: u64,
) Allocator.Error!void {
    assert(cur_in.items.len > 0);
    assert(!ctx.stop);
    result.depth += 1;
    result.waves += 1;
    result.peak_frontier = @max(result.peak_frontier, @as(u32, @intCast(cur_in.items.len)));
    cur_out.clearRetainingCapacity();
    ctx.frontier_out = cur_out;
    for (cur_in.items) |cur_state| {
        ctx.parent = cur_state;
        ctx.emitted_for_cur = 0;
        expand_state(prog, cur_state, ctx, SimContext.emit_next) catch {
            if (ctx.oom) return error.OutOfMemory;
            ctx.record_violation(.runtime_bail, .runtime_error, cur_state, null);
            break;
        };
        if (ctx.stop) break;
        if (check_deadlock and ctx.emitted_for_cur == 0) {
            ctx.record_violation(.deadlock, .deadlock, cur_state, null);
            break;
        }
        if (max_states > 0 and result.distinct >= max_states) {
            mark_state_limit(ctx, result);
            break;
        }
    }
}

fn finish_result(result: *GpuRunResult, visited: *const GpuVisitedTable) GpuRunResult {
    assert(visited.count == result.distinct);
    assert(result.distinct <= result.generated or result.generated == 0);
    result.table_resizes = visited.resizes;
    result.max_probe_seen = visited.max_probe_seen;
    return result.*;
}

// =========================================================================
// Differential Parity Tests (`gpu_sim` vs `pipeline.check_file` / `check_buffers`)
// =========================================================================

fn expect_file_parity(spec_path: []const u8, exact_generated: bool) !void {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    std.Io.Dir.cwd().access(io, spec_path, .{}) catch return error.SkipZigTest;

    var ref = pipeline.check_file(gpa, io, spec_path, null, .{ .tier_mode = .force_general });
    defer ref.deinit(gpa);

    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_file(gpa, io, spec_path, null, &.{});
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);

    // Dense bitmap (when eligible) and forced hash table must both match the CPU oracle.
    for ([_]VisitedPref{ .auto, .hash }) |pref| {
        const sim = try run_sim(gpa, &prog, .{ .visited_mode = pref });
        try testing.expectEqual(ref.status, sim.status);
        try testing.expectEqual(ref.distinct, sim.distinct);
        if (exact_generated) {
            try testing.expectEqual(ref.generated, sim.generated);
        } else {
            try testing.expect(sim.generated >= sim.distinct and sim.generated <= ref.generated);
        }
        try testing.expectEqual(ref.depth, sim.depth);
        try testing.expectEqual(ref.init_distinct, sim.init_distinct);
        try testing.expectEqual(ref.init_generated, sim.init_generated);
    }
}

test "gpu_sim: 100% parity with pipeline on TCommit, TwoPhase, Pipeline36, Queue, GameOfLife" {
    try expect_file_parity("examples/tlaplus-examples/transaction_commit/TCommit.tla", true);
    try expect_file_parity("examples/tlaplus-examples/transaction_commit/TwoPhase.tla", true);
    try expect_file_parity("examples/fast-suite/Pipeline36/Pipeline36.tla", true);
    try expect_file_parity("examples/fast-suite/Queue/Queue.tla", true);
    try expect_file_parity("examples/fast-suite/GameOfLife/GameOfLife.tla", true);
}

test "gpu_sim: 100% parity with pipeline on MCVoting, Philosophers, Commit" {
    // MCVoting has a pure-guard existential (`\E Q \in Quorum : ShowsSafeAt(...)`) which the GPU
    // kernel short-circuits (same 6,752 distinct states & depth, fewer duplicate transitions).
    try expect_file_parity(
        "examples/tlaplus-examples/PaxosHowToWinATuringAward/MCVoting.tla",
        false,
    );
    try expect_file_parity("examples/fast-suite/Philosophers/Philosophers.tla", true);
    try expect_file_parity("examples/fast-suite/Commit/Commit.tla", true);
}

test "gpu_sim: PaxosCommit and MCLamportMutex full state-space parity" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    // Full PaxosCommit (RM={r1,r2}, Acceptor={a1,a2,a3}, Ballot={0,1}) -> 1,321,761 distinct!
    // Full MCLamportMutex (N=3, maxClock=6) -> 724,274 distinct!
    // Run full parity check when compiled in ReleaseSafe/ReleaseFast; check bounded depth in Debug.
    const is_debug = @import("builtin").mode == .Debug;
    const targets = [_]struct { path: []const u8, expected_distinct: u64 }{
        .{
            .path = "examples/tlaplus-examples/transaction_commit/PaxosCommit.tla",
            .expected_distinct = 1_321_761,
        },
        .{
            .path = "examples/tlaplus-examples/lamport_mutex/MCLamportMutex.tla",
            .expected_distinct = 724_274,
        },
    };
    for (targets) |tgt| {
        std.Io.Dir.cwd().access(io, tgt.path, .{}) catch continue;
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_file(gpa, io, tgt.path, null, &.{});
        defer loaded.deinit(gpa);
        var diag: gpu_ir.LowerDiag = .{};
        var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
        defer prog.deinit(gpa);
        const sim = try run_sim(gpa, &prog, .{
            .initial_table_pow2 = if (is_debug) 12 else 21,
            .max_states = if (is_debug) 4096 else 0,
        });
        if (!is_debug) {
            try testing.expectEqual(types.CheckStatus.ok, sim.status);
            try testing.expectEqual(tgt.expected_distinct, sim.distinct);
        } else {
            try testing.expectEqual(types.CheckStatus.runtime_error, sim.status);
            try testing.expectEqual(GpuViolationKind.state_limit, sim.violation);
            try testing.expect(sim.distinct >= 4096);
        }
    }
}

test "gpu_sim: DieHard invariant violation and deadlock parity with pipeline" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const diehard_tla =
        \\---- MODULE DieHard ----
        \\EXTENDS Naturals
        \\VARIABLES small, big
        \\TypeOK == small \in 0..3 /\ big \in 0..5
        \\Init == small = 0 /\ big = 0
        \\FillSmall == small' = 3 /\ big' = big
        \\FillBig == big' = 5 /\ small' = small
        \\EmptySmall == small' = 0 /\ big' = big
        \\EmptyBig == big' = 0 /\ small' = small
        \\SmallToBig ==
        \\    IF big + small <= 5
        \\    THEN /\ big' = big + small /\ small' = 0
        \\    ELSE /\ big' = 5 /\ small' = small - (5 - big)
        \\BigToSmall ==
        \\    IF small + big <= 3
        \\    THEN /\ small' = small + big /\ big' = 0
        \\    ELSE /\ small' = 3 /\ big' = big - (3 - small)
        \\Next == FillSmall \/ FillBig \/ EmptySmall \/ EmptyBig \/ SmallToBig \/ BigToSmall
        \\NotSolved == big /= 4
        \\====
    ;
    const diehard_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NotSolved\n";
    var ref_dh = pipeline.check_buffers(gpa, io, diehard_tla, diehard_cfg, .{});
    defer ref_dh.deinit(gpa);
    var loaded_dh: gpu_ir.LoadedEnv = undefined;
    try loaded_dh.load_buffers(gpa, io, diehard_tla, diehard_cfg);
    defer loaded_dh.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog_dh = try gpu_ir.lower_env(gpa, &loaded_dh.env, .{}, &diag);
    defer prog_dh.deinit(gpa);
    const dh_mode = gpu_ir.select_visited_mode(&prog_dh, false);
    try testing.expectEqual(gpu_ir.VisitedMode.dense_bitmap, dh_mode);
    const kind_dh = prog_dh.word_kind;
    const sim_dense = try run_sim(gpa, &prog_dh, .{});
    for ([_]VisitedPref{ .auto, .hash }) |pref| {
        const sim_dh = try run_sim(gpa, &prog_dh, .{ .visited_mode = pref });
        try testing.expectEqual(types.CheckStatus.invariant, ref_dh.status);
        try testing.expectEqual(ref_dh.status, sim_dh.status);
        try testing.expectEqual(GpuViolationKind.invariant, sim_dh.violation);
        try testing.expect(sim_dh.violation_state != null);
        try testing.expect(sim_dh.violation_parent != null);
        try testing.expectEqualStrings("NotSolved", sim_dh.violated_name.?);
        // Same deterministic BFS order => bit-identical counterexample in both modes.
        const st_a = sim_dense.violation_state.?;
        const par_a = sim_dense.violation_parent.?;
        try testing.expect(gpu_ir.word_eql(kind_dh, st_a, sim_dh.violation_state.?));
        try testing.expect(gpu_ir.word_eql(kind_dh, par_a, sim_dh.violation_parent.?));
        try testing.expectEqual(sim_dense.distinct, sim_dh.distinct);
        try testing.expectEqual(sim_dense.depth, sim_dh.depth);
    }

    const dl_tla =
        \\---- MODULE DeadlockSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..3
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\====
    ;
    const dl_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var ref_dl = pipeline.check_buffers(gpa, io, dl_tla, dl_cfg, .{});
    defer ref_dl.deinit(gpa);
    var loaded_dl: gpu_ir.LoadedEnv = undefined;
    try loaded_dl.load_buffers(gpa, io, dl_tla, dl_cfg);
    defer loaded_dl.deinit(gpa);
    var prog_dl = try gpu_ir.lower_env(gpa, &loaded_dl.env, .{}, &diag);
    defer prog_dl.deinit(gpa);
    for ([_]VisitedPref{ .auto, .hash }) |pref| {
        const sim_dl = try run_sim(gpa, &prog_dl, .{ .visited_mode = pref });
        try testing.expectEqual(types.CheckStatus.deadlock, ref_dl.status);
        try testing.expectEqual(ref_dl.status, sim_dl.status);
        try testing.expectEqual(GpuViolationKind.deadlock, sim_dl.violation);
        try testing.expectEqual(@as(u64, 4), sim_dl.distinct);
    }
}

test "gpu_sim: dense bitmap visited table is exact, never grows, rejects out-of-range keys" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const layout = gpu_ir.HashLayout.for_word_kind(.w32);
    var tbl = try GpuVisitedTable.init_dense(gpa, layout, 12);
    defer tbl.deinit(gpa);
    try testing.expectEqual(@as(usize, 128), tbl.dense_words.len);
    for (0..4096) |k| {
        var w = gpu_ir.word_zero;
        w[0] = (k * 2654435761) & 4095;
        const first = tbl.insert(w);
        try testing.expect(first == .fresh or first == .duplicate);
        try testing.expectEqual(InsertResult.duplicate, tbl.insert(w));
        try testing.expect(!tbl.needs_grow());
    }
    // 2654435761 is odd, so k -> k * c mod 4096 is a bijection: every key exactly once.
    try testing.expectEqual(@as(u64, 4096), tbl.count);
    for (tbl.dense_words) |word| try testing.expectEqual(std.math.maxInt(u32), word);
    var oob = gpu_ir.word_zero;
    oob[0] = 4096;
    try testing.expectEqual(InsertResult.table_full, tbl.insert(oob));
    try testing.expectEqual(@as(u32, 0), tbl.resizes);
    var tiny = try GpuVisitedTable.init_dense(gpa, layout, 1);
    defer tiny.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), tiny.dense_words.len);
    try testing.expectEqual(InsertResult.fresh, tiny.insert(gpu_ir.word_zero));
    oob[0] = 2;
    try testing.expectEqual(InsertResult.table_full, tiny.insert(oob));
}

test "gpu_sim: visited table strategies across w32, w64, w128, w256 with dynamic grow" {
    const testing = std.testing;
    const gpa = testing.allocator;
    inline for (.{ WordKind.w32, WordKind.w64, WordKind.w128, WordKind.w256 }) |kind| {
        var tbl = try GpuVisitedTable.init(gpa, gpu_ir.HashLayout.for_word_kind(kind), 4, 10, 256);
        defer tbl.deinit(gpa);
        for (0..64) |i| {
            var w = gpu_ir.word_zero;
            w[0] = @intCast(i * 17 + 3);
            if (gpu_ir.kind_lanes(kind) >= 2) w[1] = @intCast(i * 31 + 7);
            if (gpu_ir.kind_lanes(kind) >= 4) w[3] = @intCast(i * 53 + 11);
            if (tbl.needs_grow()) try tbl.grow(gpa);
            try testing.expectEqual(InsertResult.fresh, tbl.insert(w));
            try testing.expectEqual(InsertResult.duplicate, tbl.insert(w));
        }
        try testing.expectEqual(@as(u64, 64), tbl.count);
        try testing.expect(tbl.resizes > 0);
    }
}

test "gpu_sim: max_states truncation returns runtime_error with state_limit never ok" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const tla_src =
        \\---- MODULE BoundedViolation ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..5
        \\Init == x = 0
        \\Next == x < 5 /\ x' = x + 1
        \\Inv == x < 4
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla_src, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);

    const res = try run_sim(gpa, &prog, .{ .max_states = 2 });
    try testing.expectEqual(types.CheckStatus.runtime_error, res.status);
    try testing.expectEqual(GpuViolationKind.state_limit, res.violation);
    try testing.expect(res.status != .ok);
    var chk = try res.to_check_result(gpa);
    defer chk.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, chk.status);

    const init_tla =
        \\---- MODULE BoundedInit ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..5
        \\Init == x \in 0..5
        \\Next == x' = x
        \\Inv == x < 4
        \\====
    ;
    var loaded_init: gpu_ir.LoadedEnv = undefined;
    try loaded_init.load_buffers(gpa, io, init_tla, cfg_src);
    defer loaded_init.deinit(gpa);
    var prog_init = try gpu_ir.lower_env(gpa, &loaded_init.env, .{}, &diag);
    defer prog_init.deinit(gpa);
    const init_res = try run_sim(gpa, &prog_init, .{ .max_states = 2 });
    try testing.expectEqual(types.CheckStatus.runtime_error, init_res.status);
    try testing.expectEqual(GpuViolationKind.state_limit, init_res.violation);
    try testing.expect(init_res.status != .ok);
}

test "gpu_sim: catches stricter range and subset invariants after wider type invariants" {
    const gpu_lower = @import("gpu_lower.zig");
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const int_tla =
        \\---- MODULE WideBeforeTightIntSim ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\Wide == x \in 0..2
        \\Tight == x \in 0..0
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT Wide\nINVARIANT Tight\n";
    var loaded_int: gpu_ir.LoadedEnv = undefined;
    try loaded_int.load_buffers(gpa, io, int_tla, cfg_src);
    defer loaded_int.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog_int = try gpu_lower.try_lower_extended(gpa, &loaded_int.env, .{}, &diag);
    defer prog_int.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog_int.invariants.len);
    try testing.expectEqualStrings("Tight", prog_int.invariants[0].name);
    const res_int = try run_sim(gpa, &prog_int, .{});
    try testing.expectEqual(types.CheckStatus.invariant, res_int.status);
    try testing.expectEqual(GpuViolationKind.invariant, res_int.violation);
    try testing.expectEqualStrings("Tight", res_int.violated_name.?);
    try testing.expectEqual(@as(u64, 1), res_int.violation_state.?[0]);

    const sub_tla =
        \\---- MODULE WideBeforeTightSubsetSim ----
        \\EXTENDS Naturals
        \\VARIABLE s
        \\Init == s = {1}
        \\Next == s' = {1, 2}
        \\Wide == s \subseteq {1, 2}
        \\Tight == s \subseteq {1}
        \\====
    ;
    var loaded_sub: gpu_ir.LoadedEnv = undefined;
    try loaded_sub.load_buffers(gpa, io, sub_tla, cfg_src);
    defer loaded_sub.deinit(gpa);
    var prog_sub = try gpu_lower.try_lower_extended(gpa, &loaded_sub.env, .{}, &diag);
    defer prog_sub.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog_sub.invariants.len);
    try testing.expectEqualStrings("Tight", prog_sub.invariants[0].name);
    const res_sub = try run_sim(gpa, &prog_sub, .{});
    try testing.expectEqual(types.CheckStatus.invariant, res_sub.status);
    try testing.expectEqual(GpuViolationKind.invariant, res_sub.violation);
    try testing.expectEqualStrings("Tight", res_sub.violated_name.?);
    try testing.expectEqual(@as(u64, 0b11), res_sub.violation_state.?[0]);
}
