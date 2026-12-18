const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");

pub const Bail = error{Bail};
pub const Range = ast.RangeSlice;

pub const WordKind = enum {
    w32,
    w64,
    w128,
    w256,
    w512,

    pub fn from_bits(total_bits: u32) Bail!WordKind {
        comptime {
            assert(@bitSizeOf(u32) == 32);
            assert(@bitSizeOf([8]u64) == 512);
        }
        if (total_bits >= 512) return error.Bail;
        const kind: WordKind = switch (total_bits) {
            0...31 => .w32,
            32...63 => .w64,
            64...127 => .w128,
            128...255 => .w256,
            else => .w512,
        };
        assert(total_bits < (@as(u32, 32) << @backingInt(kind)));
        return kind;
    }
};

pub fn mask64(width: u32) u64 {
    comptime assert(@bitSizeOf(u64) == 64);
    assert(width <= 64);
    const mask: u64 = if (width == 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(width)) - 1;
    assert(@popCount(mask) == width);
    return mask;
}

pub fn mix64(value: u64) u64 {
    const multiplier_low: u64 = 0xbf58_476d_1ce4_e5b9;
    const multiplier_high: u64 = 0x94d0_49bb_1331_11eb;
    comptime {
        // Odd multipliers preserve the bijection over 64-bit words.
        assert(multiplier_low & 1 == 1);
        assert(multiplier_high & 1 == 1);
    }
    const low = (value ^ (value >> 30)) *% multiplier_low;
    const high = (low ^ (low >> 27)) *% multiplier_high;
    return high ^ (high >> 31);
}

pub fn mix_words(words: []const u64) u64 {
    assert(words.len > 0);
    assert(words.len <= 8);
    var hash: u64 = 0x9e37_79b9_7f4a_7c15;
    for (words) |lane| hash = mix64(hash ^ lane);
    return hash;
}

pub fn int_value(value: i32) u64 {
    const widened: i64 = value;
    const raw: u64 = @bitCast(widened);
    assert((raw >> 32) == (if (value < 0) @as(u64, 0xffff_ffff) else 0));
    return raw;
}

pub fn as_int(value: u64) Bail!i32 {
    const signed: i64 = @bitCast(value);
    const narrow = std.math.cast(i32, signed) orelse return error.Bail;
    assert(@as(i64, narrow) == signed);
    assert(int_value(narrow) == value);
    return narrow;
}

pub fn as_bool(value: u64) Bail!bool {
    if (value > 1) return error.Bail;
    const boolean = value == 1;
    assert(@as(u64, @intFromBool(boolean)) == value);
    return boolean;
}

pub fn pool_slice(comptime T: type, pool: []const T, range: Range) Bail![]const T {
    if (range.start > pool.len or range.len > pool.len - range.start) return error.Bail;
    assert(range.start <= pool.len);
    const suffix = pool[range.start..];
    assert(range.len <= suffix.len);
    return suffix[0..range.len];
}

pub const Field = struct {
    offset: u16,
    width: u8,
    /// Maximum inclusive raw code. A value beyond the width leaves the full field usable.
    max_code: u64 = std.math.maxInt(u64),
    /// A signed integer is encoded as its nonnegative distance from this lower bound.
    int_base: ?i32 = null,
    /// Optional logical assignment bit, including for singleton, zero-width variables.
    assignment: ?u6 = null,

    pub fn decode(self: Field, raw: u64) Bail!u64 {
        assert(self.width <= 64);
        assert(raw <= mask64(self.width));
        if (raw > self.max_code) return error.Bail;
        const base = self.int_base orelse return raw;
        if (raw > std.math.maxInt(u32)) return error.Bail;
        const value = std.math.cast(i32, @as(i64, base) + @as(i64, @intCast(raw))) orelse
            return error.Bail;
        return int_value(value);
    }

    pub fn encode(self: Field, value: u64) Bail!u64 {
        assert(self.width <= 64);
        const raw = if (self.int_base) |base| code: {
            const distance = @as(i64, try as_int(value)) - base;
            if (distance < 0) return error.Bail;
            break :code @as(u64, @intCast(distance));
        } else value;
        if (raw > self.max_code or raw > mask64(self.width)) return error.Bail;
        assert(raw <= self.max_code);
        assert(raw <= mask64(self.width));
        return raw;
    }
};

pub const StateSource = enum { current, next };

pub const FieldRead = struct {
    field: Field,
    source: StateSource = .current,
};

pub const Sequence = struct {
    len: Field,
    first: Field,
    capacity: u16,
    /// Stride in bits between elements. Zero means the element width.
    stride: u16 = 0,

    pub fn element(self: Sequence, index: u32) Bail!Field {
        if (index >= self.capacity) return error.Bail;
        assert(index < self.capacity);
        assert(self.first.width <= 64);
        const stride = if (self.stride == 0) self.first.width else self.stride;
        return indexed_field(self.first, index, stride);
    }
};

pub const SequenceRead = struct {
    layout: u32,
    source: StateSource = .current,
};

pub const SequenceWrite = struct {
    from: SequenceRead,
    to: u32,
    patch: bool = false,
};

pub const Function = struct {
    first: Field,
    count: u32,
    /// Use a slice of codes when keys are not a dense integer interval starting at key_base.
    keys: ?Range = null,
    key_base: i32 = 0,
    /// Stride in bits between entries. Zero means the entry width.
    stride: u16 = 0,

    /// Locate the entry of `key` (by explicit key table or dense interval).
    pub fn field_at(self: *const Function, values: []const u64, key: u64) Bail!Field {
        assert(self.first.width <= 64);
        const index: u32 = if (self.keys) |range| index: {
            const keys = try pool_slice(u64, values, range);
            if (keys.len != self.count) return error.Bail;
            const found = std.mem.indexOfScalar(u64, keys, key) orelse return error.Bail;
            assert(keys[found] == key);
            break :index @intCast(found);
        } else index: {
            const distance = @as(i64, try as_int(key)) - self.key_base;
            if (distance < 0 or distance >= self.count) return error.Bail;
            break :index @intCast(distance);
        };
        assert(index < self.count);
        const stride = if (self.stride == 0) self.first.width else self.stride;
        return indexed_field(self.first, index, stride);
    }
};

pub const FunctionRead = struct {
    layout: u32,
    source: StateSource = .current,
};

pub fn indexed_field(first: Field, index: u32, stride: u32) Bail!Field {
    assert(stride <= std.math.maxInt(u16));
    assert(first.width <= 64);
    const offset = @as(u64, first.offset) + @as(u64, index) * stride;
    var field = first;
    field.offset = std.math.cast(u16, offset) orelse return error.Bail;
    return field;
}

pub const IntRange = struct { lo: i32, hi: i32 };
pub const IntMask = struct { base: i32, mask: u64 };
pub const IntCmp = enum { eq, ne, lt, le, gt, ge };
pub const LoopMode = enum { all, any, emit };

/// loop_int consumes lo and hi. loop_set_bit consumes a mask. loop_idx reads the value pool.
/// end points past the matching loop_end instruction. Loop end consumes a predicate for all/any.
pub const Loop = struct {
    mode: LoopMode,
    slot: u4,
    end: u32,
};

pub const LoopIdx = struct {
    loop: Loop,
    values: Range,
};

pub const LoopSetBit = struct {
    loop: Loop,
    base: i32 = 0,
};

pub const UpdateValue = union(enum) {
    keep,
    constant: u64,
    copy: Field,
    delta: struct { source: Field, step: i8 },
};

pub const SequenceUpdate = struct {
    write: SequenceWrite,
    operation: union(enum) { tail, append_constant: u64, append_head: u32 },
};

pub const GuardKind = enum(u8) {
    membership,
    limit_lt,
    limit_ge,
    rel_eq,
    rel_ne,
    rel_lt,
    rel_le,
};

/// 16-byte L1-cache-resident scalar precondition evaluated before rule/action dispatch.
pub const CompactGuard = struct {
    imm: u64 = 0,
    off_a: u16,
    off_b: u16 = 0,
    width_a: u8,
    width_b: u8 = 0,
    kind: GuardKind,
    _pad: u8 = 0,

    comptime {
        assert(@sizeOf(CompactGuard) == 16);
    }
};

pub const ExceptInv = struct {
    inv_mask: u64,
    fcn_layout: u32,
    key_range: ?IntRange = null,
    domain_keys: Range = .{},
    body_ops: Range,
};

pub const FieldLimit = struct {
    field: Field,
    cutoff: u64,
    lower: bool,
};

pub const FieldRelation = struct { lhs: Field, rhs: Field, cmp: IntCmp };
pub const FieldMembership = struct { field: Field, codes: u64, negate: bool = false };

pub const ViewPart = struct {
    ops: Range,
    field: Field,
};

pub const SymElemKind = enum { identity, enum_val, subset_val };

pub const SymOp = union(enum) {
    enum_field: struct { field: Field, table_start: u32, domain_len: u16 },
    subset_field: struct { field: Field, map_start: u32, len: u8 },
    fcn_permute: struct {
        first: Field,
        count: u16,
        key_map_start: u32,
        elem_kind: SymElemKind,
        elem_map_start: u32,
        elem_len: u16,
    },
    seq_remap: struct {
        seq: Sequence,
        elem_kind: SymElemKind,
        elem_map_start: u32,
        elem_len: u16,
    },
};

pub const all_invariants: u64 = std.math.maxInt(u64);
pub const no_except_key: u64 = std.math.maxInt(u64);

pub const Stack = struct {
    values: [64]u64 = undefined,
    len: u32 = 0,
    floor: u32 = 0,

    pub inline fn push(self: *Stack, value: u64) Bail!void {
        assert(self.len <= self.values.len);
        if (self.len == self.values.len) return error.Bail;
        self.values[self.len] = value;
        self.len += 1;
        assert(self.len <= self.values.len);
    }

    /// Pop an integer and push 1 when it equals any of `codes`, else 0.
    pub fn push_int_in(self: *Stack, codes: []const u64) Bail!void {
        assert(self.len <= self.values.len);
        const v = try as_int(try self.pop());
        for (codes) |code| {
            if (v == try as_int(code)) return self.push(1);
        }
        assert(self.len < self.values.len);
        try self.push(0);
    }

    pub inline fn pop(self: *Stack) Bail!u64 {
        assert(self.len <= self.values.len);
        assert(self.floor <= self.len);
        if (self.len == self.floor) return error.Bail;
        self.len -= 1;
        assert(self.len < self.values.len);
        return self.values[self.len];
    }
};

pub const LoopValues = union(enum) {
    ints: struct { next: i64, last: i32 },
    indices: []const u64,
    set: struct { bits: u64, base: i32 },

    pub fn next_value(self: *LoopValues) Bail!?u64 {
        return switch (self.*) {
            .ints => |*ints| value: {
                if (ints.next > ints.last) break :value null;
                assert(ints.next >= std.math.minInt(i32));
                const current = int_value(@intCast(ints.next));
                ints.next += 1;
                assert(ints.next <= @as(i64, ints.last) + 1);
                break :value current;
            },
            .indices => |*indices| value: {
                if (indices.len == 0) break :value null;
                const current = indices.*[0];
                indices.* = indices.*[1..];
                break :value current;
            },
            .set => |*set| value: {
                if (set.bits == 0) break :value null;
                const bit = @ctz(set.bits);
                assert(bit < 64);
                set.bits &= set.bits - 1;
                const raw = @as(i64, set.base) + bit;
                break :value int_value(std.math.cast(i32, raw) orelse return error.Bail);
            },
        };
    }
};

pub fn int_compare(op: IntCmp, lhs: anytype, rhs: @TypeOf(lhs)) bool {
    return switch (op) {
        .eq => lhs == rhs,
        .ne => lhs != rhs,
        .lt => lhs < rhs,
        .le => lhs <= rhs,
        .gt => lhs > rhs,
        .ge => lhs >= rhs,
    };
}

pub const Arithmetic = enum { add, sub, mul, div_floor, mod, neg };

pub fn arithmetic(stack: *Stack, op: Arithmetic) Bail!void {
    const rhs: i64 = try as_int(try stack.pop());
    const lhs: i64 = if (op == .neg) 0 else try as_int(try stack.pop());
    assert(rhs >= std.math.minInt(i32));
    assert(rhs <= std.math.maxInt(i32));
    assert(lhs >= std.math.minInt(i32));
    assert(lhs <= std.math.maxInt(i32));
    const result = switch (op) {
        .add => lhs + rhs,
        .sub, .neg => lhs - rhs,
        .mul => lhs * rhs,
        .div_floor => if (rhs == 0) return error.Bail else @divFloor(lhs, rhs),
        .mod => if (rhs <= 0) return error.Bail else @mod(lhs, rhs),
    };
    try stack.push(int_value(std.math.cast(i32, result) orelse return error.Bail));
}

pub fn set_member_bit(value: i32, base: i32) u64 {
    const bit = @as(i64, value) - base;
    if (bit < 0 or bit >= 64) return 0;
    assert(bit >= 0);
    assert(bit < 64);
    return @as(u64, 1) << @intCast(bit);
}

pub const SetOp = enum { union_bits, inter, diff, subseteq };
pub const SetElementOp = enum { test_bit, add, remove };

pub fn set_binary(stack: *Stack, op: SetOp) Bail!void {
    const rhs = try stack.pop();
    const lhs = try stack.pop();
    assert(stack.len <= stack.values.len - 2);
    const result = switch (op) {
        .union_bits => lhs | rhs,
        .inter => lhs & rhs,
        .diff => lhs & ~rhs,
        .subseteq => @intFromBool(lhs & ~rhs == 0),
    };
    try stack.push(result);
    assert(stack.len < stack.values.len);
}

pub fn set_element(stack: *Stack, op: SetElementOp, domain: IntRange) Bail!void {
    const value = try as_int(try stack.pop());
    const set = try stack.pop();
    if (@as(i64, domain.hi) - domain.lo >= 64 or domain.lo > domain.hi) return error.Bail;
    assert(domain.lo <= domain.hi);
    const bit = if (value <= domain.hi) set_member_bit(value, domain.lo) else 0;
    assert(@popCount(bit) <= 1);
    const result = switch (op) {
        .test_bit => @intFromBool(set & bit != 0),
        .add => if (bit == 0) return error.Bail else set | bit,
        .remove => set & ~bit,
    };
    try stack.push(result);
}

pub fn dense_sequence_width(source: *const Sequence, dest: *const Sequence) ?u32 {
    const elem = source.first.width;
    const size = @as(u32, dest.len.width) + @as(u32, dest.capacity) * dest.first.width;
    assert(source.len.width <= 64);
    assert(dest.len.width <= 64);
    assert(elem <= 64);
    assert(dest.first.width <= 64);
    if (size > 64 or source.stride != 0 or dest.stride != 0 or
        elem != dest.first.width or source.first.int_base != dest.first.int_base or
        source.first.max_code > dest.first.max_code or
        dest.first.offset != @as(u32, dest.len.offset) + dest.len.width) return null;
    return size;
}

pub fn remap_sym_val(kind: SymElemKind, maps: []const u16, base: u32, len: u16, raw: u64) Bail!u64 {
    assert(len <= 512);
    assert(base <= maps.len);
    return switch (kind) {
        .identity => raw,
        .enum_val => val: {
            if (raw >= len or base + raw >= maps.len) return error.Bail;
            break :val maps[base + @as(usize, @intCast(raw))];
        },
        .subset_val => val: {
            if (len > 64 or base + len > maps.len) return error.Bail;
            var out: u64 = 0;
            var bits = raw;
            while (bits != 0) {
                const bit: u6 = @intCast(@ctz(bits));
                bits &= bits - 1;
                if (bit >= len) return error.Bail;
                const dst = maps[base + bit];
                if (dst >= 64) return error.Bail;
                out |= @as(u64, 1) << @intCast(dst);
            }
            break :val out;
        },
    };
}

test "word kinds, mixing and scalar helpers" {
    const testing = std.testing;
    try testing.expectEqual(WordKind.w32, try WordKind.from_bits(31));
    try testing.expectEqual(WordKind.w64, try WordKind.from_bits(32));
    try testing.expectEqual(WordKind.w128, try WordKind.from_bits(64));
    try testing.expectEqual(WordKind.w256, try WordKind.from_bits(128));
    try testing.expectEqual(WordKind.w512, try WordKind.from_bits(511));
    try testing.expectError(error.Bail, WordKind.from_bits(512));

    try testing.expectEqual(@as(u64, 0xff), mask64(8));
    try testing.expectEqual(~@as(u64, 0), mask64(64));
    try testing.expect(mix64(1) != mix64(2));
    try testing.expect(mix_words(&.{ 1, 2 }) != mix_words(&.{ 2, 1 }));
    try testing.expectEqual(mix_words(&.{ 7, 9 }), mix_words(&.{ 7, 9 }));

    try testing.expectEqual(@as(i32, -7), try as_int(int_value(-7)));
    try testing.expectError(error.Bail, as_int(@as(u64, 1) << 40));
    try testing.expect(try as_bool(1));
    try testing.expectError(error.Bail, as_bool(2));
    const pool = [_]u32{ 1, 2, 3 };
    const slice = try pool_slice(u32, &pool, .{ .start = 1, .len = 2 });
    try testing.expectEqual(@as(usize, 2), slice.len);
    try testing.expectError(error.Bail, pool_slice(u32, &pool, .{ .start = 2, .len = 2 }));
}

test "field codecs, sequences and functions locate the right bits" {
    const testing = std.testing;
    const field: Field = .{ .offset = 3, .width = 4, .max_code = 9, .int_base = -2 };
    try testing.expectEqual(@as(u64, 0), try field.encode(int_value(-2)));
    try testing.expectEqual(@as(u64, 5), try field.encode(int_value(3)));
    try testing.expectEqual(int_value(3), try field.decode(5));
    try testing.expectError(error.Bail, field.encode(int_value(-3)));
    try testing.expectError(error.Bail, field.encode(int_value(8)));
    try testing.expectError(error.Bail, field.decode(15));

    const seq: Sequence = .{
        .len = .{ .offset = 0, .width = 3 },
        .first = .{ .offset = 5, .width = 2 },
        .capacity = 3,
    };
    try testing.expectEqual(@as(u16, 9), (try seq.element(2)).offset);
    try testing.expectError(error.Bail, seq.element(3));

    const function: Function = .{
        .first = .{ .offset = 8, .width = 4 },
        .count = 3,
        .key_base = 1,
    };
    try testing.expectEqual(@as(u16, 12), (try function.field_at(&.{}, int_value(2))).offset);
    try testing.expectError(error.Bail, function.field_at(&.{}, int_value(4)));
    const keyed: Function = .{
        .first = .{ .offset = 8, .width = 4 },
        .count = 3,
        .keys = .{ .start = 0, .len = 3 },
    };
    const keys = [_]u64{ 10, 20, 30 };
    try testing.expectEqual(@as(u16, 12), (try keyed.field_at(&keys, 20)).offset);
    try testing.expectError(error.Bail, keyed.field_at(&keys, 25));
}

test "signed arithmetic traps overflow, zero divisors and stack underflow" {
    const testing = std.testing;
    var stack: Stack = .{};
    try stack.push(int_value(-9));
    try stack.push(int_value(2));
    try arithmetic(&stack, .div_floor);
    try testing.expectEqual(@as(i32, -5), try as_int(try stack.pop()));
    try stack.push(int_value(-9));
    try stack.push(int_value(2));
    try arithmetic(&stack, .mod);
    try testing.expectEqual(@as(i32, 1), try as_int(try stack.pop()));

    try stack.push(int_value(std.math.maxInt(i32)));
    try stack.push(int_value(1));
    try testing.expectError(error.Bail, arithmetic(&stack, .add));
    stack = .{};
    try stack.push(int_value(std.math.minInt(i32)));
    try testing.expectError(error.Bail, arithmetic(&stack, .neg));
    stack = .{};
    try stack.push(int_value(4));
    try stack.push(int_value(0));
    try testing.expectError(error.Bail, arithmetic(&stack, .div_floor));
    stack = .{};
    try testing.expectError(error.Bail, stack.pop());
    try stack.push(int_value(3));
    try stack.push_int_in(&.{ int_value(1), int_value(3) });
    try testing.expectEqual(@as(u64, 1), try stack.pop());
}

test "set operations and loop values stay inside the 64-bit domain" {
    const testing = std.testing;
    var stack: Stack = .{};
    const cases = [_]struct { op: SetOp, expect: u64 }{
        .{ .op = .union_bits, .expect = 0b0111 },
        .{ .op = .inter, .expect = 0b0010 },
        .{ .op = .diff, .expect = 0b0100 },
        .{ .op = .subseteq, .expect = 0 },
    };
    for (cases) |case| {
        try stack.push(0b0110);
        try stack.push(0b0011);
        try set_binary(&stack, case.op);
        try testing.expectEqual(case.expect, try stack.pop());
    }

    const domain: IntRange = .{ .lo = 1, .hi = 5 };
    try stack.push(0);
    try stack.push(int_value(3));
    try set_element(&stack, .add, domain);
    const added = try stack.pop();
    try testing.expectEqual(@as(u64, 0b100), added);
    try stack.push(added);
    try stack.push(int_value(3));
    try set_element(&stack, .test_bit, domain);
    try testing.expectEqual(@as(u64, 1), try stack.pop());
    try stack.push(added);
    try stack.push(int_value(9));
    try testing.expectError(error.Bail, set_element(&stack, .add, domain));
    try testing.expectEqual(@as(u64, 1) << 4, set_member_bit(5, 1));
    try testing.expectEqual(@as(u64, 0), set_member_bit(70, 1));

    var ints: LoopValues = .{ .ints = .{ .next = -1, .last = 1 } };
    try testing.expectEqual(int_value(-1), (try ints.next_value()).?);
    try testing.expectEqual(int_value(0), (try ints.next_value()).?);
    try testing.expectEqual(int_value(1), (try ints.next_value()).?);
    try testing.expectEqual(@as(?u64, null), try ints.next_value());
}

test "dense sequence width and symmetry remapping reject mismatches" {
    const testing = std.testing;
    const source: Sequence = .{
        .len = .{ .offset = 0, .width = 3 },
        .first = .{ .offset = 3, .width = 4 },
        .capacity = 4,
    };
    try testing.expectEqual(@as(?u32, 19), dense_sequence_width(&source, &source));
    var wide = source;
    wide.capacity = 16;
    try testing.expectEqual(@as(?u32, null), dense_sequence_width(&source, &wide));
    var shifted = source;
    shifted.first.offset = 4;
    try testing.expectEqual(@as(?u32, null), dense_sequence_width(&source, &shifted));
    var strided = source;
    strided.stride = 8;
    try testing.expectEqual(@as(?u32, null), dense_sequence_width(&strided, &source));

    const maps = [_]u16{ 2, 0, 1 };
    try testing.expectEqual(@as(u64, 5), try remap_sym_val(.identity, &maps, 0, 3, 5));
    try testing.expectEqual(@as(u64, 0), try remap_sym_val(.enum_val, &maps, 0, 3, 1));
    try testing.expectError(error.Bail, remap_sym_val(.enum_val, &maps, 0, 3, 3));
    try testing.expectEqual(@as(u64, 0b101), try remap_sym_val(.subset_val, &maps, 0, 3, 0b011));
    try testing.expectError(error.Bail, remap_sym_val(.subset_val, &maps, 0, 3, 0b1000));
    const far = [_]u16{70};
    try testing.expectError(error.Bail, remap_sym_val(.subset_val, &far, 0, 1, 1));
}

test "SYMMETRY invariant violation without TypeOK returns violation cleanly without panic" {
    const pipeline = @import("pipeline.zig");
    const types = @import("types.zig");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const tla =
        \\---- MODULE SymNoTypeOKViol ----
        \\EXTENDS Integers, TLC
        \\CONSTANTS p1, p2
        \\VARIABLES f, x
        \\Procs == {p1, p2}
        \\Sym == Permutations(Procs)
        \\Init == f = [p \in Procs |-> 0] /\ x = 0
        \\Next == x' = x + 1 /\ UNCHANGED f
        \\Inv == x < 2
        \\====
    ;
    const cfg =
        \\CONSTANTS p1 = p1 p2 = p2
        \\INIT Init
        \\NEXT Next
        \\INVARIANT Inv
        \\SYMMETRY Sym
        \\
    ;
    for ([_]types.TierMode{ .auto, .force_bitpack, .force_general }) |tm| {
        var res = pipeline.check_buffers(gpa, io, tla, cfg, .{
            .workers = 1,
            .tier_mode = tm,
        });
        defer res.deinit(gpa);
        if (tm == .force_bitpack) {
            try std.testing.expect(
                res.status == .invariant or res.status == .runtime_error,
            );
            continue;
        }
        try std.testing.expectEqual(types.CheckStatus.invariant, res.status);
        try std.testing.expectEqual(@as(u8, 12), res.exit_code());
        try std.testing.expect(res.trace_text != null and res.trace_text.?.len > 0);
    }
}
