const std = @import("std");
const builtin = @import("builtin");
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

    pub fn word(comptime kind: WordKind) type {
        const Word = switch (kind) {
            .w32 => u32,
            .w64 => u64,
            .w128 => u128,
            .w256 => [4]u64,
            .w512 => [8]u64,
        };
        comptime {
            assert(@bitSizeOf(Word) == @as(u32, 32) << @backingInt(kind));
            assert(@bitSizeOf(Word) >= @bitSizeOf(u32));
        }
        return Word;
    }
};

// The factory is comptime-only. Keep its nested methods visible to the line-based style checker.
pub noinline fn PackedOps(comptime Word: type) type {
    return struct {
        pub const bits: u32 = @bitSizeOf(Word);
        const lanes = @typeInfo(Word) == .array;
        const Int = if (lanes) u64 else Word;
        pub const zero: Word = if (lanes) @splat(0) else 0;
        pub const empty: Word = if (lanes) @splat(std.math.maxInt(u64)) else std.math.maxInt(Word);

        comptime {
            assert(Word == u32 or Word == u64 or Word == u128 or
                Word == [4]u64 or Word == [8]u64);
            assert(eql(zero, bit_not(empty)));
            assert(eql(empty, bit_not(zero)));
            assert(eql(bit_and(empty, zero), zero));
            assert(eql(bit_or(empty, zero), empty));
            assert(eql(low_mask(bits), empty));
            assert(popcount(empty, low_mask(bits - 1)) == bits - 1);
            assert(get_field(set_bit(zero, bits - 1), bits - 1, 1) == 1);
            assert(eql(clear_bit(empty, bits - 1), low_mask(bits - 1)));
        }

        pub fn eql(a: Word, b: Word) bool {
            if (!lanes) return a == b;
            return std.mem.eql(u64, &a, &b);
        }

        pub fn less_than(a: Word, b: Word) bool {
            if (!lanes) return a < b;
            var lane: usize = bits / 64;
            while (lane > 0) {
                lane -= 1;
                if (a[lane] != b[lane]) return a[lane] < b[lane];
            }
            return false;
        }

        pub fn bit_and(a: Word, b: Word) Word {
            if (!lanes) return a & b;
            var result: Word = undefined;
            inline for (0..bits / 64) |lane| result[lane] = a[lane] & b[lane];
            return result;
        }

        pub fn bit_or(a: Word, b: Word) Word {
            if (!lanes) return a | b;
            var result: Word = undefined;
            inline for (0..bits / 64) |lane| result[lane] = a[lane] | b[lane];
            return result;
        }

        pub fn bit_not(a: Word) Word {
            if (!lanes) return ~a;
            var result: Word = undefined;
            inline for (0..bits / 64) |lane| result[lane] = ~a[lane];
            return result;
        }

        pub fn get_field(value: Word, offset: u32, width: u32) u64 {
            assert(width <= 64);
            assert(offset <= bits and width <= bits - offset);
            if (width == 0) return 0;
            if (!lanes) {
                const shifted = value >> @intCast(offset);
                return @intCast(shifted & @as(Int, @intCast(mask64(width))));
            }
            const lane = offset / 64;
            const shift: u6 = @truncate(offset);
            var raw = value[lane] >> shift;
            if (@as(u32, shift) + width > 64) {
                raw |= value[lane + 1] << @intCast(64 - @as(u32, shift));
            }
            return raw & mask64(width);
        }

        pub fn set_field(value: Word, offset: u32, width: u32, raw: u64) Word {
            assert(width <= 64);
            assert(offset <= bits and width <= bits - offset);
            assert(raw & ~mask64(width) == 0);
            if (width == 0) return value;
            if (!lanes) {
                const shift: std.math.Log2Int(Int) = @intCast(offset);
                const mask = @as(Int, @intCast(mask64(width))) << shift;
                return (value & ~mask) | (@as(Int, @intCast(raw)) << shift);
            }
            var next = value;
            const lane = offset / 64;
            const shift: u6 = @truncate(offset);
            next[lane] = (value[lane] & ~(mask64(width) << shift)) | (raw << shift);
            if (@as(u32, shift) + width > 64) {
                const remaining: u6 = @intCast(64 - @as(u32, shift));
                const high_mask = mask64(width - remaining);
                next[lane + 1] = (value[lane + 1] & ~high_mask) | (raw >> remaining);
            }
            return next;
        }

        pub fn test_bit(value: Word, bit: u32) bool {
            assert(bit < bits);
            const raw = get_field(value, bit, 1);
            assert(raw <= 1);
            return raw != 0;
        }

        pub fn set_bit(value: Word, bit: u32) Word {
            assert(bit < bits);
            const result = set_field(value, bit, 1, 1);
            assert(test_bit(result, bit));
            return result;
        }

        pub fn clear_bit(value: Word, bit: u32) Word {
            assert(bit < bits);
            const result = set_field(value, bit, 1, 0);
            assert(!test_bit(result, bit));
            return result;
        }

        pub fn low_mask(width: u32) Word {
            assert(width <= bits);
            if (!lanes) {
                if (width == bits) return empty;
                return (@as(Word, 1) << @intCast(width)) - 1;
            }
            var result = zero;
            var offset: u32 = 0;
            while (offset < width) : (offset += 64) {
                const chunk = @min(width - offset, 64);
                result[offset / 64] = mask64(chunk);
            }
            assert(width != bits or eql(result, empty));
            return result;
        }

        pub fn popcount(value: Word, mask: Word) u32 {
            const masked = bit_and(value, mask);
            if (!lanes) return @popCount(masked);
            var count: u32 = 0;
            for (masked) |lane| count += @popCount(lane);
            assert(count <= bits);
            return count;
        }

        pub fn mix(value: Word) u64 {
            comptime {
                assert(bits >= 32);
                assert(bits <= 512);
            }
            if (lanes) return mix_words(&value);
            if (Word == u128) return mix_words(&.{ @truncate(value), @truncate(value >> 64) });
            return mix64(value);
        }
    };
}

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

pub fn hash_word(comptime Word: type, value: Word) u32 {
    comptime {
        assert(@bitSizeOf(Word) >= 32);
        assert(@bitSizeOf(u64) == 2 * @bitSizeOf(u32));
    }
    const mixed = PackedOps(Word).mix(value);
    return @truncate(mixed ^ (mixed >> 32));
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
        assert(raw <= self.max_code and raw <= mask64(self.width));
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

pub fn PopRule(comptime Word: type) type {
    return struct {
        self_bit: u16,
        nbr_mask: Word,
        alive_lut: u64,
        dead_lut: u64,
    };
}

pub fn PopGridCell(comptime Word: type) type {
    return struct {
        output_bit: u16,
        rule: PopRule(Word),
    };
}

pub fn PopGridBlock(comptime Word: type) type {
    return struct {
        neighbors: [4]Word,
        self_bits: [4]Word,
        output_bits: [4]Word,
        alive_luts: [4]Word,
        dead_luts: [4]Word,
    };
}

pub noinline fn BytecodeOp(comptime Word: type) type {
    return union(enum) {
        push: u64,
        drop,
        dup,
        load_local: u4,
        store_local: u4,
        read_bit: u16,
        read_field: FieldRead,
        pop_count: Word,
        pop_rule: PopRule(Word),
        bool_pop_grid: Range,
        eq,
        bool_not,
        int_cmp: IntCmp,
        int_add,
        int_sub,
        int_mul,
        int_div_floor,
        int_mod,
        int_neg,
        int_in_range: IntRange,
        int_in_bit_mask: IntMask,
        int_in_slice: Range,
        set_union,
        set_inter,
        set_diff,
        set_card,
        set_subseteq,
        set_bit_test: IntRange,
        set_add_int: IntRange,
        set_rem_int: IntRange,
        seq_len: SequenceRead,
        seq_head: SequenceRead,
        seq_index: SequenceRead,
        seq_tail: SequenceWrite,
        seq_append: SequenceWrite,
        fcn_index: FunctionRead,
        /// Patch an entry of a function already copied or constructed in the output.
        except_update: u32,
        /// Load the value captured by save_at. The compiler can save it in a local for nesting.
        at,
        save_at,
        /// Jump and loop offsets are relative to the beginning of the current tape slice.
        jump: u32,
        jump_if_false: u32,
        jump_if_true: u32,
        loop_int: Loop,
        loop_idx: LoopIdx,
        loop_set_bit: LoopSetBit,
        loop_end,
        /// A false guard skips this action or the current nondeterministic loop iteration.
        guard_bail_if_false,
        assign_field: Field,
        patch_field: Field,
        or_bit: u16,
        clear_bit: u16,
        unchanged: Word,
        copy_unchanged: struct { mask: Word, logical: u64 },
        mark_assigned: u6,
        emit_state,
        bail,
    };
}

pub const DetOp = BytecodeOp;

pub fn BitRule(comptime Word: type) type {
    return struct {
        guard_mask: Word,
        guard_val: Word,
        write_keep: Word,
        write_set: Word,
        check_inv_mask: u64,
        action_id: u32,
    };
}

pub fn BitRules(comptime Word: type) type {
    return struct {
        len: u32 = 0,
        guard_masks: []const Word = &.{},
        guard_vals: []const Word = &.{},
        write_keeps: []const Word = &.{},
        write_sets: []const Word = &.{},
        action_ids: []const u32 = &.{},
        inv_masks: []const u64 = &.{},
    };
}

pub fn MaskTest(comptime Word: type) type {
    return struct {
        mask: Word,
        value: Word,
        negate: bool = false,

        pub inline fn matches(self: @This(), state: Word) bool {
            const Ops = PackedOps(Word);
            assert(Ops.eql(Ops.bit_and(self.mask, self.value), self.value));
            assert(!Ops.eql(state, Ops.empty));
            return Ops.eql(Ops.bit_and(state, self.mask), self.value) != self.negate;
        }
    };
}

pub const UpdateValue = union(enum) {
    keep,
    constant: u64,
    copy: Field,
    delta: struct { source: Field, step: i8 },
};

pub fn FieldUpdate(comptime Word: type) type {
    return struct {
        field: Field,
        condition: ?FastPred(Word) = null,
        yes: UpdateValue,
        no: UpdateValue = .keep,
    };
}

pub const SequenceUpdate = struct {
    write: SequenceWrite,
    operation: union(enum) { tail, append_constant: u64, append_head: u32 },
};

pub fn ConditionalWrite(comptime Word: type) type {
    return struct {
        condition: FastPred(Word),
        mask: Word,
        yes_keep: Word,
        yes_set: Word,
        no_keep: Word,
        no_set: Word,
    };
}

pub fn RuleUpdate(comptime Word: type) type {
    return union(enum) {
        field: FieldUpdate(Word),
        sequence: SequenceUpdate,
        conditional: ConditionalWrite(Word),
    };
}

pub fn DeltaRule(comptime Word: type) type {
    return struct {
        rule: BitRule(Word),
        updates: Range,
        guards: Range = .{},
    };
}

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

    pub inline fn matches(self: CompactGuard, comptime Word: type, state: Word) bool {
        const Ops = PackedOps(Word);
        assert(!Ops.eql(state, Ops.empty));
        assert(self.width_a > 0 and self.width_a <= 64);
        const a = Ops.get_field(state, self.off_a, self.width_a);
        return switch (self.kind) {
            .membership => a < 64 and (self.imm >> @as(u6, @intCast(a))) & 1 != 0,
            .limit_lt => a < self.imm,
            .limit_ge => a >= self.imm,
            .rel_eq => a == Ops.get_field(state, self.off_b, self.width_b),
            .rel_ne => a != Ops.get_field(state, self.off_b, self.width_b),
            .rel_lt => a < Ops.get_field(state, self.off_b, self.width_b),
            .rel_le => a <= Ops.get_field(state, self.off_b, self.width_b),
        };
    }
};

pub const CompactRange = struct {
    start: u16 = 0,
    len: u8 = 0,
    has_slow: bool = false,
};

/// Contiguous L1-resident bitmask + compact scalar pre-filter for delta rules and det actions.
pub fn FastGuards(comptime Word: type) type {
    return struct {
        len: u32 = 0,
        guard_masks: []const Word = &.{},
        guard_vals: []const Word = &.{},
        compact: []const CompactGuard = &.{},
        ranges: []const CompactRange = &.{},
    };
}

/// Incremental check for `\A q \in D : P(f[q])` when an action modifies only `f[p]`.
pub const ExceptInv = struct {
    inv_mask: u64,
    fcn_layout: u32,
    key_range: ?IntRange = null,
    domain_keys: Range = .{},
    body_ops: Range,
};

pub const DetAction = struct {
    ops: Range,
    pop_grid: ?Range = null,
    pop_blocks: ?Range = null,
    guard: ?u32 = null,
    entry: u32 = 0,
    action_id: u32,
    inv_mask: u64 = all_invariants,
    except_layout: ?u16 = null,
    except_inv_mask: u64 = 0,
};

pub const InitField = struct {
    offset: u16,
    width: u8,
    first: u64,
    count: u32,
    codes: ?[]const u64 = null,
};

pub fn InitProduct(comptime Word: type) type {
    return struct {
        fixed: Word,
        fields: []const InitField,
    };
}

pub const TruthTable = struct {
    offset: u16,
    width: u8,
    rejects: []const u64,
};

pub const FieldLimit = struct {
    field: Field,
    cutoff: u64,
    lower: bool,
};

pub const FieldRelation = struct { lhs: Field, rhs: Field, cmp: IntCmp };
pub const FieldMembership = struct { field: Field, codes: u64, negate: bool = false };

pub fn PredicateTest(comptime Word: type) type {
    return union(enum) {
        mask: MaskTest(Word),
        limit: FieldLimit,
        relation: FieldRelation,
        membership: FieldMembership,

        pub inline fn matches(self: *const @This(), state: Word) bool {
            const Ops = PackedOps(Word);
            assert(!Ops.eql(state, Ops.empty));
            return switch (self.*) {
                .mask => |test_| test_.matches(state),
                .limit => |limit| result: {
                    const field = limit.field;
                    assert(limit.cutoff <= field.max_code);
                    const raw = Ops.get_field(state, field.offset, field.width);
                    break :result (raw < limit.cutoff) == limit.lower;
                },
                .relation => |relation| result: {
                    const a = relation.lhs;
                    const b = relation.rhs;
                    assert((a.int_base == null) == (b.int_base == null));
                    const raw_a = Ops.get_field(state, a.offset, a.width);
                    const raw_b = Ops.get_field(state, b.offset, b.width);
                    if (a.int_base) |base_a| {
                        assert(a.width <= 32 and b.width <= 32);
                        const lhs = @as(i64, @intCast(raw_a)) + base_a;
                        const rhs = @as(i64, @intCast(raw_b)) + b.int_base.?;
                        break :result int_compare(relation.cmp, lhs, rhs);
                    }
                    break :result int_compare(relation.cmp, raw_a, raw_b);
                },
                .membership => |members| result: {
                    const f = members.field;
                    assert(f.max_code < 64);
                    const raw = Ops.get_field(state, f.offset, f.width);
                    const contains = members.codes & (@as(u64, 1) << @as(u6, @intCast(raw))) != 0;
                    break :result contains != members.negate;
                },
            };
        }
    };
}

pub fn PredOp(comptime Word: type) type {
    return union(enum) { test_: PredicateTest(Word), constant: bool, not, and_, or_, implies };
}

pub fn FastPred(comptime Word: type) type {
    return union(enum) {
        constant: bool,
        test_: PredicateTest(Word),
        program: []const PredOp(Word),
        reject_patterns: Range,
        reject_table: TruthTable,
        guarded_inv: struct {
            guard: PredicateTest(Word),
            guard2: ?PredicateTest(Word) = null,
            tape: Range,
        },

        pub inline fn eval(
            self: *const @This(),
            model: *const CompiledModel(Word),
            state: Word,
        ) Bail!bool {
            const Ops = PackedOps(Word);
            assert(!Ops.eql(state, Ops.empty));
            assert(model.total_bits < Ops.bits);
            return switch (self.*) {
                .constant => |result| result,
                .test_ => |*test_| test_.matches(state),
                .program => |tape| eval_pred_program(Word, state, tape),
                .reject_patterns => |range| !matches_pattern(
                    Word,
                    state,
                    try pool_slice(Word, model.pattern_masks, range),
                    try pool_slice(Word, model.pattern_values, range),
                ),
                .reject_table => |table| result: {
                    const raw = Ops.get_field(state, table.offset, table.width);
                    const bit = @as(u64, 1) << @as(u6, @truncate(raw));
                    break :result table.rejects[raw / 64] & bit == 0;
                },
                .guarded_inv => |gi| result: {
                    if (!gi.guard.matches(state)) break :result true;
                    if (gi.guard2) |g2| if (!g2.matches(state)) break :result true;
                    break :result try eval_predicate(Word, model, state, gi.tape);
                },
            };
        }
    };
}

fn eval_pred_program(comptime Word: type, state: Word, tape: []const PredOp(Word)) bool {
    assert(tape.len > 0);
    assert(!PackedOps(Word).eql(state, PackedOps(Word).empty));
    // The compiler verifies the maximum stack depth before publishing a program.
    var stack: u64 = 0;
    for (tape) |*op| {
        switch (op.*) {
            .test_ => |*test_| stack = (stack << 1) | @intFromBool(test_.matches(state)),
            .constant => |value_| stack = (stack << 1) | @intFromBool(value_),
            .not => stack ^= 1,
            .and_ => stack = (stack >> 1) & (stack | ~@as(u64, 1)),
            .or_ => stack = (stack >> 1) | (stack & 1),
            .implies => stack = ((stack >> 1) ^ 1) | (stack & 1),
        }
    }
    assert(stack <= 1);
    return stack != 0;
}

pub const ViewPart = struct {
    ops: Range,
    field: Field,
};

pub fn ViewSpec(comptime Word: type) type {
    return union(enum) {
        mask: Word,
        parts: []const ViewPart,
    };
}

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

pub fn SymmetrySpec(comptime Word: type) type {
    return struct {
        invariant_mask: Word,
        perm_count: u32,
        ops: []const SymOp = &.{},
        maps: []const u16 = &.{},
        /// Set when the group is a product of full symmetric groups and every packed item is
        /// fixed or owned by exactly one symmetric element: canonicalization then sorts element
        /// columns in O(n^2) instead of enumerating all `perm_count` permutations.
        columns: ?ColumnSym = null,
    };
}

/// Marks a fixed item (`owner`) or an absent (element, class) item (`inv`).
pub const col_none: u16 = std.math.maxInt(u16);
pub const max_col_elems: usize = 64;
pub const max_col_blocks: usize = 8;

/// Items `[start, start + len)` of `ColumnSym.owner/class`; `inv[inv_start + e * classes + c]`
/// is the item owned by element `e` with class `c` (`col_none` when `e` has no such item).
pub const ColDomain = struct {
    start: u32,
    len: u16,
    classes: u16,
    inv_start: u32,
};

pub const ColScalar = struct { field: Field, dom: u16 };
pub const ColFcn = struct { first: Field, count: u16, dom: u16 };

pub const ColOp = union(enum) {
    /// Enumeration scalar whose code indexes domain items.
    scalar_enum: ColScalar,
    /// Subset scalar whose bit `i` is domain item `i`.
    scalar_subset: ColScalar,
    /// Function whose keys are domain items: values move with their key's owner.
    fcn_keys: ColFcn,
    /// Function with fixed keys whose values are enumeration codes of domain items.
    fcn_enum: ColFcn,
    /// Function with fixed keys whose values are subsets of domain items.
    fcn_subset: ColFcn,
};

/// Column-decomposable symmetry over a product of full symmetric groups (one per block of
/// global elements `[block_start[b], block_start[b] + block_len[b])`).
pub const ColumnSym = struct {
    elem_count: u8,
    block_count: u8,
    block_start: [max_col_blocks]u8 = @splat(0),
    block_len: [max_col_blocks]u8 = @splat(0),
    ops: []const ColOp,
    doms: []const ColDomain,
    owner: []const u16,
    class: []const u16,
    inv: []const u16,
};

pub fn CompiledModel(comptime Word: type) type {
    return struct {
        total_bits: u32,
        init_states: ?[]const Word = null,
        init_ops: ?Range = null,
        init_product: ?InitProduct(Word) = null,
        ops: []const BytecodeOp(Word) = &.{},
        /// Each rule is responsible for a complete successor, including singleton variables.
        bit_rules: BitRules(Word) = .{},
        delta_rules: []const DeltaRule(Word) = &.{},
        delta_guards: FastGuards(Word) = .{},
        rule_updates: []const RuleUpdate(Word) = &.{},
        rule_guards: []const FastPred(Word) = &.{},
        det_actions: []const DetAction = &.{},
        det_guards: FastGuards(Word) = .{},
        constraints: ?Range = null,
        constraints_fast: ?FastPred(Word) = null,
        invariants: []const Range = &.{},
        invariants_fast: []const ?FastPred(Word) = &.{},
        except_invs: []const ExceptInv = &.{},
        pattern_masks: []const Word = &.{},
        pattern_values: []const Word = &.{},
        action_masks: []const Word = &.{},
        action_values: []const Word = &.{},
        /// Empty checks every conjunct. Otherwise indexed by action ID into inv_indices.
        action_inv_indices: []const Range = &.{},
        inv_indices: []const u32 = &.{},
        implied_inits: []const Range = &.{},
        implied_actions: []const Range = &.{},
        view: ?ViewSpec(Word) = null,
        symmetry: ?SymmetrySpec(Word) = null,
        values: []const u64 = &.{},
        pop_grid_cells: []const PopGridCell(Word) = &.{},
        pop_grid_blocks: []const PopGridBlock(Word) = &.{},
        sequences: []const Sequence = &.{},
        functions: []const Function = &.{},
        /// Field metadata for explicit validation and literal initial states.
        trusted_domains: bool = false,
        state_fields: []const Field = &.{},
        state_sequences: []const u32 = &.{},
        state_domain: ?Range = null,
        required_assignments: u64 = 0,
    };
}

pub const all_invariants: u64 = std.math.maxInt(u64);
pub const no_except_key: u64 = std.math.maxInt(u64);

pub fn Transition(comptime Word: type) type {
    return struct {
        state: Word,
        action_id: u32,
        inv_mask: u64 = all_invariants,
    };
}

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
    assert(rhs >= std.math.minInt(i32) and rhs <= std.math.maxInt(i32));
    assert(lhs >= std.math.minInt(i32) and lhs <= std.math.maxInt(i32));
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

const no_action: u32 = std.math.maxInt(u32);
const instruction_limit: u32 = 1 << 20;
const init_instruction_limit: u64 = 1 << 32;

noinline fn Vm(comptime Word: type) type {
    return struct {
        const Self = @This();
        const Ops = PackedOps(Word);
        const Op = BytecodeOp(Word);
        const Model = CompiledModel(Word);

        const Output = struct {
            state: Word = Ops.zero,
            assigned: Word = Ops.zero,
            logical: u64 = 0,
            except_key: u64 = no_except_key,
            except_writes: u8 = 0,
        };

        const LoopFrame = struct {
            loop: Loop,
            values: LoopValues,
            body: u32,
            stack_len: u32,
            stack_floor: u32,
            prev_local: u64,
            prev_had: bool,
            // Explicit stores are rare. Save only the slots they actually overwrite.
            stored: u16 = 0,
            stored_present: u16 = 0,
            at_value: ?u64,
            output: Output,
            emitted_before: u32,
            saw_child_emit: bool = false,
        };

        model: *const Model,
        tape: []const Op,
        current: Word,
        state_mask: Word,
        action_id: ?u32 = null,
        inv_mask: u64 = all_invariants,
        track_except_layout: ?u16 = null,
        except_inv_mask: u64 = 0,
        output: Output = .{},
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

        fn run(self: *Self, context: anytype, comptime emit: anytype) Bail!void {
            assert(self.tape.len <= std.math.maxInt(u32));
            assert(self.pc <= self.tape.len);
            var remaining: u64 = if (self.action_id == no_action)
                init_instruction_limit
            else
                instruction_limit;
            while (self.pc < self.tape.len and !self.disabled) {
                if (remaining == 0) return error.Bail;
                remaining -= 1;
                const op = self.tape[self.pc];
                self.pc += 1;
                switch (op) {
                    .jump => |target| try self.jump(target),
                    .jump_if_false, .jump_if_true => |target| {
                        if (try as_bool(try self.stack.pop()) == (op == .jump_if_true)) {
                            try self.jump(target);
                        }
                    },
                    .loop_int => |loop| {
                        const hi = try as_int(try self.stack.pop());
                        const lo = try as_int(try self.stack.pop());
                        try self.begin_loop(loop, .{ .ints = .{ .next = lo, .last = hi } });
                    },
                    .loop_idx => |spec| {
                        const values = try pool_slice(u64, self.model.values, spec.values);
                        try self.begin_loop(spec.loop, .{ .indices = values });
                    },
                    .loop_set_bit => |spec| {
                        const bits = try self.stack.pop();
                        const values: LoopValues = .{ .set = .{ .bits = bits, .base = spec.base } };
                        try self.begin_loop(spec.loop, values);
                    },
                    .loop_end => try self.end_loop(false),
                    .guard_bail_if_false => {
                        if (!try as_bool(try self.stack.pop())) try self.disable_branch();
                    },
                    .emit_state => try self.emit_state(context, emit),
                    .bail => return error.Bail,
                    else => try self.eval_op(op),
                }
            }
            if (!self.disabled and self.loop_count != 0) return error.Bail;
            assert(self.pc <= self.tape.len);
            assert(self.loop_count <= self.loops.len);
        }

        fn eval_op(self: *Self, op: Op) Bail!void {
            assert(self.stack.len <= self.stack.values.len);
            assert(self.pc > 0);
            switch (op) {
                .push => |value| try self.stack.push(value),
                .drop => _ = try self.stack.pop(),
                .dup => {
                    const value = try self.stack.pop();
                    try self.stack.push(value);
                    try self.stack.push(value);
                },
                .load_local => |slot| {
                    if (self.local_mask & local_bit(slot) == 0) return error.Bail;
                    try self.stack.push(self.locals[slot]);
                },
                .store_local => |slot| {
                    self.store_local(slot, try self.stack.pop());
                },
                .read_bit => |bit| {
                    const field: Field = .{ .offset = bit, .width = 1 };
                    try self.stack.push(try self.read_field(.current, field));
                },
                .read_field => |read| {
                    try self.stack.push(try self.read_field(read.source, read.field));
                },
                .pop_count => |mask| {
                    const word = try self.read_word(.current);
                    try self.check_mask(mask);
                    try self.stack.push(Ops.popcount(word, mask));
                },
                .pop_rule => |rule| {
                    const word = try self.read_word(.current);
                    try self.stack.push(@intFromBool(try self.pop_rule(word, &rule)));
                },
                .bool_pop_grid => |range| try self.pop_grid(range),
                .eq => {
                    const rhs = try self.stack.pop();
                    try self.stack.push(@intFromBool((try self.stack.pop()) == rhs));
                },
                .bool_not => try self.stack.push(@intFromBool(!try as_bool(try self.stack.pop()))),
                .assign_field => |field| try self.assign_field(field, try self.stack.pop(), false),
                .patch_field => |field| try self.assign_field(field, try self.stack.pop(), true),
                .or_bit, .clear_bit => |bit| {
                    const field: Field = .{ .offset = bit, .width = 1 };
                    try self.assign_field(field, @intFromBool(op == .or_bit), false);
                },
                .unchanged => |mask| try self.write_mask(
                    try self.read_word(.current),
                    mask,
                    false,
                ),
                .copy_unchanged => |copy| {
                    try self.write_mask(try self.read_word(.current), copy.mask, false);
                    self.output.logical |= copy.logical;
                },
                .mark_assigned => |slot| {
                    if (!self.can_emit()) return error.Bail;
                    self.output.logical |= @as(u64, 1) << slot;
                },
                .at => try self.stack.push(self.at_value orelse return error.Bail),
                .save_at => self.at_value = try self.stack.pop(),
                else => try self.eval_value(op),
            }
        }

        fn eval_value(self: *Self, op: Op) Bail!void {
            const stack = &self.stack;
            assert(stack.len <= stack.values.len);
            assert(self.pc > 0);
            switch (op) {
                .int_cmp => |cmp| {
                    const rhs = try as_int(try stack.pop());
                    const lhs = try as_int(try stack.pop());
                    try stack.push(@intFromBool(int_compare(cmp, lhs, rhs)));
                },
                .int_add => try arithmetic(stack, .add),
                .int_sub => try arithmetic(stack, .sub),
                .int_mul => try arithmetic(stack, .mul),
                .int_div_floor => try arithmetic(stack, .div_floor),
                .int_mod => try arithmetic(stack, .mod),
                .int_neg => try arithmetic(stack, .neg),
                .int_in_range => |range| {
                    const value = try as_int(try stack.pop());
                    try stack.push(@intFromBool(value >= range.lo and value <= range.hi));
                },
                .int_in_bit_mask => |spec| {
                    const value = try as_int(try stack.pop());
                    try stack.push(@intFromBool(set_member_bit(value, spec.base) & spec.mask != 0));
                },
                .int_in_slice => |range| {
                    try self.stack.push_int_in(try pool_slice(u64, self.model.values, range));
                },
                .set_union => try set_binary(stack, .union_bits),
                .set_inter => try set_binary(stack, .inter),
                .set_diff => try set_binary(stack, .diff),
                .set_subseteq => try set_binary(stack, .subseteq),
                .set_card => try stack.push(@popCount(try stack.pop())),
                .set_bit_test => |domain| try set_element(stack, .test_bit, domain),
                .set_add_int => |domain| try set_element(stack, .add, domain),
                .set_rem_int => |domain| try set_element(stack, .remove, domain),
                .seq_len, .seq_head, .seq_index => |read| try self.sequence_read(op, read),
                .seq_tail, .seq_append => |write| try self.sequence_write(op, write),
                .fcn_index => |read| {
                    const field = try self.function_field(read.layout, try stack.pop());
                    try stack.push(try self.read_field(read.source, field));
                },
                .except_update => |layout| {
                    const value = try stack.pop();
                    const key = try stack.pop();
                    const field = try self.function_field(layout, key);
                    try self.assign_field(field, value, true);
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
                else => unreachable,
            }
        }

        fn pop_rule(self: *const Self, word: Word, rule: *const PopRule(Word)) Bail!bool {
            if (rule.self_bit >= self.model.total_bits) return error.Bail;
            try self.check_mask(rule.nbr_mask);
            const n = Ops.popcount(word, rule.nbr_mask);
            assert(n <= self.model.total_bits);
            if (n >= 64) return error.Bail;
            assert(rule.self_bit < Ops.bits);
            const lut = if (Ops.test_bit(word, rule.self_bit)) rule.alive_lut else rule.dead_lut;
            return lut & (@as(u64, 1) << @intCast(n)) != 0;
        }

        fn pop_grid(self: *Self, range: Range) Bail!void {
            const cells = try pool_slice(PopGridCell(Word), self.model.pop_grid_cells, range);
            assert(cells.len == range.len);
            const word = try self.read_word(.current);
            for (cells) |*cell| {
                const field: Field = .{ .offset = cell.output_bit, .width = 1 };
                const alive = try self.pop_rule(word, &cell.rule);
                try self.assign_field(field, @intFromBool(alive), false);
            }
            assert(self.pc > 0);
        }

        fn field_mask(self: *const Self, field: Field) Bail!Word {
            if (field.width > 64 or field.offset > self.model.total_bits or
                field.width > self.model.total_bits - field.offset) return error.Bail;
            assert(field.offset <= self.model.total_bits);
            assert(self.model.total_bits < Ops.bits);
            return Ops.set_field(Ops.zero, field.offset, field.width, mask64(field.width));
        }

        fn check_mask(self: *const Self, mask: Word) Bail!void {
            assert(self.model.total_bits < Ops.bits);
            assert(!Ops.eql(self.state_mask, Ops.empty));
            if (!Ops.eql(Ops.bit_and(mask, self.state_mask), mask)) return error.Bail;
        }

        fn read_word(self: *const Self, source: StateSource) Bail!Word {
            assert(self.model.total_bits < Ops.bits);
            assert(!Ops.eql(self.current, Ops.empty));
            if (source == .next) return self.output.state;
            if (self.action_id == no_action) return error.Bail;
            return self.current;
        }

        inline fn read_field(self: *const Self, source: StateSource, field: Field) Bail!u64 {
            const mask = try self.field_mask(field);
            if (source == .next and !Ops.eql(Ops.bit_and(self.output.assigned, mask), mask)) {
                return error.Bail;
            }
            if (source == .next and field.width == 0) {
                if (field.assignment) |slot| {
                    if (self.output.logical & (@as(u64, 1) << slot) == 0) return error.Bail;
                }
            }
            const state = try self.read_word(source);
            assert(field.width <= 64);
            assert(field.offset <= self.model.total_bits);
            return field.decode(Ops.get_field(state, field.offset, field.width));
        }

        inline fn assign_field(self: *Self, field: Field, value: u64, patch: bool) Bail!void {
            const mask = try self.field_mask(field);
            const raw = try field.encode(value);
            assert(field.width <= 64);
            assert(raw <= mask64(field.width));
            const state = Ops.set_field(Ops.zero, field.offset, field.width, raw);
            try self.write_mask(state, mask, patch);
            if (field.assignment) |slot| self.output.logical |= @as(u64, 1) << slot;
        }

        fn write_mask(self: *Self, value: Word, mask: Word, patch: bool) Bail!void {
            if (!self.can_emit()) return error.Bail;
            try self.check_mask(mask);
            assert(self.model.total_bits < Ops.bits);
            const overlap = Ops.bit_and(self.output.assigned, mask);
            if (patch) {
                if (!Ops.eql(overlap, mask)) return error.Bail;
            } else {
                const expected = Ops.bit_and(overlap, value);
                const assigned = Ops.bit_and(overlap, self.output.state);
                if (!Ops.eql(expected, assigned)) return error.Bail;
            }
            const keep = Ops.bit_and(self.output.state, Ops.bit_not(mask));
            self.output.state = Ops.bit_or(keep, Ops.bit_and(value, mask));
            self.output.assigned = Ops.bit_or(self.output.assigned, mask);
            assert(Ops.eql(Ops.bit_and(self.output.assigned, mask), mask));
            assert(Ops.eql(Ops.bit_and(self.output.state, mask), Ops.bit_and(value, mask)));
        }

        fn sequence_length(self: *const Self, seq: *const Sequence, source: StateSource) Bail!u32 {
            assert(seq.len.width <= 64);
            const len = try self.read_field(source, seq.len);
            if (len > seq.capacity) return error.Bail;
            assert(len <= seq.capacity);
            return @intCast(len);
        }

        fn sequence_read(self: *Self, op: Op, read: SequenceRead) Bail!void {
            if (read.layout >= self.model.sequences.len) return error.Bail;
            assert(read.layout < self.model.sequences.len);
            assert(op == .seq_len or op == .seq_head or op == .seq_index);
            const seq = &self.model.sequences[read.layout];
            const len = try self.sequence_length(seq, read.source);
            if (op == .seq_len) return self.stack.push(len);
            const index = if (op == .seq_index) try as_int(try self.stack.pop()) else 1;
            if (index < 1 or index > len) return error.Bail;
            assert(index > 0);
            const field = try seq.element(@intCast(index - 1));
            try self.stack.push(try self.read_field(read.source, field));
        }

        fn sequence_write(self: *Self, op: Op, write: SequenceWrite) Bail!void {
            if (write.to >= self.model.sequences.len or
                write.from.layout >= self.model.sequences.len) return error.Bail;
            const source = &self.model.sequences[write.from.layout];
            const dest = &self.model.sequences[write.to];
            const len = try self.sequence_length(source, write.from.source);
            if (op == .seq_tail and len == 0) return error.Bail;
            assert(op == .seq_tail or op == .seq_append);
            const append = op == .seq_append;
            const next_len = if (append) len + 1 else len - 1;
            if (next_len > dest.capacity) return error.Bail;
            assert(next_len <= dest.capacity);
            const appended = if (append) try self.stack.pop() else 0;
            if (self.model.trusted_domains and write.from.source == .current) {
                if (try self.sequence_dense(source, dest, len, appended, append, write.patch)) {
                    return;
                }
            }
            // Build from the original output before assigning any fields, including in-place tail.
            var result = Ops.zero;
            for (0..next_len) |index_usize| {
                const index: u32 = @intCast(index_usize);
                const value = if (append and index == len)
                    appended
                else
                    try self.read_field(
                        write.from.source,
                        try source.element(if (append) index else index + 1),
                    );
                const field = try dest.element(index);
                _ = try self.field_mask(field);
                result = Ops.set_field(result, field.offset, field.width, try field.encode(value));
            }
            try self.assign_field(dest.len, next_len, write.patch);
            var index: u32 = 0;
            while (index < dest.capacity) : (index += 1) {
                const field = try dest.element(index);
                const mask = try self.field_mask(field);
                try self.write_mask(result, mask, write.patch);
                if (field.assignment) |slot| self.output.logical |= @as(u64, 1) << slot;
            }
            assert(index == dest.capacity);
        }

        fn sequence_dense(
            self: *Self,
            source: *const Sequence,
            dest: *const Sequence,
            len: u32,
            appended: u64,
            append: bool,
            patch: bool,
        ) Bail!bool {
            assert(len <= source.capacity);
            assert(append or len != 0);
            const size = dense_sequence_width(source, dest) orelse return false;
            const raw = try dense_sequence_value(
                Word,
                self.current,
                source,
                dest,
                len,
                if (append) appended else null,
            );
            const mask = Ops.set_field(Ops.zero, dest.len.offset, size, mask64(size));
            const bits = Ops.set_field(Ops.zero, dest.len.offset, size, raw);
            try self.write_mask(bits, mask, patch);
            if (dest.len.assignment) |slot| self.output.logical |= @as(u64, 1) << slot;
            return true;
        }

        fn function_field(self: *const Self, layout: u32, key: u64) Bail!Field {
            if (layout >= self.model.functions.len) return error.Bail;
            assert(layout < self.model.functions.len);
            return self.model.functions[layout].field_at(self.model.values, key);
        }

        fn jump(self: *Self, target: u32) Bail!void {
            if (target < self.pc or target > self.tape.len) return error.Bail;
            assert(self.pc > 0);
            if (self.loop_count > 0 and target >= self.loops[self.loop_count - 1].loop.end) {
                return error.Bail;
            }
            self.pc = target;
            assert(self.pc <= self.tape.len);
        }

        fn store_local(self: *Self, slot: u4, value: u64) void {
            assert(self.loop_count <= self.loops.len);
            const bit = local_bit(slot);
            if (self.loop_count > 0) {
                const frame = &self.loops[self.loop_count - 1];
                if (slot != frame.loop.slot and frame.stored & bit == 0) {
                    frame.stored |= bit;
                    if (self.local_mask & bit != 0) {
                        frame.stored_present |= bit;
                        self.stored_locals[self.loop_count - 1][slot] = self.locals[slot];
                    }
                }
                assert(frame.stored_present & ~frame.stored == 0);
            }
            self.locals[slot] = value;
            self.local_mask |= bit;
        }

        fn restore_stores(self: *Self, frame: *LoopFrame) void {
            assert(self.loop_count > 0 and self.loop_count <= self.loops.len);
            assert(frame.stored & local_bit(frame.loop.slot) == 0);
            assert(frame.stored_present & ~frame.stored == 0);
            self.local_mask &= ~frame.stored;
            self.local_mask |= frame.stored_present;
            var present = frame.stored_present;
            while (present != 0) : (present &= present - 1) {
                const index = @ctz(present);
                self.locals[index] = self.stored_locals[self.loop_count - 1][index];
            }
            frame.stored = 0;
            frame.stored_present = 0;
        }

        fn begin_loop(self: *Self, loop: Loop, values: LoopValues) Bail!void {
            if (loop.end <= self.pc or loop.end > self.tape.len) return error.Bail;
            if (self.tape[loop.end - 1] != .loop_end or self.loop_count == self.loops.len) {
                return error.Bail;
            }
            if (self.loop_count > 0 and loop.end >= self.loops[self.loop_count - 1].loop.end) {
                return error.Bail;
            }
            if (loop.mode == .emit and !self.can_emit()) return error.Bail;
            assert(self.loop_count < self.loops.len);
            assert(self.stack.floor <= self.stack.len);
            var pending = values;
            const first = (try pending.next_value()) orelse {
                if (loop.mode == .emit and self.loop_count > 0) {
                    self.loops[self.loop_count - 1].saw_child_emit = true;
                }
                self.pc = loop.end;
                if (loop.mode != .emit) try self.stack.push(@intFromBool(loop.mode == .all));
                return;
            };
            const had_local = self.local_mask & local_bit(loop.slot) != 0;
            const frame = &self.loops[self.loop_count];
            frame.* = .{
                .loop = loop,
                .values = pending,
                .body = self.pc,
                .stack_len = self.stack.len,
                .stack_floor = self.stack.floor,
                .prev_local = if (had_local) self.locals[loop.slot] else undefined,
                .prev_had = had_local,
                .at_value = self.at_value,
                .output = undefined,
                .emitted_before = self.emitted,
            };
            if (loop.mode == .emit) {
                frame.output = self.output;
                if (self.loop_count > 0) self.loops[self.loop_count - 1].saw_child_emit = true;
            }
            self.loop_count += 1;
            assert(self.loop_count <= self.loops.len);
            self.stack.floor = self.stack.len;
            self.locals[loop.slot] = first;
            self.local_mask |= local_bit(loop.slot);
        }

        fn end_loop(self: *Self, disabled: bool) Bail!void {
            if (self.loop_count == 0) return error.Bail;
            assert(self.loop_count <= self.loops.len);
            const frame = &self.loops[self.loop_count - 1];
            assert(frame.body < frame.loop.end);
            assert(frame.stack_floor <= frame.stack_len);
            if (self.pc != frame.loop.end) return error.Bail;
            assert(self.pc <= self.tape.len);
            const predicate = switch (frame.loop.mode) {
                .all, .any => try as_bool(try self.stack.pop()),
                .emit => false,
            };
            if (!disabled and self.stack.len != frame.stack_len) return error.Bail;
            assert(self.stack.floor == frame.stack_len);
            if (!disabled and !frame.saw_child_emit and
                frame.loop.mode == .emit and self.emitted == frame.emitted_before)
            {
                if (!Ops.eql(self.output.assigned, frame.output.assigned) or
                    !Ops.eql(self.output.state, frame.output.state) or
                    self.output.logical != frame.output.logical) return error.Bail;
            }
            self.stack.len = frame.stack_len;
            if (frame.stored != 0) self.restore_stores(frame);
            self.at_value = frame.at_value;
            if (frame.loop.mode == .emit) self.output = frame.output;

            const existential = frame.loop.mode == .any;
            const short_circuit = frame.loop.mode != .emit and predicate == existential;
            if (!short_circuit) {
                if (try frame.values.next_value()) |value| {
                    assert(self.local_mask & local_bit(frame.loop.slot) != 0);
                    self.locals[frame.loop.slot] = value;
                    self.pc = frame.body;
                    frame.emitted_before = self.emitted;
                    frame.saw_child_emit = false;
                    return;
                }
            }
            self.loop_count -= 1;
            const slot = frame.loop.slot;
            if (frame.prev_had) {
                self.locals[slot] = frame.prev_local;
            } else {
                self.local_mask &= ~local_bit(slot);
            }
            self.stack.floor = frame.stack_floor;
            if (frame.loop.mode != .emit) {
                const answer = if (short_circuit) predicate else !existential;
                try self.stack.push(@intFromBool(answer));
            }
        }

        fn disable_branch(self: *Self) Bail!void {
            if (!self.can_emit()) return error.Bail;
            assert(self.loop_count <= self.loops.len);
            if (self.loop_count == 0) {
                assert(self.stack.floor == 0);
                self.disabled = true;
                return;
            }
            const frame = &self.loops[self.loop_count - 1];
            assert(frame.loop.mode == .emit);
            self.pc = frame.loop.end;
            try self.end_loop(true);
        }

        fn can_emit(self: *const Self) bool {
            assert(self.loop_count <= self.loops.len);
            assert(self.stack.floor <= self.stack.len);
            return self.action_id != null and
                (self.loop_count == 0 or self.loops[self.loop_count - 1].loop.mode == .emit);
        }

        fn emit_state(self: *Self, context: anytype, comptime emit: anytype) Bail!void {
            if (!self.can_emit()) return error.Bail;
            if (!Ops.eql(self.output.assigned, self.state_mask)) return error.Bail;
            if (self.output.logical & self.model.required_assignments !=
                self.model.required_assignments) return error.Bail;
            assert(self.action_id != null);
            assert(!Ops.eql(self.output.state, Ops.empty));
            var inv_mask = self.inv_mask;
            if (self.model.trusted_domains and self.track_except_layout != null and
                self.except_inv_mask != 0 and self.output.except_writes <= 1 and
                self.model.invariants.len <= 64)
            {
                if (self.output.except_writes == 1) {
                    try check_except_invs(
                        Word,
                        self.model,
                        self.output.state,
                        self.track_except_layout.?,
                        self.output.except_key,
                        self.except_inv_mask,
                    );
                }
                if (inv_mask == all_invariants) {
                    const n = self.model.invariants.len;
                    inv_mask = if (n >= 64) all_invariants else mask64(@intCast(n));
                }
                inv_mask &= ~self.except_inv_mask;
            }
            try emit(context, Transition(Word){
                .state = self.output.state,
                .action_id = self.action_id.?,
                .inv_mask = inv_mask,
            });
            assert(self.emitted < instruction_limit);
            self.emitted += 1;
            assert(self.emitted > 0);
        }

        fn validate_sequence(self: *const Self, layout: u32) Bail!void {
            if (layout >= self.model.sequences.len) return error.Bail;
            assert(layout < self.model.sequences.len);
            const seq = &self.model.sequences[layout];
            const len = try self.sequence_length(seq, .current);
            assert(len <= seq.capacity);
            var index: u32 = 0;
            while (index < seq.capacity) : (index += 1) {
                const field = try seq.element(index);
                _ = try self.field_mask(field);
                if (index < len) {
                    _ = try self.read_field(.current, field);
                } else if (Ops.get_field(self.current, field.offset, field.width) != 0) {
                    return error.Bail;
                }
            }
            assert(index == seq.capacity);
        }
    };
}

pub fn dense_sequence_width(source: *const Sequence, dest: *const Sequence) ?u32 {
    const elem = source.first.width;
    const size = @as(u32, dest.len.width) + @as(u32, dest.capacity) * dest.first.width;
    assert(source.len.width <= 64 and dest.len.width <= 64);
    assert(elem <= 64 and dest.first.width <= 64);
    if (size > 64 or source.stride != 0 or dest.stride != 0 or
        elem != dest.first.width or source.first.int_base != dest.first.int_base or
        source.first.max_code > dest.first.max_code or
        dest.first.offset != @as(u32, dest.len.offset) + dest.len.width) return null;
    return size;
}

inline fn dense_sequence_value(
    comptime Word: type,
    word: Word,
    source: *const Sequence,
    dest: *const Sequence,
    len: u32,
    appended: ?u64,
) Bail!u64 {
    const Ops = PackedOps(Word);
    const elem = source.first.width;
    const append = appended != null;
    assert(len <= source.capacity);
    if (!append and len == 0) return error.Bail;
    const next_len = if (append) len + 1 else len - 1;
    if (next_len > dest.capacity) return error.Bail;
    const kept = if (append) len else next_len;
    const source_bits = kept * elem;
    assert(@as(u32, dest.len.width) + next_len * elem <= 64);
    const start = @as(u32, source.first.offset) + if (appended == null) @as(u32, elem) else 0;
    var raw = try dest.len.encode(next_len);
    if (source_bits != 0) {
        const payload = Ops.get_field(word, start, source_bits);
        raw |= payload << @intCast(dest.len.width);
    }
    if (appended) |value_| {
        const code = try dest.first.encode(value_);
        if (elem != 0) raw |= code << @intCast(@as(u32, dest.len.width) + source_bits);
    }
    return raw;
}

fn local_bit(slot: u4) u16 {
    const bit = @as(u16, 1) << slot;
    assert(@popCount(bit) == 1);
    assert(@ctz(bit) == slot);
    return bit;
}

/// Check table shape before calling initial_states or successors.
pub fn validate_model(comptime Word: type, model: *const CompiledModel(Word)) Bail!void {
    const Ops = PackedOps(Word);
    if (model.total_bits >= Ops.bits or model.ops.len > std.math.maxInt(u32)) return error.Bail;
    if (model.invariants.len > std.math.maxInt(u32)) return error.Bail;
    if (model.init_states == null and model.init_ops == null and model.init_product == null) {
        return error.Bail;
    }
    assert(model.total_bits < Ops.bits);
    const rules = &model.bit_rules;
    const padded: u64 = (@as(u64, rules.len) + 3) & ~@as(u64, 3);
    if (padded > std.math.maxInt(u32)) return error.Bail;
    assert(padded >= rules.len and padded - rules.len < 4);
    if (rules.guard_masks.len != padded or rules.guard_vals.len != padded or
        rules.write_keeps.len != padded or rules.write_sets.len != padded or
        rules.action_ids.len != padded or rules.inv_masks.len != padded) return error.Bail;
    const mask = Ops.low_mask(model.total_bits);
    for (0..rules.len) |index| {
        if (rules.action_ids[index] > std.math.maxInt(i32)) return error.Bail;
        const guard_val = rules.guard_vals[index];
        if (!Ops.eql(Ops.bit_and(rules.guard_masks[index], guard_val), guard_val)) {
            return error.Bail;
        }
        const used = Ops.bit_or(rules.guard_masks[index], rules.write_sets[index]);
        if (!Ops.eql(Ops.bit_and(mask, used), used)) return error.Bail;
    }
    if (model.action_masks.len != model.action_values.len) return error.Bail;
    for (model.det_actions) |action| {
        if (action.action_id > std.math.maxInt(i32) or action.entry > action.ops.len) {
            return error.Bail;
        }
        if (action.guard) |index| if (index >= model.action_masks.len) return error.Bail;
        _ = try pool_slice(BytecodeOp(Word), model.ops, action.ops);
    }
    if (model.invariants_fast.len != 0 and model.invariants_fast.len != model.invariants.len) {
        return error.Bail;
    }
    for (model.implied_actions) |range| _ = try pool_slice(BytecodeOp(Word), model.ops, range);
    if (model.view) |view| switch (view) {
        .mask => |m| if (!Ops.eql(Ops.bit_and(mask, m), m)) return error.Bail,
        .parts => |parts| for (parts) |part| {
            _ = try pool_slice(BytecodeOp(Word), model.ops, part.ops);
            if (part.field.width > 64 or
                @as(u32, part.field.offset) + part.field.width >= Ops.bits)
            {
                return error.Bail;
            }
        },
    };
    try validate_delta_rules(Word, model, mask);
    try validate_except_invs(Word, model);
    assert(padded % 4 == 0);
}

fn validate_except_invs(comptime Word: type, model: *const CompiledModel(Word)) Bail!void {
    assert(model.total_bits < PackedOps(Word).bits);
    assert(model.invariants.len <= std.math.maxInt(u32));
    const valid_mask: u64 = if (model.invariants.len >= 64)
        all_invariants
    else
        mask64(@intCast(model.invariants.len));
    for (model.except_invs) |ei| {
        if (ei.inv_mask == 0 or ei.inv_mask & ~valid_mask != 0) return error.Bail;
        if (ei.fcn_layout >= model.functions.len) return error.Bail;
        _ = try pool_slice(BytecodeOp(Word), model.ops, ei.body_ops);
        _ = try pool_slice(u64, model.values, ei.domain_keys);
    }
    for (model.det_actions) |action| {
        if (action.except_inv_mask == 0) continue;
        const layout = action.except_layout orelse return error.Bail;
        if (layout >= model.functions.len) return error.Bail;
        var covered: u64 = 0;
        for (model.except_invs) |ei| {
            if (ei.fcn_layout == layout) covered |= ei.inv_mask;
        }
        if (action.except_inv_mask & ~covered != 0) return error.Bail;
    }
}

fn validate_delta_rules(
    comptime Word: type,
    model: *const CompiledModel(Word),
    mask: Word,
) Bail!void {
    const Ops = PackedOps(Word);
    assert(model.total_bits < Ops.bits);
    assert(Ops.eql(mask, Ops.low_mask(model.total_bits)));
    if (model.delta_guards.len != 0) {
        try validate_fast_guards(
            Word,
            &model.delta_guards,
            model.delta_rules.len,
            mask,
            model.total_bits,
        );
    }
    if (model.det_guards.len != 0) {
        try validate_fast_guards(
            Word,
            &model.det_guards,
            model.det_actions.len,
            mask,
            model.total_bits,
        );
    }
    for (model.delta_rules, 0..) |*delta, idx| {
        const has_compact = model.delta_guards.len != 0 and model.delta_guards.ranges[idx].len != 0;
        if (delta.updates.len == 0 and delta.guards.len == 0 and !has_compact) return error.Bail;
        _ = try pool_slice(RuleUpdate(Word), model.rule_updates, delta.updates);
        _ = try pool_slice(FastPred(Word), model.rule_guards, delta.guards);
        const rule = &delta.rule;
        if (rule.action_id > std.math.maxInt(i32)) return error.Bail;
        if (!Ops.eql(Ops.bit_and(rule.guard_mask, rule.guard_val), rule.guard_val)) {
            return error.Bail;
        }
        const used = Ops.bit_or(rule.guard_mask, rule.write_set);
        if (!Ops.eql(Ops.bit_and(mask, used), used)) return error.Bail;
    }
}

fn validate_fast_guards(
    comptime Word: type,
    guards: *const FastGuards(Word),
    expected: usize,
    mask: Word,
    total_bits: u32,
) Bail!void {
    const Ops = PackedOps(Word);
    assert(total_bits < Ops.bits);
    assert(Ops.eql(mask, Ops.low_mask(total_bits)));
    if (guards.len != expected) return error.Bail;
    const padded: u64 = (@as(u64, guards.len) + 3) & ~@as(u64, 3);
    if (guards.guard_masks.len != padded or guards.guard_vals.len != padded or
        guards.ranges.len != guards.len) return error.Bail;
    for (0..guards.len) |i| {
        const gval = guards.guard_vals[i];
        if (!Ops.eql(Ops.bit_and(guards.guard_masks[i], gval), gval)) return error.Bail;
        if (!Ops.eql(Ops.bit_and(mask, guards.guard_masks[i]), guards.guard_masks[i])) {
            return error.Bail;
        }
        const r = guards.ranges[i];
        if (@as(usize, r.start) + r.len > guards.compact.len) return error.Bail;
    }
    for (guards.compact) |cg| {
        if (cg.width_a == 0 or cg.width_a > 64) return error.Bail;
        if (@as(u32, cg.off_a) + cg.width_a > total_bits) return error.Bail;
        if (@backingInt(cg.kind) >= @backingInt(GuardKind.rel_eq)) {
            if (cg.width_b == 0 or cg.width_b > 64) return error.Bail;
            if (@as(u32, cg.off_b) + cg.width_b > total_bits) return error.Bail;
        }
    }
}

pub fn eval_predicate(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    range: Range,
) Bail!bool {
    const raw = try eval_expr_value(Word, model, state, range);
    assert(model.total_bits < PackedOps(Word).bits);
    return as_bool(raw);
}

pub fn eval_expr_value(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    range: Range,
) Bail!u64 {
    const Ops = PackedOps(Word);
    if (model.total_bits >= Ops.bits) return error.Bail;
    const mask = Ops.low_mask(model.total_bits);
    if (!Ops.eql(Ops.bit_and(state, mask), state)) return error.Bail;
    assert(!Ops.eql(state, Ops.empty));
    var vm: Vm(Word) = .{
        .model = model,
        .tape = try pool_slice(BytecodeOp(Word), model.ops, range),
        .current = state,
        .state_mask = mask,
    };
    try vm.run({}, reject_emit);
    if (vm.stack.len != 1) return error.Bail;
    assert(vm.emitted == 0 and !vm.disabled);
    return vm.stack.pop();
}

pub fn eval_action_predicate(
    comptime Word: type,
    model: *const CompiledModel(Word),
    current: Word,
    next: Word,
    range: Range,
) Bail!bool {
    const Ops = PackedOps(Word);
    if (model.total_bits >= Ops.bits) return error.Bail;
    const mask = Ops.low_mask(model.total_bits);
    if (!Ops.eql(Ops.bit_and(current, mask), current)) return error.Bail;
    if (!Ops.eql(Ops.bit_and(next, mask), next)) return error.Bail;
    assert(!Ops.eql(current, Ops.empty) and !Ops.eql(next, Ops.empty));
    var vm: Vm(Word) = .{
        .model = model,
        .tape = try pool_slice(BytecodeOp(Word), model.ops, range),
        .current = current,
        .state_mask = mask,
        .output = .{ .state = next, .assigned = mask, .logical = model.required_assignments },
    };
    try vm.run({}, reject_emit);
    if (vm.stack.len != 1) return error.Bail;
    assert(vm.emitted == 0 and !vm.disabled);
    return as_bool(try vm.stack.pop());
}

pub fn check_implied_actions(
    comptime Word: type,
    model: *const CompiledModel(Word),
    current: Word,
    next: Word,
) Bail!void {
    assert(model.total_bits < PackedOps(Word).bits);
    assert(!PackedOps(Word).eql(current, PackedOps(Word).empty));
    for (model.implied_actions) |range| {
        if (!try eval_action_predicate(Word, model, current, next, range)) return error.Bail;
    }
}

pub fn eval_view(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
) Bail!Word {
    const Ops = PackedOps(Word);
    assert(model.total_bits < Ops.bits);
    assert(!Ops.eql(state, Ops.empty));
    const view = model.view orelse return state;
    return switch (view) {
        .mask => |m| Ops.bit_and(state, m),
        .parts => |parts| result: {
            var out = Ops.zero;
            for (parts) |part| {
                const raw = try part.field.encode(
                    try eval_expr_value(Word, model, state, part.ops),
                );
                out = Ops.set_field(out, part.field.offset, part.field.width, raw);
            }
            if (Ops.eql(out, Ops.empty)) return error.Bail;
            break :result out;
        },
    };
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

fn apply_sym_perm(
    comptime Word: type,
    sym: *const SymmetrySpec(Word),
    perm_idx: u32,
    state: Word,
) Bail!Word {
    const Ops = PackedOps(Word);
    assert(perm_idx < sym.perm_count);
    assert(!Ops.eql(state, Ops.empty));
    var out = Ops.bit_and(state, sym.invariant_mask);
    for (sym.ops) |op| switch (op) {
        .enum_field => |ef| {
            const raw = Ops.get_field(state, ef.field.offset, ef.field.width);
            const base = ef.table_start + perm_idx * ef.domain_len;
            const mapped = try remap_sym_val(.enum_val, sym.maps, base, ef.domain_len, raw);
            out = Ops.set_field(out, ef.field.offset, ef.field.width, mapped);
        },
        .subset_field => |sf| {
            const raw = Ops.get_field(state, sf.field.offset, sf.field.width);
            const base = sf.map_start + perm_idx * sf.len;
            const mapped = try remap_sym_val(.subset_val, sym.maps, base, sf.len, raw);
            out = Ops.set_field(out, sf.field.offset, sf.field.width, mapped);
        },
        .fcn_permute => |fp| {
            const stride: u32 = fp.first.width;
            const kbase = fp.key_map_start + perm_idx * fp.count;
            const ebase = fp.elem_map_start + perm_idx * fp.elem_len;
            for (0..fp.count) |k| {
                const src_off = @as(u32, fp.first.offset) + @as(u32, @intCast(k)) * stride;
                const raw = Ops.get_field(state, src_off, stride);
                const mapped = try remap_sym_val(fp.elem_kind, sym.maps, ebase, fp.elem_len, raw);
                const dst_k = sym.maps[kbase + k];
                if (dst_k >= fp.count) return error.Bail;
                const dst_off = @as(u32, fp.first.offset) + @as(u32, dst_k) * stride;
                out = Ops.set_field(out, dst_off, stride, mapped);
            }
        },
        .seq_remap => |sr| {
            const len = Ops.get_field(state, sr.seq.len.offset, sr.seq.len.width);
            out = Ops.set_field(out, sr.seq.len.offset, sr.seq.len.width, len);
            const ebase = sr.elem_map_start + perm_idx * sr.elem_len;
            const stride: u32 = if (sr.seq.stride == 0) sr.seq.first.width else sr.seq.stride;
            for (0..sr.seq.capacity) |i| {
                const off = @as(u32, sr.seq.first.offset) + @as(u32, @intCast(i)) * stride;
                const raw = Ops.get_field(state, off, sr.seq.first.width);
                const mapped = if (i < len)
                    try remap_sym_val(sr.elem_kind, sym.maps, ebase, sr.elem_len, raw)
                else
                    raw;
                out = Ops.set_field(out, off, sr.seq.first.width, mapped);
            }
        },
    };
    return out;
}

pub fn canonicalize_word(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
) Bail!Word {
    const Ops = PackedOps(Word);
    assert(model.total_bits < Ops.bits);
    assert(!Ops.eql(state, Ops.empty));
    const sym = if (model.symmetry) |*s| s else return state;
    if (sym.columns) |*cs| return canonicalize_columns(Word, cs, sym.invariant_mask, state);
    var best = state;
    for (0..sym.perm_count) |p| {
        const cand = try apply_sym_perm(Word, sym, @intCast(p), state);
        if (Ops.less_than(cand, best)) best = cand;
    }
    return best;
}

/// Exact orbit representative of a column-decomposable state: sorts each block's elements by
/// their columns, then relabels every owned item. Elements with equal columns are swapped by an
/// automorphism of `state`, so tie order cannot change the result.
fn canonicalize_columns(
    comptime Word: type,
    cs: *const ColumnSym,
    invariant_mask: Word,
    state: Word,
) Bail!Word {
    assert(cs.elem_count <= max_col_elems);
    assert(cs.block_count >= 1 and cs.block_count <= max_col_blocks);
    var order: [max_col_elems]u8 = undefined;
    for (0..cs.elem_count) |e| order[e] = @intCast(e);
    for (0..cs.block_count) |b| {
        const start: usize = cs.block_start[b];
        const len: usize = cs.block_len[b];
        var i: usize = start + 1;
        while (i < start + len) : (i += 1) {
            const key = order[i];
            var j = i;
            while (j > start and try col_elem_less(Word, cs, state, key, order[j - 1])) {
                order[j] = order[j - 1];
                j -= 1;
            }
            order[j] = key;
        }
    }
    var pi: [max_col_elems]u8 = undefined;
    for (0..cs.elem_count) |rank| pi[order[rank]] = @intCast(rank);
    var out = PackedOps(Word).bit_and(state, invariant_mask);
    for (cs.ops) |op| out = try col_apply_op(Word, cs, op, state, out, &pi);
    return out;
}

inline fn col_inv(cs: *const ColumnSym, d: ColDomain, e: u8, c: u16) u16 {
    assert(e < cs.elem_count and c < d.classes);
    assert(d.inv_start + @as(u32, cs.elem_count) * d.classes <= cs.inv.len);
    return cs.inv[d.inv_start + @as(u32, e) * d.classes + c];
}

inline fn col_stride(first: Field) u32 {
    assert(first.width <= 64);
    assert(first.offset < 512);
    return first.width;
}

fn col_enum_tag(cs: *const ColumnSym, d: ColDomain, raw: u64, e: u8) Bail!u32 {
    assert(e < cs.elem_count);
    assert(d.start + d.len <= cs.owner.len);
    if (raw >= d.len) return error.Bail;
    const item = d.start + @as(u32, @intCast(raw));
    if (cs.owner[item] != e) return 0;
    return @as(u32, cs.class[item]) + 1;
}

fn col_subset_order(cs: *const ColumnSym, d: ColDomain, raw: u64, a: u8, b: u8) std.math.Order {
    assert(a < cs.elem_count and b < cs.elem_count);
    assert(d.len <= 64);
    for (0..d.classes) |c| {
        const ia = col_inv(cs, d, a, @intCast(c));
        const ib = col_inv(cs, d, b, @intCast(c));
        if (ia == col_none or ib == col_none) continue;
        const ba = (raw >> @intCast(ia)) & 1;
        const bb = (raw >> @intCast(ib)) & 1;
        if (ba != bb) return std.math.order(ba, bb);
    }
    return .eq;
}

fn col_elem_less(comptime Word: type, cs: *const ColumnSym, state: Word, a: u8, b: u8) Bail!bool {
    assert(a < cs.elem_count and b < cs.elem_count);
    assert(a != b);
    for (cs.ops) |op| {
        const ord = try col_op_order(Word, cs, op, state, a, b);
        if (ord != .eq) return ord == .lt;
    }
    return false;
}

fn col_op_order(
    comptime Word: type,
    cs: *const ColumnSym,
    op: ColOp,
    state: Word,
    a: u8,
    b: u8,
) Bail!std.math.Order {
    const Ops = PackedOps(Word);
    assert(a < cs.elem_count and b < cs.elem_count);
    assert(cs.doms.len > 0);
    switch (op) {
        .scalar_enum => |x| {
            if (x.field.width == 0) return error.Bail;
            const raw = Ops.get_field(state, x.field.offset, x.field.width);
            const d = cs.doms[x.dom];
            return std.math.order(
                try col_enum_tag(cs, d, raw, a),
                try col_enum_tag(cs, d, raw, b),
            );
        },
        .scalar_subset => |x| {
            if (x.field.width == 0) return error.Bail;
            const raw = Ops.get_field(state, x.field.offset, x.field.width);
            return col_subset_order(cs, cs.doms[x.dom], raw, a, b);
        },
        .fcn_keys => |x| return col_keys_order(Word, cs, x.first, x.dom, state, a, b),
        .fcn_enum, .fcn_subset => |x| {
            const d = cs.doms[x.dom];
            const stride = col_stride(x.first);
            if (stride == 0) return error.Bail;
            for (0..x.count) |k| {
                const off = @as(u32, x.first.offset) + @as(u32, @intCast(k)) * stride;
                const raw = Ops.get_field(state, off, x.first.width);
                const ord = if (op == .fcn_enum) std.math.order(
                    try col_enum_tag(cs, d, raw, a),
                    try col_enum_tag(cs, d, raw, b),
                ) else col_subset_order(cs, d, raw, a, b);
                if (ord != .eq) return ord;
            }
            return .eq;
        },
    }
}

fn col_keys_order(
    comptime Word: type,
    cs: *const ColumnSym,
    first: Field,
    dom: u16,
    state: Word,
    a: u8,
    b: u8,
) std.math.Order {
    const Ops = PackedOps(Word);
    assert(a < cs.elem_count and b < cs.elem_count);
    assert(dom < cs.doms.len);
    const d = cs.doms[dom];
    const stride = col_stride(first);
    if (stride == 0) return .eq;
    for (0..d.classes) |c| {
        const ka = col_inv(cs, d, a, @intCast(c));
        const kb = col_inv(cs, d, b, @intCast(c));
        if (ka == col_none or kb == col_none) continue;
        const va = Ops.get_field(state, @as(u32, first.offset) + ka * stride, first.width);
        const vb = Ops.get_field(state, @as(u32, first.offset) + kb * stride, first.width);
        if (va != vb) return std.math.order(va, vb);
    }
    return .eq;
}

fn col_map_enum(
    cs: *const ColumnSym,
    d: ColDomain,
    raw: u64,
    pi: *const [max_col_elems]u8,
) Bail!u64 {
    assert(d.start + d.len <= cs.owner.len);
    assert(cs.elem_count <= max_col_elems);
    if (raw >= d.len) return error.Bail;
    const item = d.start + @as(u32, @intCast(raw));
    const o = cs.owner[item];
    if (o == col_none) return raw;
    const dst = col_inv(cs, d, pi[o], cs.class[item]);
    if (dst == col_none) return error.Bail;
    return dst;
}

fn col_map_subset(
    cs: *const ColumnSym,
    d: ColDomain,
    raw: u64,
    pi: *const [max_col_elems]u8,
) Bail!u64 {
    assert(d.len <= 64);
    assert(cs.elem_count <= max_col_elems);
    var out: u64 = 0;
    var bits = raw;
    while (bits != 0) {
        const bit: u6 = @intCast(@ctz(bits));
        bits &= bits - 1;
        const mapped = try col_map_enum(cs, d, bit, pi);
        out |= @as(u64, 1) << @intCast(mapped);
    }
    return out;
}

fn col_apply_op(
    comptime Word: type,
    cs: *const ColumnSym,
    op: ColOp,
    state: Word,
    out_in: Word,
    pi: *const [max_col_elems]u8,
) Bail!Word {
    const Ops = PackedOps(Word);
    assert(cs.doms.len > 0);
    assert(cs.elem_count <= max_col_elems);
    var out = out_in;
    switch (op) {
        .scalar_enum, .scalar_subset => |x| {
            if (x.field.width == 0) return error.Bail;
            const raw = Ops.get_field(state, x.field.offset, x.field.width);
            const d = cs.doms[x.dom];
            const mapped = if (op == .scalar_enum)
                try col_map_enum(cs, d, raw, pi)
            else
                try col_map_subset(cs, d, raw, pi);
            if (mapped > mask64(x.field.width)) return error.Bail;
            out = Ops.set_field(out, x.field.offset, x.field.width, mapped);
        },
        .fcn_keys => |x| {
            out = try col_apply_keys(Word, cs, x.first, x.count, x.dom, state, out, pi);
        },
        .fcn_enum, .fcn_subset => |x| {
            const d = cs.doms[x.dom];
            const stride = col_stride(x.first);
            if (stride == 0) return error.Bail;
            for (0..x.count) |k| {
                const off = @as(u32, x.first.offset) + @as(u32, @intCast(k)) * stride;
                const raw = Ops.get_field(state, off, x.first.width);
                const mapped = if (op == .fcn_enum)
                    try col_map_enum(cs, d, raw, pi)
                else
                    try col_map_subset(cs, d, raw, pi);
                if (mapped > mask64(x.first.width)) return error.Bail;
                out = Ops.set_field(out, off, x.first.width, mapped);
            }
        },
    }
    return out;
}

fn col_apply_keys(
    comptime Word: type,
    cs: *const ColumnSym,
    first: Field,
    count: u16,
    dom: u16,
    state: Word,
    out_in: Word,
    pi: *const [max_col_elems]u8,
) Bail!Word {
    const Ops = PackedOps(Word);
    assert(dom < cs.doms.len);
    assert(cs.doms[dom].len == count);
    const d = cs.doms[dom];
    const stride = col_stride(first);
    if (stride == 0) return out_in;
    var out = out_in;
    for (0..count) |k| {
        const src_off = @as(u32, first.offset) + @as(u32, @intCast(k)) * stride;
        const raw = Ops.get_field(state, src_off, first.width);
        const dst: u32 = @intCast(try col_map_enum(cs, d, k, pi));
        out = Ops.set_field(out, @as(u32, first.offset) + dst * stride, first.width, raw);
    }
    return out;
}

fn reject_emit(_: void, _: anytype) Bail!void {
    unreachable;
}

pub fn validate_state(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
) Bail!void {
    const Ops = PackedOps(Word);
    assert(model.total_bits < Ops.bits);
    const mask = Ops.low_mask(model.total_bits);
    if (!Ops.eql(Ops.bit_and(state, mask), state)) return error.Bail;
    assert(!Ops.eql(state, Ops.empty));
    const vm: Vm(Word) = .{ .model = model, .tape = &.{}, .current = state, .state_mask = mask };
    for (model.state_fields) |field| _ = try vm.read_field(.current, field);
    for (model.state_sequences) |layout| try vm.validate_sequence(layout);
    if (model.state_domain) |range| {
        if (!try eval_predicate(Word, model, state, range)) return error.Bail;
    }
}

pub fn check_initial(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
) Bail!void {
    assert(model.total_bits < PackedOps(Word).bits);
    assert(!PackedOps(Word).eql(state, PackedOps(Word).empty));
    for (0..model.invariants.len) |index| {
        if (!try eval_invariant(Word, model, state, @intCast(index))) return error.Bail;
    }
    for (model.implied_inits) |range| {
        if (!try eval_predicate(Word, model, state, range)) return error.Bail;
    }
}

pub inline fn check_successor(
    comptime Word: type,
    model: *const CompiledModel(Word),
    transition: Transition(Word),
) Bail!void {
    assert(transition.action_id <= std.math.maxInt(i32));
    assert(model.total_bits < PackedOps(Word).bits);
    if (transition.inv_mask == 0) return;
    return check_successor_slow(Word, model, transition);
}

fn check_successor_slow(
    comptime Word: type,
    model: *const CompiledModel(Word),
    transition: Transition(Word),
) Bail!void {
    assert(transition.inv_mask != 0);
    assert(model.total_bits < PackedOps(Word).bits);
    if (model.trusted_domains and transition.inv_mask != all_invariants) {
        var mask = transition.inv_mask;
        while (mask != 0) {
            const index: u32 = @ctz(mask);
            if (index >= model.invariants.len) return error.Bail;
            if (!try eval_invariant(Word, model, transition.state, index)) return error.Bail;
            mask &= mask - 1;
        }
        if (model.invariants.len > 64) {
            for (64..model.invariants.len) |index| {
                if (!try eval_invariant(Word, model, transition.state, @intCast(index))) {
                    return error.Bail;
                }
            }
        }
        return;
    }
    if (model.action_inv_indices.len > 0) {
        if (transition.action_id >= model.action_inv_indices.len) return error.Bail;
        const range = model.action_inv_indices[transition.action_id];
        assert(transition.action_id < model.action_inv_indices.len);
        for (try pool_slice(u32, model.inv_indices, range)) |index| {
            try check_conjunct(Word, model, transition, index);
        }
        return;
    }
    for (0..model.invariants.len) |index| {
        try check_conjunct(Word, model, transition, @intCast(index));
    }
}

fn check_except_invs(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    layout: u32,
    key: u64,
    mask: u64,
) Bail!void {
    assert(mask != 0 and key != no_except_key);
    assert(layout < model.functions.len);
    for (model.except_invs) |*ei| {
        if (ei.fcn_layout != layout or mask & ei.inv_mask == 0) continue;
        if (!try except_key_in_domain(Word, model, ei, key)) continue;
        const ok = try eval_except_body(Word, model, state, ei.body_ops, key);
        if (!ok) return error.Bail;
    }
}

fn except_key_in_domain(
    comptime Word: type,
    model: *const CompiledModel(Word),
    ei: *const ExceptInv,
    key: u64,
) Bail!bool {
    assert(ei.fcn_layout < model.functions.len);
    assert(ei.inv_mask != 0);
    if (ei.key_range) |kr| {
        const v = try as_int(key);
        return v >= kr.lo and v <= kr.hi;
    }
    if (ei.domain_keys.len == 0) return true;
    const keys = try pool_slice(u64, model.values, ei.domain_keys);
    return std.mem.indexOfScalar(u64, keys, key) != null;
}

fn eval_except_body(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    range: Range,
    key: u64,
) Bail!bool {
    const Ops = PackedOps(Word);
    assert(model.total_bits < Ops.bits);
    assert(!Ops.eql(state, Ops.empty));
    var vm: Vm(Word) = .{
        .model = model,
        .tape = try pool_slice(BytecodeOp(Word), model.ops, range),
        .current = state,
        .state_mask = Ops.low_mask(model.total_bits),
    };
    vm.locals[0] = key;
    vm.local_mask = 1;
    try vm.run({}, reject_emit);
    if (vm.stack.len != 1) return error.Bail;
    assert(vm.emitted == 0 and !vm.disabled);
    return as_bool(try vm.stack.pop());
}

fn check_conjunct(
    comptime Word: type,
    model: *const CompiledModel(Word),
    transition: Transition(Word),
    index: u32,
) Bail!void {
    if (index >= model.invariants.len) return error.Bail;
    assert(index < model.invariants.len);
    const mask = transition.inv_mask;
    if (mask != all_invariants) {
        if (index >= 64) return error.Bail;
        assert(index < 64);
        if (mask & (@as(u64, 1) << @intCast(index)) == 0) return;
    }
    if (!try eval_invariant(Word, model, transition.state, index)) {
        return error.Bail;
    }
}

pub fn eval_invariant(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    index: u32,
) Bail!bool {
    assert(index < model.invariants.len);
    assert(model.invariants_fast.len == 0 or index < model.invariants_fast.len);
    if (model.invariants_fast.len != 0) {
        if (model.invariants_fast[index]) |*fast| return fast.eval(model, state);
    }
    return eval_predicate(Word, model, state, model.invariants[index]);
}

fn matches_pattern(
    comptime Word: type,
    state: Word,
    masks: []const Word,
    values: []const Word,
) bool {
    const Ops = PackedOps(Word);
    assert(masks.len == values.len and masks.len % 4 == 0);
    assert(!Ops.eql(state, Ops.empty));
    if (Word == u32 or Word == u64) {
        const current: @Vector(4, Word) = @splat(state);
        var i: usize = 0;
        while (i < masks.len) : (i += 4) {
            const mask: @Vector(4, Word) = masks[i..][0..4].*;
            const target: @Vector(4, Word) = values[i..][0..4].*;
            if (@reduce(.Or, (current & mask) == target)) return true;
        }
    } else {
        for (masks, values) |mask, target| {
            if (Ops.eql(Ops.bit_and(state, mask), target)) return true;
        }
    }
    return false;
}

pub fn initial_states(
    comptime Word: type,
    model: *const CompiledModel(Word),
    context: anytype,
    comptime emit: anytype,
) Bail!void {
    assert(model.total_bits < PackedOps(Word).bits);
    assert(model.init_states != null or model.init_ops != null or model.init_product != null);
    if (model.init_states) |states| {
        for (states) |state| {
            try emit(context, Transition(Word){ .state = state, .action_id = no_action });
        }
    }
    if (model.init_product) |product| try enumerate_product(Word, product, context, emit);
    if (model.init_ops) |range| {
        comptime assert(no_action > std.math.maxInt(i32));
        try run_action(Word, model, PackedOps(Word).zero, .{
            .ops = range,
            .action_id = no_action,
        }, context, emit);
    }
}

fn enumerate_product(
    comptime Word: type,
    product: InitProduct(Word),
    context: anytype,
    comptime emit: anytype,
) Bail!void {
    const Ops = PackedOps(Word);
    var digits: [16]u32 = @splat(0);
    if (product.fields.len > digits.len) return error.Bail;
    assert(!Ops.eql(product.fixed, Ops.empty));
    var state = product.fixed;
    for (product.fields) |field| {
        if (field.count == 0) return error.Bail;
        state = Ops.set_field(state, field.offset, field.width, init_code(field, 0));
    }
    while (true) {
        try emit(context, Transition(Word){ .state = state, .action_id = no_action });
        var i = product.fields.len;
        while (i > 0) {
            i -= 1;
            const field = product.fields[i];
            assert(digits[i] < field.count);
            digits[i] += 1;
            const carry = digits[i] == field.count;
            if (carry) digits[i] = 0;
            state = Ops.set_field(state, field.offset, field.width, init_code(field, digits[i]));
            if (!carry) break;
        } else return;
    }
}

fn init_code(field: InitField, digit: u32) u64 {
    assert(digit < field.count);
    const raw = if (field.codes) |codes| codes[digit] else field.first + digit;
    assert(raw <= mask64(field.width));
    return raw;
}

pub fn successors(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    context: anytype,
    comptime emit: anytype,
) Bail!void {
    assert(!PackedOps(Word).eql(state, PackedOps(Word).empty));
    assert(model.total_bits < PackedOps(Word).bits);
    if (Word == u32 or Word == u64) {
        try rule_simd(Word, &model.bit_rules, state, context, emit);
    } else {
        const Ops = PackedOps(Word);
        const rules = &model.bit_rules;
        for (0..rules.len) |index| {
            if (!Ops.eql(Ops.bit_and(state, rules.guard_masks[index]), rules.guard_vals[index])) {
                continue;
            }
            const retained = Ops.bit_and(state, rules.write_keeps[index]);
            const next = Ops.bit_or(retained, rules.write_sets[index]);
            try emit(context, Transition(Word){
                .state = next,
                .action_id = rules.action_ids[index],
                .inv_mask = rules.inv_masks[index],
            });
        }
    }
    if (model.delta_guards.len != 0) {
        try dispatch_deltas(Word, model, state, context, emit);
    } else {
        for (model.delta_rules) |*delta| {
            if (try delta_successor(Word, model, state, delta)) |next| {
                try emit(context, Transition(Word){
                    .state = next,
                    .action_id = delta.rule.action_id,
                    .inv_mask = delta.rule.check_inv_mask,
                });
            }
        }
    }
    if (model.det_guards.len != 0) {
        try dispatch_det_actions(Word, model, state, context, emit);
    } else {
        for (model.det_actions) |action| {
            if (action.guard) |i| {
                const Ops = PackedOps(Word);
                if (!Ops.eql(Ops.bit_and(state, model.action_masks[i]), model.action_values[i])) {
                    continue;
                }
            }
            try run_action(Word, model, state, action, context, emit);
        }
    }
}

pub inline fn compact_guards_match(
    comptime Word: type,
    guards: *const FastGuards(Word),
    index: usize,
    state: Word,
) bool {
    assert(index < guards.ranges.len);
    assert(!PackedOps(Word).eql(state, PackedOps(Word).empty));
    const r = guards.ranges[index];
    if (r.len == 0) return true;
    for (guards.compact[r.start..][0..r.len]) |cg| {
        if (!cg.matches(Word, state)) return false;
    }
    return true;
}

inline fn fast_guard_mask_block(
    comptime Word: type,
    comptime lanes: u32,
    guards: *const FastGuards(Word),
    state: Word,
    base: u32,
) @Int(.unsigned, lanes) {
    const Vec = @Vector(lanes, Word);
    const Mask = @Int(.unsigned, lanes);
    assert(base < guards.len);
    assert(base + lanes <= guards.guard_masks.len);
    const current: Vec = @splat(state);
    const masks: Vec = guards.guard_masks[base..][0..lanes].*;
    const vals: Vec = guards.guard_vals[base..][0..lanes].*;
    const enabled = (current & masks) == vals;
    var active: Mask = 0;
    inline for (0..lanes) |lane| {
        if (enabled[lane]) active |= @as(Mask, 1) << lane;
    }
    const count = guards.len - base;
    if (count < lanes) active &= @intCast(mask64(count));
    return active;
}

fn dispatch_deltas(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    context: anytype,
    comptime emit: anytype,
) Bail!void {
    const guards = &model.delta_guards;
    assert(guards.len == model.delta_rules.len);
    assert(guards.guard_masks.len % 4 == 0);
    if (Word == u32 or Word == u64) {
        var base: u32 = 0;
        if (Word == u32) {
            while (base < guards.len and guards.guard_masks.len - base >= 8) : (base += 8) {
                var active = fast_guard_mask_block(Word, 8, guards, state, base);
                while (active != 0) : (active &= active - 1) {
                    try emit_delta_at(Word, model, state, base + @ctz(active), context, emit);
                }
            }
        }
        while (base < guards.len) : (base += 4) {
            var active = fast_guard_mask_block(Word, 4, guards, state, base);
            while (active != 0) : (active &= active - 1) {
                try emit_delta_at(Word, model, state, base + @ctz(active), context, emit);
            }
        }
        return;
    }
    const Ops = PackedOps(Word);
    for (0..guards.len) |index| {
        if (!Ops.eql(Ops.bit_and(state, guards.guard_masks[index]), guards.guard_vals[index])) {
            continue;
        }
        try emit_delta_at(Word, model, state, index, context, emit);
    }
}

inline fn emit_delta_at(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    index: usize,
    context: anytype,
    comptime emit: anytype,
) Bail!void {
    assert(index < model.delta_rules.len);
    assert(index < model.delta_guards.ranges.len);
    if (!compact_guards_match(Word, &model.delta_guards, index, state)) return;
    const delta = &model.delta_rules[index];
    const has_slow = model.delta_guards.ranges[index].has_slow;
    if (try delta_body(Word, model, state, delta, has_slow)) |next| {
        try emit(context, Transition(Word){
            .state = next,
            .action_id = delta.rule.action_id,
            .inv_mask = delta.rule.check_inv_mask,
        });
    }
}

fn dispatch_det_actions(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    context: anytype,
    comptime emit: anytype,
) Bail!void {
    const guards = &model.det_guards;
    assert(guards.len == model.det_actions.len);
    assert(guards.guard_masks.len % 4 == 0);
    if (Word == u32 or Word == u64) {
        var base: u32 = 0;
        while (base < guards.len) : (base += 4) {
            var active = fast_guard_mask_block(Word, 4, guards, state, base);
            while (active != 0) : (active &= active - 1) {
                const idx = base + @ctz(active);
                if (!compact_guards_match(Word, guards, idx, state)) continue;
                try run_action(Word, model, state, model.det_actions[idx], context, emit);
            }
        }
        return;
    }
    const Ops = PackedOps(Word);
    for (0..guards.len) |idx| {
        if (!Ops.eql(Ops.bit_and(state, guards.guard_masks[idx]), guards.guard_vals[idx])) {
            continue;
        }
        if (!compact_guards_match(Word, guards, idx, state)) continue;
        try run_action(Word, model, state, model.det_actions[idx], context, emit);
    }
}

pub inline fn delta_body(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    delta: *const DeltaRule(Word),
    has_slow: bool,
) Bail!?Word {
    const Ops = PackedOps(Word);
    const rule = &delta.rule;
    assert(!Ops.eql(state, Ops.empty));
    assert(Ops.eql(Ops.bit_and(state, rule.guard_mask), rule.guard_val));
    if (has_slow) {
        for (model.rule_guards[delta.guards.start..][0..delta.guards.len]) |*guard| {
            if (!try guard.eval(model, state)) return null;
        }
    }
    var next = Ops.bit_or(Ops.bit_and(state, rule.write_keep), rule.write_set);
    for (model.rule_updates[delta.updates.start..][0..delta.updates.len]) |*update| {
        next = switch (update.*) {
            .field => try update_field(Word, model, state, next, &update.field),
            .sequence => try update_sequence(Word, model, state, next, &update.sequence),
            .conditional => try update_conditional(Word, model, state, next, &update.conditional),
        };
    }
    return next;
}

pub inline fn delta_successor(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    delta: *const DeltaRule(Word),
) Bail!?Word {
    const Ops = PackedOps(Word);
    assert(!Ops.eql(state, Ops.empty));
    assert(delta.updates.len > 0 or delta.guards.len > 0);
    if (!Ops.eql(Ops.bit_and(state, delta.rule.guard_mask), delta.rule.guard_val)) return null;
    return delta_body(Word, model, state, delta, true);
}

inline fn update_conditional(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    next: Word,
    update: *const ConditionalWrite(Word),
) Bail!Word {
    const Ops = PackedOps(Word);
    assert(!Ops.eql(state, Ops.empty));
    assert(!Ops.eql(next, Ops.empty));
    const yes = try update.condition.eval(model, state);
    const keep = if (yes) update.yes_keep else update.no_keep;
    const set = if (yes) update.yes_set else update.no_set;
    const retained = Ops.bit_and(next, Ops.bit_not(update.mask));
    return Ops.bit_or(retained, Ops.bit_or(Ops.bit_and(state, keep), set));
}

inline fn update_field(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    next: Word,
    update: *const FieldUpdate(Word),
) Bail!Word {
    const Ops = PackedOps(Word);
    const field = update.field;
    assert(field.width > 0);
    assert(field.max_code <= mask64(field.width));
    const value = if (update.condition) |*test_|
        (if (try test_.eval(model, state)) update.yes else update.no)
    else
        update.yes;
    const raw: u64 = switch (value) {
        .keep => return next,
        .constant => |code| code,
        .copy => |source| try field.encode(try source.decode(
            Ops.get_field(state, source.offset, source.width),
        )),
        .delta => |delta| raw: {
            const source = delta.source;
            const before = Ops.get_field(state, source.offset, source.width);
            const logical = @as(i64, @intCast(before)) + source.int_base.? + delta.step;
            const code = logical - field.int_base.?;
            if (code < 0 or code > field.max_code) return error.Bail;
            break :raw @intCast(code);
        },
    };
    return Ops.set_field(next, field.offset, field.width, raw);
}

inline fn update_sequence(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    next: Word,
    update: *const SequenceUpdate,
) Bail!Word {
    const Ops = PackedOps(Word);
    const source = &model.sequences[update.write.from.layout];
    const dest = &model.sequences[update.write.to];
    assert(update.write.from.source == .current);
    assert(model.trusted_domains);
    const size = dense_sequence_width(source, dest) orelse unreachable;
    const len: u32 = @intCast(Ops.get_field(state, source.len.offset, source.len.width));
    const appended: ?u64 = switch (update.operation) {
        .tail => null,
        .append_constant => |code| code,
        .append_head => |layout| head: {
            const seq = &model.sequences[layout];
            if (Ops.get_field(state, seq.len.offset, seq.len.width) == 0) return error.Bail;
            const f = seq.first;
            break :head try f.decode(Ops.get_field(state, f.offset, f.width));
        },
    };
    const raw = try dense_sequence_value(Word, state, source, dest, len, appended);
    return Ops.set_field(next, dest.len.offset, size, raw);
}

fn rule_simd(
    comptime Word: type,
    rules: *const BitRules(Word),
    state: Word,
    context: anytype,
    comptime emit: anytype,
) Bail!void {
    comptime assert(Word == u32 or Word == u64);
    assert(rules.guard_masks.len % 4 == 0 and rules.len <= rules.guard_masks.len);
    var base: u32 = 0;
    if (Word == u32) {
        while (base < rules.len and rules.guard_masks.len - base >= 8) : (base += 8) {
            try rule_block(Word, 8, rules, state, base, context, emit);
        }
    }
    while (base < rules.len) : (base += 4) {
        try rule_block(Word, 4, rules, state, base, context, emit);
    }
}

inline fn rule_block(
    comptime Word: type,
    comptime lanes: u32,
    rules: *const BitRules(Word),
    state: Word,
    base: u32,
    context: anytype,
    comptime emit: anytype,
) Bail!void {
    const Mask = @Int(.unsigned, lanes);
    assert(base < rules.len);
    assert(base + lanes <= rules.guard_masks.len);
    var active: Mask = 0;
    if (comptime builtin.mode == .debug) {
        inline for (0..lanes) |lane| {
            if ((state & rules.guard_masks[base + lane]) == rules.guard_vals[base + lane]) {
                active |= @as(Mask, 1) << lane;
            }
        }
    } else {
        const Vec = @Vector(lanes, Word);
        const current: Vec = @splat(state);
        const masks: Vec = rules.guard_masks[base..][0..lanes].*;
        const vals: Vec = rules.guard_vals[base..][0..lanes].*;
        const enabled = (current & masks) == vals;
        if (comptime builtin.target.cpu.arch.endian() == .little) {
            active = @bitCast(enabled);
        } else {
            inline for (0..lanes) |lane| {
                active |= @as(Mask, @intFromBool(enabled[lane])) << lane;
            }
        }
    }
    const count = rules.len - base;
    if (count < lanes) active &= @intCast(mask64(count));
    while (active != 0) : (active &= active - 1) {
        const index = base + @ctz(active);
        try emit(context, Transition(Word){
            .state = (state & rules.write_keeps[index]) | rules.write_sets[index],
            .action_id = rules.action_ids[index],
            .inv_mask = rules.inv_masks[index],
        });
    }
}

fn grid_successor(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    range: Range,
) Bail!Word {
    const Ops = PackedOps(Word);
    const cells = try pool_slice(PopGridCell(Word), model.pop_grid_cells, range);
    assert(range.len != 0);
    assert(model.total_bits < Ops.bits);
    var next = Ops.zero;
    for (cells) |*cell| {
        const rule = &cell.rule;
        const count = Ops.popcount(state, rule.nbr_mask);
        assert(count < 64 and cell.output_bit < model.total_bits);
        const lut = if (Ops.test_bit(state, rule.self_bit)) rule.alive_lut else rule.dead_lut;
        if (lut & (@as(u64, 1) << @intCast(count)) != 0) {
            next = Ops.set_bit(next, cell.output_bit);
        }
    }
    return next;
}

fn grid_successor_simd(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    range: Range,
) Bail!Word {
    comptime assert(Word == u32 or Word == u64);
    assert(model.total_bits < @bitSizeOf(Word));
    const blocks = try pool_slice(PopGridBlock(Word), model.pop_grid_blocks, range);
    assert(blocks.len != 0);
    const Vec = @Vector(4, Word);
    const zero: Vec = @splat(0);
    const one: Vec = @splat(1);
    const current: Vec = @splat(state);
    var result: Vec = zero;
    for (blocks) |*block| {
        const adjacent: Vec = block.neighbors;
        const self_bits: Vec = block.self_bits;
        const count: @Vector(4, std.math.Log2Int(Word)) = @intCast(@popCount(current & adjacent));
        const alive = (current & self_bits) != zero;
        const luts = @select(Word, alive, block.alive_luts, block.dead_luts);
        result |= @select(Word, ((luts >> count) & one) != zero, block.output_bits, zero);
    }
    return @reduce(.Or, result);
}

fn run_action(
    comptime Word: type,
    model: *const CompiledModel(Word),
    state: Word,
    action: DetAction,
    context: anytype,
    comptime emit: anytype,
) Bail!void {
    assert(model.total_bits < PackedOps(Word).bits);
    assert(action.action_id == no_action or action.action_id <= std.math.maxInt(i32));
    if (Word == u32 or Word == u64) {
        if (action.pop_blocks) |range| {
            return emit(context, Transition(Word){
                .state = try grid_successor_simd(Word, model, state, range),
                .action_id = action.action_id,
            });
        }
    }
    if (action.pop_grid) |range| {
        return emit(context, Transition(Word){
            .state = try grid_successor(Word, model, state, range),
            .action_id = action.action_id,
        });
    }
    const tape = try pool_slice(BytecodeOp(Word), model.ops, action.ops);
    if (action.entry > tape.len) return error.Bail;
    var vm: Vm(Word) = .{
        .model = model,
        .tape = tape,
        .pc = action.entry,
        .current = state,
        .state_mask = PackedOps(Word).low_mask(model.total_bits),
        .action_id = action.action_id,
        .inv_mask = action.inv_mask,
        .track_except_layout = action.except_layout,
        .except_inv_mask = action.except_inv_mask,
    };
    try vm.run(context, emit);
    const Ops = PackedOps(Word);
    const assigned = !Ops.eql(vm.output.assigned, Ops.zero) or vm.output.logical != 0;
    if (!vm.disabled and (vm.stack.len != 0 or (vm.emitted == 0 and assigned))) return error.Bail;
    assert(vm.loop_count == 0);
}

test "packed fields, bits and hashes across all word widths" {
    const testing = std.testing;
    inline for (.{ u32, u64, u128, [4]u64, [8]u64 }) |Word| {
        const Ops = PackedOps(Word);
        const offset = if (Word == u32) 13 else if (Word == u64) 31 else 60;
        const width = if (Word == u32 or Word == u64) 17 else 64;
        const code = mask64(width) ^ 0b1010;
        var word = Ops.set_field(Ops.zero, offset, width, code);
        try testing.expectEqual(code, Ops.get_field(word, offset, width));
        const bit = Ops.bits - 2;
        const before = word;
        word = Ops.set_bit(word, bit);
        try testing.expect(Ops.test_bit(word, bit));
        try testing.expect(Ops.eql(before, Ops.clear_bit(word, bit)));
        try testing.expectEqual(@as(u32, @popCount(code) + 1), Ops.popcount(word, Ops.empty));
        try testing.expectEqual(@as(u32, bit + 1), Ops.popcount(Ops.low_mask(bit + 1), Ops.empty));
        try testing.expect(!Ops.eql(word, Ops.empty));
        try testing.expectEqual(hash_word(Word, before), hash_word(Word, Ops.clear_bit(word, bit)));
    }
    try testing.expectEqual(WordKind.w32, try WordKind.from_bits(31));
    try testing.expectEqual(WordKind.w64, try WordKind.from_bits(32));
    try testing.expectEqual(WordKind.w128, try WordKind.from_bits(64));
    try testing.expectEqual(WordKind.w256, try WordKind.from_bits(128));
    try testing.expect(WordKind.w256.word() == [4]u64);
    try testing.expectEqual(WordKind.w512, try WordKind.from_bits(511));
    try testing.expectError(error.Bail, WordKind.from_bits(512));
}

test "signed arithmetic, sets and short circuit" {
    const ops = [_]BytecodeOp(u64){
        .{ .push = int_value(-9) },
        .{ .push = 2 },
        .int_div_floor,
        .{ .push = int_value(-5) },
        .{ .int_cmp = .eq },
        .{ .jump_if_false = 20 },
        .{ .push = int_value(-9) },
        .{ .push = 2 },
        .int_mod,
        .{ .int_in_bit_mask = .{ .base = 0, .mask = 2 } },
        .{ .jump_if_false = 20 },
        .{ .push = 1 },
        .{ .push = 2 },
        .{ .set_add_int = .{ .lo = 0, .hi = 4 } },
        .{ .push = 1 },
        .set_diff,
        .set_card,
        .{ .int_in_range = .{ .lo = 1, .hi = 1 } },
        .{ .jump = 21 },
        .bail,
        .{ .push = 0 },
        .{ .push = std.math.maxInt(i32) },
        .{ .push = 1 },
        .int_add,
        .{ .push = int_value(std.math.minInt(i32)) },
        .int_neg,
        .{ .push = 1 },
        .{ .push = int_value(-1) },
        .int_mod,
    };
    const model: CompiledModel(u64) = .{ .total_bits = 1, .ops = &ops };
    try std.testing.expect(try eval_predicate(u64, &model, 0, .{ .len = 21 }));
    try std.testing.expectError(error.Bail, eval_predicate(u64, &model, 0, .{
        .start = 21,
        .len = 3,
    }));
    try std.testing.expectError(error.Bail, eval_predicate(u64, &model, 0, .{
        .start = 24,
        .len = 2,
    }));
    try std.testing.expectError(error.Bail, eval_predicate(u64, &model, 0, .{
        .start = 26,
        .len = 3,
    }));
}

test "nested all and any loops preserve the outer binding and short circuit" {
    const ops = [_]BytecodeOp(u32){
        .{ .push = int_value(-1) },
        .{ .push = 1 },
        .{ .loop_int = .{ .mode = .all, .slot = 0, .end = 10 } },
        .{ .push = 0b110 },
        .{ .loop_set_bit = .{ .base = -1, .loop = .{ .mode = .any, .slot = 1, .end = 9 } } },
        .{ .load_local = 0 },
        .{ .load_local = 1 },
        .{ .int_cmp = .le },
        .loop_end,
        .loop_end,
        .{ .loop_idx = .{ .values = .{}, .loop = .{ .mode = .any, .slot = 0, .end = 3 } } },
        .bail,
        .loop_end,
    };
    const model: CompiledModel(u32) = .{ .total_bits = 1, .ops = &ops };
    try std.testing.expect(try eval_predicate(u32, &model, 0, .{ .len = 10 }));
    const empty = try eval_predicate(u32, &model, 0, .{ .start = 10, .len = 3 });
    try std.testing.expect(!empty);
}

test "explicit loop stores restore callers' other locals" {
    const ops = [_]BytecodeOp(u32){
        .{ .push = 7 },
        .{ .store_local = 1 },
        .{ .loop_idx = .{ .values = .{ .len = 2 }, .loop = .{
            .mode = .all,
            .slot = 0,
            .end = 7,
        } } },
        .{ .push = 9 },
        .{ .store_local = 1 },
        .{ .push = 1 },
        .loop_end,
        .drop,
        .{ .load_local = 1 },
        .{ .push = 7 },
        .eq,
    };
    const model: CompiledModel(u32) = .{ .total_bits = 1, .ops = &ops, .values = &.{ 1, 2 } };
    try std.testing.expect(try eval_predicate(u32, &model, 0, .{ .len = ops.len }));
}

test "conditional delta preserves bounds and uses the source integer base" {
    const f: Field = .{ .offset = 0, .width = 2, .max_code = 2, .int_base = -2 };
    const delta: DeltaRule(u32) = .{
        .rule = .{
            .guard_mask = 0,
            .guard_val = 0,
            .write_keep = 3,
            .write_set = 0,
            .check_inv_mask = 0,
            .action_id = 0,
        },
        .updates = .{ .len = 1 },
    };
    var update: RuleUpdate(u32) = .{ .field = .{
        .field = f,
        .condition = .{ .test_ = .{ .limit = .{ .field = f, .cutoff = 2, .lower = true } } },
        .yes = .{ .delta = .{ .source = f, .step = 1 } },
    } };
    const model: CompiledModel(u32) = .{ .total_bits = 2, .rule_updates = (&update)[0..1] };
    try std.testing.expectEqual(@as(?u32, 1), try delta_successor(u32, &model, 0, &delta));
    try std.testing.expectEqual(@as(?u32, 2), try delta_successor(u32, &model, 2, &delta));
    update.field.condition = null;
    try std.testing.expectError(error.Bail, delta_successor(u32, &model, 2, &delta));
}

fn TestEmissions(comptime Word: type) type {
    return struct {
        values: [8]Transition(Word) = undefined,
        count: u32 = 0,

        fn emit(self: *@This(), transition: Transition(Word)) Bail!void {
            assert(self.count <= self.values.len);
            if (self.count == self.values.len) return error.Bail;
            self.values[self.count] = transition;
            self.count += 1;
            assert(self.count <= self.values.len);
        }
    };
}

test "wide sequences and function EXCEPT use the packed base and old value" {
    const Word = [4]u64;
    const Ops = PackedOps(Word);
    const op = BytecodeOp(Word);
    const total_bits = 74;
    const keep = Ops.bit_and(Ops.low_mask(total_bits), Ops.bit_not(Ops.low_mask(14)));
    const ops = [_]op{
        .{ .seq_len = .{ .layout = 0 } },
        .{ .push = 2 },
        .eq,
        .guard_bail_if_false,
        .{ .seq_head = .{ .layout = 0 } },
        .{ .push = 5 },
        .eq,
        .guard_bail_if_false,
        .{ .push = 2 },
        .{ .seq_index = .{ .layout = 0 } },
        .{ .push = 8 },
        .eq,
        .guard_bail_if_false,
        .{ .seq_tail = .{ .from = .{ .layout = 0 }, .to = 0 } },
        .{ .push = 9 },
        .{ .seq_append = .{ .from = .{ .layout = 0, .source = .next }, .to = 0, .patch = true } },
        .{ .unchanged = keep },
        .{ .push = 7 },
        .dup,
        .{ .fcn_index = .{ .layout = 0, .source = .next } },
        .save_at,
        .at,
        .{ .push = 1 },
        .int_add,
        .{ .except_update = 0 },
        .emit_state,
    };
    const model: CompiledModel(Word) = .{
        .total_bits = total_bits,
        .init_states = &.{},
        .ops = &ops,
        .values = &.{ 7, 9 },
        .sequences = &.{.{
            .len = .{ .offset = 0, .width = 2 },
            .first = .{ .offset = 2, .width = 4 },
            .capacity = 3,
        }},
        .state_sequences = &.{0},
        .functions = &.{.{
            .first = .{ .offset = 62, .width = 6 },
            .count = 2,
            .keys = .{ .len = 2 },
        }},
        .det_actions = &.{.{ .ops = .{ .len = ops.len }, .action_id = 7 }},
    };
    var input = Ops.set_field(Ops.zero, 0, 14, 2 | (5 << 2) | (8 << 6));
    input = Ops.set_field(input, 62, 6, 20);
    input = Ops.set_field(input, 68, 6, 3);
    var emissions: TestEmissions(Word) = .{};
    try validate_model(Word, &model);
    try successors(Word, &model, input, &emissions, TestEmissions(Word).emit);
    try std.testing.expectEqual(@as(u32, 1), emissions.count);
    const output = emissions.values[0].state;
    try validate_state(Word, &model, output);
    try std.testing.expectEqual(@as(u64, 2 | (8 << 2) | (9 << 6)), Ops.get_field(output, 0, 14));
    try std.testing.expectEqual(@as(u64, 21), Ops.get_field(output, 62, 6));
    try std.testing.expectEqual(@as(u64, 3), Ops.get_field(output, 68, 6));
}

test "mixed SIMD rules and boolean population grid with nondeterministic emit loop" {
    const Word = u32;
    const ops = [_]BytecodeOp(Word){
        .{ .bool_pop_grid = .{ .len = 2 } },
        .{ .loop_idx = .{
            .values = .{ .len = 3 },
            .loop = .{ .mode = .emit, .slot = 0, .end = 10 },
        } },
        .{ .load_local = 0 },
        .{ .push = 1 },
        .{ .int_cmp = .le },
        .guard_bail_if_false,
        .{ .load_local = 0 },
        .{ .assign_field = .{ .offset = 2, .width = 1 } },
        .emit_state,
        .loop_end,
    };
    const model: CompiledModel(Word) = .{
        .total_bits = 3,
        .init_states = &.{2},
        .ops = &ops,
        .values = &.{ 0, 1, 2 },
        .bit_rules = .{
            .len = 1,
            .guard_masks = &.{ 2, 0, 0, 0 },
            .guard_vals = &.{ 2, 0, 0, 0 },
            .write_keeps = &.{ 7, 0, 0, 0 },
            .write_sets = &.{ 4, 0, 0, 0 },
            .action_ids = &.{ 1, 0, 0, 0 },
            .inv_masks = &.{ all_invariants, 0, 0, 0 },
        },
        .pop_grid_cells = &.{
            .{ .output_bit = 0, .rule = .{
                .self_bit = 0,
                .nbr_mask = 2,
                .alive_lut = 0,
                .dead_lut = 2,
            } },
            .{ .output_bit = 1, .rule = .{
                .self_bit = 1,
                .nbr_mask = 1,
                .alive_lut = 0,
                .dead_lut = 0,
            } },
        },
        .det_actions = &.{.{ .ops = .{ .len = ops.len }, .action_id = 2 }},
    };
    var emissions: TestEmissions(Word) = .{};
    try validate_model(Word, &model);
    try successors(Word, &model, 2, &emissions, TestEmissions(Word).emit);
    try std.testing.expectEqual(@as(u32, 3), emissions.count);
    try std.testing.expectEqual(@as(u32, 6), emissions.values[0].state);
    try std.testing.expectEqual(@as(u32, 1), emissions.values[1].state);
    try std.testing.expectEqual(@as(u32, 5), emissions.values[2].state);
    try std.testing.expectEqual(@as(u32, 2), emissions.values[2].action_id);
}

test "FastGuards SIMD pre-filtering matches all CompactGuard kinds on deltas and det actions" {
    const Word = u32;
    const ops = [_]BytecodeOp(Word){
        .{ .unchanged = 0xff },
        .{ .push = 1 },
        .{ .assign_field = .{ .offset = 8, .width = 4 } },
        .emit_state,
    };
    const compact = [_]CompactGuard{
        .{ .off_a = 0, .width_a = 4, .imm = (1 << 2) | (1 << 5), .kind = .membership },
        .{ .off_a = 0, .width_a = 4, .imm = 4, .kind = .limit_lt },
        .{ .off_a = 4, .width_a = 4, .imm = 3, .kind = .limit_ge },
        .{ .off_a = 0, .width_a = 4, .off_b = 4, .width_b = 4, .kind = .rel_eq },
        .{ .off_a = 0, .width_a = 4, .off_b = 4, .width_b = 4, .kind = .rel_ne },
        .{ .off_a = 0, .width_a = 4, .off_b = 4, .width_b = 4, .kind = .rel_lt },
        .{ .off_a = 0, .width_a = 4, .off_b = 4, .width_b = 4, .kind = .rel_le },
    };
    const deltas = [_]DeltaRule(Word){
        .{ .rule = .{
            .guard_mask = 0,
            .guard_val = 0,
            .write_keep = 0xff,
            .write_set = 0x100,
            .check_inv_mask = 0,
            .action_id = 0,
        }, .updates = .{}, .guards = .{} },
        .{ .rule = .{
            .guard_mask = 0,
            .guard_val = 0,
            .write_keep = 0xff,
            .write_set = 0x200,
            .check_inv_mask = 0,
            .action_id = 1,
        }, .updates = .{}, .guards = .{} },
        .{ .rule = .{
            .guard_mask = 0,
            .guard_val = 0,
            .write_keep = 0xff,
            .write_set = 0x300,
            .check_inv_mask = 0,
            .action_id = 2,
        }, .updates = .{}, .guards = .{} },
        .{ .rule = .{
            .guard_mask = 0,
            .guard_val = 0,
            .write_keep = 0xff,
            .write_set = 0x400,
            .check_inv_mask = 0,
            .action_id = 3,
        }, .updates = .{}, .guards = .{} },
        .{ .rule = .{
            .guard_mask = 0,
            .guard_val = 0,
            .write_keep = 0xff,
            .write_set = 0x500,
            .check_inv_mask = 0,
            .action_id = 4,
        }, .updates = .{}, .guards = .{} },
        .{ .rule = .{
            .guard_mask = 0,
            .guard_val = 0,
            .write_keep = 0xff,
            .write_set = 0x600,
            .check_inv_mask = 0,
            .action_id = 5,
        }, .updates = .{}, .guards = .{} },
        .{ .rule = .{
            .guard_mask = 0,
            .guard_val = 0,
            .write_keep = 0xff,
            .write_set = 0x700,
            .check_inv_mask = 0,
            .action_id = 6,
        }, .updates = .{}, .guards = .{} },
    };
    const model: CompiledModel(Word) = .{
        .total_bits = 12,
        .init_states = &.{0},
        .ops = &ops,
        .delta_rules = &deltas,
        .delta_guards = .{
            .len = 7,
            .guard_masks = &.{ 0, 0, 0, 0, 0, 0, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0, 0, 0, 0, 0 },
            .compact = &compact,
            .ranges = &.{
                .{ .start = 0, .len = 1 },
                .{ .start = 1, .len = 1 },
                .{ .start = 2, .len = 1 },
                .{ .start = 3, .len = 1 },
                .{ .start = 4, .len = 1 },
                .{ .start = 5, .len = 1 },
                .{ .start = 6, .len = 1 },
            },
        },
        .det_actions = &.{.{ .ops = .{ .len = ops.len }, .action_id = 9 }},
        .det_guards = .{
            .len = 1,
            .guard_masks = &.{ 0, 0, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .compact = &.{compact[5]},
            .ranges = &.{.{ .start = 0, .len = 1 }},
        },
    };
    try validate_model(Word, &model);
    var em1: TestEmissions(Word) = .{};
    try successors(Word, &model, 2 | (3 << 4), &em1, TestEmissions(Word).emit);
    try std.testing.expectEqual(@as(u32, 7), em1.count);
    var em2: TestEmissions(Word) = .{};
    try successors(Word, &model, 4 | (4 << 4), &em2, TestEmissions(Word).emit);
    try std.testing.expectEqual(@as(u32, 3), em2.count);
    try std.testing.expectEqual(@as(u32, 2), em2.values[0].action_id);
    try std.testing.expectEqual(@as(u32, 3), em2.values[1].action_id);
    try std.testing.expectEqual(@as(u32, 6), em2.values[2].action_id);
}

test "validate_model rejects malformed FastGuards and ExceptInv" {
    const Word = u32;
    const bad_fg: CompiledModel(Word) = .{
        .total_bits = 8,
        .init_states = &.{0},
        .det_actions = &.{.{ .ops = .{}, .action_id = 0 }},
        .det_guards = .{
            .len = 1,
            .guard_masks = &.{ 0, 0, 0, 0 },
            .guard_vals = &.{ 0, 0, 0, 0 },
            .compact = &.{.{ .off_a = 6, .width_a = 4, .kind = .limit_lt, .imm = 1 }},
            .ranges = &.{.{ .start = 0, .len = 1 }},
        },
    };
    try std.testing.expectError(error.Bail, validate_model(Word, &bad_fg));

    const bad_ei: CompiledModel(Word) = .{
        .total_bits = 8,
        .init_states = &.{0},
        .invariants = &.{.{}},
        .except_invs = &.{.{ .inv_mask = 1, .fcn_layout = 0, .body_ops = .{} }},
    };
    try std.testing.expectError(error.Bail, validate_model(Word, &bad_ei));
}

test "canonicalize_columns handles 0-width fcn_keys and bails 0-width enum without panic" {
    const Word = u32;
    const doms = [_]ColDomain{.{ .start = 0, .len = 2, .classes = 1, .inv_start = 0 }};
    const owner = [_]u16{ 0, 1 };
    const class = [_]u16{ 0, 0 };
    const inv = [_]u16{ 0, 1 };
    const ops_keys = [_]ColOp{.{
        .fcn_keys = .{ .first = .{ .offset = 4, .width = 0 }, .count = 2, .dom = 0 },
    }};
    var cs_keys: ColumnSym = .{
        .elem_count = 2,
        .block_count = 1,
        .ops = &ops_keys,
        .doms = &doms,
        .owner = &owner,
        .class = &class,
        .inv = &inv,
    };
    cs_keys.block_start[0] = 0;
    cs_keys.block_len[0] = 2;
    const model_keys: CompiledModel(Word) = .{
        .total_bits = 4,
        .symmetry = .{ .invariant_mask = 0xF, .perm_count = 0, .columns = cs_keys },
    };
    try std.testing.expectEqual(@as(Word, 5), try canonicalize_word(Word, &model_keys, 5));

    const ops_enum = [_]ColOp{.{
        .fcn_enum = .{ .first = .{ .offset = 0, .width = 0 }, .count = 2, .dom = 0 },
    }};
    var cs_enum = cs_keys;
    cs_enum.ops = &ops_enum;
    const model_enum: CompiledModel(Word) = .{
        .total_bits = 4,
        .symmetry = .{ .invariant_mask = 0, .perm_count = 0, .columns = cs_enum },
    };
    try std.testing.expectError(error.Bail, canonicalize_word(Word, &model_enum, 5));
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
