//! Cold type vocabulary of `btor2.zig` (re-exported there): public export / IC3 options and
//! model metadata, the BTOR2 DAG node set, the 256-bit witness value and the symbolic
//! lowerer's value and frame types. Plain data with leaf methods; no recursion.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const ValueId = value.ValueId;
const invalid = intern.invalid_id;

pub const max_nodes_default: u32 = 250_000;
pub const max_actions_default: u32 = 512;
pub const max_quant_default: u32 = 256;
pub const max_bv_bits: u32 = 256;

// ==================================================================== Options & model metadata

pub const BtorError = error{
    OutOfMemory,
    Unsupported,
    EvalFailed,
    SolverNotFound,
    SolverFailed,
    WitnessInvalid,
    TraceReplayFailed,
};

pub const ExportOptions = struct {
    check_deadlock: bool = false,
    max_actions: u32 = max_actions_default,
    max_quant_expand: u32 = max_quant_default,
    max_nodes: u32 = max_nodes_default,
};

pub const Ic3Options = struct {
    solver_path: ?[]const u8 = null,
    path_env: ?[]const u8 = null,
    check_deadlock: bool = true,
    max_depth: u32 = 32,
    diff_trace: bool = false,
    export_opts: ExportOptions = .{},
};

pub const BadKind = enum(u8) { invariant, deadlock };

pub const BadProp = struct {
    bad_idx: u32,
    nid: u32,
    kind: BadKind,
    inv_idx: u32,
    name: []u8,
};

pub const StateFieldMeta = struct {
    state_idx: u32,
    nid: u32,
    width: u32,
    max_code: u64,
    init_input_idx: u32 = invalid,
    init_input_nid: u32 = 0,
    sym: []u8,
};

pub const InputMeta = struct {
    input_idx: u32,
    nid: u32,
    width: u32,
    sym: []u8,
};

pub const ScalarKind = enum(u8) {
    boolean,
    integer,
    enumeration,
    subset,
};

pub const ScalarDomain = struct {
    kind: ScalarKind,
    lo: i32 = 0,
    hi: i32 = 0,
    /// Promoted values living in `env.pool` permanent arena (for enumeration/subset).
    vals: []const ValueId = &.{},
    width: u32 = 1,
    max_code: u64 = 1,
};

pub const VarKind = enum(u8) {
    scalar,
    function,
    record,
    sequence,
};

pub const RecFieldMeta = struct {
    name: StrId,
    dom: ScalarDomain,
    state_idx: u32,
};

pub const VarMeta = struct {
    kind: VarKind,
    name: StrId,
    /// First `StateFieldMeta` index belonging to this variable.
    first_state: u32 = 0,
    state_count: u32 = 0,
    scalar: ScalarDomain = .{ .kind = .boolean },
    /// For `.function`: keys promoted in `env.pool`, values share `scalar`.
    fcn_keys: []const ValueId = &.{},
    /// For `.record`: per-field descriptors.
    rec_fields: []const RecFieldMeta = &.{},
    /// For `.sequence`: element domain is `scalar`, `first_state` is length, rest are elements.
    seq_cap: u16 = 0,
};

pub const ExportedModel = struct {
    btor2_text: []u8,
    nodes: []BtorNode,
    states: []StateFieldMeta,
    inputs: []InputMeta,
    bads: []BadProp,
    vars: []VarMeta,
    use_init_done: bool,
    init_done_state_idx: u32,
    exact_domains: bool,
    deadlock_encoded: bool,
    action_count: u32,
    constraint_count: u32,
    int_width: u32,
    arena: *std.heap.ArenaAllocator,

    pub fn deinit(self: *ExportedModel, gpa: Allocator) void {
        assert(self.btor2_text.len > 0);
        assert(self.arena.child_allocator.vtable == gpa.vtable);
        gpa.free(self.btor2_text);
        self.arena.deinit();
        gpa.destroy(self.arena);
        self.* = undefined;
    }
};

pub const ExportSummary = struct {
    ok: bool = false,
    state_count: u32 = 0,
    input_count: u32 = 0,
    action_count: u32 = 0,
    bad_count: u32 = 0,
    constraint_count: u32 = 0,
    node_count: u32 = 0,
    use_init_done: bool = false,
    message: ?[]u8 = null,

    pub fn deinit(self: *ExportSummary, gpa: Allocator) void {
        assert(self.ok or self.message != null);
        assert(self.state_count <= self.node_count);
        if (self.message) |m| gpa.free(m);
        self.* = .{};
    }
};

// ==================================================================== BTOR2 DAG nodes

pub const BtorOp = enum(u8) {
    sort_bitvec,
    zero,
    one,
    ones,
    const_bin,
    constd,
    input,
    state,
    init,
    next,
    bad,
    constraint,
    not_op,
    neg,
    slice,
    uext,
    sext,
    eq,
    neq,
    and_op,
    or_op,
    xor_op,
    implies,
    iff,
    ult,
    ulte,
    ugt,
    ugte,
    slt,
    slte,
    sgt,
    sgte,
    add,
    sub,
    mul,
    sdiv,
    smod,
    sll,
    srl,
    ite,

    pub fn mnemonic(self: BtorOp) []const u8 {
        assert(@backingInt(self) <= @backingInt(BtorOp.ite));
        const name: []const u8 = switch (self) {
            .sort_bitvec => "sort bitvec",
            .zero => "zero",
            .one => "one",
            .ones => "ones",
            .const_bin => "const",
            .constd => "constd",
            .input => "input",
            .state => "state",
            .init => "init",
            .next => "next",
            .bad => "bad",
            .constraint => "constraint",
            .not_op => "not",
            .neg => "neg",
            .slice => "slice",
            .uext => "uext",
            .sext => "sext",
            .eq => "eq",
            .neq => "neq",
            .and_op => "and",
            .or_op => "or",
            .xor_op => "xor",
            .implies => "implies",
            .iff => "iff",
            .ult => "ult",
            .ulte => "ulte",
            .ugt => "ugt",
            .ugte => "ugte",
            .slt => "slt",
            .slte => "slte",
            .sgt => "sgt",
            .sgte => "sgte",
            .add => "add",
            .sub => "sub",
            .mul => "mul",
            .sdiv => "sdiv",
            .smod => "smod",
            .sll => "sll",
            .srl => "srl",
            .ite => "ite",
        };
        assert(name.len > 0);
        return name;
    }
};

pub const BtorNode = struct {
    nid: u32,
    op: BtorOp,
    sid: u32 = 0,
    width: u32 = 0,
    a: u32 = 0,
    b: u32 = 0,
    c: u32 = 0,
    val: u64 = 0,
    bits: []const u8 = &.{},
    sym: []const u8 = &.{},
};

// ==================================================================== 256-bit value for DAG sim

pub fn mask_bits64(w: u32) u64 {
    assert(w >= 1);
    assert(w <= 64);
    const mask: u64 = if (w == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(w)) - 1;
    assert(mask != 0);
    return mask;
}

pub const Bv256 = struct {
    words: [4]u64 = .{ 0, 0, 0, 0 },

    pub fn from_u64(v: u64) Bv256 {
        const out: Bv256 = .{ .words = .{ v, 0, 0, 0 } };
        assert(out.words[0] == v);
        assert(out.words[1] == 0);
        return out;
    }

    pub fn is_zero(self: Bv256) bool {
        const z = (self.words[0] | self.words[1] | self.words[2] | self.words[3]) == 0;
        assert(!z or self.words[0] == 0);
        assert(!z or self.words[3] == 0);
        return z;
    }

    pub fn get_bit(self: Bv256, idx: u32) bool {
        assert(idx < max_bv_bits);
        const w = idx / 64;
        const sh: u6 = @intCast(idx % 64);
        assert(w < 4);
        return ((self.words[w] >> sh) & 1) != 0;
    }

    pub fn set_bit(self: *Bv256, idx: u32) void {
        assert(idx < max_bv_bits);
        const w = idx / 64;
        const sh: u6 = @intCast(idx % 64);
        self.words[w] |= @as(u64, 1) << sh;
        assert(self.get_bit(idx));
    }

    pub fn mask(self: Bv256, width: u32) Bv256 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        var out = self;
        var w: u32 = 0;
        while (w < 4) : (w += 1) {
            const base = w * 64;
            if (base >= width) {
                out.words[w] = 0;
            } else if (width - base < 64) {
                out.words[w] &= mask_bits64(width - base);
            }
        }
        assert(width == max_bv_bits or !out.get_bit(width));
        return out;
    }

    pub fn eql(a: Bv256, b: Bv256) bool {
        assert(a.words.len == 4);
        assert(b.words.len == 4);
        const same = std.mem.eql(u64, &a.words, &b.words);
        assert(!same or a.words[0] == b.words[0]);
        return same;
    }

    pub fn bit_not(self: Bv256, width: u32) Bv256 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        const out: Bv256 = .{ .words = .{
            ~self.words[0], ~self.words[1], ~self.words[2], ~self.words[3],
        } };
        assert(out.words[0] == ~self.words[0]);
        return out.mask(width);
    }

    pub fn bit_and(a: Bv256, b: Bv256) Bv256 {
        assert(a.words.len == 4);
        assert(b.words.len == 4);
        return .{ .words = .{
            a.words[0] & b.words[0], a.words[1] & b.words[1],
            a.words[2] & b.words[2], a.words[3] & b.words[3],
        } };
    }

    pub fn bit_or(a: Bv256, b: Bv256) Bv256 {
        assert(a.words.len == 4);
        assert(b.words.len == 4);
        return .{ .words = .{
            a.words[0] | b.words[0], a.words[1] | b.words[1],
            a.words[2] | b.words[2], a.words[3] | b.words[3],
        } };
    }

    pub fn bit_xor(a: Bv256, b: Bv256) Bv256 {
        assert(a.words.len == 4);
        assert(b.words.len == 4);
        return .{ .words = .{
            a.words[0] ^ b.words[0], a.words[1] ^ b.words[1],
            a.words[2] ^ b.words[2], a.words[3] ^ b.words[3],
        } };
    }

    pub fn parse_bin(bits: []const u8) BtorError!Bv256 {
        assert(bits.len <= max_bv_bits);
        if (bits.len == 0 or bits.len > max_bv_bits) return error.WitnessInvalid;
        var out: Bv256 = .{};
        for (bits, 0..) |ch, pos| {
            const bit_idx: u32 = @intCast(bits.len - 1 - pos);
            switch (ch) {
                '1' => out.set_bit(bit_idx),
                '0', 'x', 'X' => {},
                else => return error.WitnessInvalid,
            }
        }
        assert(bits.len == max_bv_bits or !out.get_bit(@intCast(bits.len)));
        return out;
    }

    pub fn slice_bits(self: Bv256, hi: u32, lo: u32) Bv256 {
        assert(lo <= hi);
        assert(hi < max_bv_bits);
        var out: Bv256 = .{};
        var i: u32 = lo;
        while (i <= hi) : (i += 1) {
            if (self.get_bit(i)) out.set_bit(i - lo);
        }
        assert(hi - lo + 1 == max_bv_bits or !out.get_bit(hi - lo + 1));
        return out;
    }

    pub fn shl(self: Bv256, shift: u32, width: u32) Bv256 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        if (shift >= width) return .{};
        var out: Bv256 = .{};
        var i: u32 = 0;
        while (i + shift < width) : (i += 1) {
            if (self.get_bit(i)) out.set_bit(i + shift);
        }
        assert(width == max_bv_bits or !out.get_bit(width));
        return out;
    }

    pub fn shr(self: Bv256, shift: u32, width: u32) Bv256 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        if (shift >= width) return .{};
        var out: Bv256 = .{};
        var i: u32 = shift;
        while (i < width) : (i += 1) {
            if (self.get_bit(i)) out.set_bit(i - shift);
        }
        assert(width == max_bv_bits or !out.get_bit(width));
        return out;
    }

    pub fn as_signed(self: Bv256, width: u32) i64 {
        assert(width >= 1);
        assert(width <= 64);
        const raw = self.words[0] & mask_bits64(width);
        if (width == 64) return @bitCast(raw);
        const sign_bit = @as(u64, 1) << @intCast(width - 1);
        const ext = if ((raw & sign_bit) != 0) raw | ~mask_bits64(width) else raw;
        assert((ext & mask_bits64(width)) == raw);
        return @bitCast(ext);
    }
};

// ==================================================================== Symbolic lowerer types

pub const RecFieldVal = struct {
    name: StrId,
    val: SymVal,
};

pub const SymVal = union(enum) {
    bv_bool: u32,
    bv_int: u32,
    bv_enum: struct { nid: u32, vals: []const ValueId },
    bv_set: struct { nid: u32, vals: []const ValueId },
    record: []const RecFieldVal,
    fcn: struct { keys: []const ValueId, vals: []const SymVal },
    seq: struct { len_nid: u32, vals: []const SymVal },
    const_val: ValueId,
};

pub const LocalBind = struct {
    name: StrId,
    val: SymVal,
    env: u32,
};

pub const LowerFrameKind = enum(u8) {
    expr,
    op_eval,
    if_cond,
    if_then,
    if_else,
    case_arm_guard,
    case_arm_body,
    case_other,
    rec_field,
    fcn_def_step,
    fcn_apply_eval,
    field_access_eval,
    quant_step,
    choose_step,
    except_base,
    except_key,
    except_val,
    call_arg,
    call_pop,
    let_pop,
    prime_pop,
    set_filter_step,
    set_map_step,
    /// Pending bound set of a binder (`extra_b` = `Binder`, `extra_a` = set node, `idx` =
    /// bound index); paired with the top `CatchMark` while open.
    bound_set,
};

pub const LowerFrame = struct {
    kind: LowerFrameKind,
    node: NodeId,
    env: u32,
    idx: u32 = 0,
    total: u32 = 0,
    extra_a: u32 = 0,
    extra_b: u32 = 0,
    flag: bool = false,
    vals_ptr: []const ValueId = &.{},
    sym_acc: ?SymVal = null,
    /// `bound_set` of a quantifier: one element set per bound name evaluated so far.
    sets: []const []const ValueId = &.{},
};

/// The binder whose bound set a `bound_set` frame evaluates (stored in its `extra_b`).
pub const Binder = enum(u8) { quant, fcn_def, choose, set_filter, set_map };

/// Restore point of an open `bound_set` frame. Lowering the set expression may fail; the
/// failure is then recovered by evaluating the set concretely (`ExprLowerer.recover_bound`).
pub const CatchMark = struct {
    frame: u32,
    vstack: u32,
    locals: u32,
    at_stack: u32,
    call_depth: u32,
    prime_active: bool,
};

/// One equality / membership query of the `ExprLowerer.bool_run` machine.
pub const BoolCall = union(enum) {
    eq: [2]SymVal,
    in_set: [2]SymVal,
    subseteq: [2]SymVal,
    in_const: struct { elem: SymVal, set_v: ValueId },
};

pub const BoolFrameKind = enum(u8) {
    enum_other,
    set_set,
    rec_rec,
    rec_const,
    fcn_fcn,
    seq_seq,
    in_bv,
    in_fcn_set,
    in_elems,
    sub_bv,
    sub_const,
};

/// A suspended compound query: `idx` is the pending child, `acc` the fold so far, `pre` the
/// node emitted just before the pending child and `aux` a per-kind node or element set.
pub const BoolFrame = struct {
    kind: BoolFrameKind,
    a: SymVal,
    b: SymVal,
    total: u32,
    acc: u32,
    idx: u32 = 0,
    pre: u32 = 0,
    aux: u32 = 0,
};

pub const BoolNext = union(enum) { call: BoolCall, done: u32 };
