//! Symbolic value pool types, lowering frames and shared bind-list helpers.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const smt = @import("smt.zig");
const schema_mod = @import("symbolic_schema.zig");

const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = schema_mod.invalid;
const SymError = schema_mod.SymError;
const Polarity = schema_mod.Polarity;

pub fn active_def_override(
    env: *const ModelEnv,
    did: DefId,
    env_id: u32,
    qualified: bool,
) @TypeOf(env.def_over.get(did)) {
    const ov = env.def_over.get(did) orelse return null;
    const not_root = env.scope_of(env_id) != env.root_scope;
    if ((ov.root_only and not_root) or (ov.skip_qualified and qualified)) return null;
    return ov;
}

pub fn push_bind_entry(
    comptime T: type,
    gpa: Allocator,
    list: *std.ArrayList(T),
    b: T,
) SymError!u32 {
    assert(b.name != invalid);
    assert(list.items.len < invalid);
    const id: u32 = @intCast(list.items.len);
    try list.append(gpa, b);
    return id;
}

pub fn lookup_bind_entry(
    comptime T: type,
    items: []const T,
    head: u32,
    name: StrId,
) ?T {
    assert(name != invalid);
    var cur = head;
    var guard: u32 = 0;
    while (cur != invalid) : (guard += 1) {
        assert(guard <= items.len);
        const b = items[cur];
        if (b.name == name) return b;
        cur = b.next;
    }
    return null;
}

pub const SymValId = u32;

pub const LinExpr = struct {
    offset: i128,
    start: u32 = 0,
    len: u32 = 0,
};

pub const EnumVal = union(enum) {
    constant: u32,
    sym: smt.ArithVar,
};

pub const SymField = struct {
    name: StrId,
    val: SymValId,
};

pub const SymFcnEntry = struct {
    key: ValueId,
    val: SymValId,
};

pub const SymSetElem = struct {
    key: ValueId,
    lit: smt.Lit,
};

pub const Range = struct {
    start: u32 = 0,
    len: u32 = 0,
};

pub const SetBinKind = enum(u8) { cup, cap, diff };

pub const SymVal = union(enum) {
    bool_v: smt.Lit,
    int_v: LinExpr,
    enum_v: EnumVal,
    record_v: Range,
    tuple_v: Range,
    fcn_v: Range,
    set_const: ValueId,
    set_interval: struct { lo: SymValId, hi: SymValId },
    set_enum: Range,
    set_bin: struct { kind: SetBinKind, a: SymValId, b: SymValId },
    set_rec: Range,
    set_fcn: struct { dom: SymValId, range: SymValId },
    set_cross: Range,
    fin_set_v: Range,
    set_powerset: SymValId,
};

pub const SymBindKind = enum(u8) { val, thunk, let_def };

pub const SymBind = struct {
    kind: SymBindKind,
    name: StrId,
    next: u32,
    a: u32 = 0,
    b: u32 = 0,
    c: u32 = 0,
};

pub const SkolemEntry = struct {
    step: u32,
    quant_node: NodeId,
    var_name: StrId,
    sym_val: SymValId,
    guard_lit: smt.Lit,
};

pub const FrameKind = enum(u8) {
    eval_node,
    not_op,
    and_seq,
    or_seq,
    imp_step,
    eqv_step,
    cmp_step,
    neg_op,
    arith_step,
    in_step,
    unchanged_step,
    box_act_step,
    angle_act_step,
    if_step,
    case_step,
    tuple_step,
    record_step,
    rec_set_step,
    set_enum_step,
    set_bin_step,
    fcn_set_step,
    cross_step,
    fcn_def_step,
    fcn_apply_step,
    field_access_step,
    except_step,
    quant_finite_step,
    quant_skolem_step,
    domain_step,
    builtin_step,
    subseteq_step,
    powerset_step,
    big_union_step,
    set_filter_step,
    set_map_step,
    choose_step,
    const_op_table_step,
    fcn_single_step,
    fcn_combine_step,
    restore_ctx,
};

pub const Frame = struct {
    kind: FrameKind,
    node: NodeId = invalid,
    env: u32 = invalid,
    bind: u32 = invalid,
    pol: Polarity = .pos,
    primed: bool = false,
    step: u32 = 0,
    a: u32 = 0,
    b: u32 = 0,
    c: u32 = 0,
    d: u32 = 0,
    lit: smt.Lit = smt.lit_true,
    def_lit: smt.Lit = smt.lit_true,

    /// A continuation of this frame: same node, env, bind and primed flag, new kind and
    /// polarity, no scratch state.
    pub fn cont(f: Frame, kind: FrameKind, pol: Polarity) Frame {
        assert(kind != .eval_node);
        assert(f.env != invalid);
        return .{
            .kind = kind,
            .node = f.node,
            .env = f.env,
            .bind = f.bind,
            .pol = pol,
            .primed = f.primed,
        };
    }

    /// Copy of this frame with scratch slots `a`, `b` and `c` set.
    pub fn abc(f: Frame, a: u32, b: u32, c: u32) Frame {
        assert(f.kind != .eval_node);
        assert(f.a == 0 and f.b == 0);
        assert(f.c == 0);
        var out = f;
        out.a = a;
        out.b = b;
        out.c = c;
        return out;
    }
};
