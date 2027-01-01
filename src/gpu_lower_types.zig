//! Cold data types of the composite-domain GPU lowerer (`gpu_lower.zig`): value kinds, the
//! domain tree, and the task/state records that drive its explicit, bounded work stacks.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const ir = @import("bitpack_ir.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const Id = value.ValueId;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const StrId = intern.StrId;
const none = intern.invalid_id;
const GpuOp = gpu_ir.GpuOp;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;

pub const Err = error{ Bail, OutOfMemory };
pub const max_work: u32 = 1 << 18;

pub const Term = struct {
    node: ExprId,
    env: u32,

    pub fn with(self: Term, id: ExprId) Term {
        assert(self.env != none);
        assert(id != none);
        return .{ .node = id, .env = self.env };
    }
};

pub const CoreBound = struct {
    sym: SymId,
    set_node: ExprId,
};

pub const CoreExpr = union(enum) {
    bool_lit: bool,
    int_lit: i64,
    str_lit: StrId,
    const_val: core_ir.ConstIdx,
    state_var: struct { idx: u32, primed: bool },
    local_ref: SymId,
    op: struct { kind: core_ir.CoreOp, args: []const ExprId },
    builtin_call: struct { bi: u32, args: []const ExprId },
    op_call: struct { sym: SymId, args: []const ExprId },
    apply_expr: struct { callee: ExprId, args: []const ExprId },
    fcn_apply: struct { fcn: ExprId, args: []const ExprId },
    field_get: struct { rec: ExprId, field: StrId },
    tuple_proj: struct { tuple: ExprId, idx: u32 },
    if_expr: struct { cond: ExprId, then_br: ExprId, else_br: ExprId },
    let_bind: struct { sym: SymId, val: ExprId, body: ExprId },
    quant: struct { is_forall: bool, bound: CoreBound, body: ExprId },
    choose: struct { bound: CoreBound, body: ExprId },
    set_filter: struct { bound: CoreBound, pred: ExprId },
    set_map: struct { bound: CoreBound, elem: ExprId },
    fcn_def: core_ir.FcnDefInfo,
    record: []const core_ir.CoreField,
    record_set: []const core_ir.CoreField,
    except_one: core_ir.ExceptStep,
    lambda: struct { syms: []const SymId, body: ExprId },
    temporal_quant: struct { sym: SymId, body: ExprId, is_forall: bool },
    trap: StrId,
};

pub const DomId = u32;

pub const RecFieldDom = struct {
    name: StrId,
    dom: DomId,
    rel_off: u16 = 0,
    width: u16 = 0,
};

pub const DomKind = union(enum) {
    boolean,
    integer: ir.IntRange,
    enumeration: []const Id,
    subset: []const Id,
    record: []RecFieldDom,
    function: struct { keys: []const Id, elem: DomId, elem_bits: u16 = 0 },
    sequence: struct { elem: DomId, elem_bits: u16 = 0, len_bits: u8 = 0, capacity: u16 = 0 },
};

pub const DomNode = struct {
    kind: DomKind,
    bits: u16 = 0,
};

pub const VarLayoutInfo = struct {
    dom: DomId = none,
    offset: u16 = 0,
    width: u16 = 0,
    seq_cap: u16 = 0,
    seq_from_inv: bool = false,
    int_lo: i32 = std.math.minInt(i32),
    int_hi: i32 = std.math.maxInt(i32),
    speculative: bool = false,
    skip_init_dom: bool = false,
};

pub const BitItem = struct { bit_off: u16, val: Id, source: ir.StateSource = .current };

pub const ValKind = union(enum) {
    boolean,
    int: ir.IntRange,
    enum_vals: []const Id,
    narrow_set: []const Id,
};

pub const Place = struct {
    dom: DomId,
    off: u16,
    source: ir.StateSource = .current,
    var_idx: ?u6 = null,
};

pub const SymBinding = struct {
    sym: SymId = none,
    name: StrId = none,
    kind: union(enum) {
        filtered_set: []const BitItem,
        local_val: struct { slot: u4, vk: ValKind },
        term_alias: Term,
    },
};

pub const ExprTask = union(enum) {
    eval: struct { term: Term, hint: ?ValKind = null },
    coerce: ValKind,
    emit_op: GpuOp,
    patch: u32,
    after_if: struct { yes: Term, no: Term, hint: ?ValKind },
    after_if_yes: struct { no: Term, hint: ?ValKind, j_false: u32 },
    after_if_no: struct { yes_kind: ValKind, j_end: u32 },
    imp_after_lhs: Term,
    imp_after_rhs: u32,
    junc: *JuncState,
    junc_step: *JuncState,
    eq_cmp: struct { rhs: Term },
    ne_cmp: struct { rhs: Term },
    eq_finish: struct { lhs_kind: ValKind, neg: bool },
    bin_int: struct { rhs: Term, op: GpuOp },
    set_bin: struct { rhs: Term, op: GpuOp },
    member_in_set: struct { set_term: Term },
    member_in_narrow_after: struct { elem_term: Term },
    member_in_narrow_test: []const Id,
    member_in_narrow_local: struct { slot: u4, ek: ValKind },
    in_set_bin_after_elem: struct { op: core_ir.CoreOp, a: Term, b: Term },
    in_set_bin_after_a: struct { op: core_ir.CoreOp, b: Term, slot: u4, ek: ValKind },
    in_set_bin_finish: struct { op: core_ir.CoreOp, j_short: u32, short_val: u64, slot: u4 },
    field_proj: StrId,
    fcn_idx_after: struct {
        layout: u32,
        source: ir.StateSource,
        key_kind: ValKind,
        out_kind: ValKind,
    },
    prime_pop,
    ctx_restore: struct { prime_depth: u32, at_place: ?Place },
    unch_check: Term,
    box_after_a: Term,
    box_after_unch: u32,
    point_eq: *PointEqState,
    point_eq_rhs: struct {
        st: *PointEqState,
        rhs: Term,
        rhs_prime: bool,
        rhs_pl: ?Place,
        rhs_at: ?Place,
    },
    point_eq_check: *PointEqState,
    narrow_quant_after: *NarrowQuantState,
    narrow_quant_step: *NarrowQuantState,
    narrow_quant_body_after: *NarrowQuantState,
    choose_item: *ChooseState,
    choose_check: *ChooseState,
    set_mask_item: *SetMaskState,
    set_mask_or: *SetMaskState,
    quant_item: *QuantState,
    quant_step: *QuantState,
    mquant_item: *MultiQuantState,
    mquant_step: *MultiQuantState,
    fold_lut: struct { def_idx: u32, def_env: u32 },
    dyn_rec_idx: *DynRecState,
    dyn_rec_after: *DynRecState,
    let_pop: struct { bind_len: usize, next_loc: u4 },
    store_let: struct { sym: SymId, name: StrId, slot: u4 },
    frame: *ExprFrame,
    sub_expr: struct { term: Term, hint: ?ValKind },
    set_kind: ValKind,
    save_kind: *ValKind,
    lbl_jump: LblJump,
    lbl_patch: LblRef,
    lbl_else_push: struct { at: LblRef, val: u64 },
    quant_finish: struct { at: LblRef, is_forall: bool },
    choose_narrow_after: *ChooseNarrowState,
    set_map_narrow_after: *SetMapNarrowState,
    enum_lut_after: Id,
    dyn_def_arg: *DynDefState,
    dyn_def_item: *DynDefState,
    dyn_def_body: *DynDefState,
    dyn_tuple_after: *DynTupleState,
};

/// Bail catch scope on the expression work stack: a nested `compile_expr`, or a node whose
/// `eval_node_or_host` call suspended into tasks. Unwinding to it restores this snapshot and
/// then tries a host region for `term`, exactly like the synchronous catch it replaces.
pub const ExprFrame = struct {
    term: Term,
    hint: ?ValKind,
    work_len: usize,
    ops_len: usize,
    binds_len: usize,
    next_local: u4,
    prime_depth: u32,
    at_place: ?Place,
    pushed: bool = false,
};

pub const JumpOp = enum { always, if_false, if_true };

pub const ExprLabels = struct { l: [4]std.ArrayList(u32) = @splat(std.ArrayList(u32).empty) };

pub const LblJump = struct { at: LblRef, op: JumpOp };

pub const LblRef = struct {
    lbls: *ExprLabels,
    k: u8,

    pub fn list(r: LblRef) *std.ArrayList(u32) {
        assert(r.k < r.lbls.l.len);
        assert(r.lbls.l[r.k].items.len <= max_work);
        return &r.lbls.l[r.k];
    }
};

/// Straight-line task program built ahead of time and pushed in reverse, so a node compiler
/// sequences sub-expressions, jumps and patches without calling back into `compile_expr`.
pub const ExprProg = struct {
    gpa: Allocator,
    lbls: *ExprLabels,
    tasks: std.ArrayList(ExprTask) = .empty,

    pub fn add(p: *ExprProg, task: ExprTask) Err!void {
        assert(p.tasks.items.len < max_work);
        assert(task != .frame);
        assert(task != .eval);
        try p.tasks.append(p.gpa, task);
    }

    pub fn op(p: *ExprProg, o: GpuOp) Err!void {
        assert(o != .jump);
        assert(o != .jump_if_false);
        assert(o != .jump_if_true);
        assert(o != .set_card);
        try p.add(.{ .emit_op = o });
    }

    /// `compile_expr(term, hint)`, then `emit_coerce_kind(got, want)` when `want` is set.
    pub fn sub(p: *ExprProg, term: Term, hint: ?ValKind, want: ?ValKind) Err!void {
        assert(term.node != none);
        assert(term.env != none);
        try p.add(.{ .sub_expr = .{ .term = term, .hint = hint } });
        if (want) |w| try p.add(.{ .coerce = w });
    }

    pub fn ref(p: *ExprProg, k: u8) LblRef {
        assert(k < p.lbls.l.len);
        assert(p.tasks.items.len < max_work);
        return .{ .lbls = p.lbls, .k = k };
    }

    pub fn jump(p: *ExprProg, k: u8, jop: JumpOp) Err!void {
        assert(k < p.lbls.l.len);
        assert(p.tasks.items.len + 1 < max_work);
        try p.add(.{ .lbl_jump = .{ .at = p.ref(k), .op = jop } });
    }

    pub fn patch(p: *ExprProg, k: u8) Err!void {
        assert(k < p.lbls.l.len);
        assert(p.tasks.items.len > 0);
        try p.add(.{ .lbl_patch = p.ref(k) });
    }

    pub fn local_bit_test(p: *ExprProg, slot: u4, mask: u64) Err!void {
        assert(slot < 15);
        assert(mask != 0);
        try p.op(.{ .load_local = slot });
        try p.op(.{ .push = mask });
        try p.op(.set_inter);
        try p.op(.{ .push = 0 });
        try p.op(.{ .int_cmp = .ne });
    }

    /// Ends a quantifier: `emit_quant_finish` over the exits in label `k`, kind `.boolean`.
    pub fn quant_end(p: *ExprProg, k: u8, is_forall: bool) Err!void {
        assert(k < p.lbls.l.len);
        assert(p.tasks.items.len + 2 < max_work);
        try p.add(.{ .quant_finish = .{ .at = p.ref(k), .is_forall = is_forall } });
        try p.add(.{ .set_kind = .boolean });
    }

    /// Releases the local slots back down to `next_loc` once the program has run.
    pub fn free_locals(p: *ExprProg, bind_len: usize, next_loc: u4) Err!void {
        assert(next_loc < 15);
        assert(bind_len <= max_work);
        try p.add(.{ .let_pop = .{ .bind_len = bind_len, .next_loc = next_loc } });
    }
};

pub const ChooseNarrowState = struct {
    t: Term,
    bound: CoreBound,
    body: ExprId,
    proj_field: ?StrId,
    hint: ?ValKind,
};

pub const SetMapNarrowState = struct {
    t: Term,
    b0: CoreBound,
    elem_node: ExprId,
    hint: ?ValKind,
};

pub const DynDefState = struct {
    ft: Term,
    b0: CoreBound,
    body: ExprId,
    keys: []const Id,
    slot: u4,
    res_k: ?ValKind,
    arg_k: ValKind = .boolean,
    idx: usize = 0,
    skip: u32 = 0,
    done: std.ArrayList(u32) = .empty,
};

pub const DynTupleState = struct {
    t: Term,
    pl: Place,
    fdom: @FieldType(DomKind, "function"),
    fargs: []const ExprId,
    save_loc: u4,
    const_vals: [8]?Id = @splat(null),
    dyn_pos: [4]usize = undefined,
    dyn_slots: [4]u4 = undefined,
    dyn_kinds: [4]ValKind = undefined,
    n_dyn: usize = 0,
};

pub const JuncState = struct {
    terms: []const Term,
    idx: usize = 0,
    is_all: bool,
    is_unchanged: bool = false,
    exits: std.ArrayList(u32) = .empty,
};

pub const ChooseState = struct {
    items: []const BitItem,
    idx: usize = 0,
    bound: CoreBound,
    pred: Term,
    proj_field: ?StrId,
    out_kind: ValKind,
    end_jumps: std.ArrayList(u32) = .empty,
};

pub const SetMaskState = struct {
    items: []const Id,
    idx: usize = 0,
    bound: CoreBound,
    pred: Term,
    out_kind: ValKind,
};

pub const QuantState = struct {
    is_forall: bool,
    items: []const Id,
    bit_offs: ?[]const u16,
    negate_bits: bool = false,
    idx: usize = 0,
    skip_jump: ?u32 = null,
    bound: CoreBound,
    body: Term,
    exits: std.ArrayList(u32) = .empty,
};

pub const MultiQuantState = struct {
    is_forall: bool,
    bounds: []const CoreBound,
    body_node: ExprId,
    pre_frames: [8]QuantFrame = undefined,
    frames: [8]QuantFrame = undefined,
    sp: usize = 0,
    bit_skips: [8]?u32 = @splat(null),
    exits: std.ArrayList(u32) = .empty,
};

pub const PointEqPair = struct {
    lhs: Term,
    lhs_prime: bool,
    lhs_pl: ?Place = null,
    lhs_at: ?Place = null,
    rhs: Term,
    rhs_prime: bool,
    rhs_pl: ?Place = null,
    rhs_at: ?Place = null,
};

pub const PointEqState = struct {
    pairs: []const PointEqPair,
    idx: usize = 0,
    neg: bool = false,
    exits: std.ArrayList(u32) = .empty,
};

pub const NarrowQuantState = struct {
    is_forall: bool,
    bound: CoreBound,
    body: Term,
    slot: u4 = 0,
    items: []const Id = &.{},
    idx: usize = 0,
    skip_jump: ?u32 = null,
    exits: std.ArrayList(u32) = .empty,
};

pub const DynRecState = struct {
    term: Term,
    field_nodes: []const core_ir.CoreField = &.{},
    tuple_nodes: []const ExprId = &.{},
    is_tuple: bool = false,
    target_elems: []const Id,
    target_base_off: u16,
    is_wide_bitset: bool,
    patch_bit_after: bool = false,
    field_names: []StrId = &.{},
    const_vals: []?Id,
    dyn_indices: std.ArrayList(usize) = .empty,
    dyn_kinds: std.ArrayList(ValKind) = .empty,
    dyn_cards: std.ArrayList(u32) = .empty,
    prod: usize = 1,
    idx: usize = 0,
    cur_field_idx: usize = 0,
};

pub const BoundedQuant = struct { is_forall: bool, b0: CoreBound, body: Term };

pub const QuantFrame = struct {
    term: Term,
    b_idx: usize,
    e_idx: usize,
    items: []const Id,
    bit_offs: ?[]const u16,
    negate_bits: bool = false,
};

pub const ConstVarAssign = struct {
    var_idx: u32,
    val: Id,
};

pub const ActionTerm = struct {
    term: Term,
    negated: bool = false,
    no_weight: bool = false,
    is_bail: bool = false,
    assign_const: ?ConstVarAssign = null,
};

pub const ActionBranch = struct {
    terms: []const ActionTerm,
    guard_bits: []const u16 = &.{},
    guard_any_bits: []const []const u16 = &.{},
    sym_binds: []const SymBinding = &.{},
    action_id: u32,

    pub fn with_terms(self: ActionBranch, nt: []const ActionTerm) ActionBranch {
        assert(nt.len > 0);
        var out = self;
        out.terms = nt;
        assert(out.action_id == self.action_id);
        return out;
    }
};

pub const WAndState = struct {
    term: Term,
    args: []const ExprId,
    idx: usize = 0,
    zero_jumps: std.ArrayList(u32) = .empty,
};

pub const WIfState = struct {
    else_term: Term,
    else_jump: u32 = 0,
    end_jump: u32 = 0,
};

pub const WQuantFilter = struct {
    term: Term,
    bound: CoreBound,
    pred: ExprId,
};

pub const WQuantState = struct {
    is_forall: bool,
    bounds: []const CoreBound,
    body: Term,
    outer: Term,
    items: []const Id,
    bit_items: ?[]const BitItem = null,
    dyn_filter: ?WQuantFilter = null,
    idx: usize = 0,
    skip_jump1: ?u32 = null,
    skip_jump2: ?u32 = null,
    zero_jumps: std.ArrayList(u32) = .empty,
};

pub const WitnessTask = union(enum) {
    eval: Term,
    and_step: *WAndState,
    and_after: *WAndState,
    add_op,
    quant_step: *WQuantState,
    quant_after: *WQuantState,
    let_pop: struct { bind_len: usize, next_loc: u4 },
    if_else: *WIfState,
    if_end: *WIfState,
    imp_end: u32,
};

pub const DynExceptState = struct {
    pl: Place,
    rhs: Term,
    val_node: ExprId,
    key_slot: u4,
    key_kind: ValKind,
    idx: usize = 0,
    skip_jump: ?u32 = null,
    end_jumps: std.ArrayList(u32) = .empty,
};

pub const AssignTask = union(enum) {
    assign: struct { pl: Place, rhs: Term, patch: bool, at_pl: ?Place },
    patch: u32,
    if_after_then: struct { pl: Place, no: Term, patch: bool, at_pl: ?Place, j_false: u32 },
    except_upd: struct { pl: Place, rhs: Term, step: core_ir.ExceptStep },
    dyn_except_step: *DynExceptState,
    dyn_except_after: *DynExceptState,
};

pub const FoldMatch = struct {
    field: ir.Field,
    mask: u64,
    raw: u64,
    negate: bool = false,
};

pub const FoldVal = union(enum) {
    constant: u64,
    field: ir.Field,
    match: FoldMatch,
    word_mask: gpu_ir.GpuMaskTest,
    intersection: struct { field: ir.Field, mask: u64 },
    limit: ir.FieldLimit,
    relation: ir.FieldRelation,
    membership: ir.FieldMembership,
};

pub const GuardMerge = enum { merged, conflict, unsupported };

pub const PredTask = union(enum) {
    slice: struct { start: u32, end: u32 },
    emit_op: gpu_ir.GpuPredOp,
};

pub const SymBitRange = struct {
    written: WordVal = gpu_ir.word_zero,
    inv: WordVal,
    kind: WordKind,

    pub fn mark(self: *SymBitRange, off: u16, width: u16) void {
        assert(width > 0);
        assert(@as(u32, off) + width <= gpu_ir.kind_bits(self.kind));
        var pos: u16 = 0;
        while (pos < width) : (pos += 64) {
            const chunk: u32 = @min(@as(u16, 64), width - pos);
            const cur = gpu_ir.word_get_field(self.kind, self.written, off + pos, chunk);
            assert(cur == 0);
            const ones = ir.mask64(chunk);
            self.written = gpu_ir.word_set_field(self.kind, self.written, off + pos, chunk, ones);
            self.inv = gpu_ir.word_set_field(self.kind, self.inv, off + pos, chunk, 0);
        }
    }
};

pub const SymWorkItem = struct {
    dom: DomId,
    src_off: u16,
    dst_off: u16,
};
