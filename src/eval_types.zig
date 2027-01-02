//! Core data types and constants shared by `eval.zig` and its sibling modules.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const StrId = intern.StrId;
pub const Bound = ast.Bound;
pub const OpKind = ast.OpKind;
pub const NodeId = ast.NodeId;
pub const DefId = ast.DefId;
const InstId = ast.InstId;
const ModuleId = ast.ModuleId;
const invalid = intern.invalid_id;
const none = value.none;

pub const frames_max: u32 = 1 << 20;
pub const at_name: StrId = invalid - 1;
pub const hops_max: u32 = 128;
pub const binder_width: u32 = 5;
pub const level_rounds_max: u32 = 64;
pub const setup_scopes_max: u32 = 1 << 16;
pub const enabled_state_base: u32 = invalid - (1 << 20);
/// Scratch values one ASSUME may allocate in the bytecode VM (`assumption_holds_vm`):
/// tens of bytes each, so a few hundred MiB at most before the interpreter takes over.
pub const assume_vm_scratch_max: u32 = 1 << 22;

comptime {
    assert(at_name != invalid);
    assert(frames_max < invalid);
    assert(binder_width == 5);
    assert(enabled_state_base > 0);
    assert(enabled_state_base < invalid - 8);
}

/// `inst`: a named instance that has no definition node (only an `InstNode` with an alias).
pub const SymKind = enum(u8) { def, variable, constant, builtin, inst };

pub const Sym = struct {
    kind: SymKind,
    /// DefId, builtin table index, InstId (`inst`), or the name for variables and constants
    id: u32,
    /// the unnamed `INSTANCE` (an InstId) the symbol is imported through, seen from the scope of
    /// the lookup; invalid for the module's own symbols and those of the modules it extends
    scope: u32 = invalid,
    /// LOCAL in the module whose table holds it: never exported to extending or instancing
    /// modules
    local: bool = false,
    /// a LOCAL member of an extended module (or what its LOCAL instance imports): kept in the
    /// table for passes that read it directly, but not visible to name resolution here
    hidden: bool = false,
    /// Packed (line << 32) | col where a module-local VARIABLE was declared (0 = from top/EXTENDS).
    decl_pos: u64 = 0,
    /// Declared arity for constants (0 for variables and other symbols).
    arity: u8 = 0,
};

pub const SymTable = std.AutoHashMapUnmanaged(StrId, Sym);

pub const Override = struct {
    val: ValueId = none,
    def: DefId = invalid,
    /// scope the overriding definition is evaluated in (invalid: the root scope)
    scope: u32 = invalid,
    /// builtin table index when `C <- Builtin` (e.g. `CONSTANT F <- +`)
    builtin: u32 = invalid,
    /// true when installed on a parameterized def via `F = val` (returns val ignoring args)
    from_def: bool = false,
    /// true when unscoped `C <- Op` on an INSTANCE-WITH def applies only at root
    root_only: bool = false,
    /// true when unscoped `C <- Op` skips direct qualified calls (`B!Next`)
    skip_qualified: bool = false,
    /// range into `const_op_entries` for `CONSTANT F(0) = 1 F(1) = 2`
    table_start: u32 = 0,
    table_len: u32 = 0,
};

pub const OpTableEntry = struct {
    args_start: u32,
    arity: u8,
    val: ValueId,
};

pub const Pred = struct {
    name: StrId,
    node: NodeId,
    env: u32,
};

pub const Action = struct {
    name: StrId,
    /// "(v1,v2)" for an action that is a parameterized definition, else empty
    params_start: u32,
    params_len: u32,
    node: NodeId,
    env: u32,
};

pub const AssumeFailure = struct {
    index: u32,
    /// the body of the failing ASSUME
    node: NodeId,
    /// false: the assumption evaluated to FALSE; true: evaluating it failed (see error_text)
    errored: bool,
};

pub const CellKind = enum(u8) {
    root,
    val,
    thunk,
    let_val,
    op_def,
    op_let,
    op_lambda,
    op_builtin,
    op_subexpr,
    inst_def,
    /// an unnamed `LET INSTANCE M`: `a` the InstId, `b` the environment of its substitutions;
    /// its name is `open_name` and it matches every name module `M` exports
    inst_open,
};

pub const open_name: StrId = invalid - 4;
pub const param_name: StrId = invalid - 3;

/// One binding of an environment. An environment is the index of its innermost cell; every chain
/// ends in a `root` cell that names the scope (module or instance) the expression belongs to.
pub const Cell = struct {
    kind: CellKind,
    name: StrId,
    next: u32,
    scope: u32,
    a: u32 = 0,
    b: u32 = 0,
    cache: ValueId = none,
    epoch: u32 = 0,
};

pub const Scope = struct {
    module: ModuleId,
    inst: InstId,
    /// environment the substitutions of the instance are evaluated in
    subst_env: u32,
    root: u32,
    /// the scope this one shares its instance with: itself, or (for the definitions of a module
    /// with LOCAL definitions that the module of `base` EXTENDS) the extending scope
    base: u32,
};

pub const LazyFn = struct {
    node: NodeId,
    env: u32,
    /// Closed-over state slot when captured under a prime (`F'`), or `invalid` for `s0`.
    cur: u32 = invalid,
    /// Snapshot of closed-over state values in `lazy_state_vals`, or `invalid` if none.
    snap_off: u32 = invalid,
    snap_len: u16 = 0,
};

pub const MemoKey = struct { handle: u32, fp: u64 };
pub const MemoVal = struct { arg: ValueId, result: ValueId };

pub const OpMemoKey = struct {
    def: DefId,
    denv: u32,
    lazy: u8,
    argc: u8,
    hash: u64,
};

pub const OpMemoVal = struct {
    args: [4]ValueId,
    result: ValueId,
};

pub const MemoStat = struct {
    def: DefId = invalid,
    denv: u32 = invalid,
    probes: u32 = 0,
    hits: u32 = 0,
    win_probes: u16 = 0,
    win_hits: u16 = 0,
    cooldown: u16 = 0,
    costly: bool = false,
    admitted: bool = false,
    disabled: bool = false,
};

pub const EvalMark = struct {
    pool: value.PoolScratchMark,
    cells: u32,
    scopes: u32,
    lazy: u32,
    frame_depth: u32,
    keep_pool: value.PoolScratchMark = undefined,
    keep_cells: u32 = 0,
    keep_scopes: u32 = 0,
    keep_lazy: u32 = 0,
    has_keep: bool = false,
    /// A cell older than the mark caches a value allocated above it (`pin_marks_for_cache`).
    pinned: bool = false,
};

pub const NodeCacheKind = enum(u8) { empty, value, variable, user_def, builtin, expr, lambda };

pub const NodeCache = struct {
    kind: NodeCacheKind = .empty,
    scope: u32 = invalid,
    a: u32 = 0,
    b: u32 = 0,
    alias_head: StrId = invalid,
};

pub const Op = enum(u8) {
    eval,
    force,
    apply_lazy,
    call_op,
    ho,
    driver,
    unch,
    mem,
    assert_error,
    set_filter_bin,
    cdot_eval,
    memo_call,
};

pub const Frame = struct {
    op: Op,
    lazy: bool = false,
    set_lazy: bool = false,
    node: NodeId = invalid,
    env: u32 = invalid,
    step: u32 = 0,
    vbase: u32,
    abase: u32,
    a: u32 = 0,
    b: u32 = 0,
    c: u32 = 0,
    d: u32 = 0,
    x: u64 = 0,
    y: u64 = 0,
    // TLC defers function bodies and set filters over symbolic domains.
    deferred_domain: bool = false,
    filter_epoch: u64 = 0,

    comptime {
        assert(@sizeOf(Frame) == 64);
    }
};

pub const Mode = enum(u8) { init, next, enabled, cdot_lhs };

pub const Pending = enum(u8) {
    none,
    test_true,
    assign,
    in_assign,
    subset_assign,
    if_cond,
    imp_ante,
    case_guard,
    bound_set,
    unch_enabled,
    fcn_apply,
    fcn_body,
    cdot_lhs,
};

pub const GoalKind = enum(u8) { expr, unchanged, not_unchanged, cdot_restore };

pub const Goal = struct {
    kind: GoalKind,
    node: NodeId,
    env: u32,
    next: u32,
};

pub const CpKind = enum(u8) {
    disj,
    elems,
    exists,
    alt_goal,
    cdot_rhs,
    exists_cursor,
    elems_cursor,
};

pub const Cp = struct {
    kind: CpKind,
    goals: u32,
    goals_len: u32 = 0,
    trail: u32,
    n_assigned: u32,
    cur: u32 = 0,
    state_mem_len: u32 = 0,
    cdot_buf: u32 = invalid,
    node: NodeId = invalid,
    env: u32 = invalid,
    idx: u32 = 0,
    count: u32 = 0,
    set: ValueId = none,
    var_idx: u32 = invalid,
    selection: u32 = invalid,
    aux_base: u32 = 0,
    binders: u32 = 0,
    alt_kind: GoalKind = .expr,
    has_eval_mark: bool = false,
    /// `exists_cursor`: index into `cursors` of the lazy `SUBSET` cursor this point owns.
    cursor: u32 = invalid,
    /// `exists_cursor`: the bound name each cursor value is bound to.
    bind_name: StrId = invalid,
};

pub const EnabledBind = struct {
    name: StrId,
    val: ValueId,
};

pub const Driver = struct {
    mode: Mode,
    goals: u32 = invalid,
    goals_base: u32,
    cp_base: u32,
    trail_base: u32,
    state_mem_base: u32,
    cdot_buf_base: u32,
    cdot_out: u32 = invalid,
    n_assigned: u32 = 0,
    target: u32,
    saved_cur: u32,
    saved_nxt: u32,
    saved_init: bool,
    saved_prime: u32,
    /// Scope in which an `ENABLED` driver started; substitutions at/outside it are cut off
    /// for primed variables (TLC's `Context.branch` barrier).
    en_scope: u32 = invalid,
    pending: Pending = .none,
    pg_kind: GoalKind = .expr,
    pg_node: NodeId = invalid,
    pg_env: u32 = invalid,
    pg_a: u32 = 0,
    pg_b: u32 = 0,
    pg_c: u32 = 0,
    action: u32 = invalid,
    backtrack: bool = false,
};

pub const RunResult = enum { done, solution };

/// What a streaming successor consumer (`EmitFn`) wants after one row.
pub const EmitAction = enum(u8) { keep_going, stop };

/// Consumes one successor row of action `ai` while the driver is still live; `row` is only
/// valid for the duration of the call.
pub const EmitFn = *const fn (
    ctx: *anyopaque,
    row: []const ValueId,
    ai: u32,
) value.Error!EmitAction;

pub const op_memo_size: usize = 16384;
pub const op_memo_mask: usize = op_memo_size - 1;
pub const OpMemoSlot = struct {
    key_fp: value.Fp128 = value.Fp128.zero,
    def_id: DefId = invalid,
    denv: u32 = invalid,
    res: ValueId = none,
};
pub const OpMemoPending = struct {
    key_fp: value.Fp128,
    def_id: DefId,
    denv: u32,
    slot: u16,
    scratch_before: u32,
};

pub const Expansion = struct { node: NodeId, env: u32, name: StrId, def: DefId };

/// What a name denotes. `expr` / `lambda`: an instance substitution (`node` in `env`);
/// `value`: a configuration value overriding a builtin (`node` holds the ValueId).
pub const ResKind = enum { local, sym, builtin, missing, expr, lambda, value };

pub const Res = struct {
    kind: ResKind,
    /// the name looked up last (after following substitutions)
    name: StrId,
    cell: u32 = invalid,
    sym: Sym = .{ .kind = .constant, .id = invalid },
    scope: u32 = invalid,
    builtin: u32 = invalid,
    node: u32 = invalid,
    env: u32 = invalid,
    /// leading arguments taken by the parameters of the instances of the alias
    skip: u32 = 0,
    /// an instance substitution was followed
    followed: bool = false,
};
