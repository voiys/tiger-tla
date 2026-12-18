//! Model resolver and evaluator of the general TLA+ engine.
//!
//! `ModelEnv` turns a parsed module tree (`ast.AstStore`) and a configuration (`ast.CfgSpec`) into
//! a checkable model: variables in TLC's order, CONSTANT bindings and overrides, the initial
//! predicate, the next-state relation split into actions, invariants, constraints, properties,
//! VIEW / ALIAS / SYMMETRY.
//!
//! Evaluation runs on one explicit machine: a stack of frames plus a value stack. Expressions,
//! operator calls (call-by-name, LET, RECURSIVE, INSTANCE), CHOOSE, EXCEPT with `@`, lazy and
//! recursive functions, ENABLED and the enumeration of initial states and successor states are all
//! frames on that stack. Action enumeration is a backtracking search (goal lists, choice points and
//! a trail of assignments) driven by a `driver` frame. A top-level driver yields after each
//! complete state, so the model checker pulls states out of the machine one at a time. No function
//! in this file calls itself, directly or through another.
//!
//! AST contract assumed from `ast.zig` (the parser fills it this way):
//! - `ModuleAst.extends`, `.variables` and `Bound.names` slice `str_ids`; `.constants` slices
//!   `params`; `.defs` and `let_in.defs` slice `def_ids`; `.insts` and `let_in.insts` slice
//!   `inst_ids`; `.assumes` slices `assumes`.
//! - argument lists slice `node_ids`; `quant` / `set_map` / `fcn_def` bounds slice `bounds`.
//! - `case_expr.other`, `Bound.set_node`, `fcn_def.rec_name` and module aliases are `invalid_id`
//!   when absent. `op.box_act` / `op.angle_act` take `[A, v]`.
//! - a named instance `I == INSTANCE M ...` is a `DefNode` whose `inst_id` is set.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const value = @import("value.zig");
const stdlib = @import("stdlib.zig");
const community = @import("community.zig");
const general_ir = @import("general_ir.zig");
const parser = @import("parser.zig");
const cfg_parser = @import("cfg_parser.zig");

pub const ValueId = value.ValueId;
pub const ValuePool = value.ValuePool;
pub const Error = value.Error;
/// `ParseFailed`: SANY's semantic analysis would reject the modules (TLC exit 150).
pub const SetupError = error{ ConfigFailed, EvalFailed, OutOfMemory, ParseFailed };

const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const InstId = ast.InstId;
const ModuleId = ast.ModuleId;
const RangeSlice = ast.RangeSlice;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;

pub const frames_max: u32 = 1 << 20;
pub const at_name: StrId = invalid - 1;
const hops_max: u32 = 128;
const binder_width: u32 = 5;
const level_rounds_max: u32 = 64;
const setup_scopes_max: u32 = 1 << 16;
const enabled_state_base: u32 = invalid - (1 << 20);
/// Scratch values one ASSUME may allocate in the bytecode VM (`assumption_holds_vm`):
/// tens of bytes each, so a few hundred MiB at most before the interpreter takes over.
const assume_vm_scratch_max: u32 = 1 << 22;

comptime {
    assert(at_name != invalid);
    assert(frames_max < invalid);
    assert(binder_width == 5);
    assert(enabled_state_base > 0 and enabled_state_base < invalid - 8);
}

// ==================================================================== model types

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
};

const SymTable = std.AutoHashMapUnmanaged(StrId, Sym);

const Override = struct {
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

const OpTableEntry = struct {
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

const CellKind = enum(u8) {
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

const open_name: StrId = invalid - 4;
const param_name: StrId = invalid - 3;

/// One binding of an environment. An environment is the index of its innermost cell; every chain
/// ends in a `root` cell that names the scope (module or instance) the expression belongs to.
const Cell = struct {
    kind: CellKind,
    name: StrId,
    next: u32,
    scope: u32,
    a: u32 = 0,
    b: u32 = 0,
    cache: ValueId = none,
    epoch: u32 = 0,
};

const Scope = struct {
    module: ModuleId,
    inst: InstId,
    /// environment the substitutions of the instance are evaluated in
    subst_env: u32,
    root: u32,
    /// the scope this one shares its instance with: itself, or (for the definitions of a module
    /// with LOCAL definitions that the module of `base` EXTENDS) the extending scope
    base: u32,
};

const LazyFn = struct {
    node: NodeId,
    env: u32,
    /// Closed-over state slot when captured under a prime (`F'`), or `invalid` for `s0`.
    cur: u32 = invalid,
    /// Snapshot of closed-over state values in `lazy_state_vals`, or `invalid` if none.
    snap_off: u32 = invalid,
    snap_len: u16 = 0,
};

const MemoKey = struct { handle: u32, fp: u64 };
const MemoVal = struct { arg: ValueId, result: ValueId };

const OpMemoKey = struct {
    def: DefId,
    denv: u32,
    lazy: u8,
    argc: u8,
    hash: u64,
};

const OpMemoVal = struct {
    args: [4]ValueId,
    result: ValueId,
};

const MemoStat = struct {
    probes: u32 = 0,
    hits: u32 = 0,
    disabled: bool = false,
};

const EvalMark = struct {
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

const NodeCacheKind = enum(u8) { empty, value, variable, user_def, builtin, expr, lambda };

const NodeCache = struct {
    kind: NodeCacheKind = .empty,
    scope: u32 = invalid,
    a: u32 = 0,
    b: u32 = 0,
    alias_head: StrId = invalid,
};

const Op = enum(u8) {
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

const Frame = struct {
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
    _pad: u64 = 0,

    comptime {
        assert(@sizeOf(Frame) == 64);
    }
};

pub const Mode = enum(u8) { init, next, enabled, cdot_lhs };

const Pending = enum(u8) {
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

const GoalKind = enum(u8) { expr, unchanged, not_unchanged, cdot_restore };

const Goal = struct {
    kind: GoalKind,
    node: NodeId,
    env: u32,
    next: u32,
};

const CpKind = enum(u8) { disj, elems, exists, alt_goal, cdot_rhs };

const Cp = struct {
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
    aux_base: u32 = 0,
    binders: u32 = 0,
    alt_kind: GoalKind = .expr,
    has_eval_mark: bool = false,
};

const EnabledBind = struct {
    name: StrId,
    val: ValueId,
};

const Driver = struct {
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

// ==================================================================== ModelEnv

const op_memo_size: usize = 16384;
const op_memo_mask: usize = op_memo_size - 1;
const OpMemoSlot = struct {
    key_fp: value.Fp128 = value.Fp128.zero,
    def_id: DefId = invalid,
    denv: u32 = invalid,
    res: ValueId = none,
};
const OpMemoPending = struct {
    key_fp: value.Fp128,
    def_id: DefId,
    denv: u32,
    slot: u16,
    scratch_before: u32,
};

pub const ModelEnv = struct {
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
    store: *const AstStore,
    cfg: *const ast.CfgSpec,
    root_module: ModuleId,
    pool: ValuePool,
    ctx: stdlib.Ctx,

    mod_by_name: std.AutoHashMapUnmanaged(StrId, ModuleId) = .empty,
    mod_syms: std.ArrayList(SymTable) = .empty,
    mod_ready: std.ArrayList(bool) = .empty,
    mod_reachable: std.ArrayList(bool) = .empty,
    mod_std_mask: std.ArrayList(u32) = .empty,
    mod_shadowed_ops: std.ArrayList(u64) = .empty,
    any_shadowed_ops: u64 = 0,
    def_module: std.ArrayList(ModuleId) = .empty,
    builtin_names: std.AutoHashMapUnmanaged(StrId, u32) = .empty,
    std_used: std.ArrayList(StrId) = .empty,
    def_level: std.ArrayList(u8) = .empty,
    def_impure: std.ArrayList(bool) = .empty,
    def_strict_mask: std.ArrayList(u16) = .empty,
    op_memo: []OpMemoSlot = &.{},
    op_memo_pending: std.ArrayList(OpMemoPending) = .empty,
    op_memo_promotes: u32 = 0,
    op_memo_probes: u32 = 0,
    def_cache: std.AutoHashMapUnmanaged(u64, ValueId) = .empty,
    tlc_cache: std.AutoHashMapUnmanaged(u64, ValueId) = .empty,
    def_over: std.AutoHashMapUnmanaged(DefId, Override) = .empty,
    const_vals: std.AutoHashMapUnmanaged(StrId, Override) = .empty,
    const_op_entries: std.ArrayList(OpTableEntry) = .empty,
    const_op_vals: std.ArrayList(ValueId) = .empty,
    /// `.cfg` overrides of builtin operators (`Nat <- MCNat`), by builtin table index
    builtin_over: std.AutoHashMapUnmanaged(u32, Override) = .empty,
    /// module that declares each instance at the top level (invalid for LET instances)
    inst_module: std.ArrayList(ModuleId) = .empty,
    /// whether a module has LOCAL definitions or instances
    mod_local: std.ArrayList(bool) = .empty,
    /// instance and extension scopes of persistent environments (see `scope_key`)
    scope_cache: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    /// the same for scratch environments (cleared by `reset_scratch`)
    scope_tmp: value.EpochMap(u64, u32) = .empty,

    vars: std.ArrayList(StrId) = .empty,
    var_index: std.AutoHashMapUnmanaged(StrId, u32) = .empty,
    init_preds: std.ArrayList(Pred) = .empty,
    actions: std.ArrayList(Action) = .empty,
    invariants: std.ArrayList(Pred) = .empty,
    constraints: std.ArrayList(Pred) = .empty,
    action_constraints: std.ArrayList(Pred) = .empty,
    implied_inits: std.ArrayList(Pred) = .empty,
    implied_actions: std.ArrayList(Pred) = .empty,
    live_props: std.ArrayList(Pred) = .empty,
    fairness: std.ArrayList(Pred) = .empty,
    postconditions: std.ArrayList(Pred) = .empty,
    possible: std.ArrayList(Pred) = .empty,
    possible_is_action: std.ArrayList(bool) = .empty,
    view: ?Pred = null,
    alias: ?Pred = null,
    symmetry: ?Pred = null,
    rl_reward: ?Pred = null,
    check_deadlock: bool = true,
    has_next: bool = false,
    except_miss: bool = false,
    texts: std.ArrayList(u8) = .empty,

    cells: std.ArrayList(Cell) = .empty,
    scopes: std.ArrayList(Scope) = .empty,
    lazy_fns: std.ArrayList(LazyFn) = .empty,
    lazy_state_vals: std.ArrayList(ValueId) = .empty,
    lazy_index: value.EpochMap(u64, u32) = .empty,
    memo: value.EpochMap(MemoKey, MemoVal) = .empty,
    perm_op_memo: std.AutoHashMapUnmanaged(OpMemoKey, OpMemoVal) = .empty,
    scratch_op_memo: value.EpochMap(OpMemoKey, OpMemoVal) = .empty,
    eval_marks: std.ArrayList(EvalMark) = .empty,
    init_row_scr_floor: u32 = 0,
    op_memo_stats: std.ArrayList(MemoStat) = .empty,
    frames: std.ArrayList(Frame) = .empty,
    vstack: std.ArrayList(ValueId) = .empty,
    aux: std.ArrayList(u32) = .empty,
    drivers: std.ArrayList(Driver) = .empty,
    goals: std.ArrayList(Goal) = .empty,
    cps: std.ArrayList(Cp) = .empty,
    trail: std.ArrayList(u32) = .empty,
    enabled_binds: std.ArrayList(EnabledBind) = .empty,
    state_mem: std.ArrayList(ValueId) = .empty,
    hos: std.ArrayList(stdlib.HoState) = .empty,
    cursors: std.ArrayList(value.ProductCursor) = .empty,
    cdot_bufs: std.ArrayList(std.ArrayList(ValueId)) = .empty,
    cdot_extra_generated: u32 = 0,
    scratch_list: std.ArrayList(u32) = .empty,
    /// Per-AST-node frozen-scope resolution cache (allocated at `freeze`).
    node_cache: std.ArrayList(NodeCache) = .empty,
    /// Immutable resolved slot-bytecode IR and static read/write masks (built at `freeze`).
    compiled: general_ir.CompiledModel = .empty,
    /// Structured counterexample rows/actions captured when `-dumpTrace` is active.
    ce_capture: bool = false,
    ce_rows: std.ArrayList(ValueId) = .empty,
    ce_acts: std.ArrayList(i32) = .empty,
    /// Optional `-loadTrace` state rows (flattened `loaded_trace_len * var_count()`).
    loaded_trace_rows: std.ArrayList(ValueId) = .empty,
    loaded_trace_len: u32 = 0,

    cells_frozen: u32 = 0,
    scopes_frozen: u32 = 0,
    lazy_frozen: u32 = 0,
    lazy_vals_frozen: u32 = 0,
    consts_ready: bool = false,
    frozen: bool = false,
    epoch: u32 = 1,
    reads_cur: u64 = 0,
    has_cur_state: bool = false,
    reads_nxt: u64 = 0,
    impure_calls: u64 = 0,
    cur: u32 = invalid,
    nxt: u32 = invalid,
    init_mode: bool = false,
    prime_depth: u32 = 0,
    yielded: bool = false,
    root_scope: u32 = invalid,
    /// node of the frame that raised the last evaluation error
    err_node: NodeId = invalid,
    err_nested: bool = false,
    /// True for thread-local worker clones sharing immutable metadata and permanent arena.
    is_worker: bool = false,
    /// Optional cumulative step budget for speculative compilation (null = unlimited).
    step_budget: ?u64 = null,
    /// When true (`--symbolic`), `split_exists` leaves large existential sets unsplit for SMT.
    symbolic_setup: bool = false,
    /// True once all ASSUME declarations passed, avoiding duplicate checks on tier fallback.
    assumptions_checked: bool = false,
    /// Try ASSUMEs in the bytecode VM before the interpreter (`assumption_holds_vm`). Tests
    /// that pin the interpreter's own ASSUME behavior turn it off.
    assume_vm: bool = true,
    /// Synthetic module alias used by `--auto-symmetry` to resolve `Permutations` cleanly.
    auto_sym_alias: StrId = invalid,
    /// Original unsplit next-state relation root (preserved for static analyses like auto-sym).
    next_root: ?Pred = null,

    pub fn init_in_place(
        target: *ModelEnv,
        gpa: std.mem.Allocator,
        strings: *intern.StringPool,
        store: *const AstStore,
        root_module: ModuleId,
        cfg: *const ast.CfgSpec,
    ) SetupError!void {
        assert(root_module < store.modules.items.len);
        assert(!strings.read_only);
        return init_in_place_diag(target, gpa, strings, store, root_module, cfg, null);
    }

    /// `init_in_place`, and when setup fails, TLC's error text is appended to `err_out` (the
    /// evaluator and its own copy are freed).
    pub fn init_in_place_diag(
        target: *ModelEnv,
        gpa: std.mem.Allocator,
        strings: *intern.StringPool,
        store: *const AstStore,
        root_module: ModuleId,
        cfg: *const ast.CfgSpec,
        err_out: ?*std.ArrayList(u8),
    ) SetupError!void {
        assert(root_module < store.modules.items.len);
        assert(store.nodes.items.len == store.locs.items.len);
        return init_in_place_io(target, gpa, strings, store, root_module, cfg, err_out, null);
    }

    /// As `init_in_place_diag`, with file/process access for the IO operators (IOUtils, CSV,
    /// Json, SVG), which constant definitions and assumptions may already call during setup.
    pub fn init_in_place_io(
        target: *ModelEnv,
        gpa: std.mem.Allocator,
        strings: *intern.StringPool,
        store: *const AstStore,
        root_module: ModuleId,
        cfg: *const ast.CfgSpec,
        err_out: ?*std.ArrayList(u8),
        io: ?std.Io,
    ) SetupError!void {
        assert(root_module < store.modules.items.len);
        assert(store.nodes.items.len == store.locs.items.len);
        return init_in_place_seeded(
            target,
            gpa,
            strings,
            store,
            root_module,
            cfg,
            err_out,
            io,
            null,
        );
    }

    /// As `init_in_place_io`, also initializing `ctx.rng` before `setup()` so constant-level
    /// expressions evaluated during action splitting (e.g. `RandomElement`) observe `-seed`.
    pub fn init_in_place_symbolic(
        target: *ModelEnv,
        gpa: std.mem.Allocator,
        strings: *intern.StringPool,
        store: *const AstStore,
        root_module: ModuleId,
        cfg: *const ast.CfgSpec,
        err_out: ?*std.ArrayList(u8),
        io: ?std.Io,
        rng_init: ?u64,
    ) SetupError!void {
        assert(root_module < store.modules.items.len);
        assert(store.nodes.items.len == store.locs.items.len);
        return init_in_place_full(
            target,
            gpa,
            strings,
            store,
            root_module,
            cfg,
            err_out,
            io,
            rng_init,
            true,
        );
    }

    pub fn init_in_place_seeded(
        target: *ModelEnv,
        gpa: std.mem.Allocator,
        strings: *intern.StringPool,
        store: *const AstStore,
        root_module: ModuleId,
        cfg: *const ast.CfgSpec,
        err_out: ?*std.ArrayList(u8),
        io: ?std.Io,
        rng_init: ?u64,
    ) SetupError!void {
        assert(root_module < store.modules.items.len);
        assert(store.nodes.items.len == store.locs.items.len);
        return init_in_place_full(
            target,
            gpa,
            strings,
            store,
            root_module,
            cfg,
            err_out,
            io,
            rng_init,
            false,
        );
    }

    fn init_in_place_full(
        target: *ModelEnv,
        gpa: std.mem.Allocator,
        strings: *intern.StringPool,
        store: *const AstStore,
        root_module: ModuleId,
        cfg: *const ast.CfgSpec,
        err_out: ?*std.ArrayList(u8),
        io: ?std.Io,
        rng_init: ?u64,
        symbolic_setup: bool,
    ) SetupError!void {
        assert(root_module < store.modules.items.len);
        assert(store.nodes.items.len == store.locs.items.len);
        target.* = blank(gpa, strings, store, root_module, cfg);
        target.symbolic_setup = symbolic_setup;
        try target.pool.init_in_place(gpa, strings);
        target.ctx = stdlib.Ctx.init(gpa, &target.pool);
        target.ctx.io = io;
        if (rng_init) |r| {
            assert(r != 0);
            target.ctx.rng = r;
        }
        target.setup() catch |err| {
            defer target.deinit();
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (err_out) |out| try out.appendSlice(gpa, target.pool.error_text());
            return err;
        };
        assert(target.frozen);
    }

    fn blank(
        gpa: std.mem.Allocator,
        strings: *intern.StringPool,
        store: *const AstStore,
        root_module: ModuleId,
        cfg: *const ast.CfgSpec,
    ) ModelEnv {
        assert(root_module < store.modules.items.len);
        assert(store.nodes.items.len == store.locs.items.len);
        return .{
            .gpa = gpa,
            .strings = strings,
            .store = store,
            .cfg = cfg,
            .root_module = root_module,
            .pool = undefined,
            .ctx = undefined,
        };
    }

    pub fn deinit(self: *ModelEnv) void {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(self.scopes.items.len >= self.scopes_frozen);
        const gpa = self.gpa;
        for (self.mod_syms.items) |*t| t.deinit(gpa);
        self.mod_syms.deinit(gpa);
        for (self.hos.items) |*h| h.deinit(gpa);
        for (self.cursors.items) |*c| c.deinit(gpa);
        self.cursors.deinit(gpa);
        for (self.cdot_bufs.items) |*cb| cb.deinit(gpa);
        self.cdot_bufs.deinit(gpa);
        inline for (.{
            &self.mod_ready,          &self.mod_reachable,    &self.mod_std_mask,
            &self.mod_shadowed_ops,   &self.def_module,       &self.std_used,
            &self.def_level,          &self.def_impure,       &self.def_strict_mask,
            &self.op_memo_pending,    &self.const_op_entries, &self.const_op_vals,
            &self.vars,               &self.init_preds,       &self.actions,
            &self.invariants,         &self.constraints,      &self.action_constraints,
            &self.implied_inits,      &self.implied_actions,  &self.live_props,
            &self.fairness,           &self.postconditions,   &self.possible,
            &self.possible_is_action, &self.texts,            &self.cells,
            &self.scopes,             &self.lazy_fns,         &self.lazy_state_vals,
            &self.frames,             &self.vstack,           &self.aux,
            &self.drivers,            &self.goals,            &self.cps,
            &self.trail,              &self.state_mem,        &self.hos,
            &self.scratch_list,       &self.inst_module,      &self.mod_local,
            &self.enabled_binds,      &self.node_cache,       &self.eval_marks,
            &self.op_memo_stats,
        }) |list| list.deinit(gpa);
        inline for (.{
            &self.mod_by_name,  &self.builtin_names,   &self.def_cache,   &self.tlc_cache,
            &self.def_over,     &self.const_vals,      &self.scope_cache, &self.scope_tmp,
            &self.var_index,    &self.lazy_index,      &self.memo,        &self.builtin_over,
            &self.perm_op_memo, &self.scratch_op_memo,
        }) |map| map.deinit(gpa);
        self.ce_rows.deinit(gpa);
        self.ce_acts.deinit(gpa);
        self.loaded_trace_rows.deinit(gpa);
        if (self.op_memo.len > 0) gpa.free(self.op_memo);
        self.compiled.deinit(gpa);
        self.ctx.deinit();
        self.pool.deinit();
    }

    /// Initializes a thread-local worker `ModelEnv` sharing `master`'s immutable tables and
    /// permanent `ValueArena` read-only, with private scratch arena, caches, and VM stacks.
    pub fn init_worker(
        target: *ModelEnv,
        gpa: std.mem.Allocator,
        master: *const ModelEnv,
    ) error{OutOfMemory}!void {
        assert(master.frozen);
        assert(!master.is_worker);
        target.* = master.*;
        target.gpa = gpa;
        target.is_worker = true;
        target.scope_tmp = .empty;
        target.cells = .empty;
        target.scopes = .empty;
        target.lazy_fns = .empty;
        target.lazy_state_vals = .empty;
        target.lazy_index = .empty;
        target.memo = .empty;
        target.perm_op_memo = .empty;
        target.scratch_op_memo = .empty;
        target.eval_marks = .empty;
        target.op_memo_stats = .empty;
        target.frames = .empty;
        target.vstack = .empty;
        target.aux = .empty;
        target.drivers = .empty;
        target.goals = .empty;
        target.cps = .empty;
        target.trail = .empty;
        target.enabled_binds = .empty;
        target.state_mem = .empty;
        target.hos = .empty;
        target.cursors = .empty;
        target.cdot_bufs = .empty;
        target.cdot_extra_generated = 0;
        target.scratch_list = .empty;
        target.node_cache = .empty;
        target.def_strict_mask = .empty;
        target.op_memo = &.{};
        target.op_memo_pending = .empty;
        target.op_memo_promotes = 0;
        target.op_memo_probes = 0;
        try target.pool.init_worker(gpa, &master.pool);
        errdefer target.pool.deinit_worker();
        target.ctx = stdlib.Ctx.init(gpa, &target.pool);
        target.ctx.config = master.ctx.config;
        target.ctx.rng = master.ctx.rng;
        target.ctx.stats = master.ctx.stats;
        errdefer target.ctx.deinit();
        errdefer target.free_worker_lists();
        try target.cells.appendSlice(gpa, master.cells.items[0..master.cells_frozen]);
        try target.scopes.appendSlice(gpa, master.scopes.items[0..master.scopes_frozen]);
        try target.lazy_fns.appendSlice(gpa, master.lazy_fns.items[0..master.lazy_frozen]);
        try target.lazy_state_vals.appendSlice(
            gpa,
            master.lazy_state_vals.items[0..master.lazy_vals_frozen],
        );
        try target.node_cache.appendSlice(gpa, master.node_cache.items);
        try target.state_mem.resize(gpa, 2 * @as(usize, master.var_count()));
        @memset(target.state_mem.items, none);
        target.cur = 0;
        target.nxt = invalid;
    }

    fn free_worker_lists(self: *ModelEnv) void {
        assert(self.is_worker);
        const gpa = self.gpa;
        for (self.hos.items) |*h| h.deinit(gpa);
        for (self.cursors.items) |*c| c.deinit(gpa);
        self.cursors.deinit(gpa);
        for (self.cdot_bufs.items) |*cb| cb.deinit(gpa);
        self.cdot_bufs.deinit(gpa);
        inline for (.{
            &self.cells,      &self.scopes,        &self.lazy_fns,      &self.lazy_state_vals,
            &self.frames,     &self.vstack,        &self.aux,           &self.drivers,
            &self.goals,      &self.cps,           &self.trail,         &self.state_mem,
            &self.hos,        &self.scratch_list,  &self.enabled_binds, &self.node_cache,
            &self.eval_marks, &self.op_memo_stats,
        }) |list| list.deinit(gpa);
        inline for (.{
            &self.scope_tmp, &self.lazy_index, &self.memo, &self.scratch_op_memo,
        }) |map| map.deinit(gpa);
    }

    pub fn deinit_worker(self: *ModelEnv) void {
        assert(self.is_worker);
        assert(self.frozen);
        self.free_worker_lists();
        self.ctx.deinit();
        self.pool.deinit_worker();
    }

    /// Synchronizes a worker clone with `master`'s frozen tables and current frontier arena.
    pub fn sync_worker(
        self: *ModelEnv,
        master: *const ModelEnv,
        curr: ?*const value.Arena,
    ) error{OutOfMemory}!void {
        assert(self.is_worker);
        assert(master.frozen and !master.is_worker);
        self.def_cache = master.def_cache;
        self.scope_cache = master.scope_cache;
        self.compiled = master.compiled;
        self.ctx.stats = master.ctx.stats;
        if (master.cells_frozen > self.cells_frozen) {
            self.cells.clearRetainingCapacity();
            try self.cells.appendSlice(self.gpa, master.cells.items[0..master.cells_frozen]);
            self.cells_frozen = master.cells_frozen;
        }
        if (master.scopes_frozen > self.scopes_frozen) {
            self.scopes.clearRetainingCapacity();
            try self.scopes.appendSlice(self.gpa, master.scopes.items[0..master.scopes_frozen]);
            self.scopes_frozen = master.scopes_frozen;
        }
        if (master.lazy_frozen > self.lazy_frozen) {
            self.lazy_fns.clearRetainingCapacity();
            try self.lazy_fns.appendSlice(
                self.gpa,
                master.lazy_fns.items[0..master.lazy_frozen],
            );
            self.lazy_frozen = master.lazy_frozen;
        }
        if (master.lazy_vals_frozen > self.lazy_vals_frozen) {
            self.lazy_state_vals.clearRetainingCapacity();
            try self.lazy_state_vals.appendSlice(
                self.gpa,
                master.lazy_state_vals.items[0..master.lazy_vals_frozen],
            );
            self.lazy_vals_frozen = master.lazy_vals_frozen;
        }
        try self.pool.sync_worker(&master.pool, curr);
    }

    // ================================================================ small helpers

    pub fn error_text(self: *const ModelEnv) []const u8 {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(self.pool.err_msg.items.len <= std.math.maxInt(u32));
        return self.pool.error_text();
    }

    pub fn ce_clear(self: *ModelEnv) void {
        assert(self.ce_acts.items.len <= std.math.maxInt(u32));
        assert(self.vars.items.len <= std.math.maxInt(u32));
        self.ce_rows.clearRetainingCapacity();
        self.ce_acts.clearRetainingCapacity();
    }

    pub fn ce_push(self: *ModelEnv, act: i32, row: []const ValueId) error{OutOfMemory}!void {
        assert(row.len == self.var_count());
        assert(self.frozen);
        if (!self.ce_capture) return;
        try self.ce_acts.append(self.gpa, act);
        try self.ce_rows.ensureUnusedCapacity(self.gpa, row.len);
        for (row) |v| {
            const pv = self.pool.promote(v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => v,
            };
            self.ce_rows.appendAssumeCapacity(pv);
        }
    }

    pub fn loaded_trace_matches(
        self: *ModelEnv,
        level: u32,
        row: []const ValueId,
    ) value.Error!bool {
        assert(level >= 1);
        assert(row.len == self.var_count());
        if (self.loaded_trace_len == 0) return true;
        if (level > self.loaded_trace_len) return false;
        const n = self.var_count();
        const off = @as(usize, level - 1) * n;
        const expected = self.loaded_trace_rows.items[off .. off + n];
        for (row, expected) |actual, exp| {
            if (!try self.pool.value_eq(actual, exp)) return false;
        }
        return true;
    }

    pub fn var_count(self: *const ModelEnv) u32 {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(self.vars.items.len <= std.math.maxInt(u16));
        return @intCast(self.vars.items.len);
    }

    pub fn name_text(self: *const ModelEnv, s: StrId) []const u8 {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(s != invalid);
        if (s == at_name) return "@";
        return self.strings.get(s);
    }

    pub fn action_params(self: *const ModelEnv, a: Action) []const u8 {
        assert(a.params_start + a.params_len <= self.texts.items.len);
        assert(a.node != invalid);
        return self.texts.items[a.params_start .. a.params_start + a.params_len];
    }

    pub fn node(self: *const ModelEnv, id: NodeId) ast.Expr {
        assert(id != invalid);
        assert(id < self.store.nodes.items.len);
        return self.store.node(id);
    }

    pub fn node_ids(self: *const ModelEnv, r: RangeSlice) []const NodeId {
        assert(@as(u64, r.start) + r.len <= std.math.maxInt(u32));
        assert(r.start <= self.store.node_ids.items.len);
        return AstStore.get_slice(NodeId, &self.store.node_ids, r);
    }

    pub fn str_ids(self: *const ModelEnv, r: RangeSlice) []const StrId {
        assert(@as(u64, r.start) + r.len <= std.math.maxInt(u32));
        assert(r.start <= self.store.str_ids.items.len);
        return AstStore.get_slice(StrId, &self.store.str_ids, r);
    }

    pub fn def_of(self: *const ModelEnv, d: DefId) ast.DefNode {
        assert(d != invalid);
        assert(d < self.store.defs.items.len);
        return self.store.defs.items[d];
    }

    pub fn def_params(self: *const ModelEnv, d: DefId) []const ast.Param {
        assert(d < self.store.defs.items.len);
        const def = self.def_of(d);
        assert(def.params.start <= self.store.params.items.len);
        return AstStore.get_slice(ast.Param, &self.store.params, def.params);
    }

    pub fn bound_at(self: *const ModelEnv, idx: u32) ast.Bound {
        assert(idx < self.store.bounds.items.len);
        assert(idx != invalid);
        return self.store.bounds.items[idx];
    }

    fn fail(self: *ModelEnv, comptime fmt: []const u8, args: anytype) Error {
        assert(fmt.len > 0);
        assert(self.pool.consistent());
        return self.pool.fail(fmt, args);
    }

    fn config_fail(self: *ModelEnv, comptime fmt: []const u8, args: anytype) SetupError {
        assert(fmt.len <= std.math.maxInt(u32));
        assert(fmt.len > 0);
        const e = self.pool.fail(fmt, args);
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return error.ConfigFailed;
    }

    fn undefined_ident(self: *ModelEnv, name: StrId) Error {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(name != invalid);
        return self.fail(
            "In evaluation, the identifier {s} is either undefined or not an operator.",
            .{self.name_text(name)},
        );
    }

    fn not_bool(self: *ModelEnv, what: []const u8, v: ValueId) Error {
        assert(what.len <= std.math.maxInt(u32));
        assert(v != none);
        self.pool.msg_reset();
        try self.pool.msg_print(
            "A non-boolean expression ({s}) was evaluated where a boolean was expected:\n",
            .{what},
        );
        try self.pool.msg_val(v);
        return error.EvalFailed;
    }

    fn want_bool(self: *ModelEnv, v: ValueId, what: []const u8) Error!bool {
        assert(what.len <= std.math.maxInt(u32));
        assert(v != none);
        if (self.pool.tag(v) != .bool_v) return self.not_bool(what, v);
        return self.pool.bool_of(v);
    }

    pub fn mod_name(self: *const ModelEnv, m: ModuleId) []const u8 {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(m < self.store.modules.items.len);
        const n = self.store.modules.items[m].name;
        return if (n == invalid) "?" else self.strings.get(n);
    }

    // ================================================================ cells and scopes

    fn new_cell(self: *ModelEnv, c: Cell) Error!u32 {
        assert(c.scope < self.scopes.items.len);
        if (self.cells.items.len >= invalid - 8) return self.fail(
            "Too many environment bindings.",
            .{},
        );
        const id: u32 = @intCast(self.cells.items.len);
        try self.cells.append(self.gpa, c);
        assert(self.cells.items[id].name == c.name);
        return id;
    }

    fn bind(self: *ModelEnv, env: u32, kind: CellKind, name: StrId, a: u32, b: u32) Error!u32 {
        assert(env < self.cells.items.len);
        assert(name != invalid);
        const scope = self.cells.items[env].scope;
        return self.new_cell(
            .{ .kind = kind, .name = name, .next = env, .scope = scope, .a = a, .b = b },
        );
    }

    fn bind_val(self: *ModelEnv, env: u32, name: StrId, v: ValueId) Error!u32 {
        assert(v != none);
        assert(name != invalid);
        return self.bind(env, .val, name, v, 0);
    }

    fn new_scope(self: *ModelEnv, module: ModuleId, inst: InstId, subst_env: u32) Error!u32 {
        assert(module < self.store.modules.items.len);
        const sid: u32 = @intCast(self.scopes.items.len);
        try self.scopes.append(self.gpa, .{
            .module = module,
            .inst = inst,
            .subst_env = subst_env,
            .root = invalid,
            .base = sid,
        });
        const root = try self.new_cell(
            .{ .kind = .root, .name = invalid - 2, .next = invalid, .scope = sid },
        );
        self.scopes.items[sid].root = root;
        assert(self.cells.items[root].scope == sid);
        return sid;
    }

    pub fn scope_of(self: *const ModelEnv, env: u32) u32 {
        assert(env < self.cells.items.len);
        const s = self.cells.items[env].scope;
        assert(s < self.scopes.items.len);
        return s;
    }

    pub fn root_env(self: *const ModelEnv) u32 {
        assert(self.root_scope != invalid);
        const r = self.scopes.items[self.root_scope].root;
        assert(self.cells.items[r].kind == .root);
        return r;
    }

    /// The innermost cell of `env` that binds `name` (an unnamed LET instance binds every name
    /// its module exports), or null.
    fn lookup_local(self: *const ModelEnv, env: u32, name: StrId) ?u32 {
        assert(env < self.cells.items.len);
        var c = env;
        var guard: u32 = 0;
        while (c != invalid) : (guard += 1) {
            assert(guard <= self.cells.items.len);
            const cell = self.cells.items[c];
            if (cell.kind == .root) return null;
            if (cell.kind == .inst_open) {
                if (self.inst_exports(cell.a, name)) return c;
            } else if (cell.name == name) return c;
            c = cell.next;
        }
        return null;
    }

    /// Whether the module of instance `inst` exports a definition named `name`.
    fn inst_exports(self: *const ModelEnv, inst: InstId, name: StrId) bool {
        assert(inst < self.store.insts.items.len);
        assert(name != invalid);
        const mname = self.store.insts.items[inst].module_name;
        const m = self.mod_by_name.get(mname) orelse return false;
        if (!self.mod_ready.items[m]) return false;
        const s = self.mod_syms.items[m].get(name) orelse return false;
        return !s.local and s.kind != .variable and s.kind != .constant;
    }

    /// The symbol `name` resolves to in `scope`'s module table, if any.
    pub fn scope_sym(self: *const ModelEnv, scope: u32, name: StrId) ?Sym {
        assert(scope < self.scopes.items.len);
        const m = self.scopes.items[scope].module;
        assert(m < self.mod_syms.items.len);
        return self.mod_syms.items[m].get(name);
    }

    /// The plain module-level def `name` in `scope_id`'s module when no `def_over` override
    /// (CONSTANT substitution) replaces it; null if absent, instance-imported, or overridden.
    pub fn lookup_unoverridden_def(self: *const ModelEnv, scope_id: u32, name: StrId) ?DefId {
        const sym = self.scope_sym(scope_id, name) orelse return null;
        if (sym.kind != .def or sym.scope != invalid) return null;
        if (self.def_over.contains(sym.id)) return null;
        assert(sym.id < self.store.defs.items.len);
        assert(self.store.defs.items[sym.id].name == name);
        return sym.id;
    }

    // ================================================================ setup

    fn setup(self: *ModelEnv) SetupError!void {
        assert(!self.frozen);
        try self.setup_modules();
        self.root_scope = try self.new_scope(self.root_module, invalid, invalid);
        try self.setup_builtins();
        try self.build_all_syms();
        try self.setup_inst_scopes();
        try self.setup_levels();
        try self.validate_static_semantics();
        try self.check_int_literals();
        try self.setup_vars();
        try self.state_mem.resize(self.gpa, 2 * @as(usize, self.var_count()));
        @memset(self.state_mem.items, none);
        self.cur = 0;
        try self.setup_constants();
        self.consts_ready = true;
        try self.setup_spec();
        try self.setup_named_preds();
        try self.setup_properties();
        try self.freeze();
        assert(self.frozen);
    }

    /// TLC's SpecProcessor turns every numeral of every module into a value before checking and
    /// fails on one it cannot represent (EC.TLC_INTEGER_TOO_BIG): magnitudes of 2^31 or more as
    /// written, so also `-2147483648` and literals in branches that are never evaluated.
    fn check_int_literals(self: *ModelEnv) SetupError!void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        assert(self.store.nodes.items.len < invalid);
        for (self.store.nodes.items, 0..) |e, k| {
            if (e != .int_lit or @abs(e.int_lit) <= value.tlc_int_max) continue;
            const loc = self.store.locs.items[k];
            if (loc.line_start == 0 or loc.module_name == invalid) {
                return self.fail("TLC can't handle a number this big.", .{});
            }
            return self.fail(
                "TLC can't handle a number this big.\nline {d}, col {d} to line {d}, col {d} " ++
                    "of module {s}",
                .{
                    loc.line_start,                    loc.col_start, loc.line_end, loc.col_end,
                    self.strings.get(loc.module_name),
                },
            );
        }
    }

    fn setup_modules(self: *ModelEnv) SetupError!void {
        const n = self.store.modules.items.len;
        assert(n > 0);
        try self.mod_syms.resize(self.gpa, n);
        for (self.mod_syms.items) |*t| t.* = .empty;
        try self.mod_ready.resize(self.gpa, n);
        @memset(self.mod_ready.items, false);
        try self.mod_reachable.resize(self.gpa, n);
        @memset(self.mod_reachable.items, false);
        try self.mod_std_mask.resize(self.gpa, n);
        @memset(self.mod_std_mask.items, 0);
        try self.mod_shadowed_ops.resize(self.gpa, n);
        @memset(self.mod_shadowed_ops.items, 0);
        for (self.store.modules.items, 0..) |m, k| {
            if (m.name == invalid) continue;
            const gop = try self.mod_by_name.getOrPut(self.gpa, m.name);
            if (!gop.found_existing) gop.value_ptr.* = @intCast(k);
        }
        try self.def_module.resize(self.gpa, self.store.defs.items.len);
        @memset(self.def_module.items, invalid);
        for (self.store.modules.items, 0..) |m, k| {
            for (AstStore.get_slice(DefId, &self.store.def_ids, m.defs)) |d| {
                if (self.def_module.items[d] == invalid) self.def_module.items[d] = @intCast(k);
            }
        }
        try self.setup_owners();
        assert(self.def_module.items.len == self.store.defs.items.len);
    }

    /// The module that declares each top-level instance (named ones may be definitions too), and
    /// which modules have LOCAL members.
    fn setup_owners(self: *ModelEnv) SetupError!void {
        assert(self.def_module.items.len == self.store.defs.items.len);
        try self.inst_module.resize(self.gpa, self.store.insts.items.len);
        @memset(self.inst_module.items, invalid);
        try self.mod_local.resize(self.gpa, self.store.modules.items.len);
        @memset(self.mod_local.items, false);
        const owners = self.inst_module.items;
        for (self.store.modules.items, 0..) |m, k| {
            for (AstStore.get_slice(DefId, &self.store.def_ids, m.defs)) |d| {
                const def = self.def_of(d);
                if (def.is_local) self.mod_local.items[k] = true;
                if (def.inst_id != invalid and owners[def.inst_id] == invalid) {
                    owners[def.inst_id] = @intCast(k);
                }
            }
            for (AstStore.get_slice(InstId, &self.store.inst_ids, m.insts)) |i| {
                if (self.store.insts.items[i].is_local) self.mod_local.items[k] = true;
                if (owners[i] == invalid) owners[i] = @intCast(k);
            }
        }
        assert(self.mod_local.items.len == self.store.modules.items.len);
    }

    fn setup_builtins(self: *ModelEnv) SetupError!void {
        assert(self.builtin_names.count() == 0);
        for (stdlib.table, 0..) |entry, k| {
            const sid = self.strings.lookup(entry.name) orelse continue;
            const gop = try self.builtin_names.getOrPut(self.gpa, sid);
            if (!gop.found_existing) gop.value_ptr.* = @intCast(k);
        }
        assert(self.builtin_names.count() <= stdlib.table.len);
    }

    fn module_by_name(self: *const ModelEnv, name: StrId) ?ModuleId {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(name != invalid);
        return self.mod_by_name.get(name);
    }

    fn shadowable_op_bit(kind: ast.OpKind) ?u6 {
        return switch (kind) {
            .add => 0,
            .sub => 1,
            .mul => 2,
            .div_floor => 3,
            .div_real => 4,
            .mod_op => 5,
            .pow_op => 6,
            .lt => 7,
            .le => 8,
            .gt => 9,
            .ge => 10,
            .dot_dot => 11,
            .neg => 12,
            .cup => 13,
            .cap => 14,
            .set_diff => 15,
            .subseteq => 16,
            .seq_cat => 17,
            .fcn_single => 18,
            .fcn_combine => 19,
            .cdot => 20,
            else => null,
        };
    }

    fn shadowable_op_name(kind: ast.OpKind) []const u8 {
        assert(shadowable_op_bit(kind) != null);
        const name: []const u8 = switch (kind) {
            .add => "+",
            .sub => "-",
            .mul => "*",
            .div_floor => "\\div",
            .div_real => "/",
            .mod_op => "%",
            .pow_op => "^",
            .lt => "<",
            .le => "<=",
            .gt => ">",
            .ge => ">=",
            .dot_dot => "..",
            .neg => "-.",
            .cup => "\\cup",
            .cap => "\\cap",
            .set_diff => "\\",
            .subseteq => "\\subseteq",
            .seq_cat => "\\o",
            .fcn_single => ":>",
            .fcn_combine => "@@",
            .cdot => "\\cdot",
            else => unreachable,
        };
        assert(name.len > 0);
        return name;
    }

    fn shadowable_name_bit(name: []const u8) ?u6 {
        assert(name.len <= std.math.maxInt(u32));
        if (name.len == 0) return null;
        const map = std.StaticStringMap(u6).initComptime(.{
            .{ "+", 0 },      .{ "-", 1 },           .{ "*", 2 },       .{ "\\div", 3 },
            .{ "/", 4 },      .{ "%", 5 },           .{ "^", 6 },       .{ "<", 7 },
            .{ "<=", 8 },     .{ "=<", 8 },          .{ "\\leq", 8 },   .{ ">", 9 },
            .{ ">=", 10 },    .{ "\\geq", 10 },      .{ "..", 11 },     .{ "-.", 12 },
            .{ "\\cup", 13 }, .{ "\\union", 13 },    .{ "\\cap", 14 },  .{ "\\intersect", 14 },
            .{ "\\", 15 },    .{ "\\subseteq", 16 }, .{ "\\o", 17 },    .{ "\\circ", 17 },
            .{ ":>", 18 },    .{ "@@", 19 },         .{ "\\cdot", 20 },
        });
        return map.get(name);
    }

    fn op_required_std_mask(kind: ast.OpKind) u32 {
        return switch (kind) {
            .add, .sub, .mul, .div_floor, .mod_op, .pow_op => stdlib.std_mask_naturals,
            .lt, .le, .gt, .ge, .dot_dot => stdlib.std_mask_naturals,
            .neg => stdlib.std_mask_integers,
            .div_real => stdlib.std_mask_reals,
            .seq_cat => stdlib.std_mask_sequences,
            .fcn_single, .fcn_combine => stdlib.std_mask_tlc,
            else => 0,
        };
    }

    fn note_shadowed(self: *ModelEnv, mid: ModuleId, name: StrId) void {
        assert(mid < self.mod_shadowed_ops.items.len);
        assert(name != invalid);
        if (shadowable_name_bit(self.strings.get(name))) |bit| {
            const m: u64 = @as(u64, 1) << bit;
            self.mod_shadowed_ops.items[mid] |= m;
            self.any_shadowed_ops |= m;
        }
    }

    fn mark_reachable_modules(self: *ModelEnv) SetupError!u32 {
        assert(self.root_module < self.store.modules.items.len);
        var queue: std.ArrayList(ModuleId) = .empty;
        defer queue.deinit(self.gpa);
        self.mod_reachable.items[self.root_module] = true;
        try queue.append(self.gpa, self.root_module);
        for (self.cfg.constants.items) |c| {
            if (c.module_name == invalid) continue;
            if (self.module_by_name(c.module_name)) |cm| {
                if (!self.mod_reachable.items[cm]) {
                    self.mod_reachable.items[cm] = true;
                    try queue.append(self.gpa, cm);
                }
            }
        }
        var qi: usize = 0;
        while (qi < queue.items.len) : (qi += 1) {
            try self.enqueue_mod_deps(queue.items[qi], &queue);
        }
        assert(queue.items.len >= 1);
        return @intCast(queue.items.len);
    }

    fn enqueue_mod_deps(
        self: *ModelEnv,
        m: ModuleId,
        queue: *std.ArrayList(ModuleId),
    ) SetupError!void {
        assert(m < self.store.modules.items.len);
        const mod = self.store.modules.items[m];
        for (self.str_ids(mod.extends)) |ext| try self.enqueue_mod_name(ext, queue);
        for (AstStore.get_slice(ModuleId, &self.store.module_ids, mod.submodules)) |sub| {
            if (!self.mod_reachable.items[sub]) {
                self.mod_reachable.items[sub] = true;
                try queue.append(self.gpa, sub);
            }
        }
        for (AstStore.get_slice(InstId, &self.store.inst_ids, mod.insts)) |i| {
            try self.enqueue_mod_name(self.store.insts.items[i].module_name, queue);
        }
        var walk: std.ArrayList(NodeId) = .empty;
        defer walk.deinit(self.gpa);
        for (AstStore.get_slice(DefId, &self.store.def_ids, mod.defs)) |d| {
            const def = self.def_of(d);
            if (def.inst_id != invalid) {
                try self.enqueue_mod_name(self.store.insts.items[def.inst_id].module_name, queue);
            }
            if (def.body != invalid) try walk.append(self.gpa, def.body);
        }
        for (AstStore.get_slice(ast.AssumeDecl, &self.store.assumes, mod.assumes)) |a| {
            if (a.body != invalid) try walk.append(self.gpa, a.body);
        }
        try self.scan_let_insts(m, &walk, queue);
        assert(queue.items.len <= self.store.modules.items.len);
    }

    fn scan_let_insts(
        self: *ModelEnv,
        m: ModuleId,
        walk: *std.ArrayList(NodeId),
        queue: *std.ArrayList(ModuleId),
    ) SetupError!void {
        assert(m < self.store.modules.items.len);
        var visits: u64 = 0;
        while (walk.pop()) |nid| : (visits += 1) {
            assert(visits <= 1 << 30);
            switch (self.node(nid)) {
                .let_in => |l| {
                    for (AstStore.get_slice(DefId, &self.store.def_ids, l.defs)) |ld| {
                        const def = self.def_of(ld);
                        self.note_shadowed(m, def.name);
                        for (self.def_params(ld)) |prm| self.note_shadowed(m, prm.name);
                        if (def.inst_id != invalid) {
                            const mn = self.store.insts.items[def.inst_id].module_name;
                            try self.enqueue_mod_name(mn, queue);
                        }
                    }
                    for (AstStore.get_slice(InstId, &self.store.inst_ids, l.insts)) |li| {
                        try self.enqueue_mod_name(self.store.insts.items[li].module_name, queue);
                    }
                },
                else => {},
            }
            try self.node_children(nid, walk);
        }
    }

    fn enqueue_mod_name(
        self: *ModelEnv,
        name: StrId,
        queue: *std.ArrayList(ModuleId),
    ) SetupError!void {
        assert(name != invalid);
        const m = self.module_by_name(name) orelse return;
        assert(m < self.mod_reachable.items.len);
        if (!self.mod_reachable.items[m]) {
            self.mod_reachable.items[m] = true;
            try queue.append(self.gpa, m);
        }
    }

    /// Every reachable module's symbol table, each one after its parent module and the modules it
    /// instances without a name (whose definitions it imports).
    fn build_all_syms(self: *ModelEnv) SetupError!void {
        const n: u32 = @intCast(self.store.modules.items.len);
        assert(n > 0);
        var left = try self.mark_reachable_modules();
        var round: u32 = 0;
        while (left > 0) : (round += 1) {
            assert(round < n);
            var progress = false;
            var stuck: ModuleId = invalid;
            var m: u32 = 0;
            while (m < n) : (m += 1) {
                if (!self.mod_reachable.items[m] or self.mod_ready.items[m]) continue;
                if (!try self.imports_ready(m)) {
                    stuck = m;
                    continue;
                }
                try self.build_syms(m);
                progress = true;
                left -= 1;
            }
            if (!progress) return self.config_fail(
                "Circular dependency among the modules that module {s} instances.",
                .{self.mod_name(stuck)},
            );
        }
        assert(self.mod_ready.items[self.root_module]);
    }

    /// `mid` and the user modules it extends (transitively) in `work`, `mid` first; the standard
    /// modules among the extended ones in `stds`. Local user modules shadow stdlib names.
    fn ext_closure(
        self: *ModelEnv,
        mid: ModuleId,
        work: *std.ArrayList(ModuleId),
        stds: *std.ArrayList(StrId),
    ) SetupError!void {
        assert(work.items.len == 0);
        assert(mid < self.store.modules.items.len);
        try work.append(self.gpa, mid);
        var k: usize = 0;
        while (k < work.items.len) : (k += 1) {
            for (self.str_ids(self.store.modules.items[work.items[k]].extends)) |ext| {
                const text = self.strings.get(ext);
                if (self.module_by_name(ext)) |em| {
                    if (std.mem.indexOfScalar(ModuleId, work.items, em) == null) {
                        try work.append(self.gpa, em);
                    }
                    continue;
                }
                if (stdlib.is_std_module(text)) {
                    if (mid == self.root_module) try self.note_std(ext);
                    if (std.mem.indexOfScalar(StrId, stds.items, ext) == null) {
                        try stds.append(self.gpa, ext);
                    }
                    continue;
                }
                if (stdlib.is_community_module(text)) continue;
                return self.config_fail("Cannot find source file for module {s}.", .{text});
            }
        }
        assert(work.items[0] == mid);
    }

    /// The module an instance instantiates; null for a standard module (its operators are
    /// builtins).
    fn inst_target(self: *ModelEnv, inst: InstId) SetupError!?ModuleId {
        assert(inst < self.store.insts.items.len);
        const name = self.store.insts.items[inst].module_name;
        assert(name != invalid);
        if (self.module_by_name(name)) |m| return m;
        const text = self.strings.get(name);
        if (stdlib.is_std_module(text) or stdlib.is_community_module(text)) return null;
        return self.config_fail("Cannot find source file for module {s}.", .{text});
    }

    /// Whether every module that `m` (or a module it extends) instances without a name already
    /// has its symbol table (and any enclosing parent module is ready first).
    fn module_instances_child(self: *const ModelEnv, parent: ModuleId, child: ModuleId) bool {
        assert(parent < self.store.modules.items.len);
        assert(child < self.store.modules.items.len);
        const cname = self.store.modules.items[child].name;
        const insts = self.store.modules.items[parent].insts;
        for (AstStore.get_slice(InstId, &self.store.inst_ids, insts)) |i| {
            const in = self.store.insts.items[i];
            if (in.alias == invalid and in.module_name == cname) return true;
        }
        return false;
    }

    fn imports_ready(self: *ModelEnv, m: ModuleId) SetupError!bool {
        assert(m < self.store.modules.items.len);
        assert(!self.mod_ready.items[m]);
        const parent = self.store.modules.items[m].parent_module;
        if (parent != invalid and
            self.mod_reachable.items[parent] and
            !self.mod_ready.items[parent] and
            !self.module_instances_child(parent, m))
        {
            return false;
        }
        var work: std.ArrayList(ModuleId) = .empty;
        defer work.deinit(self.gpa);
        var stds: std.ArrayList(StrId) = .empty;
        defer stds.deinit(self.gpa);
        try self.ext_closure(m, &work, &stds);
        for (work.items) |c| {
            const insts = self.store.modules.items[c].insts;
            for (AstStore.get_slice(InstId, &self.store.inst_ids, insts)) |i| {
                const in = self.store.insts.items[i];
                if (in.alias != invalid) continue;
                const t = try self.inst_target(i) orelse continue;
                if (t == m) return self.config_fail(
                    "Module {s} instances itself.",
                    .{self.mod_name(m)},
                );
                if (!self.mod_ready.items[t]) return false;
            }
        }
        return true;
    }

    /// The symbol table of a module: its own declarations and definitions, the non-LOCAL ones of
    /// every module it extends (transitively), and the definitions its unnamed instances import;
    /// standard-module operators are left to the builtins.
    fn build_syms(self: *ModelEnv, mid: ModuleId) SetupError!void {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(!self.mod_ready.items[mid]);
        var work: std.ArrayList(ModuleId) = .empty;
        defer work.deinit(self.gpa);
        var stds: std.ArrayList(StrId) = .empty;
        defer stds.deinit(self.gpa);
        try self.ext_closure(mid, &work, &stds);
        var std_mask: u32 = 0;
        for (stds.items) |sm| std_mask |= stdlib.std_module_mask(self.strings.get(sm));
        const parent = self.store.modules.items[mid].parent_module;
        if (parent != invalid and self.mod_ready.items[parent]) {
            std_mask |= self.mod_std_mask.items[parent];
            self.mod_shadowed_ops.items[mid] |= self.mod_shadowed_ops.items[parent];
        }
        self.mod_std_mask.items[mid] = std_mask;
        for (work.items, 0..) |m, k| try self.add_own_syms(mid, m, k == 0);
        for (work.items, 0..) |m, k| try self.add_inst_imports(mid, m, k == 0);
        try self.check_redefinitions(mid, work.items[1..], stds.items);
        self.mod_ready.items[mid] = true;
        assert(work.items.len >= 1);
    }

    /// SANY's "Multiply-defined symbol": a module may not define an operator that a module it
    /// EXTENDS (`extended`, user modules, or `stds`, standard modules) already exports.
    fn check_redefinitions(
        self: *ModelEnv,
        mid: ModuleId,
        extended: []const ModuleId,
        stds: []const StrId,
    ) SetupError!void {
        assert(mid < self.store.modules.items.len);
        assert(std.mem.indexOfScalar(ModuleId, extended, mid) == null);
        if (stdlib.is_community_module(self.mod_name(mid))) return;
        const own_defs = self.store.modules.items[mid].defs;
        for (AstStore.get_slice(DefId, &self.store.def_ids, own_defs)) |d| {
            const name = self.def_of(d).name;
            const text = self.strings.get(name);
            for (stds) |sm| {
                const mtext = self.strings.get(sm);
                if (stdlib.std_module_exports(mtext, text)) return self.redefined(d, mtext);
            }
            for (extended) |m| {
                if (stdlib.is_community_module(self.mod_name(m))) continue;
                if (self.exports_def(m, name)) return self.redefined(d, self.mod_name(m));
            }
        }
    }

    /// Whether module `m` itself has a non-LOCAL definition named `name`.
    fn exports_def(self: *const ModelEnv, m: ModuleId, name: StrId) bool {
        assert(m < self.store.modules.items.len);
        assert(name != invalid);
        const defs = self.store.modules.items[m].defs;
        for (AstStore.get_slice(DefId, &self.store.def_ids, defs)) |d| {
            const def = self.def_of(d);
            if (def.name == name and !def.is_local) return true;
        }
        return false;
    }

    fn redefined(self: *ModelEnv, d: DefId, other: []const u8) SetupError {
        assert(d < self.store.defs.items.len);
        assert(other.len > 0);
        const def = self.def_of(d);
        const l = def.loc;
        const m = if (l.module_name != invalid) self.strings.get(l.module_name) else "?";
        const e = self.pool.fail(
            "Semantic errors:\n\n*** Errors: 1\n\nline {d}, col {d} to line {d}, col {d} of " ++
                "module {s}\n\nMultiply-defined symbol '{s}': this definition or declaration " ++
                "conflicts \nwith the one in module {s}.\n",
            .{
                l.line_start, l.col_start,              l.line_end, l.col_end,
                m,            self.name_text(def.name), other,
            },
        );
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return error.ParseFailed;
    }

    fn note_std(self: *ModelEnv, name: StrId) SetupError!void {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(name != invalid);
        for (self.std_used.items) |x| {
            if (x == name) return;
        }
        try self.std_used.append(self.gpa, name);
    }

    fn put_new(self: *ModelEnv, into: ModuleId, name: StrId, sym: Sym) SetupError!void {
        assert(into < self.mod_syms.items.len);
        assert(name != invalid);
        const gop = try self.mod_syms.items[into].getOrPut(self.gpa, name);
        if (!gop.found_existing or (gop.value_ptr.hidden and !sym.hidden)) gop.value_ptr.* = sym;
    }

    /// The declarations of module `m` in the table of `into` (`own`: `m` is `into`; otherwise
    /// `into` extends `m` and LOCAL members are hidden).
    fn check_dup_sym(self: *ModelEnv, into: ModuleId, name: StrId) SetupError!void {
        assert(into < self.mod_syms.items.len);
        assert(name != invalid);
        if (self.mod_syms.items[into].get(name)) |prev| {
            if (!prev.hidden) return self.parse_fail(
                "Multiply-defined symbol {s}.",
                .{self.name_text(name)},
            );
        }
    }

    fn add_own_syms(self: *ModelEnv, into: ModuleId, m: ModuleId, own: bool) SetupError!void {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(own == (into == m));
        const mod = self.store.modules.items[m];
        const mname = self.mod_name(m);
        const community_mod = stdlib.is_community_module(mname);
        const std_mod = stdlib.is_std_module(mname);
        const check_dup = own and !std_mod and !community_mod;
        for (AstStore.get_slice(DefId, &self.store.def_ids, mod.defs)) |d| {
            const def = self.def_of(d);
            const hidden = def.is_local and !own;
            var sym: Sym = .{ .kind = .def, .id = d, .local = def.is_local, .hidden = hidden };
            if (community_mod) {
                if (community.native(mname, self.strings.get(def.name))) |id| {
                    const bi = stdlib.index_of(id);
                    sym = .{ .kind = .builtin, .id = bi, .local = def.is_local, .hidden = hidden };
                }
            } else if (std_mod and stdlib.std_module_exports(mname, self.strings.get(def.name))) {
                if (builtin_index(self.strings.get(def.name))) |bi| {
                    sym = .{ .kind = .builtin, .id = bi, .local = def.is_local, .hidden = hidden };
                }
            }
            if (check_dup and !def.is_statement) try self.check_dup_sym(into, def.name);
            try self.put_new(into, def.name, sym);
            if (!hidden and sym.kind == .def) self.note_shadowed(into, def.name);
            if (own) {
                for (self.def_params(d)) |prm| self.note_shadowed(into, prm.name);
            }
        }
        const vpos = AstStore.get_slice(u64, &self.store.var_pos, mod.var_pos);
        for (self.str_ids(mod.variables), 0..) |v, vi| {
            if (check_dup) try self.check_dup_sym(into, v);
            const decl_pos: u64 = if (own and vi < vpos.len) vpos[vi] else 0;
            try self.put_new(into, v, .{ .kind = .variable, .id = v, .decl_pos = decl_pos });
        }
        for (AstStore.get_slice(ast.Param, &self.store.params, mod.constants)) |c| {
            if (check_dup) try self.check_dup_sym(into, c.name);
            try self.put_new(into, c.name, .{ .kind = .constant, .id = c.name });
            self.note_shadowed(into, c.name);
        }
        for (AstStore.get_slice(InstId, &self.store.inst_ids, mod.insts)) |i| {
            const in = self.store.insts.items[i];
            if (in.alias == invalid) continue;
            try self.put_new(into, in.alias, .{
                .kind = .inst,
                .id = i,
                .local = in.is_local,
                .hidden = in.is_local and !own,
            });
        }
        assert(self.mod_syms.items[into].count() <= self.strings.count());
    }

    /// The definitions that the unnamed instances of module `m` bring into the table of `into`
    /// (`own`: `m` is `into`; otherwise `into` extends `m`, and LOCAL instances are hidden).
    fn add_inst_imports(self: *ModelEnv, into: ModuleId, m: ModuleId, own: bool) SetupError!void {
        assert(own == (into == m));
        assert(into < self.mod_syms.items.len);
        const insts = self.store.modules.items[m].insts;
        for (AstStore.get_slice(InstId, &self.store.inst_ids, insts)) |i| {
            const in = self.store.insts.items[i];
            if (in.alias != invalid) continue;
            const hidden = in.is_local and !own;
            const t = try self.inst_target(i) orelse {
                if (!hidden) {
                    const sm = self.strings.get(in.module_name);
                    self.mod_std_mask.items[into] |= stdlib.std_module_mask(sm);
                }
                continue;
            };
            assert(self.mod_ready.items[t] and t != into);
            if (!hidden) self.mod_std_mask.items[into] |= self.mod_std_mask.items[t];
            var it = self.mod_syms.items[t].iterator();
            while (it.next()) |e| {
                const s = e.value_ptr.*;
                if (s.local or s.kind == .variable or s.kind == .constant) continue;
                var imp: Sym = .{
                    .kind = s.kind,
                    .id = s.id,
                    .scope = i,
                    .local = in.is_local,
                    .hidden = hidden,
                };
                if (s.kind == .builtin) imp.scope = invalid;
                try self.put_new(into, e.key_ptr.*, imp);
                if (!hidden and imp.kind == .def) self.note_shadowed(into, e.key_ptr.*);
            }
        }
    }

    /// Key of the scope cache: an instance scope (`inst`, substitution env) or an extension
    /// scope (`ext`: module, base scope).
    fn scope_key(ext: bool, a: u32, b: u32) u64 {
        assert(a < 1 << 31);
        assert(b != invalid);
        return (@as(u64, @intFromBool(ext)) << 63) | (@as(u64, a) << 32) | b;
    }

    fn scope_find(self: *const ModelEnv, key: u64) ?u32 {
        assert(self.scopes.items.len >= self.scopes_frozen);
        const s = self.scope_cache.get(key) orelse self.scope_tmp.get(key) orelse return null;
        assert(s < self.scopes.items.len);
        return s;
    }

    fn scope_keep(self: *ModelEnv, key: u64, sid: u32) Error!void {
        assert(sid < self.scopes.items.len);
        assert(self.scope_find(key) == null);
        if (self.frozen and sid >= self.scopes_frozen) {
            try self.scope_tmp.put(self.gpa, key, sid);
        } else try self.scope_cache.put(self.gpa, key, sid);
    }

    /// Builds (ahead of evaluation, so that they persist and cache) the scopes of the instances
    /// and LOCAL-hiding extended modules reachable from the root scope.
    fn setup_inst_scopes(self: *ModelEnv) SetupError!void {
        assert(self.root_scope != invalid);
        assert(self.scopes.items.len == self.root_scope + 1);
        var k: u32 = self.root_scope;
        while (k < self.scopes.items.len) : (k += 1) {
            if (self.scopes.items.len > setup_scopes_max) return self.config_fail(
                "The specification instances too many modules.",
                .{},
            );
            try self.open_scope(k);
        }
        assert(k == self.scopes.items.len);
    }

    fn open_scope(self: *ModelEnv, sc: u32) SetupError!void {
        assert(sc < self.scopes.items.len);
        const m = self.scopes.items[sc].module;
        assert(self.mod_ready.items[m]);
        var it = self.mod_syms.items[m].iterator();
        while (it.next()) |e| {
            const s = e.value_ptr.*;
            if (s.scope != invalid) {
                _ = try self.import_scope(s.scope, sc);
                continue;
            }
            const inst = self.sym_inst(s) orelse {
                if (s.kind == .def) _ = try self.home_scope(self.def_module.items[s.id], sc);
                continue;
            };
            if (self.store.insts.items[inst].params.len > 0) continue;
            if (try self.inst_target(inst) == null) continue;
            const owner = try self.home_scope(self.inst_module.items[inst], sc);
            _ = try self.inst_scope(inst, self.scopes.items[owner].root);
        }
    }

    /// The instance a symbol names (a named instance), or null.
    fn sym_inst(self: *const ModelEnv, s: Sym) ?InstId {
        assert(s.id != invalid);
        assert(s.kind != .def or s.id < self.store.defs.items.len);
        return switch (s.kind) {
            .def => if (self.def_of(s.id).inst_id != invalid) self.def_of(s.id).inst_id else null,
            .inst => s.id,
            else => null,
        };
    }

    /// The scope to evaluate the definitions of module `m` in, reached from scope `sc`: the base
    /// of `sc`, or (when `m` has LOCAL members that the base's module cannot see) a scope of `m`
    /// that shares the base's instance and substitutions.
    fn home_scope(self: *ModelEnv, m: ModuleId, sc: u32) Error!u32 {
        assert(m < self.store.modules.items.len);
        const base = self.scopes.items[sc].base;
        const b = self.scopes.items[base];
        assert(b.base == base);
        if (b.module == m or !self.mod_local.items[m]) return base;
        const key = scope_key(true, m, base);
        if (self.scope_find(key)) |s| return s;
        const sid = try self.new_scope(m, b.inst, b.subst_env);
        self.scopes.items[sid].base = base;
        try self.scope_keep(key, sid);
        return sid;
    }

    /// The scope of `INSTANCE M WITH ...` whose substitutions are evaluated in `env`.
    fn inst_scope(self: *ModelEnv, inst: InstId, env: u32) Error!u32 {
        assert(inst < self.store.insts.items.len);
        assert(env < self.cells.items.len);
        const key = scope_key(false, inst, env);
        if (self.scope_find(key)) |s| return s;
        const in = self.store.insts.items[inst];
        const m = self.module_by_name(in.module_name) orelse {
            return self.fail(
                "Cannot find source file for module {s}.",
                .{self.name_text(in.module_name)},
            );
        };
        const sid = try self.new_scope(m, inst, env);
        try self.scope_keep(key, sid);
        assert(self.scopes.items[sid].inst == inst);
        return sid;
    }

    /// The scope of the top-level unnamed instance `inst`, seen from scope `sc` (whose module
    /// or one it extends declares it).
    fn import_scope(self: *ModelEnv, inst: InstId, sc: u32) Error!u32 {
        assert(inst < self.inst_module.items.len);
        const owner_mod = self.inst_module.items[inst];
        assert(owner_mod != invalid);
        const owner = try self.home_scope(owner_mod, sc);
        return self.inst_scope(inst, self.scopes.items[owner].root);
    }

    // ---------------------------------------------------------------- static levels

    /// Every node directly inside `n` (for the static walks).
    fn node_children(self: *const ModelEnv, n: NodeId, out: *std.ArrayList(NodeId)) Error!void {
        assert(n != invalid);
        const s = self.store;
        const gpa = self.gpa;
        switch (self.node(n)) {
            .op => |o| try out.appendSlice(gpa, self.node_ids(o.args)),
            .apply => |a| try out.appendSlice(gpa, self.node_ids(a.args)),
            .apply_expr => |a| {
                try out.append(gpa, a.callee);
                try out.appendSlice(gpa, self.node_ids(a.args));
            },
            .fcn_apply => |a| {
                try out.append(gpa, a.fcn);
                try out.appendSlice(gpa, self.node_ids(a.args));
            },
            .field_access => |f| try out.append(gpa, f.rec),
            .if_expr => |i| try out.appendSlice(gpa, &.{ i.cond, i.then_br, i.else_br }),
            .case_expr => |c| {
                for (AstStore.get_slice(ast.CaseArm, &s.case_arms, c.arms)) |arm| {
                    try out.appendSlice(gpa, &.{ arm.guard, arm.body });
                }
                if (c.other != invalid) try out.append(gpa, c.other);
            },
            .let_in => |l| {
                for (AstStore.get_slice(DefId, &s.def_ids, l.defs)) |d| {
                    if (self.def_of(d).body != invalid) try out.append(gpa, self.def_of(d).body);
                }
                try out.append(gpa, l.body);
            },
            .quant => |q| try self.bounds_children(q.bounds, q.body, out),
            .set_map => |q| try self.bounds_children(q.bounds, q.elem, out),
            .fcn_def => |q| try self.bounds_children(q.bounds, q.body, out),
            .choose => |c| try self.bound_children(c.bound, c.body, out),
            .set_filter => |c| try self.bound_children(c.bound, c.pred, out),
            else => try self.node_children_rest(n, out),
        }
        assert(out.items.len <= s.nodes.items.len * 4 + 16);
    }

    fn node_children_rest(
        self: *const ModelEnv,
        n: NodeId,
        out: *std.ArrayList(NodeId),
    ) Error!void {
        assert(n != invalid);
        const s = self.store;
        const gpa = self.gpa;
        switch (self.node(n)) {
            .record, .record_set => |r| {
                for (AstStore.get_slice(
                    ast.FieldNode,
                    &s.field_nodes,
                    r,
                )) |f| try out.append(gpa, f.node);
            },
            .except => |x| {
                try out.append(gpa, x.base);
                for (AstStore.get_slice(ast.ExceptUpdate, &s.except_updates, x.updates)) |u| {
                    for (AstStore.get_slice(ast.ExceptPathElem, &s.except_paths, u.path)) |p| {
                        if (!p.is_field) try out.append(gpa, p.key_node);
                    }
                    try out.append(gpa, u.value);
                }
            },
            .lambda => |l| try out.append(gpa, l.body),
            .temporal_quant => |t| try out.append(gpa, t.body),
            .label => |lb| try out.append(gpa, lb.body),
            .subexpr => |se| {
                try out.append(gpa, se.base);
                switch (se.part) {
                    .bind_args => |ar| try out.appendSlice(gpa, self.node_ids(ar)),
                    else => {},
                }
            },
            else => {},
        }
        assert(out.items.len <= std.math.maxInt(u32));
    }

    fn bounds_children(
        self: *const ModelEnv,
        r: RangeSlice,
        body: NodeId,
        out: *std.ArrayList(NodeId),
    ) Error!void {
        assert(@as(u64, r.start) + r.len <= std.math.maxInt(u32));
        assert(body != invalid);
        for (AstStore.get_slice(ast.Bound, &self.store.bounds, r)) |b| {
            if (b.set_node != invalid) try out.append(self.gpa, b.set_node);
        }
        try out.append(self.gpa, body);
    }

    fn bound_children(
        self: *const ModelEnv,
        b: ast.Bound,
        body: NodeId,
        out: *std.ArrayList(NodeId),
    ) Error!void {
        assert(b.names.len > 0);
        assert(body != invalid);
        if (b.set_node != invalid) try out.append(self.gpa, b.set_node);
        try out.append(self.gpa, body);
    }

    const LevelInfo = struct { level: u8, impure: bool };

    const LvlBindKind = enum(u8) { bound, let_def, param_arg, inst_alias, inst_open };

    const LvlBind = struct {
        kind: LvlBindKind,
        name: StrId,
        next: u32,
        node: NodeId = invalid,
        env: u32 = invalid,
        mod: ModuleId = invalid,
        lbind: u32 = invalid,
    };

    const LevelItem = struct {
        node: NodeId,
        env: u32,
        mod: ModuleId,
        lbind: u32,
        under: bool,
    };

    fn lvl_push_bind(
        self: *ModelEnv,
        binds: *std.ArrayList(LvlBind),
        b: LvlBind,
    ) Error!u32 {
        assert(binds.items.len < invalid - 8);
        const id: u32 = @intCast(binds.items.len);
        try binds.append(self.gpa, b);
        assert(binds.items[id].kind == b.kind);
        return id;
    }

    fn lvl_lookup(binds: []const LvlBind, head: u32, name: StrId) ?u32 {
        assert(name != invalid);
        var cur = head;
        var hops: u32 = 0;
        while (cur != invalid) : (hops += 1) {
            assert(hops <= binds.len);
            const b = binds[cur];
            if (b.kind != .inst_open and b.name == name) return cur;
            cur = b.next;
        }
        return null;
    }

    /// Unified scoped TLA+ level analyzer (0 constant, 1 state, 2 action, 3 temporal).
    /// Handles lexical binders, lazy LET, formal-parameter propagation through ENABLED,
    /// instance substitutions, labels, and subexpression selectors.
    fn eval_level(
        self: *ModelEnv,
        root: NodeId,
        env0: u32,
        mod0: ModuleId,
        init_params: []const ast.Param,
    ) Error!LevelInfo {
        assert(root != invalid);
        assert(mod0 < self.mod_syms.items.len);
        return self.eval_level_opts(root, env0, mod0, init_params, false);
    }

    /// `tlc_bound`: TLC's conservative `Tool.getLevelBound` (SpecProcessor's constant-definition
    /// check) instead of SANY's level: LET definitions and every operator argument count, also
    /// arguments whose parameter the operator's body ignores.
    fn eval_level_opts(
        self: *ModelEnv,
        root: NodeId,
        env0: u32,
        mod0: ModuleId,
        init_params: []const ast.Param,
        tlc_bound: bool,
    ) Error!LevelInfo {
        assert(root != invalid);
        assert(mod0 < self.mod_syms.items.len);
        var binds: std.ArrayList(LvlBind) = .empty;
        defer binds.deinit(self.gpa);
        var head: u32 = invalid;
        for (init_params) |prm| {
            head = try self.lvl_push_bind(&binds, .{
                .kind = .bound,
                .name = prm.name,
                .next = head,
            });
        }
        var work: std.ArrayList(LevelItem) = .empty;
        defer work.deinit(self.gpa);
        var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer seen.deinit(self.gpa);
        try work.append(self.gpa, .{
            .node = root,
            .env = env0,
            .mod = mod0,
            .lbind = head,
            .under = false,
        });
        var info: LevelInfo = .{ .level = 0, .impure = false };
        var visits: u64 = 0;
        while (work.pop()) |it| : (visits += 1) {
            if (visits > 1 << 20) break;
            try self.eval_level_step(it, &binds, &work, &seen, &info, tlc_bound);
        }
        assert(info.level <= 3);
        return info;
    }

    fn eval_level_step(
        self: *ModelEnv,
        it: LevelItem,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(LevelItem),
        seen: *std.AutoHashMapUnmanaged(u64, void),
        info: *LevelInfo,
        tlc_bound: bool,
    ) Error!void {
        assert(it.node != invalid);
        assert(it.mod < self.mod_syms.items.len);
        switch (self.node(it.node)) {
            .ident => |i| {
                const l = try self.lvl_name(
                    it,
                    i.name,
                    i.module_alias,
                    &.{},
                    binds,
                    work,
                    seen,
                    info,
                    tlc_bound,
                );
                info.level = @max(info.level, if (it.under and l == 2) 1 else l);
            },
            .apply => |a| {
                const args = self.node_ids(a.args);
                // TLC's `getLevelBound` counts every argument, used by the body or not.
                if (tlc_bound) try self.lvl_push_args(it, args, work);
                const l = try self.lvl_name(
                    it,
                    a.op_name,
                    a.module_alias,
                    args,
                    binds,
                    work,
                    seen,
                    info,
                    tlc_bound,
                );
                info.level = @max(info.level, if (it.under and l == 2) 1 else l);
            },
            .let_in => |l| try self.lvl_let(it, l.defs, l.insts, l.body, binds, work, tlc_bound),
            .quant => |q| try self.lvl_bounds(it, q.bounds, q.body, invalid, binds, work),
            .set_map => |sm| try self.lvl_bounds(it, sm.bounds, sm.elem, invalid, binds, work),
            .fcn_def => |fd| try self.lvl_bounds(it, fd.bounds, fd.body, fd.rec_name, binds, work),
            .choose => |c| try self.lvl_bound1(it, c.bound, c.body, binds, work),
            .set_filter => |sf| try self.lvl_bound1(it, sf.bound, sf.pred, binds, work),
            .lambda, .temporal_quant, .label, .subexpr => try self.eval_level_extra(
                it,
                binds,
                work,
                info,
            ),
            else => try self.lvl_push_plain_kids(it, work, info),
        }
    }

    fn eval_level_extra(
        self: *ModelEnv,
        it: LevelItem,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(LevelItem),
        info: *LevelInfo,
    ) Error!void {
        assert(it.node != invalid);
        assert(it.mod < self.mod_syms.items.len);
        var lb = it.lbind;
        switch (self.node(it.node)) {
            .lambda => |l| {
                for (AstStore.get_slice(ast.Param, &self.store.params, l.params)) |prm| {
                    lb = try self.lvl_push_bind(
                        binds,
                        .{ .kind = .bound, .name = prm.name, .next = lb },
                    );
                }
                try work.append(self.gpa, .{
                    .node = l.body,
                    .env = it.env,
                    .mod = it.mod,
                    .lbind = lb,
                    .under = it.under,
                });
            },
            .temporal_quant => |t| {
                info.level = 3;
                for (self.str_ids(t.names)) |v| {
                    lb = try self.lvl_push_bind(binds, .{ .kind = .bound, .name = v, .next = lb });
                }
                try work.append(self.gpa, .{
                    .node = t.body,
                    .env = it.env,
                    .mod = it.mod,
                    .lbind = lb,
                    .under = it.under,
                });
            },
            .label => |ln| {
                for (self.str_ids(ln.params)) |p| {
                    lb = try self.lvl_push_bind(binds, .{ .kind = .bound, .name = p, .next = lb });
                }
                try work.append(self.gpa, .{
                    .node = ln.body,
                    .env = it.env,
                    .mod = it.mod,
                    .lbind = lb,
                    .under = it.under,
                });
            },
            .subexpr => {
                if (it.env != invalid) {
                    if (self.resolve_subexpr(it.node, it.env) catch null) |sub| {
                        const sm = self.scopes.items[self.scope_of(sub.env)].module;
                        try work.append(self.gpa, .{
                            .node = sub.node,
                            .env = sub.env,
                            .mod = sm,
                            .lbind = invalid,
                            .under = it.under,
                        });
                        return;
                    }
                }
                try self.lvl_push_plain_kids(it, work, info);
            },
            else => unreachable,
        }
    }

    fn lvl_push_plain_kids(
        self: *ModelEnv,
        it: LevelItem,
        work: *std.ArrayList(LevelItem),
        info: *LevelInfo,
    ) Error!void {
        assert(it.node != invalid);
        const here: u8 = switch (self.node(it.node)) {
            .op => |o| switch (o.kind) {
                .prime, .unchanged, .box_act, .angle_act, .cdot => 2,
                .always, .eventually, .leads_to, .wf, .sf, .guarantee => 3,
                .enabled => 1,
                else => 0,
            },
            else => 0,
        };
        const clamped: u8 = if (it.under and here == 2) 1 else here;
        info.level = @max(info.level, clamped);
        var kids: std.ArrayList(NodeId) = .empty;
        defer kids.deinit(self.gpa);
        try self.node_children(it.node, &kids);
        const marks = it.under or self.is_enabled_node(it.node);
        for (kids.items) |k| {
            try work.append(self.gpa, .{
                .node = k,
                .env = it.env,
                .mod = it.mod,
                .lbind = it.lbind,
                .under = marks,
            });
        }
        assert(info.level <= 3);
    }

    fn lvl_let(
        self: *ModelEnv,
        it: LevelItem,
        defs: RangeSlice,
        insts: RangeSlice,
        body: NodeId,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(LevelItem),
        tlc_bound: bool,
    ) Error!void {
        assert(body != invalid);
        var lb = it.lbind;
        const first = binds.items.len;
        for (AstStore.get_slice(DefId, &self.store.def_ids, defs)) |d| {
            const def = self.def_of(d);
            if (def.inst_id != invalid) {
                lb = try self.lvl_push_bind(binds, .{
                    .kind = .inst_alias,
                    .name = def.name,
                    .next = lb,
                    .node = def.inst_id,
                    .env = it.env,
                    .mod = it.mod,
                });
            } else {
                lb = try self.lvl_push_bind(binds, .{
                    .kind = .let_def,
                    .name = def.name,
                    .next = lb,
                    .node = d,
                    .env = it.env,
                    .mod = it.mod,
                });
            }
        }
        for (AstStore.get_slice(InstId, &self.store.inst_ids, insts)) |i| {
            const in = self.store.insts.items[i];
            lb = try self.lvl_push_bind(binds, .{
                .kind = if (in.alias == invalid) .inst_open else .inst_alias,
                .name = if (in.alias == invalid) open_name else in.alias,
                .next = lb,
                .node = i,
                .env = it.env,
                .mod = it.mod,
            });
        }
        for (binds.items[first..]) |*b| b.lbind = lb;
        assert(binds.items.len >= first);
        if (tlc_bound) try self.lvl_push_let_defs(it, defs, lb, binds, work);
        try work.append(self.gpa, .{
            .node = body,
            .env = it.env,
            .mod = it.mod,
            .lbind = lb,
            .under = it.under,
        });
    }

    fn lvl_push_let_defs(
        self: *ModelEnv,
        it: LevelItem,
        defs: RangeSlice,
        lb: u32,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(LevelItem),
    ) Error!void {
        assert(it.mod < self.mod_syms.items.len);
        assert(self.store.defs.items.len <= std.math.maxInt(u32));
        for (AstStore.get_slice(DefId, &self.store.def_ids, defs)) |d| {
            const def = self.def_of(d);
            if (def.inst_id != invalid or def.body == invalid) continue;
            var dlb = lb;
            for (self.def_params(d)) |prm| {
                dlb = try self.lvl_push_bind(binds, .{
                    .kind = .bound,
                    .name = prm.name,
                    .next = dlb,
                });
            }
            try work.append(self.gpa, .{
                .node = def.body,
                .env = it.env,
                .mod = it.mod,
                .lbind = dlb,
                .under = it.under,
            });
        }
    }

    fn lvl_bounds(
        self: *ModelEnv,
        it: LevelItem,
        bounds: RangeSlice,
        body: NodeId,
        rec_name: StrId,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(LevelItem),
    ) Error!void {
        assert(body != invalid);
        var lb = it.lbind;
        if (rec_name != invalid) {
            lb = try self.lvl_push_bind(binds, .{ .kind = .bound, .name = rec_name, .next = lb });
        }
        for (AstStore.get_slice(ast.Bound, &self.store.bounds, bounds)) |b| {
            lb = try self.lvl_bind_names(it, b, lb, binds, work);
        }
        assert(work.items.len <= 1 << 24);
        try work.append(self.gpa, .{
            .node = body,
            .env = it.env,
            .mod = it.mod,
            .lbind = lb,
            .under = it.under,
        });
    }

    fn lvl_bound1(
        self: *ModelEnv,
        it: LevelItem,
        b: ast.Bound,
        body: NodeId,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(LevelItem),
    ) Error!void {
        assert(body != invalid);
        assert(b.names.len > 0);
        const lb = try self.lvl_bind_names(it, b, it.lbind, binds, work);
        try work.append(self.gpa, .{
            .node = body,
            .env = it.env,
            .mod = it.mod,
            .lbind = lb,
            .under = it.under,
        });
    }

    /// Queues bound `b`'s domain set (scoped outside the new binders) and pushes one binder
    /// per bound name onto `lb_in`, returning the extended binder chain.
    fn lvl_bind_names(
        self: *ModelEnv,
        it: LevelItem,
        b: ast.Bound,
        lb_in: u32,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(LevelItem),
    ) Error!u32 {
        assert(lb_in == invalid or lb_in < binds.items.len);
        assert(work.items.len < 1 << 24);
        if (b.set_node != invalid) {
            try work.append(self.gpa, .{
                .node = b.set_node,
                .env = it.env,
                .mod = it.mod,
                .lbind = it.lbind,
                .under = it.under,
            });
        }
        var lb = lb_in;
        for (self.str_ids(b.names)) |nm| {
            lb = try self.lvl_push_bind(binds, .{ .kind = .bound, .name = nm, .next = lb });
        }
        return lb;
    }

    fn lvl_push_args(
        self: *ModelEnv,
        it: LevelItem,
        args: []const NodeId,
        work: *std.ArrayList(LevelItem),
    ) Error!void {
        assert(it.node != invalid);
        assert(args.len <= std.math.maxInt(u32));
        for (args) |a| {
            try work.append(self.gpa, .{
                .node = a,
                .env = it.env,
                .mod = it.mod,
                .lbind = it.lbind,
                .under = it.under,
            });
        }
    }

    fn lvl_push_dedup(
        self: *ModelEnv,
        next: LevelItem,
        sig: u64,
        work: *std.ArrayList(LevelItem),
        seen: *std.AutoHashMapUnmanaged(u64, void),
    ) Error!void {
        assert(next.node != invalid);
        const h1 = (@as(u64, next.node) << 32) ^
            (@as(u64, next.env) << 1) ^ @intFromBool(next.under);
        const key = ValuePool.mix_add(h1, sig);
        if ((try seen.getOrPut(self.gpa, key)).found_existing) return;
        try work.append(self.gpa, next);
        assert(work.items.len > 0);
    }

    fn lvl_args_sig(args: []const NodeId) u64 {
        assert(args.len <= std.math.maxInt(u32));
        var h: u64 = args.len;
        for (args) |a| h = ValuePool.mix_add(h, a);
        assert(args.len > 0 or h == 0);
        return h;
    }

    fn lvl_name(
        self: *ModelEnv,
        it: LevelItem,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(LevelItem),
        seen: *std.AutoHashMapUnmanaged(u64, void),
        info: *LevelInfo,
        tlc_bound: bool,
    ) Error!u8 {
        assert(name != invalid);
        assert(it.mod < self.mod_syms.items.len);
        // TLC's `getLevelBoundAppl` checks `opName.getVarLoc() >= 0` before lexical Context,
        // so any identifier sharing a spec variable name (even under LET/INSTANCE) gets level 1.
        if (tlc_bound and alias == invalid and self.var_index.contains(name)) {
            try self.lvl_push_args(it, args, work);
            return 1;
        }
        if (alias == invalid) {
            if (lvl_lookup(binds.items, it.lbind, name)) |bi| {
                const b = binds.items[bi];
                switch (b.kind) {
                    .bound => {
                        try self.lvl_push_args(it, args, work);
                        return 0;
                    },
                    .param_arg => {
                        try self.lvl_push_args(it, args, work);
                        try self.lvl_push_dedup(.{
                            .node = b.node,
                            .env = b.env,
                            .mod = b.mod,
                            .lbind = b.lbind,
                            .under = it.under,
                        }, 0, work, seen);
                        return 0;
                    },
                    .let_def => {
                        return self.lvl_call_def(
                            it,
                            b.node,
                            b.env,
                            b.mod,
                            b.lbind,
                            args,
                            binds,
                            work,
                            seen,
                            info,
                        );
                    },
                    else => {},
                }
            }
        }
        if (it.env == invalid) {
            return self.lvl_static_name(it, name, alias, args, binds, work, seen, info);
        }
        return self.lvl_scoped_name(it, name, alias, args, binds, work, seen, info);
    }

    fn lvl_tlc_get_level(self: *const ModelEnv, args: []const NodeId) u8 {
        assert(args.len <= std.math.maxInt(u32));
        assert(self.store.nodes.items.len <= std.math.maxInt(u32));
        if (args.len == 1) {
            const e = self.node(args[0]);
            if (e == .str_lit and std.mem.eql(u8, self.strings.get(e.str_lit), "config")) return 0;
        }
        return 1;
    }

    fn lvl_static_name(
        self: *ModelEnv,
        it: LevelItem,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(LevelItem),
        seen: *std.AutoHashMapUnmanaged(u64, void),
        info: *LevelInfo,
    ) Error!u8 {
        assert(it.env == invalid);
        assert(name != invalid);
        const mod = if (alias != invalid)
            (self.alias_module(alias, it.mod) orelse {
                try self.lvl_push_args(it, args, work);
                return 0;
            })
        else
            it.mod;
        const s = self.lookup_sym_with_parent(mod, name) orelse {
            try self.lvl_push_args(it, args, work);
            const bi = self.builtin_names.get(name) orelse builtin_index(self.name_text(name));
            if (bi) |b| {
                const bid = stdlib.table[b].info.id;
                if (is_impure(bid)) info.impure = true;
                if (bid == .tlc_get) return self.lvl_tlc_get_level(args);
            }
            return 0;
        };
        if (s.kind == .def and self.def_of(s.id).inst_id == invalid) {
            const dmod = self.def_module.items[s.id];
            const m_eff = if (dmod != invalid) dmod else mod;
            return self.lvl_call_def(
                it,
                s.id,
                invalid,
                m_eff,
                invalid,
                args,
                binds,
                work,
                seen,
                info,
            );
        }
        try self.lvl_push_args(it, args, work);
        return switch (s.kind) {
            .variable => 1,
            .builtin => blk: {
                const bid = stdlib.table[s.id].info.id;
                if (is_impure(bid)) info.impure = true;
                break :blk if (bid == .tlc_get) self.lvl_tlc_get_level(args) else 0;
            },
            else => 0,
        };
    }

    fn lvl_call_def(
        self: *ModelEnv,
        it: LevelItem,
        d: DefId,
        denv: u32,
        dmod: ModuleId,
        base_lb: u32,
        args: []const NodeId,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(LevelItem),
        seen: *std.AutoHashMapUnmanaged(u64, void),
        info: *LevelInfo,
    ) Error!u8 {
        assert(d < self.store.defs.items.len);
        const def = self.def_of(d);
        if (self.def_impure.items[d]) info.impure = true;
        if (def.body == invalid) {
            try self.lvl_push_args(it, args, work);
            return self.def_level.items[d];
        }
        const params = self.def_params(d);
        if (params.len == args.len and args.len > 0) {
            var lb = base_lb;
            for (params, args) |prm, a| {
                lb = try self.lvl_push_bind(binds, .{
                    .kind = .param_arg,
                    .name = prm.name,
                    .next = lb,
                    .node = a,
                    .env = it.env,
                    .mod = it.mod,
                    .lbind = it.lbind,
                });
            }
            try self.lvl_push_dedup(.{
                .node = def.body,
                .env = denv,
                .mod = dmod,
                .lbind = lb,
                .under = it.under,
            }, lvl_args_sig(args), work, seen);
            return 0;
        }
        try self.lvl_push_args(it, args, work);
        assert(d < self.def_level.items.len);
        const local_env = denv != invalid and self.cells.items[denv].kind != .root;
        const walk_body = base_lb != invalid or local_env or it.under or
            (denv != invalid and self.in_instance(self.scope_of(denv))) or
            (denv == invalid and self.def_level.items[d] == 0);
        if (walk_body) {
            try self.lvl_push_dedup(.{
                .node = def.body,
                .env = denv,
                .mod = dmod,
                .lbind = base_lb,
                .under = it.under,
            }, 0, work, seen);
            return 0;
        }
        return self.def_level.items[d];
    }

    fn lvl_scoped_name(
        self: *ModelEnv,
        it: LevelItem,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(LevelItem),
        seen: *std.AutoHashMapUnmanaged(u64, void),
        info: *LevelInfo,
    ) Error!u8 {
        assert(it.env != invalid);
        const res = self.resolve_ref(name, alias, it.env, args) catch |err| switch (err) {
            error.EvalFailed => {
                try self.lvl_push_args(it, args, work);
                return 0;
            },
            else => |e| return e,
        };
        if (res.skip > 0) try self.lvl_push_args(it, args[0..res.skip], work);
        const rest = args[res.skip..];
        switch (res.kind) {
            .sym => return self.lvl_scoped_sym(
                it,
                res,
                alias != invalid,
                rest,
                binds,
                work,
                seen,
                info,
            ),
            .builtin => {
                const bid = stdlib.table[res.builtin].info.id;
                if (is_impure(bid)) info.impure = true;
                try self.lvl_push_args(it, rest, work);
                return if (bid == .tlc_get) self.lvl_tlc_get_level(rest) else 0;
            },
            .expr, .lambda => {
                try self.lvl_push_args(it, rest, work);
                const em = self.scopes.items[self.scope_of(res.env)].module;
                try self.lvl_push_dedup(.{
                    .node = res.node,
                    .env = res.env,
                    .mod = em,
                    .lbind = invalid,
                    .under = it.under,
                }, 0, work, seen);
                return 0;
            },
            .local => return self.lvl_local_cell(it, res.cell, rest, binds, work, seen, info),
            .value, .missing => {
                try self.lvl_push_args(it, rest, work);
                return 0;
            },
        }
    }

    fn lvl_scoped_sym(
        self: *ModelEnv,
        it: LevelItem,
        res: Res,
        qualified: bool,
        rest: []const NodeId,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(LevelItem),
        seen: *std.AutoHashMapUnmanaged(u64, void),
        info: *LevelInfo,
    ) Error!u8 {
        assert(res.kind == .sym);
        assert(it.env != invalid);
        switch (res.sym.kind) {
            .variable => {
                try self.lvl_push_args(it, rest, work);
                return 1;
            },
            .inst, .builtin => {
                try self.lvl_push_args(it, rest, work);
                return 0;
            },
            .constant, .def => {
                var d: DefId = if (res.sym.kind == .def) res.sym.id else invalid;
                var sc = res.scope;
                if (self.res_override_in(res, self.scope_of(it.env), qualified)) |ov| {
                    d = ov.def;
                    if (d != invalid) sc = self.over_scope(ov);
                }
                if (d == invalid) {
                    try self.lvl_push_args(it, rest, work);
                    return 0;
                }
                const dm = self.scopes.items[sc].module;
                return self.lvl_call_def(
                    it,
                    d,
                    self.scopes.items[sc].root,
                    dm,
                    invalid,
                    rest,
                    binds,
                    work,
                    seen,
                    info,
                );
            },
        }
    }

    fn lvl_local_cell(
        self: *ModelEnv,
        it: LevelItem,
        cell: u32,
        rest: []const NodeId,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(LevelItem),
        seen: *std.AutoHashMapUnmanaged(u64, void),
        info: *LevelInfo,
    ) Error!u8 {
        assert(cell < self.cells.items.len);
        const c = self.cells.items[cell];
        assert(c.scope < self.scopes.items.len);
        switch (c.kind) {
            .thunk, .op_lambda, .op_subexpr => {
                try self.lvl_push_args(it, rest, work);
                const cm = self.scopes.items[self.scope_of(c.b)].module;
                try self.lvl_push_dedup(.{
                    .node = c.a,
                    .env = c.b,
                    .mod = cm,
                    .lbind = invalid,
                    .under = it.under,
                }, 0, work, seen);
            },
            .let_val, .op_let, .op_def => {
                const cm = self.scopes.items[self.scope_of(c.b)].module;
                return self.lvl_call_def(it, c.a, c.b, cm, invalid, rest, binds, work, seen, info);
            },
            else => try self.lvl_push_args(it, rest, work),
        }
        return 0;
    }

    fn is_enabled_node(self: *const ModelEnv, n: NodeId) bool {
        assert(n != invalid);
        assert(n < self.store.nodes.items.len);
        const e = self.node(n);
        return e == .op and e.op.kind == .enabled;
    }

    pub fn lookup_sym_with_parent(self: *const ModelEnv, m0: ModuleId, name: StrId) ?Sym {
        assert(m0 < self.mod_syms.items.len);
        assert(name != invalid);
        var m = m0;
        var hops: u32 = 0;
        while (m != invalid and hops < hops_max) : (hops += 1) {
            if (self.mod_syms.items[m].get(name)) |s| {
                if (!s.hidden) return s;
            }
            m = self.store.modules.items[m].parent_module;
        }
        return null;
    }

    fn loc_pos(loc: ast.SrcLoc) u64 {
        assert(loc.line_end == 0 or loc.line_end >= loc.line_start);
        assert(loc.line_start <= std.math.maxInt(u32));
        return (@as(u64, loc.line_start) << 32) | loc.col_start;
    }

    /// True if `name` is a declared VARIABLE already in scope at `use_pos` in module `m0`
    /// Respects TLA+ top-to-bottom order: variables declared later are not yet in scope.
    fn var_in_scope_at(self: *const ModelEnv, m0: ModuleId, name: StrId, use_pos: u64) bool {
        assert(m0 < self.mod_syms.items.len);
        assert(name != invalid);
        var m = m0;
        var pos = use_pos;
        var hops: u32 = 0;
        while (m != invalid and hops < hops_max) : (hops += 1) {
            if (self.mod_syms.items[m].get(name)) |s| {
                if (!s.hidden) {
                    if (s.kind != .variable) return false;
                    if (s.decl_pos == 0 or pos == 0 or s.decl_pos < pos) return true;
                }
            }
            const mod = self.store.modules.items[m];
            pos = mod.start_pos;
            m = mod.parent_module;
        }
        return false;
    }

    /// The module that the (possibly chained, `A!B`) instance alias names from module `m`, or
    /// null when it does not name a user module.
    fn alias_module(self: *const ModelEnv, alias: StrId, m: ModuleId) ?ModuleId {
        assert(alias != invalid);
        assert(m < self.mod_syms.items.len);
        var mod = m;
        var it = std.mem.splitScalar(u8, self.name_text(alias), '!');
        while (it.next()) |part| {
            const pid = self.strings.lookup(part) orelse return null;
            const s = self.lookup_sym_with_parent(mod, pid) orelse return null;
            const inst = self.sym_inst(s) orelse return null;
            mod = self.mod_by_name.get(self.store.insts.items[inst].module_name) orelse return null;
        }
        return mod;
    }

    /// Builtins whose value depends on mutable checker state (TLC registers/level) or external
    /// I/O, so 0-arity level-0 definitions calling them cannot be cached across states.
    /// TLC caches 0-arity constant definitions calling RandomElement/JavaTime/Print/PrintT.
    fn is_impure(id: stdlib.Fn) bool {
        const impure = switch (id) {
            .tlc_get, .tlc_set => true,
            else => community.is_impure(id),
        };
        assert(!impure or stdlib.table[stdlib.index_of(id)].info.kind == .impure);
        assert(@backingInt(id) < std.enums.values(stdlib.Fn).len);
        return impure;
    }

    /// Levels of all definitions in reachable modules, iterated to a fixed point.
    fn setup_levels(self: *ModelEnv) SetupError!void {
        assert(self.cells.items.len >= self.cells_frozen);
        const n = self.store.defs.items.len;
        try self.def_level.resize(self.gpa, n);
        @memset(self.def_level.items, 0);
        try self.def_impure.resize(self.gpa, n);
        @memset(self.def_impure.items, false);
        var round: u32 = 0;
        var changed = true;
        while (changed and round < level_rounds_max) : (round += 1) {
            changed = false;
            var d: u32 = 0;
            while (d < n) : (d += 1) {
                const m = self.def_module.items[d];
                const body = self.def_of(d).body;
                if (m == invalid or !self.mod_reachable.items[m] or body == invalid) continue;
                const li = try self.eval_level(body, invalid, m, self.def_params(d));
                if (li.level > self.def_level.items[d]) {
                    self.def_level.items[d] = li.level;
                    changed = true;
                }
                if (li.impure and !self.def_impure.items[d]) {
                    self.def_impure.items[d] = true;
                    changed = true;
                }
            }
        }
        assert(round <= level_rounds_max);
    }

    /// Level of `n` evaluated in `env` (used by setup and temporal lowering).
    pub fn node_level_in_env(self: *ModelEnv, n: NodeId, env: u32) Error!u8 {
        assert(n != invalid);
        assert(env < self.cells.items.len);
        return self.level_of(n, env);
    }

    fn level_of(self: *ModelEnv, n: NodeId, env: u32) Error!u8 {
        assert(n != invalid);
        assert(env < self.cells.items.len);
        const mod = self.scopes.items[self.scope_of(env)].module;
        const info = try self.eval_level(n, env, mod, &.{});
        assert(info.level <= 3);
        return info.level;
    }

    /// The level of definition `d` whose body is evaluated in `env` (a definition inside an
    /// instance can take the level of its substitutions).
    fn def_level_in(self: *ModelEnv, d: DefId, env: u32) Error!u8 {
        assert(d < self.def_level.items.len);
        assert(env < self.cells.items.len);
        const body = self.def_of(d).body;
        if (body == invalid) return self.def_level.items[d];
        if (self.def_module.items[d] != invalid and !self.in_instance(self.scope_of(env))) {
            return self.def_level.items[d];
        }
        return @max(self.def_level.items[d], try self.level_of(body, env));
    }

    // ---------------------------------------------------------------- static semantics (SANY)

    fn parse_fail(self: *ModelEnv, comptime fmt: []const u8, args: anytype) SetupError {
        assert(fmt.len > 0);
        assert(self.pool.consistent());
        const e = self.pool.fail(fmt, args);
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return error.ParseFailed;
    }

    /// Post-level static checks mirroring SANY semantic errors (TLC exit 150):
    /// arity mismatches, unresolved M!op aliases, non-Leibniz / temporal / level>=2 INSTANCE
    /// substitutions, raw TLA temporal level rules, and unimported standard operators.
    fn validate_static_semantics(self: *ModelEnv) SetupError!void {
        assert(self.mod_ready.items[self.root_module]);
        for (self.store.modules.items, 0..) |mod, mi| {
            const m: ModuleId = @intCast(mi);
            if (!self.mod_reachable.items[m]) continue;
            if (stdlib.is_community_module(self.mod_name(m))) continue;
            for (AstStore.get_slice(InstId, &self.store.inst_ids, mod.insts)) |inst| {
                try self.validate_inst(inst, m, &.{});
            }
            for (AstStore.get_slice(DefId, &self.store.def_ids, mod.defs)) |d| {
                const def = self.def_of(d);
                try self.validate_def_params(m, loc_pos(def.loc), self.def_params(d));
                if (def.inst_id != invalid) {
                    try self.validate_inst(def.inst_id, m, self.def_params(d));
                    continue;
                }
                if (def.body != invalid) try self.validate_expr(def.body, m, self.def_params(d));
            }
            for (AstStore.get_slice(ast.AssumeDecl, &self.store.assumes, mod.assumes)) |a| {
                if (a.body != invalid) try self.validate_expr(a.body, m, &.{});
            }
            for (self.str_ids(mod.use_defs)) |uname| {
                if (self.lookup_sym_with_parent(m, uname) == null and
                    self.builtin_names.get(uname) == null and
                    builtin_index(self.name_text(uname)) == null)
                {
                    return self.parse_fail(
                        "Unknown operator {s} in USE DEF.",
                        .{self.name_text(uname)},
                    );
                }
            }
        }
        assert(self.def_level.items.len == self.store.defs.items.len);
    }

    fn validate_def_params(
        self: *ModelEnv,
        m: ModuleId,
        def_pos: u64,
        params: []const ast.Param,
    ) SetupError!void {
        assert(m < self.mod_syms.items.len);
        assert(params.len <= self.store.params.items.len);
        for (params, 0..) |p0, i| {
            if (self.var_in_scope_at(m, p0.name, def_pos)) {
                return self.parse_fail(
                    "Parameter {s} shadows declared variable.",
                    .{self.name_text(p0.name)},
                );
            }
            for (params[i + 1 ..]) |p1| {
                if (p0.name == p1.name) {
                    return self.parse_fail(
                        "Duplicate parameter {s} in operator definition.",
                        .{self.name_text(p0.name)},
                    );
                }
            }
        }
    }

    fn validate_inst(
        self: *ModelEnv,
        inst: InstId,
        m: ModuleId,
        params: []const ast.Param,
    ) SetupError!void {
        assert(inst < self.store.insts.items.len);
        const in = self.store.insts.items[inst];
        const tm = self.module_by_name(in.module_name) orelse return;
        const tmod = self.store.modules.items[tm];
        for (AstStore.get_slice(ast.Subst, &self.store.substs, in.substs)) |sub| {
            const sym = self.mod_syms.items[tm].get(sub.target) orelse continue;
            const li = try self.eval_level(sub.expr, invalid, m, params);
            if (sym.kind == .variable and li.level >= 2) {
                return self.parse_fail(
                    "Level error: variable {s} substituted by expression of level {d}.",
                    .{ self.name_text(sub.target), li.level },
                );
            }
            if (sym.kind == .constant) {
                if (li.level == 3) {
                    return self.parse_fail(
                        "Level error: constant {s} substituted by temporal expression.",
                        .{self.name_text(sub.target)},
                    );
                }
                const ar = self.const_arity(tmod, sub.target);
                if (ar > 0 and try self.is_non_leibniz_expr(sub.expr, m)) {
                    return self.parse_fail(
                        "Non-Leibniz operator substituted for constant {s}.",
                        .{self.name_text(sub.target)},
                    );
                }
            }
        }
    }

    fn const_arity(self: *const ModelEnv, mod: ast.ModuleAst, name: StrId) u8 {
        assert(name != invalid);
        for (AstStore.get_slice(ast.Param, &self.store.params, mod.constants)) |c| {
            if (c.name == name) return c.arity;
        }
        assert(mod.constants.len <= self.store.params.items.len);
        return 0;
    }

    /// True if `expr` denotes a user operator that primes, UNCHANGEDs, or applies ENABLED to
    /// one of its own formal parameters (or through a parameterized instance).
    fn is_non_leibniz_expr(self: *ModelEnv, expr: NodeId, m: ModuleId) Error!bool {
        assert(expr != invalid);
        assert(m < self.mod_syms.items.len);
        const target_def: ?DefId = switch (self.node(expr)) {
            .ident => |i| blk: {
                const mod = if (i.module_alias != invalid)
                    (self.alias_module(i.module_alias, m) orelse break :blk null)
                else
                    m;
                if (i.module_alias != invalid and try self.alias_non_leibniz(i.module_alias, m)) {
                    return true;
                }
                const s = self.lookup_sym_with_parent(mod, i.name) orelse break :blk null;
                break :blk if (s.kind == .def) s.id else null;
            },
            .lambda => |l| return self.node_non_leibniz(
                l.body,
                AstStore.get_slice(ast.Param, &self.store.params, l.params),
                m,
            ),
            else => null,
        };
        const d = target_def orelse return false;
        const def = self.def_of(d);
        if (def.body == invalid) return false;
        return self.node_non_leibniz(def.body, self.def_params(d), self.def_module.items[d]);
    }

    fn alias_non_leibniz(self: *ModelEnv, alias: StrId, m: ModuleId) Error!bool {
        assert(alias != invalid);
        assert(m < self.mod_syms.items.len);
        var mod = m;
        var it = std.mem.splitScalar(u8, self.name_text(alias), '!');
        while (it.next()) |part| {
            const pid = self.strings.lookup(part) orelse return false;
            const s = self.lookup_sym_with_parent(mod, pid) orelse return false;
            const inst = self.sym_inst(s) orelse return false;
            const in = self.store.insts.items[inst];
            const iparams = AstStore.get_slice(ast.Param, &self.store.params, in.params);
            if (iparams.len > 0) {
                for (AstStore.get_slice(ast.Subst, &self.store.substs, in.substs)) |sub| {
                    if (try self.node_non_leibniz(sub.expr, iparams, mod)) return true;
                }
            }
            mod = self.mod_by_name.get(in.module_name) orelse return false;
        }
        return false;
    }

    fn node_non_leibniz(
        self: *ModelEnv,
        root: NodeId,
        params: []const ast.Param,
        m: ModuleId,
    ) Error!bool {
        assert(root != invalid);
        if (params.len == 0) return false;
        var stack: std.ArrayList([2]u32) = .empty;
        defer stack.deinit(self.gpa);
        try stack.append(self.gpa, .{ root, 0 });
        var visits: u32 = 0;
        while (stack.pop()) |item| : (visits += 1) {
            if (visits > 1 << 16) break;
            const n = item[0];
            const under_non_l = item[1] != 0;
            switch (self.node(n)) {
                .ident => |i| if (under_non_l and i.module_alias == invalid) {
                    for (params) |prm| {
                        if (prm.name == i.name) return true;
                    }
                },
                .op => |o| {
                    const nl = under_non_l or o.kind == .prime or o.kind == .unchanged or
                        o.kind == .enabled;
                    for (self.node_ids(o.args)) |a| {
                        try stack.append(self.gpa, .{ a, @intFromBool(nl) });
                    }
                },
                else => {
                    var kids: std.ArrayList(NodeId) = .empty;
                    defer kids.deinit(self.gpa);
                    try self.node_children(n, &kids);
                    for (kids.items) |k| try stack.append(self.gpa, .{ k, item[1] });
                },
            }
        }
        assert(m < self.mod_syms.items.len);
        return false;
    }

    const SemItem = struct { node: NodeId, lbind: u32, std_mask: u32 };

    fn validate_expr(
        self: *ModelEnv,
        root: NodeId,
        m: ModuleId,
        params: []const ast.Param,
    ) SetupError!void {
        assert(root != invalid);
        assert(m < self.mod_syms.items.len);
        var binds: std.ArrayList(LvlBind) = .empty;
        defer binds.deinit(self.gpa);
        var head: u32 = invalid;
        for (params) |prm| {
            head = try self.lvl_push_bind(
                &binds,
                .{ .kind = .bound, .name = prm.name, .next = head },
            );
        }
        var work: std.ArrayList(SemItem) = .empty;
        defer work.deinit(self.gpa);
        try work.append(self.gpa, .{
            .node = root,
            .lbind = head,
            .std_mask = self.mod_std_mask.items[m],
        });
        var visits: u64 = 0;
        while (work.pop()) |it| : (visits += 1) {
            if (visits > 1 << 20) break;
            try self.validate_expr_step(it, m, params, &binds, &work);
        }
    }

    fn validate_expr_step(
        self: *ModelEnv,
        it: SemItem,
        m: ModuleId,
        params: []const ast.Param,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(SemItem),
    ) SetupError!void {
        assert(it.node != invalid);
        assert(m < self.mod_syms.items.len);
        switch (self.node(it.node)) {
            .ident => |i| try self.validate_ident_use(i.name, i.module_alias, &.{}, it, m, binds),
            .apply => |a| {
                const args = self.node_ids(a.args);
                try self.validate_ident_use(a.op_name, a.module_alias, args, it, m, binds);
                try self.validate_inst_call_levels(a.module_alias, args, m, params);
                for (args) |arg| try work.append(self.gpa, .{
                    .node = arg,
                    .lbind = it.lbind,
                    .std_mask = it.std_mask,
                });
            },
            .op => |o| {
                try self.validate_op_node(o.kind, self.node_ids(o.args), it, m, params, binds);
                for (self.node_ids(o.args)) |arg| try work.append(self.gpa, .{
                    .node = arg,
                    .lbind = it.lbind,
                    .std_mask = it.std_mask,
                });
            },
            .let_in => |l| try self.validate_let_node(l, it, m, params, binds, work),
            .quant => |q| try self.validate_quant_node(q, it, m, params, binds, work),
            .set_map => |sm| try self.sem_push_bounds(
                m,
                it,
                sm.bounds,
                sm.elem,
                invalid,
                binds,
                work,
            ),
            .fcn_def => |fd| try self.sem_push_bounds(
                m,
                it,
                fd.bounds,
                fd.body,
                fd.rec_name,
                binds,
                work,
            ),
            .choose => |c| try self.sem_push_bound1(m, it, c.bound, c.body, binds, work),
            .set_filter => |sf| try self.sem_push_bound1(m, it, sf.bound, sf.pred, binds, work),
            .lambda => |l| try self.sem_push_lambda(l, it, binds, work),
            .temporal_quant => |tq| try self.sem_push_tquant(tq, it, binds, work),
            .except => |ex| try self.validate_except_node(ex, it, work),
            else => {
                var kids: std.ArrayList(NodeId) = .empty;
                defer kids.deinit(self.gpa);
                try self.node_children(it.node, &kids);
                for (kids.items) |k| try work.append(self.gpa, .{
                    .node = k,
                    .lbind = it.lbind,
                    .std_mask = it.std_mask,
                });
            },
        }
    }

    fn validate_except_node(
        self: *ModelEnv,
        ex: @FieldType(ast.Expr, "except"),
        it: SemItem,
        work: *std.ArrayList(SemItem),
    ) SetupError!void {
        assert(ex.base != invalid);
        assert(self.store.nodes.items.len <= std.math.maxInt(u32));
        try work.append(self.gpa, .{
            .node = ex.base,
            .lbind = it.lbind,
            .std_mask = it.std_mask,
        });
        for (AstStore.get_slice(ast.ExceptUpdate, &self.store.except_updates, ex.updates)) |u| {
            if (self.contains_label(u.value)) {
                return self.parse_fail(
                    "Labels inside EXCEPT clauses are not yet implemented.",
                    .{},
                );
            }
            try work.append(self.gpa, .{
                .node = u.value,
                .lbind = it.lbind,
                .std_mask = it.std_mask,
            });
            for (AstStore.get_slice(ast.ExceptPathElem, &self.store.except_paths, u.path)) |ps| {
                if (ps.key_node != invalid) try work.append(self.gpa, .{
                    .node = ps.key_node,
                    .lbind = it.lbind,
                    .std_mask = it.std_mask,
                });
            }
        }
    }

    fn contains_label(self: *const ModelEnv, root: NodeId) bool {
        assert(root != invalid);
        assert(self.store.nodes.items.len <= std.math.maxInt(u32));
        var stack: [64]NodeId = undefined;
        var sp: usize = 0;
        stack[sp] = root;
        sp += 1;
        while (sp > 0) {
            sp -= 1;
            const n = stack[sp];
            if (self.node(n) == .label) return true;
            var kids: [8]NodeId = undefined;
            var kn: usize = 0;
            switch (self.node(n)) {
                .op => |o| for (self.node_ids(o.args)) |a| {
                    if (kn < kids.len) {
                        kids[kn] = a;
                        kn += 1;
                    }
                },
                .if_expr => |ie| {
                    kids[0] = ie.cond;
                    kids[1] = ie.then_br;
                    kids[2] = ie.else_br;
                    kn = 3;
                },
                .let_in => |l| {
                    kids[0] = l.body;
                    kn = 1;
                },
                .apply => |a| for (self.node_ids(a.args)) |arg| {
                    if (kn < kids.len) {
                        kids[kn] = arg;
                        kn += 1;
                    }
                },
                else => {},
            }
            for (kids[0..kn]) |k| {
                if (k != invalid and sp < stack.len) {
                    stack[sp] = k;
                    sp += 1;
                }
            }
        }
        return false;
    }

    fn validate_let_node(
        self: *ModelEnv,
        l: @FieldType(ast.Expr, "let_in"),
        it: SemItem,
        m: ModuleId,
        params: []const ast.Param,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(SemItem),
    ) SetupError!void {
        assert(l.body != invalid);
        var lb = it.lbind;
        var mask = it.std_mask;
        for (AstStore.get_slice(InstId, &self.store.inst_ids, l.insts)) |inst| {
            const in = self.store.insts.items[inst];
            try self.validate_inst(inst, m, params);
            if (in.alias == invalid) {
                mask |= stdlib.std_module_mask(self.strings.get(in.module_name));
            } else {
                lb = try self.lvl_push_bind(binds, .{
                    .kind = .inst_alias,
                    .name = in.alias,
                    .next = lb,
                    .node = inst,
                });
            }
        }
        const defs = AstStore.get_slice(DefId, &self.store.def_ids, l.defs);
        for (defs) |d| {
            const def = self.def_of(d);
            if (!def.is_recursive) continue;
            lb = try self.lvl_push_bind(binds, .{
                .kind = .let_def,
                .name = def.name,
                .next = lb,
                .node = d,
            });
        }
        for (defs) |d| {
            const def = self.def_of(d);
            if (def.inst_id != invalid) {
                try self.validate_inst(def.inst_id, m, params);
            } else if (def.body != invalid) {
                var dlb = lb;
                for (self.def_params(d)) |prm| {
                    dlb = try self.lvl_push_bind(
                        binds,
                        .{ .kind = .bound, .name = prm.name, .next = dlb },
                    );
                }
                try work.append(self.gpa, .{ .node = def.body, .lbind = dlb, .std_mask = mask });
            }
            if (!def.is_recursive) {
                lb = try self.lvl_push_bind(binds, .{
                    .kind = if (def.inst_id != invalid) .inst_alias else .let_def,
                    .name = def.name,
                    .next = lb,
                    .node = d,
                });
            }
        }
        try work.append(self.gpa, .{ .node = l.body, .lbind = lb, .std_mask = mask });
        assert(work.items.len > 0);
    }

    fn validate_quant_node(
        self: *ModelEnv,
        q: @FieldType(ast.Expr, "quant"),
        it: SemItem,
        m: ModuleId,
        params: []const ast.Param,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(SemItem),
    ) SetupError!void {
        assert(q.body != invalid);
        const body_lvl = (try self.eval_level(q.body, invalid, m, params)).level;
        if (body_lvl == 3) {
            for (AstStore.get_slice(ast.Bound, &self.store.bounds, q.bounds)) |b| {
                if (b.set_node == invalid) continue;
                const sl = (try self.eval_level(b.set_node, invalid, m, params)).level;
                if (sl >= 2) return self.parse_fail(
                    "Level error: temporal quantifier bound has action or temporal level.",
                    .{},
                );
            }
        }
        try self.sem_push_bounds(m, it, q.bounds, q.body, invalid, binds, work);
        assert(work.items.len > 0);
    }

    fn sem_push_tquant(
        self: *ModelEnv,
        tq: @FieldType(ast.Expr, "temporal_quant"),
        it: SemItem,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(SemItem),
    ) Error!void {
        assert(tq.body != invalid);
        assert(self.store.nodes.items.len <= std.math.maxInt(u32));
        var lb = it.lbind;
        for (self.str_ids(tq.names)) |nm| {
            lb = try self.lvl_push_bind(binds, .{ .kind = .bound, .name = nm, .next = lb });
        }
        try work.append(self.gpa, .{ .node = tq.body, .lbind = lb, .std_mask = it.std_mask });
    }

    fn sem_push_lambda(
        self: *ModelEnv,
        l: @FieldType(ast.Expr, "lambda"),
        it: SemItem,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(SemItem),
    ) Error!void {
        assert(l.body != invalid);
        assert(self.store.nodes.items.len <= std.math.maxInt(u32));
        var lb = it.lbind;
        for (AstStore.get_slice(ast.Param, &self.store.params, l.params)) |prm| {
            lb = try self.lvl_push_bind(binds, .{ .kind = .bound, .name = prm.name, .next = lb });
        }
        try work.append(self.gpa, .{ .node = l.body, .lbind = lb, .std_mask = it.std_mask });
    }

    fn sem_push_bounds(
        self: *ModelEnv,
        m: ModuleId,
        it: SemItem,
        bounds: RangeSlice,
        body: NodeId,
        rec_name: StrId,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(SemItem),
    ) SetupError!void {
        assert(body != invalid);
        assert(m < self.mod_syms.items.len);
        var lb = it.lbind;
        if (rec_name != invalid) {
            lb = try self.lvl_push_bind(binds, .{ .kind = .bound, .name = rec_name, .next = lb });
        }
        for (AstStore.get_slice(ast.Bound, &self.store.bounds, bounds)) |b| {
            lb = try self.sem_bind_names(m, it, b, lb, binds, work);
        }
        try work.append(self.gpa, .{ .node = body, .lbind = lb, .std_mask = it.std_mask });
        assert(work.items.len > 0);
    }

    fn sem_push_bound1(
        self: *ModelEnv,
        m: ModuleId,
        it: SemItem,
        b: ast.Bound,
        body: NodeId,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(SemItem),
    ) SetupError!void {
        assert(body != invalid);
        assert(m < self.mod_syms.items.len);
        const lb = try self.sem_bind_names(m, it, b, it.lbind, binds, work);
        assert(b.names.len > 0);
        try work.append(self.gpa, .{ .node = body, .lbind = lb, .std_mask = it.std_mask });
    }

    /// Queues bound `b`'s domain set (scoped outside the new binders), then pushes one
    /// binder per bound name onto `lb_in`, rejecting names that shadow a binder or a
    /// declared variable. Returns the extended binder chain.
    fn sem_bind_names(
        self: *ModelEnv,
        m: ModuleId,
        it: SemItem,
        b: ast.Bound,
        lb_in: u32,
        binds: *std.ArrayList(LvlBind),
        work: *std.ArrayList(SemItem),
    ) SetupError!u32 {
        assert(m < self.mod_syms.items.len);
        assert(lb_in == invalid or lb_in < binds.items.len);
        if (b.set_node != invalid) {
            try work.append(self.gpa, .{
                .node = b.set_node,
                .lbind = it.lbind,
                .std_mask = it.std_mask,
            });
        }
        var lb = lb_in;
        for (self.str_ids(b.names)) |nm| {
            if (lvl_lookup(binds.items, lb, nm) != null) return self.parse_fail(
                "Bound variable {s} shadows an existing symbol in scope.",
                .{self.name_text(nm)},
            );
            if (self.var_in_scope_at(m, nm, loc_pos(self.store.loc_of(it.node)))) {
                return self.parse_fail(
                    "Bound variable {s} shadows declared variable.",
                    .{self.name_text(nm)},
                );
            }
            lb = try self.lvl_push_bind(binds, .{ .kind = .bound, .name = nm, .next = lb });
        }
        return lb;
    }

    fn is_module_builtin(self: *const ModelEnv, m: ModuleId, name: StrId) bool {
        assert(m < self.mod_std_mask.items.len);
        assert(name != invalid);
        const bi = self.builtin_names.get(name) orelse builtin_index(self.name_text(name)) orelse
            return self.is_module_community_op(m, name);
        const req = stdlib.builtin_std_mask(bi);
        return req == 0 or (self.mod_std_mask.items[m] & req) == req;
    }

    fn is_module_community_op(self: *const ModelEnv, m: ModuleId, name: StrId) bool {
        assert(m < self.store.modules.items.len);
        assert(name != invalid);
        const op_text = self.name_text(name);
        const mod = self.store.modules.items[m];
        for (self.str_ids(mod.extends)) |ext| {
            const ename = self.strings.get(ext);
            if (community.native(ename, op_text) != null) return true;
            if (stdlib.is_community_module(ename) and self.module_by_name(ext) == null) return true;
        }
        return false;
    }

    fn validate_alias_use(
        self: *ModelEnv,
        name: StrId,
        alias: StrId,
        it: SemItem,
        m: ModuleId,
        binds: *const std.ArrayList(LvlBind),
    ) SetupError!void {
        assert(alias != invalid);
        assert(m < self.mod_syms.items.len);
        const text = self.name_text(alias);
        const head_txt = if (std.mem.indexOfScalar(u8, text, '!')) |i| text[0..i] else text;
        const hid = self.strings.lookup(head_txt) orelse return self.parse_fail(
            "Unknown operator or module alias {s}.",
            .{head_txt},
        );
        if (lvl_lookup(binds.items, it.lbind, hid) != null) return;
        if (self.lookup_sym_with_parent(m, hid) != null) {
            if (self.alias_module(alias, m)) |tmod| {
                if (self.mod_syms.items[tmod].get(name)) |ts| {
                    if (!ts.hidden and !ts.local) return;
                }
                const tn = self.mod_name(tmod);
                if (stdlib.is_std_module(tn) or stdlib.is_community_module(tn)) return;
                if (self.is_module_builtin(tmod, name)) return;
                return self.parse_fail(
                    "Unknown operator {s}!{s}.",
                    .{ text, self.name_text(name) },
                );
            }
            return;
        }
        if (stdlib.is_std_module(head_txt) or stdlib.is_community_module(head_txt)) return;
        return self.parse_fail("Unknown module or instance alias {s}.", .{head_txt});
    }

    fn validate_ident_use(
        self: *ModelEnv,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
        it: SemItem,
        m: ModuleId,
        binds: *const std.ArrayList(LvlBind),
    ) SetupError!void {
        assert(name != invalid);
        assert(m < self.mod_syms.items.len);
        if (alias != invalid) return self.validate_alias_use(name, alias, it, m, binds);
        if (lvl_lookup(binds.items, it.lbind, name) != null) return;
        if (self.lookup_sym_with_parent(m, name)) |s| {
            const is_inst_sym = s.kind == .inst or
                (s.kind == .def and self.def_of(s.id).inst_id != invalid);
            if (is_inst_sym) {
                return self.parse_fail(
                    "Module instance {s} cannot be used as an expression.",
                    .{self.name_text(name)},
                );
            }
            if (args.len > 0 and s.kind == .def) {
                const def = self.def_of(s.id);
                if (def.inst_id == invalid and self.def_params(s.id).len != args.len) {
                    return self.parse_fail(
                        "Operator {s} requires {d} arguments, got {d}.",
                        .{ self.name_text(name), self.def_params(s.id).len, args.len },
                    );
                }
            }
            return;
        }
        const bi = self.builtin_names.get(name) orelse
            builtin_index(self.name_text(name)) orelse {
            if (self.is_module_community_op(m, name)) return;
            return self.parse_fail("Unknown operator {s}.", .{self.name_text(name)});
        };
        const req = stdlib.builtin_std_mask(bi);
        if (req != 0 and (it.std_mask & req) != req and
            !(req == stdlib.std_mask_community_only and self.is_module_community_op(m, name)))
        {
            return self.parse_fail(
                "Operator {s} is not defined (missing EXTENDS).",
                .{self.name_text(name)},
            );
        }
        if (args.len > 0 and stdlib.table[bi].info.arity != args.len) {
            return self.parse_fail(
                "Operator {s} requires {d} arguments, got {d}.",
                .{ self.name_text(name), stdlib.table[bi].info.arity, args.len },
            );
        }
    }

    fn validate_inst_call_levels(
        self: *ModelEnv,
        alias: StrId,
        args: []const NodeId,
        m: ModuleId,
        params: []const ast.Param,
    ) SetupError!void {
        if (alias == invalid or args.len == 0) return;
        assert(m < self.mod_syms.items.len);
        const text = self.name_text(alias);
        if (std.mem.indexOfScalar(u8, text, '!') != null) return;
        const s = self.lookup_sym_with_parent(m, alias) orelse return;
        const inst = self.sym_inst(s) orelse return;
        const in = self.store.insts.items[inst];
        const iparams = AstStore.get_slice(ast.Param, &self.store.params, in.params);
        if (iparams.len == 0 or iparams.len > args.len) return;
        const tm = self.module_by_name(in.module_name) orelse return;
        for (AstStore.get_slice(ast.Subst, &self.store.substs, in.substs)) |sub| {
            const tsym = self.mod_syms.items[tm].get(sub.target) orelse continue;
            if (tsym.kind != .variable) continue;
            for (iparams, 0..) |ip, k| {
                if (self.expr_uses_name(sub.expr, ip.name)) {
                    const al = (try self.eval_level(args[k], invalid, m, params)).level;
                    if (al >= 2) return self.parse_fail(
                        "Level error: variable {s} substituted by action/temporal argument.",
                        .{self.name_text(sub.target)},
                    );
                }
            }
        }
    }

    fn expr_uses_name(self: *const ModelEnv, root: NodeId, name: StrId) bool {
        assert(root != invalid);
        assert(name != invalid);
        var stack: std.ArrayList(NodeId) = .empty;
        defer stack.deinit(self.gpa);
        stack.append(self.gpa, root) catch return false;
        var visits: u32 = 0;
        while (stack.pop()) |n| : (visits += 1) {
            if (visits > 1 << 14) break;
            if (self.node(n) == .ident and self.node(n).ident.module_alias == invalid and
                self.node(n).ident.name == name) return true;
            self.node_children(n, &stack) catch return false;
        }
        return false;
    }

    fn validate_op_node(
        self: *ModelEnv,
        kind: ast.OpKind,
        args: []const NodeId,
        it: SemItem,
        m: ModuleId,
        params: []const ast.Param,
        binds: *const std.ArrayList(LvlBind),
    ) SetupError!void {
        assert(m < self.mod_syms.items.len);
        const req = op_required_std_mask(kind);
        if (req != 0 and (it.std_mask & req) != req) {
            const op_nm = shadowable_op_name(kind);
            const sid = self.strings.lookup(op_nm);
            const shadowed = if (sid) |id|
                (lvl_lookup(binds.items, it.lbind, id) != null or
                    self.lookup_sym_with_parent(m, id) != null)
            else
                false;
            if (!shadowed) return self.parse_fail(
                "Operator {s} is not defined (missing EXTENDS).",
                .{op_nm},
            );
        }
        assert(args.len <= std.math.maxInt(u32));
        switch (kind) {
            .prime => {
                const l = (try self.eval_level(args[0], invalid, m, params)).level;
                if (l >= 2) {
                    return self.parse_fail(
                        "Level error: priming an action or temporal formula.",
                        .{},
                    );
                }
            },
            .always => {
                const a = self.node(args[0]);
                if (!(a == .op and a.op.kind == .box_act)) {
                    const l = (try self.eval_level(args[0], invalid, m, params)).level;
                    if (l == 2) {
                        return self.parse_fail("Level error: [] applied to action formula.", .{});
                    }
                }
            },
            .eventually => {
                const a = self.node(args[0]);
                if (!(a == .op and a.op.kind == .angle_act)) {
                    const l = (try self.eval_level(args[0], invalid, m, params)).level;
                    if (l == 2) {
                        return self.parse_fail("Level error: <> applied to action formula.", .{});
                    }
                }
            },
            .leads_to, .guarantee => {
                const l0 = (try self.eval_level(args[0], invalid, m, params)).level;
                const l1 = (try self.eval_level(args[1], invalid, m, params)).level;
                if (l0 == 2 or l1 == 2) return self.parse_fail(
                    "Level error: temporal operator applied to action formula.",
                    .{},
                );
            },
            else => {},
        }
    }

    // ---------------------------------------------------------------- variables

    fn java_hash(s: []const u8) i64 {
        assert(s.len <= std.math.maxInt(u32));
        var h: i32 = 0;
        for (s) |c| h = h *% 31 +% @as(i32, c);
        const r: i64 = @intCast(h & 0x7fff_ffff);
        assert(r >= 0);
        return r;
    }

    /// TLC's variable order: SANY's symbol table hashes names into a table sized from the number
    /// of symbols in the root module, and TLC numbers variables in bucket order.
    fn setup_vars(self: *ModelEnv) SetupError!void {
        assert(self.cells.items.len >= self.cells_frozen);
        const table = &self.mod_syms.items[self.root_module];
        var count: u64 = 72 + table.count();
        for (self.std_used.items) |sname| count += stdlib.std_symbol_count(
            self.strings.get(sname),
        ) orelse 0;
        var cap: u64 = 11;
        while (count > cap * 3 / 4) cap = cap * 2 + 1;
        var decl: std.ArrayList(StrId) = .empty;
        defer decl.deinit(self.gpa);
        try self.declared_vars(&decl);
        var keys: std.ArrayList(i64) = .empty;
        defer keys.deinit(self.gpa);
        for (decl.items) |v| try keys.append(
            self.gpa,
            @mod(java_hash(self.strings.get(v)), @as(i64, @intCast(cap))),
        );
        var order: std.ArrayList(u32) = .empty;
        defer order.deinit(self.gpa);
        var k: u32 = 0;
        while (k < decl.items.len) : (k += 1) try order.append(self.gpa, k);
        var i: usize = 1;
        while (i < order.items.len) : (i += 1) {
            const x = order.items[i];
            var j = i;
            while (j > 0 and keys.items[order.items[j - 1]] > keys.items[x]) : (j -= 1) {
                order.items[j] = order.items[j - 1];
            }
            order.items[j] = x;
        }
        for (order.items, 0..) |o, idx| {
            try self.vars.append(self.gpa, decl.items[o]);
            try self.var_index.put(self.gpa, decl.items[o], @intCast(idx));
        }
        assert(self.vars.items.len == decl.items.len);
    }

    fn declared_vars(self: *ModelEnv, out: *std.ArrayList(StrId)) SetupError!void {
        assert(self.root_module < self.store.modules.items.len);
        assert(out.items.len == 0);
        var work: std.ArrayList(ModuleId) = .empty;
        defer work.deinit(self.gpa);
        try work.append(self.gpa, self.root_module);
        var k: usize = 0;
        while (k < work.items.len) : (k += 1) {
            const mod = self.store.modules.items[work.items[k]];
            for (self.str_ids(mod.variables)) |v| {
                if (std.mem.indexOfScalar(StrId, out.items, v) == null) try out.append(self.gpa, v);
            }
            for (self.str_ids(mod.extends)) |ext| {
                const em = self.module_by_name(ext) orelse continue;
                if (std.mem.indexOfScalar(
                    ModuleId,
                    work.items,
                    em,
                ) == null) try work.append(self.gpa, em);
            }
        }
        assert(out.items.len <= std.math.maxInt(u16));
    }

    // ---------------------------------------------------------------- constants

    fn setup_constants(self: *ModelEnv) SetupError!void {
        assert(self.cells.items.len >= self.cells_frozen);
        var aliases: std.ArrayList(ast.CfgConst) = .empty;
        defer aliases.deinit(self.gpa);
        var ops: std.ArrayList(ast.CfgConst) = .empty;
        defer ops.deinit(self.gpa);
        for (self.cfg.constants.items) |c| {
            if (c.kind == .override_op) {
                if (try self.names_constant(c)) {
                    try aliases.append(self.gpa, c);
                } else try ops.append(self.gpa, c);
            } else if (c.kind != .op_table) {
                try self.apply_cfg_constant(c);
            }
        }
        try self.apply_cfg_op_tables();
        for (ops.items) |c| try self.apply_cfg_constant(c);
        try self.apply_constant_aliases(aliases.items);
        try self.check_missing_constants();
        self.consts_ready = true;
        try self.eval_const_overrides();
        assert(self.consts_ready);
    }

    fn check_missing_constants(self: *ModelEnv) SetupError!void {
        assert(self.root_module < self.mod_syms.items.len);
        const table = &self.mod_syms.items[self.root_module];
        var it = table.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.kind != .constant or entry.value_ptr.hidden) continue;
            if (self.const_vals.contains(entry.key_ptr.*)) continue;
            return self.config_fail(
                "The constant parameter {s} is not assigned a value by the configuration file.",
                .{self.name_text(entry.key_ptr.*)},
            );
        }
        assert(self.const_vals.count() <= table.count());
    }

    /// Groups `CONSTANT F(0) = 1 F(1) = 2` entries by `(module, name)` into `const_op_entries`.
    fn apply_cfg_op_tables(self: *ModelEnv) SetupError!void {
        assert(self.const_op_entries.items.len == 0);
        const cs = self.cfg.constants.items;
        var visited = try self.gpa.alloc(bool, cs.len);
        defer self.gpa.free(visited);
        @memset(visited, false);
        for (cs, 0..) |c, i| {
            if (c.kind != .op_table or visited[i]) continue;
            const start: u32 = @intCast(self.const_op_entries.items.len);
            for (cs[i..], i..) |c2, j| {
                if (c2.kind != .op_table or visited[j]) continue;
                if (c2.name != c.name or c2.module_name != c.module_name) continue;
                visited[j] = true;
                const astart: u32 = @intCast(self.const_op_vals.items.len);
                const slice = self.cfg.const_items.items[c2.items.start..][0..c2.items.len];
                assert(slice.len >= 2);
                for (slice[0 .. slice.len - 1]) |arg_item| {
                    try self.const_op_vals.append(self.gpa, try self.cfg_item_val(arg_item));
                }
                const rhs = try self.cfg_item_val(slice[slice.len - 1]);
                try self.const_op_entries.append(self.gpa, .{
                    .args_start = astart,
                    .arity = @intCast(slice.len - 1),
                    .val = rhs,
                });
            }
            const len: u32 = @as(u32, @intCast(self.const_op_entries.items.len)) - start;
            try self.apply_cfg_constant_as(c, .{ .table_start = start, .table_len = len });
        }
    }

    fn cfg_item_val(self: *ModelEnv, item: ast.CfgConstVal) SetupError!ValueId {
        assert(self.pool.consistent());
        const v = switch (item) {
            .int_val => |x| try self.pool.mk_int(x),
            .bool_val => |x| self.pool.mk_bool(x),
            .str_val => |x| try self.pool.mk_str(x),
            .model_val => |x| try self.pool.mk_model(x),
            .set_vals => |r| try self.cfg_set(r),
        };
        const kept = try self.pool.promote(v);
        assert(!ValuePool.is_scratch(kept));
        return kept;
    }

    /// Validates and eagerly caches 0-arity `CONSTANT C <- Def` overrides (K3).
    fn eval_const_overrides(self: *ModelEnv) SetupError!void {
        assert(self.consts_ready);
        self.ctx.in_const_setup = true;
        defer self.ctx.in_const_setup = false;
        var it = self.const_vals.iterator();
        while (it.next()) |entry| {
            const ov = entry.value_ptr.*;
            if (ov.def == invalid or ov.val != none) continue;
            if (self.def_params(ov.def).len != 0) continue;
            const env = self.over_env(ov);
            const lvl = try self.def_level_in(ov.def, env);
            if (lvl > 0) return self.config_fail(
                "The configuration file substitutes constant {s} with non-constant {s}.",
                .{ self.name_text(entry.key_ptr.*), self.name_text(self.def_of(ov.def).name) },
            );
            const body = self.def_of(ov.def).body;
            if (body == invalid) continue;
            const sc = self.over_scope(ov);
            const key = (@as(u64, ov.def) << 32) | sc;
            if (self.def_cache.contains(key)) continue;
            const v = self.eval(body, env) catch |err| switch (err) {
                error.EvalFailed => {
                    self.abort();
                    return error.ConfigFailed;
                },
                else => |e| return e,
            };
            if (!self.def_impure.items[ov.def]) {
                const kept = self.pool.promote(v) catch |err| switch (err) {
                    error.EvalFailed => continue,
                    else => |e| return e,
                };
                try self.def_cache.put(self.gpa, key, kept);
            }
        }
        assert(self.frames.items.len == 0);
    }

    /// Whether `c` is `C <- D` with D a CONSTANT of the root module (not an operator).
    fn names_constant(self: *ModelEnv, c: ast.CfgConst) SetupError!bool {
        assert(self.cells.items.len >= self.cells_frozen);
        if (c.kind != .override_op) return false;
        assert(c.override_name != invalid);
        const r0: Res = .{ .kind = .missing, .name = c.override_name };
        const r = try self.scope_res(r0, self.root_scope);
        return r.kind == .sym and r.sym.kind == .constant;
    }

    /// `C <- D` with D a CONSTANT: C takes the value the configuration gives D (TLC substitutes
    /// the constant's value), resolved after every plain assignment, in rounds for chains.
    fn apply_constant_aliases(self: *ModelEnv, aliases: []ast.CfgConst) SetupError!void {
        assert(aliases.len <= self.cfg.constants.items.len);
        var left = aliases.len;
        var done = try self.gpa.alloc(bool, aliases.len);
        defer self.gpa.free(done);
        @memset(done, false);
        var round: usize = 0;
        while (left > 0) : (round += 1) {
            assert(round <= aliases.len);
            var progress = false;
            for (aliases, 0..) |c, k| {
                if (done[k]) continue;
                const ov = self.const_vals.get(c.override_name) orelse continue;
                try self.apply_cfg_constant_as(c, ov);
                done[k] = true;
                left -= 1;
                progress = true;
            }
            if (!progress) {
                const stuck = for (aliases, 0..) |c, k| {
                    if (!done[k]) break c;
                } else unreachable;
                return self.config_fail(
                    "The configuration substitutes for {s} with the constant {s}, which it " ++
                        "gives no value.",
                    .{ self.name_text(stuck.name), self.name_text(stuck.override_name) },
                );
            }
        }
        assert(left == 0);
    }

    fn apply_cfg_constant(self: *ModelEnv, c: ast.CfgConst) SetupError!void {
        assert(c.name != invalid);
        assert(c.kind != .override_op or c.override_name != invalid);
        return self.apply_cfg_constant_as(c, null);
    }

    /// Applies one configuration constant; `given` is the override to use instead of the one
    /// the entry itself describes.
    fn apply_cfg_constant_as(self: *ModelEnv, c: ast.CfgConst, given: ?Override) SetupError!void {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(given == null or c.kind == .override_op or c.kind == .op_table);
        const sym = try self.resolve_cfg_target(c) orelse return;
        var ov: Override = if (given) |g|
            g
        else if (c.kind == .override_op)
            try self.cfg_override_target(c)
        else
            .{ .val = try self.cfg_value(c) };
        if (sym.kind == .def) {
            if (c.kind == .override_op and c.module_name == invalid) {
                if (sym.scope != invalid and self.store.insts.items[sym.scope].substs.len > 0) {
                    ov.root_only = true;
                } else {
                    ov.skip_qualified = true;
                }
            }
            if (c.kind != .override_op and c.kind != .op_table and ov.val != none) {
                ov.from_def = true;
            }
        }
        switch (sym.kind) {
            .constant => try self.const_vals.put(self.gpa, c.name, ov),
            .def => try self.def_over.put(self.gpa, sym.id, ov),
            .builtin => {
                try self.builtin_over.put(self.gpa, sym.id, ov);
                self.note_shadowed(self.root_module, c.name);
            },
            .variable => return self.config_fail(
                "The configuration assigns a value to the variable {s}.",
                .{self.name_text(c.name)},
            ),
            .inst => return self.config_fail(
                "The configuration assigns a value to the instance {s}.",
                .{self.name_text(c.name)},
            ),
        }
        assert(ov.val != none or ov.def != invalid or ov.builtin != invalid or ov.table_len > 0);
    }

    fn resolve_cfg_target(self: *ModelEnv, c: ast.CfgConst) SetupError!?Sym {
        assert(c.name != invalid);
        var mid = self.root_module;
        var std_mod_target = false;
        if (c.module_name != invalid) {
            if (self.module_by_name(c.module_name)) |m| {
                mid = m;
            } else if (stdlib.is_std_module(self.name_text(c.module_name))) {
                std_mod_target = true;
            } else {
                return self.config_fail(
                    "The configuration names the unknown module {s}.",
                    .{self.name_text(c.module_name)},
                );
            }
        }
        if (!std_mod_target) {
            if (self.mod_syms.items[mid].get(c.name)) |s| {
                if (c.module_name == invalid and s.hidden) return null;
                return s;
            }
        }
        const bi = self.builtin_names.get(c.name) orelse builtin_index(self.name_text(c.name));
        if (c.kind == .override_op or std_mod_target) {
            if (bi) |b| return Sym{ .kind = .builtin, .id = b };
            return self.config_fail(
                "The constant parameter {s} is not a constant or operator of the specification.",
                .{self.name_text(c.name)},
            );
        }
        assert(mid < self.mod_syms.items.len);
        return null;
    }

    /// The definition (or overridden value/builtin) that `c.name <- c.override_name` substitutes.
    fn cfg_override_target(self: *ModelEnv, c: ast.CfgConst) SetupError!Override {
        assert(c.kind == .override_op);
        assert(c.override_name != invalid);
        const r0: Res = .{ .kind = .missing, .name = c.override_name };
        const r = try self.scope_res(r0, self.root_scope);
        if (r.kind == .missing) {
            const bi = self.builtin_names.get(c.override_name) orelse
                builtin_index(self.name_text(c.override_name));
            if (bi) |b| return .{ .builtin = b };
            return self.config_fail(
                "The configuration file substitutes for {s} with the undefined identifier {s}.",
                .{ self.name_text(c.name), self.name_text(c.override_name) },
            );
        }
        if (r.kind == .builtin) return .{ .builtin = r.builtin };
        if (r.kind != .sym or r.sym.kind != .def or self.def_of(r.sym.id).inst_id != invalid) {
            return self.config_fail(
                "The substitution for {s} is not an operator.",
                .{self.name_text(c.name)},
            );
        }
        if (self.def_over.get(r.sym.id)) |ov| return ov;
        return .{ .def = r.sym.id, .scope = r.scope };
    }

    /// The permanent value of a configuration constant (nested sets built bottom-up).
    fn cfg_value(self: *ModelEnv, c: ast.CfgConst) SetupError!ValueId {
        assert(self.cells.items.len >= self.cells_frozen);
        const p = &self.pool;
        const v = switch (c.kind) {
            .int_val => try p.mk_int(c.int_val),
            .bool_val => p.mk_bool(c.bool_val),
            .str_val => try p.mk_str(c.str_val),
            .model_val => try p.mk_model(c.str_val),
            .set_vals, .model_set_typed => try self.cfg_set(c.items),
            .override_op, .op_table => unreachable,
        };
        const kept = try p.promote(v);
        assert(!ValuePool.is_scratch(kept));
        return kept;
    }

    fn cfg_set(self: *ModelEnv, outer: RangeSlice) SetupError!ValueId {
        assert(@as(u64, outer.start) + outer.len <= std.math.maxInt(u32));
        const items = &self.cfg.const_items;
        var stack: std.ArrayList(u32) = .empty;
        defer stack.deinit(self.gpa);
        var vals: std.ArrayList(ValueId) = .empty;
        defer vals.deinit(self.gpa);
        try stack.appendSlice(self.gpa, &.{ outer.start, outer.len, 0, @intCast(vals.items.len) });
        var guard: u32 = 0;
        while (stack.items.len > 0) : (guard += 1) {
            if (guard > 1 << 24) return self.config_fail(
                "The configuration value is too large.",
                .{},
            );
            const len = stack.items.len;
            const start = stack.items[len - 4];
            const count = stack.items[len - 3];
            const k = stack.items[len - 2];
            const vbase = stack.items[len - 1];
            if (k == count) {
                const set = try self.pool.mk_set(vals.items[vbase..]);
                vals.shrinkRetainingCapacity(vbase);
                try vals.append(self.gpa, set);
                stack.shrinkRetainingCapacity(len - 4);
                continue;
            }
            stack.items[len - 2] = k + 1;
            const item = items.items[start + k];
            switch (item) {
                .int_val => |x| try vals.append(self.gpa, try self.pool.mk_int(x)),
                .bool_val => |x| try vals.append(self.gpa, self.pool.mk_bool(x)),
                .str_val => |x| try vals.append(self.gpa, try self.pool.mk_str(x)),
                .model_val => |x| try vals.append(self.gpa, try self.pool.mk_model(x)),
                .set_vals => |r| try stack.appendSlice(
                    self.gpa,
                    &.{ r.start, r.len, 0, @intCast(vals.items.len) },
                ),
            }
        }
        assert(vals.items.len == 1);
        return vals.items[0];
    }

    // ---------------------------------------------------------------- spec

    const RootDef = struct { def: DefId, env: u32 };

    /// The definition the configuration names, honoring cfg `<-` overrides with cycle checks.
    fn root_def(self: *ModelEnv, name: StrId, what: []const u8) SetupError!RootDef {
        assert(name != invalid);
        assert(self.root_scope != invalid);
        const r = try self.scope_res(.{ .kind = .missing, .name = name }, self.root_scope);
        if (r.kind == .missing) {
            return self.config_fail(
                "The {s} {s} specified in the configuration file\nis not defined in t" ++
                    "he specification.",
                .{ what, self.name_text(name) },
            );
        }
        if (r.kind != .sym or r.sym.kind != .def or self.def_of(r.sym.id).inst_id != invalid) {
            return self.config_fail(
                "The {s} {s} specified in the configuration file\nis not a defined operator.",
                .{ what, self.name_text(name) },
            );
        }
        var d = r.sym.id;
        var sc = r.scope;
        var hops: u32 = 0;
        while (self.def_over.get(d)) |ov| : (hops += 1) {
            if (hops >= hops_max) return self.config_fail(
                "Circular configuration override for {s}.",
                .{self.name_text(name)},
            );
            if (ov.def == invalid) return self.config_fail(
                "The {s} {s} specified in the configuration file\nwas overridden by a value.",
                .{ what, self.name_text(name) },
            );
            d = ov.def;
            sc = self.over_scope(ov);
        }
        return .{ .def = d, .env = self.scopes.items[sc].root };
    }

    fn setup_spec(self: *ModelEnv) SetupError!void {
        assert(self.cells.items.len >= self.cells_frozen);
        const cfg = self.cfg;
        if (cfg.check_deadlock) |cd| self.check_deadlock = cd;
        if (cfg.spec_name != invalid) {
            const d = try self.root_def(cfg.spec_name, "specification");
            if (self.def_params(d.def).len > 0) return self.config_fail(
                "The specification {s} cannot take arguments.",
                .{self.name_text(cfg.spec_name)},
            );
            try self.process_spec(self.def_of(d.def).body, d.env, cfg.spec_name);
        } else {
            if (cfg.init_name != invalid) {
                const d = try self.root_def(cfg.init_name, "initial predicate");
                if (self.def_params(d.def).len > 0) return self.config_fail(
                    "The initial predicate {s} cannot take arguments.",
                    .{self.name_text(cfg.init_name)},
                );
                try self.init_preds.append(
                    self.gpa,
                    .{ .name = cfg.init_name, .node = self.def_of(d.def).body, .env = d.env },
                );
            }
            if (cfg.next_name != invalid) {
                const d = try self.root_def(cfg.next_name, "next-state relation");
                if (self.def_params(d.def).len > 0) return self.config_fail(
                    "The next-state relation {s} cannot take arguments.",
                    .{self.name_text(cfg.next_name)},
                );
                try self.split_next(self.def_of(d.def).body, d.env, cfg.next_name);
            }
        }
        const wants_init = cfg.init_name != invalid or
            (cfg.spec_name != invalid and !self.has_next);
        if (self.init_preds.items.len == 0 and wants_init) {
            return self.config_fail("The specification has no initial predicate.", .{});
        }
        assert(self.root_scope != invalid);
    }

    /// Splits a SPECIFICATION formula into initial predicates, the next-state relation and
    /// fairness conditions (an explicit worklist: definitions are expanded in place).
    fn process_spec(self: *ModelEnv, root: NodeId, env0: u32, name0: StrId) SetupError!void {
        assert(root != invalid);
        var work: std.ArrayList(u32) = .empty;
        defer work.deinit(self.gpa);
        try work.appendSlice(self.gpa, &.{ root, env0, name0 });
        var next_seen = false;
        var guard: u32 = 0;
        while (work.items.len > 0) : (guard += 1) {
            if (guard > 1 << 20) return self.config_fail(
                "The specification is too deeply nested.",
                .{},
            );
            const name = work.pop().?;
            const env = work.pop().?;
            const n = work.pop().?;
            switch (self.node(n)) {
                .let_in => |l| try work.appendSlice(
                    self.gpa,
                    &.{ l.body, try self.bind_let(l.defs, l.insts, env), name },
                ),
                .label => |lb| try work.appendSlice(self.gpa, &.{ lb.body, env, name }),
                .subexpr => {
                    const sub = try self.resolve_subexpr(n, env);
                    try work.appendSlice(self.gpa, &.{ sub.node, sub.env, name });
                },
                .ident, .apply => {
                    if (try self.expand_goal(n, env)) |exp| {
                        const lvl = try self.level_of(exp.node, exp.env);
                        if (lvl <= 1) {
                            try self.spec_const_or_init(exp.node, exp.env, exp.name, lvl);
                        } else try work.appendSlice(self.gpa, &.{ exp.node, exp.env, exp.name });
                        continue;
                    }
                    try self.spec_conjunct(n, env, name, &next_seen);
                },
                .op => |o| {
                    if (o.kind == .and_op or o.kind == .conj_list) {
                        const args = self.node_ids(o.args);
                        var k = args.len;
                        while (k > 0) {
                            k -= 1;
                            try work.appendSlice(self.gpa, &.{ args[k], env, name });
                        }
                        continue;
                    }
                    try self.spec_conjunct(n, env, name, &next_seen);
                },
                else => try self.spec_conjunct(n, env, name, &next_seen),
            }
        }
        assert(work.items.len == 0);
    }

    fn spec_const_or_init(
        self: *ModelEnv,
        n: NodeId,
        env: u32,
        name: StrId,
        lvl: u8,
    ) SetupError!void {
        assert(n != invalid);
        assert(lvl <= 1);
        if (lvl == 0) {
            const v = self.eval(n, env) catch |err| switch (err) {
                error.EvalFailed => {
                    self.abort();
                    return error.ConfigFailed;
                },
                else => |e| return e,
            };
            if (self.pool.tag(v) != .bool_v) return self.config_fail(
                "A constant conjunct of the specification is not a boolean.",
                .{},
            );
            if (!self.pool.bool_of(v)) return self.config_fail(
                "The specification is trivially false.",
                .{},
            );
            return;
        }
        try self.init_preds.append(self.gpa, .{ .name = name, .node = n, .env = env });
    }

    fn spec_conjunct(
        self: *ModelEnv,
        n: NodeId,
        env: u32,
        name: StrId,
        next_seen: *bool,
    ) SetupError!void {
        assert(n != invalid);
        const e = self.node(n);
        if (e == .ident) {
            const res = try self.resolve_ref(e.ident.name, e.ident.module_alias, env, &.{});
            if (res.kind == .sym and res.sym.kind == .variable) {
                return self.config_fail(
                    "The specification cannot be the bare variable {s}.",
                    .{self.name_text(e.ident.name)},
                );
            }
        }
        if (e == .op and e.op.kind == .always) {
            const arg = self.node_ids(e.op.args)[0];
            const ae = self.node(arg);
            if (ae == .op and ae.op.kind == .box_act) {
                if (next_seen.*) return self.config_fail(
                    "TLC cannot handle a specification with more than one next-state " ++
                        "relation ([][Next]_v conjunct).",
                    .{},
                );
                next_seen.* = true;
                const box_args = self.node_ids(ae.op.args);
                try self.check_box_subscript(box_args[1], env);
                const next_node = box_args[0];
                const ne = self.node(next_node);
                const nn = if (ne == .ident) ne.ident.name else name;
                return self.split_next(next_node, env, nn);
            }
            if (!(ae == .op and (ae.op.kind == .eventually or ae.op.kind == .wf or
                ae.op.kind == .sf)))
            {
                return self.fail(
                    "TLC cannot handle the temporal formula [](...) in SPECIFICATION.",
                    .{},
                );
            }
        }
        const lvl = try self.level_of(n, env);
        if (lvl <= 1) return self.spec_const_or_init(n, env, name, lvl);
        if (lvl == 3) return self.fairness.append(
            self.gpa,
            .{ .name = name, .node = n, .env = env },
        );
        assert(lvl == 2);
        return self.config_fail(
            "TLC cannot handle a conjunct of the specification that is an action form" ++
                "ula outside [][...]_v.",
            .{},
        );
    }

    /// Expands the subscript `v` of `[][Next]_v` during setup so cyclic subscript redefinitions
    /// (such as `CONSTANT vars <- ReDefVars` where `ReDefVars == <<vars, z>>`) overflow in setup,
    /// matching TLC's `SpecProcessor`.
    fn check_box_subscript(self: *ModelEnv, root: NodeId, env0: u32) SetupError!void {
        assert(root != invalid);
        assert(env0 < self.cells.items.len);
        const Item = struct { node: NodeId, env: u32, depth: u32 };
        var stack: std.ArrayList(Item) = .empty;
        defer stack.deinit(self.gpa);
        try stack.append(self.gpa, .{ .node = root, .env = env0, .depth = 0 });
        var steps: u32 = 0;
        while (stack.pop()) |it| : (steps += 1) {
            if (it.depth >= 256) return self.fail(
                "Stack overflow while evaluating the specification (recursion too deep).",
                .{},
            );
            if (steps >= 4096) break;
            switch (self.node(it.node)) {
                .op => |o| {
                    for (self.node_ids(o.args)) |el| {
                        try stack.append(self.gpa, .{
                            .node = el,
                            .env = it.env,
                            .depth = it.depth,
                        });
                    }
                },
                .let_in => |l| try stack.append(self.gpa, .{
                    .node = l.body,
                    .env = try self.bind_let(l.defs, l.insts, it.env),
                    .depth = it.depth,
                }),
                .label => |lb| try stack.append(self.gpa, .{
                    .node = lb.body,
                    .env = it.env,
                    .depth = it.depth,
                }),
                .subexpr => {
                    const sub = try self.resolve_subexpr(it.node, it.env);
                    try stack.append(self.gpa, .{
                        .node = sub.node,
                        .env = sub.env,
                        .depth = it.depth + 1,
                    });
                },
                .ident, .apply => if (try self.expand_goal(it.node, it.env)) |exp| {
                    try stack.append(self.gpa, .{
                        .node = exp.node,
                        .env = exp.env,
                        .depth = it.depth + 1,
                    });
                },
                else => {},
            }
        }
    }

    pub const Expansion = struct { node: NodeId, env: u32, name: StrId, def: DefId };

    /// A use of a user definition (with its arguments bound) as the definition's body, or null.
    /// Configuration overrides by an operator expand to the overriding definition.
    fn expand_def(self: *ModelEnv, n: NodeId, env: u32) Error!?Expansion {
        assert(n != invalid);
        const name, const alias, const args_r = switch (self.node(n)) {
            .ident => |i| .{ i.name, i.module_alias, RangeSlice{} },
            .apply => |a| .{ a.op_name, a.module_alias, a.args },
            else => return null,
        };
        const all = self.node_ids(args_r);
        const res = try self.resolve_ref(name, alias, env, all);
        if (res.kind != .sym) return null;
        const args = all[res.skip..];
        var d: DefId = invalid;
        var denv: u32 = invalid;
        if (self.res_override_in(res, self.scope_of(env), alias != invalid)) |ov| {
            if (ov.def == invalid) return null;
            d = ov.def;
            denv = self.over_env(ov);
        } else if (res.sym.kind == .def) {
            d = res.sym.id;
            denv = self.scopes.items[res.scope].root;
        } else return null;
        const def = self.def_of(d);
        if (def.inst_id != invalid or def.body == invalid) return null;
        if (self.def_params(d).len != args.len) return null;
        const benv = try self.bind_args(d, denv, args, env);
        assert(benv < self.cells.items.len);
        return .{ .node = def.body, .env = benv, .name = name, .def = d };
    }

    /// Splits the next-state relation into actions (disjuncts, \E over constant sets, and
    /// definitions applied to constant arguments), in TLC's order.
    fn split_next(self: *ModelEnv, root: NodeId, env0: u32, name0: StrId) SetupError!void {
        assert(root != invalid);
        self.has_next = true;
        self.next_root = .{ .name = name0, .node = root, .env = env0 };
        var work: std.ArrayList(u32) = .empty;
        defer work.deinit(self.gpa);
        try work.appendSlice(self.gpa, &.{ root, env0, name0, invalid });
        var guard: u32 = 0;
        while (work.items.len > 0) : (guard += 1) {
            if (guard > 1 << 22) return self.config_fail(
                "The next-state relation is too large to split.",
                .{},
            );
            const def = work.pop().?;
            const name = work.pop().?;
            const env = work.pop().?;
            const n = work.pop().?;
            if (try self.split_one(n, env, name, &work)) continue;
            try self.add_action(n, env, name, def);
        }
        assert(work.items.len == 0);
    }

    fn split_one(
        self: *ModelEnv,
        n: NodeId,
        env: u32,
        name: StrId,
        work: *std.ArrayList(u32),
    ) SetupError!bool {
        assert(n != invalid);
        assert(env < self.cells.items.len);
        switch (self.node(n)) {
            .let_in => |l| {
                try work.appendSlice(
                    self.gpa,
                    &.{ l.body, try self.bind_let(l.defs, l.insts, env), name, invalid },
                );
                return true;
            },
            .label => |lb| {
                try work.appendSlice(self.gpa, &.{ lb.body, env, name, invalid });
                return true;
            },
            .subexpr => {
                const sub = self.resolve_subexpr(n, env) catch return false;
                try work.appendSlice(self.gpa, &.{ sub.node, sub.env, name, invalid });
                return true;
            },
            .ident, .apply => {
                const ne = self.node(n);
                const args: RangeSlice = if (ne == .apply) ne.apply.args else .{};
                for (self.node_ids(args)) |a| {
                    if (try self.level_of(a, env) != 0) return false;
                }
                const exp = (self.expand_goal(n, env) catch return false) orelse return false;
                try work.appendSlice(self.gpa, &.{ exp.node, exp.env, exp.name, exp.def });
                return true;
            },
            .op => |o| {
                if (o.kind != .or_op and o.kind != .disj_list) return false;
                const args = self.node_ids(o.args);
                var k = args.len;
                while (k > 0) {
                    k -= 1;
                    try work.appendSlice(self.gpa, &.{ args[k], env, name, invalid });
                }
                return true;
            },
            .quant => |q| {
                if (q.is_forall) return false;
                return self.split_exists(q.bounds, q.body, env, name, work);
            },
            else => return false,
        }
    }

    fn split_exists(
        self: *ModelEnv,
        bounds: RangeSlice,
        body: NodeId,
        env: u32,
        name: StrId,
        work: *std.ArrayList(u32),
    ) SetupError!bool {
        assert(@as(u64, bounds.start) + bounds.len <= std.math.maxInt(u32));
        if (self.symbolic_setup and try self.symbolic_skip_exists_split(bounds, env)) return false;
        var envs: std.ArrayList(u32) = .empty;
        defer envs.deinit(self.gpa);
        self.all_bindings(bounds, env, &envs) catch |err| switch (err) {
            error.EvalFailed => {
                self.abort();
                return false;
            },
            else => |x| return x,
        };
        if (envs.items.len == 0) return false;
        var k = envs.items.len;
        while (k > 0) {
            k -= 1;
            try work.appendSlice(self.gpa, &.{ body, envs.items[k], name, invalid });
        }
        assert(envs.items.len > 0);
        return true;
    }

    fn symbolic_skip_exists_split(self: *ModelEnv, bounds: RangeSlice, env: u32) SetupError!bool {
        assert(self.symbolic_setup);
        assert(@as(u64, bounds.start) + bounds.len <= self.store.bounds.items.len);
        for (AstStore.get_slice(ast.Bound, &self.store.bounds, bounds)) |b| {
            if (b.set_node == invalid) return true;
            const s = self.eval(b.set_node, env) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => {
                    self.abort();
                    return true;
                },
            };
            if (!self.pool.is_set(s)) return true;
            const sz = self.pool.known_size(s);
            if (sz < 0 or sz > 16) return true;
        }
        return false;
    }

    /// The environments of every binding of `bounds` (first bound variable fastest).
    fn all_bindings(
        self: *ModelEnv,
        bounds: RangeSlice,
        env: u32,
        out: *std.ArrayList(u32),
    ) Error!void {
        assert(@as(u64, bounds.start) + bounds.len <= std.math.maxInt(u32));
        const base: u32 = @intCast(self.aux.items.len);
        defer self.aux.shrinkRetainingCapacity(base);
        for (AstStore.get_slice(ast.Bound, &self.store.bounds, bounds), 0..) |b, k| {
            if (b.set_node == invalid) return self.fail(
                "TLC cannot handle unbounded quantification.",
                .{},
            );
            const s = try self.eval(b.set_node, env);
            try self.add_binders(bounds.start + @as(u32, @intCast(k)), s);
        }
        const count: u32 = (@as(u32, @intCast(self.aux.items.len)) - base) / binder_width;
        if (!self.binders_start(base, count)) return;
        var guard: u64 = 0;
        while (true) : (guard += 1) {
            assert(guard < 1 << 40);
            try out.append(self.gpa, try self.binders_env(base, count, env));
            if (!self.binders_next(base, count, true)) break;
        }
    }

    fn add_action(self: *ModelEnv, n: NodeId, env: u32, name: StrId, def: DefId) SetupError!void {
        assert(n != invalid);
        const start: u32 = @intCast(self.texts.items.len);
        if (def != invalid and self.def_params(def).len > 0) {
            try self.texts.append(self.gpa, '(');
            for (self.def_params(def), 0..) |prm, k| {
                if (k > 0) try self.texts.append(self.gpa, ',');
                try self.param_text(env, prm.name);
            }
            try self.texts.append(self.gpa, ')');
        }
        const len: u32 = @as(u32, @intCast(self.texts.items.len)) - start;
        try self.actions.append(
            self.gpa,
            .{ .name = name, .params_start = start, .params_len = len, .node = n, .env = env },
        );
        assert(self.actions.items.len > 0);
    }

    fn param_text(self: *ModelEnv, env: u32, name: StrId) SetupError!void {
        assert(env < self.cells.items.len);
        const c = self.lookup_local(env, name) orelse return self.texts.append(self.gpa, '?');
        const cell = self.cells.items[c];
        var v: ValueId = none;
        if (cell.kind == .val) v = cell.a;
        if (cell.kind == .thunk) {
            v = self.eval(cell.a, cell.b) catch |err| switch (err) {
                error.EvalFailed => blk: {
                    self.abort();
                    break :blk none;
                },
                else => |x| return x,
            };
        }
        if (v == none) return self.texts.append(self.gpa, '?');
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        try self.pool.format_value(v, &buf);
        try self.texts.appendSlice(self.gpa, buf.items);
        assert(buf.items.len > 0);
    }

    fn check_const_pred(self: *ModelEnv, p: Pred, what: []const u8) SetupError!bool {
        assert(p.node != invalid);
        assert(p.env < self.cells.items.len);
        const mod = self.scopes.items[self.scope_of(p.env)].module;
        const info = try self.eval_level_opts(p.node, p.env, mod, &.{}, true);
        if (info.level != 0 or info.impure) return false;
        const v = self.eval_const_bounded(p.node, p.env, false, 1 << 20) catch |err| switch (err) {
            error.EvalFailed => {
                self.ctx.assert_failed = false;
                self.pool.err_msg.clearRetainingCapacity();
                return false;
            },
            else => return err,
        };
        if (self.pool.tag(v) != .bool_v) return false;
        if (self.pool.bool_of(v)) return true;
        return self.config_fail(
            "The {s} of {s} is equal to FALSE",
            .{ what, self.name_text(p.name) },
        );
    }

    fn named_pred(self: *ModelEnv, name: StrId, what: []const u8, max_level: u8) SetupError!Pred {
        assert(name != invalid);
        const rd = try self.root_def(name, what);
        const d = rd.def;
        if (self.def_of(d).is_sequent or self.def_of(d).body == invalid) {
            return self.config_fail(
                "The theorem {s} cannot be checked as an {s}.",
                .{ self.name_text(name), what },
            );
        }
        if (self.def_params(d).len > 0) return self.config_fail(
            "The {s} {s} cannot take arguments.",
            .{ what, self.name_text(name) },
        );
        if (try self.def_level_in(d, rd.env) > max_level) {
            return self.config_fail(
                "The {s} {s} is not a state predicate (it has primed variables or tem" ++
                    "poral operators).",
                .{ what, self.name_text(name) },
            );
        }
        assert(self.def_of(d).body != invalid);
        return .{ .name = name, .node = self.def_of(d).body, .env = rd.env };
    }

    fn setup_named_preds(self: *ModelEnv) SetupError!void {
        assert(self.cells.items.len >= self.cells_frozen);
        const cfg = self.cfg;
        for (cfg.invariants.items) |n| {
            const p = try self.named_pred(n, "invariant", 1);
            _ = try self.check_const_pred(p, "invariant");
            try self.invariants.append(self.gpa, p);
        }
        for (cfg.constraints.items) |n| try self.constraints.append(
            self.gpa,
            try self.named_pred(n, "constraint", 1),
        );
        for (cfg.action_constraints.items) |n| {
            try self.action_constraints.append(
                self.gpa,
                try self.named_pred(n, "action constraint", 2),
            );
        }
        if (cfg.view != invalid) self.view = try self.named_pred(cfg.view, "view", 1);
        // TLC resolves ALIAS lazily during trace printing and records _ALIASEvalError on failure
        // rather than failing model setup with exit 151.
        if (cfg.alias != invalid) {
            self.alias = self.named_pred(cfg.alias, "alias", 2) catch |err| switch (err) {
                error.ConfigFailed => blk: {
                    self.pool.err_msg.clearRetainingCapacity();
                    break :blk null;
                },
                else => return err,
            };
        }
        if (cfg.symmetry != invalid) self.symmetry = try self.named_pred(
            cfg.symmetry,
            "symmetry",
            0,
        );
        for (cfg.postconditions.items) |n| {
            try self.postconditions.append(self.gpa, try self.named_pred(n, "postcondition", 1));
        }
        for (cfg.possible.items) |n| {
            const p = try self.named_pred(n, "possible", 2);
            const lvl = try self.level_of(p.node, p.env);
            try self.possible.append(self.gpa, p);
            try self.possible_is_action.append(self.gpa, lvl == 2);
        }
        if (cfg.rl_reward != invalid) self.rl_reward = try self.named_pred(
            cfg.rl_reward,
            "RL reward",
            2,
        );
        assert(self.invariants.items.len == cfg.invariants.items.len);
    }

    const PropItem = struct {
        node: NodeId,
        env: u32,
        name: StrId,
        depth: u32,
    };

    /// PROPERTIES: [][A]_v becomes an action property, []P an invariant, a state predicate an
    /// implied initial condition, anything temporal a liveness property.
    fn resolve_theorem_prop(
        self: *ModelEnv,
        d: DefId,
        env: u32,
        name: StrId,
    ) SetupError!NodeId {
        assert(d < self.store.defs.items.len);
        assert(env < self.cells.items.len);
        const def = self.def_of(d);
        if (def.is_sequent or def.body == invalid) {
            return self.config_fail(
                "The theorem {s} cannot be checked as a property.",
                .{self.name_text(name)},
            );
        }
        if (!def.is_theorem) return def.body;
        const body = self.node(def.body);
        if (body != .op or body.op.kind != .imp) return def.body;
        const args = self.node_ids(body.op.args);
        if (args.len != 2) return def.body;
        if (self.theorem_lhs_matches_spec(args[0], env)) return args[1];
        if (self.node(args[0]) == .ident and self.is_spec_like_ident(args[0], env)) {
            return self.config_fail(
                "The theorem {s} cannot be checked as a property.",
                .{self.name_text(name)},
            );
        }
        return def.body;
    }

    fn theorem_lhs_matches_spec(self: *ModelEnv, lhs: NodeId, env: u32) bool {
        assert(lhs != invalid);
        assert(env < self.cells.items.len);
        if (self.cfg.spec_name == invalid) return false;
        const e = self.node(lhs);
        if (e != .ident or e.ident.module_alias != invalid) return false;
        if (self.has_non_identity_substs(env)) return false;
        const spec_rd = self.root_def(self.cfg.spec_name, "specification") catch return false;
        const res = self.resolve_ref(e.ident.name, invalid, env, &.{}) catch return false;
        return res.kind == .sym and res.sym.kind == .def and res.sym.id == spec_rd.def;
    }

    fn has_non_identity_substs(self: *const ModelEnv, env: u32) bool {
        assert(env < self.cells.items.len);
        assert(self.scopes.items.len > 0);
        var sc = self.scope_of(env);
        var depth: u32 = 0;
        while (sc != invalid and depth < 64) : (depth += 1) {
            const scope = self.scopes.items[sc];
            if (scope.inst != invalid) {
                const in = self.store.insts.items[scope.inst];
                for (AstStore.get_slice(ast.Subst, &self.store.substs, in.substs)) |sub| {
                    const se = self.node(sub.expr);
                    if (se != .ident or se.ident.module_alias != invalid or
                        se.ident.name != sub.target)
                    {
                        return true;
                    }
                }
            }
            if (scope.subst_env == invalid) break;
            sc = self.scope_of(scope.subst_env);
        }
        return false;
    }

    fn is_spec_like_ident(self: *ModelEnv, lhs: NodeId, env: u32) bool {
        assert(lhs != invalid);
        assert(env < self.cells.items.len);
        const e = self.node(lhs);
        if (e != .ident or e.ident.module_alias != invalid) return false;
        const res = self.resolve_ref(e.ident.name, invalid, env, &.{}) catch return false;
        if (res.kind != .sym or res.sym.kind != .def) return false;
        const sc_root = self.scopes.items[res.scope].root;
        const lvl = self.def_level_in(res.sym.id, sc_root) catch return false;
        return lvl == 3;
    }

    fn setup_properties(self: *ModelEnv) SetupError!void {
        assert(self.cells.items.len >= self.cells_frozen);
        var work: std.ArrayList(PropItem) = .empty;
        defer work.deinit(self.gpa);
        for (self.cfg.properties.items) |pname| {
            try self.setup_property_one(pname, &work);
        }
        assert(work.items.len == 0);
    }

    fn setup_property_one(
        self: *ModelEnv,
        pname: StrId,
        work: *std.ArrayList(PropItem),
    ) SetupError!void {
        assert(pname != invalid);
        assert(work.items.len == 0);
        const d = try self.root_def(pname, "property");
        const is_thm = self.def_of(d.def).is_theorem;
        const body = try self.resolve_theorem_prop(d.def, d.env, pname);
        if (!is_thm) {
            const prop: Pred = .{ .name = pname, .node = body, .env = d.env };
            if (try self.check_const_pred(prop, "property")) return;
        }
        try work.append(self.gpa, .{
            .node = body,
            .env = d.env,
            .name = pname,
            .depth = 0,
        });
        var guard: u32 = 0;
        while (work.pop()) |item| : (guard += 1) {
            if (item.depth >= 512) return self.fail(
                "Stack overflow while evaluating the specification (recursion too deep).",
                .{},
            );
            if (guard > 1 << 20) return self.config_fail(
                "The property {s} is too large.",
                .{self.name_text(pname)},
            );
            try self.property_part(item, work);
        }
        assert(work.items.len == 0);
    }

    fn property_part(
        self: *ModelEnv,
        item: PropItem,
        work: *std.ArrayList(PropItem),
    ) SetupError!void {
        const n = item.node;
        const env = item.env;
        const name = item.name;
        const depth = item.depth;
        assert(n != invalid);
        assert(env < self.cells.items.len);
        switch (self.node(n)) {
            .bool_lit => |b| {
                if (b) return;
                return self.config_fail(
                    "The property of {s} is equal to FALSE",
                    .{self.name_text(name)},
                );
            },
            .let_in => |l| return work.append(self.gpa, .{
                .node = l.body,
                .env = try self.bind_let(l.defs, l.insts, env),
                .name = name,
                .depth = depth,
            }),
            .subexpr => {
                const sub = try self.resolve_subexpr(n, env);
                return work.append(
                    self.gpa,
                    .{ .node = sub.node, .env = sub.env, .name = name, .depth = depth + 1 },
                );
            },
            .quant => |q| if (q.is_forall and try self.unroll_prop_forall(q, item, work)) {
                return;
            },
            .ident, .apply => {
                if (try self.expand_goal(n, env)) |exp| {
                    const nm = if (exp.def != invalid) exp.name else name;
                    if (self.node(n) == .ident and exp.def != invalid and
                        !self.def_of(exp.def).is_theorem)
                    {
                        const cp: Pred = .{ .name = nm, .node = exp.node, .env = exp.env };
                        if (try self.check_const_pred(cp, "property")) return;
                    }
                    const pnode = if (exp.def != invalid and self.def_of(exp.def).is_theorem)
                        try self.resolve_theorem_prop(exp.def, exp.env, nm)
                    else
                        exp.node;
                    return work.append(
                        self.gpa,
                        .{ .node = pnode, .env = exp.env, .name = nm, .depth = depth + 1 },
                    );
                }
                if (self.node(n) == .ident) {
                    const cp: Pred = .{ .name = name, .node = n, .env = env };
                    if (try self.check_const_pred(cp, "property")) return;
                }
            },
            .op => |o| if (try self.property_part_op(item, o, work)) return,
            else => {},
        }
        return self.property_leaf(n, env, name);
    }

    fn property_leaf(self: *ModelEnv, n: NodeId, env: u32, name: StrId) SetupError!void {
        assert(n != invalid);
        assert(env < self.cells.items.len);
        const mod = self.scopes.items[self.scope_of(env)].module;
        const info = try self.eval_level_opts(n, env, mod, &.{}, true);
        if (info.level <= 1) {
            return self.implied_inits.append(self.gpa, .{ .name = name, .node = n, .env = env });
        }
        if (info.level == 3) {
            return self.live_props.append(self.gpa, .{ .name = name, .node = n, .env = env });
        }
        assert(info.level == 2);
        return self.config_fail(
            "The property {s} is an action-level formula; TLC can only check action p" ++
                "roperties of the form [][A]_v.",
            .{self.name_text(name)},
        );
    }

    fn property_part_op(
        self: *ModelEnv,
        item: PropItem,
        o: @FieldType(ast.Expr, "op"),
        work: *std.ArrayList(PropItem),
    ) SetupError!bool {
        const n = item.node;
        const env = item.env;
        const name = item.name;
        assert(n != invalid);
        assert(env < self.cells.items.len);
        if (o.kind == .and_op or o.kind == .conj_list) {
            const args = self.node_ids(o.args);
            var k = args.len;
            while (k > 0) {
                k -= 1;
                try work.append(
                    self.gpa,
                    .{ .node = args[k], .env = env, .name = name, .depth = item.depth },
                );
            }
            return true;
        }
        if (o.kind != .always) return false;
        const arg = self.node_ids(o.args)[0];
        const ae = self.node(arg);
        if (ae == .op and ae.op.kind == .box_act) {
            try self.implied_actions.append(self.gpa, .{ .name = name, .node = arg, .env = env });
            return true;
        }
        const mod = self.scopes.items[self.scope_of(env)].module;
        const info = try self.eval_level_opts(arg, env, mod, &.{}, true);
        if (info.level < 2) {
            const nm = if (ae == .ident) ae.ident.name else name;
            try self.invariants.append(self.gpa, .{ .name = nm, .node = arg, .env = env });
            return true;
        }
        try self.live_props.append(self.gpa, .{ .name = name, .node = n, .env = env });
        return true;
    }

    /// Unrolls bounded `\A` over properties whose bound set evaluates in the empty state
    /// (TLC's `SpecProcessor.processConfigProps` `OPCODE_bf`): an empty bound is a tautology
    /// (exit 77) and each element unrolls into a separate property conjunct.
    fn unroll_prop_forall(
        self: *ModelEnv,
        q: @FieldType(ast.Expr, "quant"),
        item: PropItem,
        work: *std.ArrayList(PropItem),
    ) SetupError!bool {
        const env = item.env;
        const name = item.name;
        assert(q.is_forall);
        assert(q.body != invalid);
        for (AstStore.get_slice(ast.Bound, &self.store.bounds, q.bounds)) |b| {
            if (b.set_node == invalid or try self.level_of(b.set_node, env) >= 2) return false;
        }
        var envs: std.ArrayList(u32) = .empty;
        defer envs.deinit(self.gpa);
        self.all_bindings(q.bounds, env, &envs) catch |err| switch (err) {
            error.EvalFailed => {
                self.abort();
                return false;
            },
            else => |e| return e,
        };
        if (envs.items.len == 0) {
            return self.config_fail(
                "Temporal formula is a tautology (its negation is unsatisfiable).",
                .{},
            );
        }
        if (envs.items.len > 1024) return false;
        var k = envs.items.len;
        while (k > 0) {
            k -= 1;
            try work.append(self.gpa, .{
                .node = q.body,
                .env = envs.items[k],
                .name = name,
                .depth = item.depth,
            });
        }
        return true;
    }

    /// Ends setup: every value a persistent binding refers to moves to the permanent arena, and
    /// the cells, scopes and lazy functions built so far are kept across `reset_scratch`.
    fn freeze(self: *ModelEnv) SetupError!void {
        assert(!self.frozen);
        for (self.cells.items) |*c| {
            if (c.kind == .val) c.a = try self.pool.promote_keep_lazy(c.a);
            c.cache = none;
        }
        self.cells_frozen = @intCast(self.cells.items.len);
        self.scopes_frozen = @intCast(self.scopes.items.len);
        self.lazy_frozen = @intCast(self.lazy_fns.items.len);
        self.lazy_vals_frozen = @intCast(self.lazy_state_vals.items.len);
        try self.node_cache.resize(self.gpa, self.store.nodes.items.len);
        @memset(self.node_cache.items, .{});
        self.frozen = true;
        self.compiled = try general_ir.CompiledModel.build(self.gpa, self);
        self.reset_scratch();
        assert(self.frames.items.len == 0);
    }

    /// Appends a frozen local value binding chained onto `parent_env` for synthetic predicates.
    pub fn bind_frozen_val(
        self: *ModelEnv,
        parent_env: u32,
        name: StrId,
        val: ValueId,
    ) error{OutOfMemory}!u32 {
        assert(self.frozen);
        assert(parent_env < self.cells_frozen);
        assert(name != invalid and val != none);
        assert(self.cells.items.len == self.cells_frozen);
        const sc = self.scope_of(parent_env);
        const idx: u32 = @intCast(self.cells.items.len);
        try self.cells.append(self.gpa, .{
            .kind = .val,
            .name = name,
            .next = parent_env,
            .scope = sc,
            .a = val,
        });
        self.cells_frozen = @intCast(self.cells.items.len);
        return idx;
    }

    /// Grows `node_cache` to cover newly synthesized AST nodes after `freeze`.
    pub fn sync_node_cache(self: *ModelEnv) error{OutOfMemory}!void {
        assert(self.frozen);
        assert(self.node_cache.items.len <= self.store.nodes.items.len);
        const old = self.node_cache.items.len;
        const target = self.store.nodes.items.len;
        if (target == old) return;
        try self.node_cache.resize(self.gpa, target);
        @memset(self.node_cache.items[old..], .{});
    }

    /// Forgets every value and binding made since setup (call between state expansions).
    pub fn reset_scratch(self: *ModelEnv) void {
        assert(self.frozen);
        assert(self.drivers.items.len == 0);
        self.abort();
        value.truncate_list(&self.cells, self.cells_frozen);
        value.truncate_list(&self.scopes, self.scopes_frozen);
        value.truncate_list(&self.lazy_fns, self.lazy_frozen);
        value.truncate_list(&self.lazy_state_vals, self.lazy_vals_frozen);
        self.lazy_index.clear();
        self.memo.clear();
        self.scratch_op_memo.clear();
        value.truncate_list(&self.eval_marks, 0);
        value.truncate_list(&self.goals, 0);
        self.cdot_extra_generated = 0;
        self.scope_tmp.clear();
        self.pool.reset_scratch();
    }

    /// Frozen post-setup snapshot enabling infallible, leak-free repeated runs on one `ModelEnv`.
    pub const ReuseSnapshot = struct {
        pool: ValuePool.PermSnapshot,
        def_cache_keys: []u64,
        def_cache_vals: []ValueId,
        scope_cache_keys: []u64,
        scope_cache_vals: []u32,
        ctx_rng: u64,
        ctx_config: stdlib.Config,

        pub fn deinit(self: *ReuseSnapshot, gpa: std.mem.Allocator) void {
            assert(self.def_cache_keys.len == self.def_cache_vals.len);
            assert(self.scope_cache_keys.len == self.scope_cache_vals.len);
            self.pool.deinit(gpa);
            gpa.free(self.def_cache_keys);
            gpa.free(self.def_cache_vals);
            gpa.free(self.scope_cache_keys);
            gpa.free(self.scope_cache_vals);
            self.* = undefined;
        }
    };

    /// Captures the frozen evaluator and pool state right after setup for repeated model reuse.
    pub fn capture_reuse_snapshot(
        self: *const ModelEnv,
        gpa: std.mem.Allocator,
    ) error{OutOfMemory}!ReuseSnapshot {
        assert(self.frozen and !self.is_worker);
        assert(self.frames.items.len == 0);
        var pool_snap = try self.pool.capture_perm_snapshot(gpa);
        errdefer pool_snap.deinit(gpa);
        const dn = self.def_cache.count();
        const def_keys = try gpa.alloc(u64, dn);
        errdefer gpa.free(def_keys);
        const def_vals = try gpa.alloc(ValueId, dn);
        errdefer gpa.free(def_vals);
        var di: usize = 0;
        var dit = self.def_cache.iterator();
        while (dit.next()) |e| : (di += 1) {
            def_keys[di] = e.key_ptr.*;
            def_vals[di] = e.value_ptr.*;
        }
        const sn = self.scope_cache.count();
        const scope_keys = try gpa.alloc(u64, sn);
        errdefer gpa.free(scope_keys);
        const scope_vals = try gpa.alloc(u32, sn);
        var si: usize = 0;
        var sit = self.scope_cache.iterator();
        while (sit.next()) |e| : (si += 1) {
            scope_keys[si] = e.key_ptr.*;
            scope_vals[si] = e.value_ptr.*;
        }
        assert(di == dn and si == sn);
        return .{
            .pool = pool_snap,
            .def_cache_keys = def_keys,
            .def_cache_vals = def_vals,
            .scope_cache_keys = scope_keys,
            .scope_cache_vals = scope_vals,
            .ctx_rng = self.ctx.rng,
            .ctx_config = self.ctx.config,
        };
    }

    /// Infallibly resets all mutable evaluator, cache, and permanent-pool state back to `snap`.
    pub fn restore_reuse_snapshot(self: *ModelEnv, snap: *const ReuseSnapshot) void {
        assert(self.frozen and !self.is_worker);
        assert(snap.def_cache_keys.len <= self.def_cache.capacity());
        self.abort();
        self.pool.restore_perm_snapshot(&snap.pool);
        value.truncate_list(&self.cells, self.cells_frozen);
        for (self.cells.items) |*c| c.cache = none;
        value.truncate_list(&self.scopes, self.scopes_frozen);
        value.truncate_list(&self.lazy_fns, self.lazy_frozen);
        value.truncate_list(&self.lazy_state_vals, self.lazy_vals_frozen);
        self.lazy_index.clear();
        self.memo.clear();
        self.perm_op_memo.clearRetainingCapacity();
        self.scratch_op_memo.clear();
        self.tlc_cache.clearRetainingCapacity();
        self.scope_tmp.clear();
        self.def_cache.clearRetainingCapacity();
        for (snap.def_cache_keys, snap.def_cache_vals) |k, v| {
            self.def_cache.putAssumeCapacity(k, v);
        }
        self.scope_cache.clearRetainingCapacity();
        for (snap.scope_cache_keys, snap.scope_cache_vals) |k, v| {
            self.scope_cache.putAssumeCapacity(k, v);
        }
        self.op_memo_pending.clearRetainingCapacity();
        self.op_memo_stats.clearRetainingCapacity();
        self.op_memo_promotes = 0;
        self.op_memo_probes = 0;
        if (self.op_memo.len > 0) @memset(self.op_memo, .{});
        self.ce_capture = false;
        self.ce_rows.clearRetainingCapacity();
        self.ce_acts.clearRetainingCapacity();
        self.loaded_trace_rows.clearRetainingCapacity();
        self.loaded_trace_len = 0;
        value.truncate_list(&self.goals, 0);
        value.truncate_list(&self.scratch_list, 0);
        self.ctx.reset_for_reuse(snap.ctx_rng, snap.ctx_config);
        self.reads_cur = 0;
        self.reads_nxt = 0;
        self.impure_calls = 0;
        self.err_node = invalid;
        self.err_nested = false;
        self.step_budget = null;
        self.cdot_extra_generated = 0;
        self.epoch = if (self.epoch == std.math.maxInt(u32)) 1 else self.epoch + 1;
        assert(self.frames.items.len == 0);
    }

    pub const ScratchMark = struct {
        cells: usize,
        scopes: usize,
        lazy: usize,
    };

    /// Captures the current scratch environment watermarks so transient compiler resolution
    /// (`expand_goal`, `MaskAnalyzer`) can roll back cells, scopes, and lazy handles together.
    pub fn mark_scratch(self: *const ModelEnv) ScratchMark {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(self.scopes.items.len >= self.scopes_frozen);
        assert(self.lazy_fns.items.len >= self.lazy_frozen);
        return .{
            .cells = self.cells.items.len,
            .scopes = self.scopes.items.len,
            .lazy = self.lazy_fns.items.len,
        };
    }

    /// Restores scratch cells, scopes, and lazy function handles back to `mark`.
    pub fn restore_scratch_env(self: *ModelEnv, mark: ScratchMark) void {
        assert(mark.cells >= self.cells_frozen and mark.cells <= self.cells.items.len);
        assert(mark.scopes >= self.scopes_frozen and mark.scopes <= self.scopes.items.len);
        assert(mark.lazy >= self.lazy_frozen and mark.lazy <= self.lazy_fns.items.len);
        const scopes_shrank = mark.scopes < self.scopes.items.len;
        const lazy_shrank = mark.lazy < self.lazy_fns.items.len;
        value.truncate_list(&self.cells, mark.cells);
        value.truncate_list(&self.scopes, mark.scopes);
        value.truncate_list(&self.lazy_fns, mark.lazy);
        if (lazy_shrank) self.trim_lazy_vals();
        if (scopes_shrank) self.scope_tmp.clear();
        if (lazy_shrank) self.lazy_index.clear();
        self.scratch_op_memo.clear();
    }

    fn can_rewind_eval(self: *const ModelEnv) bool {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(self.frames.items.len > 0);
        return !self.is_worker and self.pool.shared_perm == null;
    }

    fn push_eval_mark(self: *ModelEnv, frame_depth: u32) Error!void {
        assert(self.can_rewind_eval());
        assert(frame_depth < self.frames.items.len);
        const pm = self.pool.push_scratch_mark();
        errdefer self.pool.pop_scratch_mark(pm);
        try self.eval_marks.append(self.gpa, .{
            .pool = pm,
            .cells = @intCast(self.cells.items.len),
            .scopes = @intCast(self.scopes.items.len),
            .lazy = @intCast(self.lazy_fns.items.len),
            .frame_depth = frame_depth,
        });
    }

    fn pop_eval_mark(self: *ModelEnv) void {
        assert(self.eval_marks.items.len > 0);
        const m = self.eval_marks.pop().?;
        assert(self.pool.scratch_rewind_depth > 0);
        self.pool.pop_scratch_mark(m.pool);
    }

    fn unwind_eval_marks(self: *ModelEnv, min_depth: usize) void {
        assert(min_depth <= self.frames.items.len);
        while (self.eval_marks.items.len > 0) {
            const top_m = self.eval_marks.items[self.eval_marks.items.len - 1];
            if (top_m.frame_depth < min_depth) break;
            self.pop_eval_mark();
        }
        assert(min_depth > 0 or self.eval_marks.items.len == 0);
    }

    fn rewind_to_state(
        self: *ModelEnv,
        pm: value.PoolScratchMark,
        cells_len: u32,
        scopes_len: u32,
        lazy_len: u32,
    ) void {
        assert(!self.is_worker and self.pool.shared_perm == null);
        assert(cells_len >= self.cells_frozen and cells_len <= self.cells.items.len);
        const scopes_shrank = scopes_len < self.scopes.items.len;
        const lazy_shrank = lazy_len < self.lazy_fns.items.len;
        self.pool.rewind_scratch(pm);
        value.truncate_list(&self.cells, cells_len);
        value.truncate_list(&self.scopes, scopes_len);
        value.truncate_list(&self.lazy_fns, lazy_len);
        if (lazy_shrank) self.trim_lazy_vals();
        if (scopes_shrank) self.scope_tmp.clear();
        if (lazy_shrank) self.lazy_index.clear();
        self.memo.clear();
        self.scratch_op_memo.clear();
        // No epoch bump: the cells this rewind keeps cache only values below the mark. A cache
        // stored above it pinned the mark (`pin_marks_for_cache`), which then advances instead
        // of rewinding (`advance_pinned_mark`). Bumping the epoch here dropped every LET cache
        // at each per-element rewind of a filter or quantifier, so a LET value read in the body
        // (`RR` of TransitiveClosure's TC4) was evaluated again for every element.
    }

    /// Pins every scratch mark that `cell_id`, a cell a rewind of the mark keeps (older than
    /// the mark, or than its keep point), now caches a value above: that rewind would free the
    /// value under the cache. Marks nest, so the walk stops at the first mark that would not
    /// keep the cell.
    fn pin_marks_for_cache(self: *ModelEnv, cell_id: u32) void {
        assert(cell_id < self.cells.items.len);
        assert(self.eval_marks.items.len <= frames_max);
        var i = self.eval_marks.items.len;
        while (i > 0) {
            i -= 1;
            const m = &self.eval_marks.items[i];
            const kept_cells = if (m.has_keep) m.keep_cells else m.cells;
            assert(kept_cells >= m.cells);
            if (cell_id >= kept_cells) return;
            m.pinned = true;
        }
    }

    /// Keeps everything allocated since the innermost mark (the pinned cache value included)
    /// and moves the mark up to here: later rewinds reclaim from this point on.
    fn advance_pinned_mark(self: *ModelEnv) void {
        assert(self.eval_marks.items.len > 0);
        assert(self.pool.scratch_rewind_depth > 0);
        const m = &self.eval_marks.items[self.eval_marks.items.len - 1];
        assert(m.pinned);
        self.pool.advance_scratch_mark(&m.pool);
        m.cells = @intCast(self.cells.items.len);
        m.scopes = @intCast(self.scopes.items.len);
        m.lazy = @intCast(self.lazy_fns.items.len);
        m.has_keep = false;
        m.pinned = false;
    }

    fn maybe_rewind_quant_mark(self: *ModelEnv) void {
        assert(self.eval_marks.items.len > 0);
        const m = self.eval_marks.items[self.eval_marks.items.len - 1];
        const cur_e = self.pool.scratch_count();
        assert(cur_e >= m.pool.entries);
        const scr_delta = cur_e -| m.pool.entries;
        const cell_delta = self.cells.items.len -| m.cells;
        const scope_delta = self.scopes.items.len -| m.scopes;
        if (scr_delta >= 16384 or cell_delta >= 16384 or scope_delta >= 32) {
            if (m.pinned) return self.advance_pinned_mark();
            self.rewind_to_state(m.pool, m.cells, m.scopes, m.lazy);
        }
    }

    /// Drops whatever the machine was doing (after an error).
    pub fn abort(self: *ModelEnv) void {
        assert(self.state_mem.items.len >= 2 * @as(usize, self.var_count()));
        for (self.hos.items) |*h| h.deinit(self.gpa);
        value.truncate_list(&self.hos, 0);
        for (self.cursors.items) |*c| c.deinit(self.gpa);
        value.truncate_list(&self.cursors, 0);
        self.unwind_eval_marks(0);
        self.truncate_cdot_bufs(0);
        value.truncate_list(&self.frames, 0);
        value.truncate_list(&self.vstack, 0);
        value.truncate_list(&self.aux, 0);
        value.truncate_list(&self.drivers, 0);
        value.truncate_list(&self.cps, 0);
        value.truncate_list(&self.trail, 0);
        value.truncate_list(&self.enabled_binds, 0);
        value.truncate_list(&self.op_memo_pending, 0);
        value.truncate_list(&self.pool.mem_stack, 0);
        value.truncate_list(&self.state_mem, 2 * @as(usize, self.var_count()));
        self.cur = 0;
        self.has_cur_state = false;
        self.init_row_scr_floor = 0;
        self.nxt = invalid;
        self.init_mode = false;
        self.prime_depth = 0;
        self.ctx.prime_depth = 0;
        self.except_miss = false;
        self.yielded = false;
        assert(self.frames.items.len == 0);
    }

    // ================================================================ name resolution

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

    fn in_instance(self: *const ModelEnv, sc: u32) bool {
        assert(sc < self.scopes.items.len);
        const base = self.scopes.items[sc].base;
        assert(base < self.scopes.items.len);
        return self.scopes.items[base].inst != invalid;
    }

    fn env_std_mask(self: *const ModelEnv, env: u32) u32 {
        assert(env < self.cells.items.len);
        const sc = self.scope_of(env);
        const mod = self.scopes.items[sc].module;
        assert(mod < self.mod_std_mask.items.len);
        var mask = self.mod_std_mask.items[mod];
        var cur = env;
        var steps: u32 = 0;
        while (cur != invalid and steps < 4096) : (steps += 1) {
            const c = self.cells.items[cur];
            if (c.kind == .root) break;
            if (c.kind == .inst_open) {
                const mn = self.store.insts.items[c.a].module_name;
                if (self.module_by_name(mn) == null) {
                    mask |= stdlib.std_module_mask(self.name_text(mn));
                }
            }
            cur = c.next;
        }
        return mask;
    }

    /// What `alias!name` (or a plain `name`) denotes in `env`. `args` are the arguments of the
    /// use: parameterized instances of the alias take theirs from the front (`Res.skip`).
    fn resolve(
        self: *ModelEnv,
        name: StrId,
        alias: StrId,
        env: u32,
        args: []const NodeId,
    ) Error!Res {
        assert(name != invalid);
        assert(env < self.cells.items.len);
        if (alias != invalid and alias == self.auto_sym_alias) {
            return .{
                .kind = .builtin,
                .name = name,
                .builtin = stdlib.index_of(.permutations),
            };
        }
        var r: Res = .{ .kind = .missing, .name = name };
        var alias_std_mask: u32 = 0;
        if (alias != invalid) {
            const at = try self.alias_target(alias, name, env, args);
            if (at.label_node != invalid) {
                return .{
                    .kind = .expr,
                    .name = name,
                    .node = at.label_node,
                    .env = at.label_env,
                    .skip = at.skip,
                };
            }
            r.skip = at.skip;
            alias_std_mask = at.std_mask;
            if (at.scope != invalid) r = try self.scope_res(r, at.scope);
        } else if (self.lookup_local(env, name)) |c| {
            const cell = self.cells.items[c];
            if (cell.kind != .inst_open) return .{ .kind = .local, .name = name, .cell = c };
            r = try self.scope_res(r, try self.inst_scope(cell.a, cell.b));
        } else {
            r = try self.scope_res(r, self.scope_of(env));
        }
        if (r.kind == .missing) {
            const b = self.builtin_names.get(name) orelse builtin_index(self.name_text(name));
            if (b) |bi| {
                const req = stdlib.builtin_std_mask(bi);
                const avail = if (alias != invalid) alias_std_mask else self.env_std_mask(env);
                if (req == 0 or (avail & req) == req) {
                    r.kind = .builtin;
                    r.builtin = bi;
                }
            }
        }
        if (r.kind == .builtin) return self.builtin_res(r);
        return r;
    }

    /// `r.name` in the table of scope `sc`, walking enclosing `parent_module` scopes iteratively
    /// and following unnamed instances that import it to the scope its definition is evaluated in.
    fn scope_res(self: *ModelEnv, r0: Res, sc0: u32) Error!Res {
        assert(r0.kind == .missing);
        assert(sc0 < self.scopes.items.len);
        var r = r0;
        var sc = sc0;
        var s_opt = self.scope_sym(sc, r.name);
        if (s_opt == null or s_opt.?.hidden) {
            const enc = try self.find_enclosing_sym(sc0, r.name);
            sc = enc.sc;
            s_opt = enc.sym;
        }
        var s = s_opt orelse return r0;
        var hops: u32 = 0;
        while (s.scope != invalid) : (hops += 1) {
            if (hops >= hops_max) return self.fail(
                "The instances importing {s} do not end.",
                .{self.name_text(r.name)},
            );
            sc = try self.import_scope(s.scope, sc);
            s = self.scope_sym(sc, r.name) orelse return r;
        }
        switch (s.kind) {
            .builtin => {
                r.kind = .builtin;
                r.builtin = s.id;
                return r;
            },
            .def => sc = try self.home_scope(self.def_module.items[s.id], sc),
            .inst => sc = try self.home_scope(self.inst_module.items[s.id], sc),
            .variable, .constant => {},
        }
        r.kind = .sym;
        r.sym = s;
        r.scope = sc;
        return r;
    }

    /// Iterative inner `MODULE` visibility: walks `parent_module` links without recursion (K10).
    fn find_enclosing_sym(
        self: *ModelEnv,
        sc0: u32,
        name: StrId,
    ) Error!struct { sc: u32, sym: ?Sym } {
        assert(sc0 < self.scopes.items.len);
        assert(name != invalid);
        var m = self.store.modules.items[self.scopes.items[sc0].module].parent_module;
        var hops: u32 = 0;
        while (m != invalid and hops < hops_max) : (hops += 1) {
            if (self.mod_syms.items[m].get(name)) |s| {
                if (!s.hidden) {
                    const psc = try self.enclosing_scope_for(sc0, m);
                    return .{ .sc = psc, .sym = s };
                }
            }
            m = self.store.modules.items[m].parent_module;
        }
        return .{ .sc = sc0, .sym = null };
    }

    fn enclosing_scope_for(self: *ModelEnv, sc0: u32, target_mod: ModuleId) Error!u32 {
        assert(sc0 < self.scopes.items.len);
        assert(target_mod < self.store.modules.items.len);
        var cur = sc0;
        var hops: u32 = 0;
        while (hops < hops_max) : (hops += 1) {
            const sc = self.scopes.items[cur];
            if (sc.module == target_mod) return cur;
            if (sc.inst == invalid) break;
            cur = self.scope_of(sc.subst_env);
        }
        if (target_mod == self.root_module) return self.root_scope;
        const key = scope_key(true, target_mod, self.root_scope);
        if (self.scope_find(key)) |sid| return sid;
        const sid = try self.new_scope(target_mod, invalid, invalid);
        try self.scope_keep(key, sid);
        return sid;
    }

    /// A builtin, or what the configuration overrides it with.
    fn builtin_res(self: *const ModelEnv, r0: Res) Res {
        assert(r0.kind == .builtin);
        assert(r0.builtin < stdlib.table.len);
        var r = r0;
        if (self.builtin_over.count() == 0) return r;
        const ov = self.builtin_over.get(r.builtin) orelse return r;
        if (ov.val != none) {
            r.kind = .value;
            r.node = ov.val;
            return r;
        }
        if (ov.builtin != invalid) {
            r.kind = .builtin;
            r.builtin = ov.builtin;
            return r;
        }
        if (ov.table_len > 0) return r;
        r.kind = .sym;
        r.sym = .{ .kind = .def, .id = ov.def };
        r.scope = self.over_scope(ov);
        return r;
    }

    pub fn over_scope(self: *const ModelEnv, ov: Override) u32 {
        assert(ov.def != invalid);
        assert(self.root_scope != invalid);
        return if (ov.scope != invalid) ov.scope else self.root_scope;
    }

    fn over_env(self: *const ModelEnv, ov: Override) u32 {
        assert(ov.def != invalid);
        const r = self.scopes.items[self.over_scope(ov)].root;
        assert(self.cells.items[r].kind == .root);
        return r;
    }

    /// `resolve`, then through instance substitutions: a constant or variable of an instanced
    /// module denotes what its substitution (explicit, or else the same name where the module is
    /// instanced) denotes there.
    pub fn resolve_ref(
        self: *ModelEnv,
        name: StrId,
        alias: StrId,
        env: u32,
        args: []const NodeId,
    ) Error!Res {
        assert(name != invalid);
        assert(env < self.cells.items.len);
        return self.resolve_ref_cutoff(name, alias, env, args, invalid);
    }

    /// Like `resolve_ref`, except when `cutoff_di != invalid` (primed side of `ENABLED`),
    /// variable substitutions of instance scopes at or outside that `ENABLED` driver's scope are
    /// not followed — `ENABLED` binds those abstract primed variables (TLC `Context.branch`).
    fn resolve_ref_cutoff(
        self: *ModelEnv,
        name: StrId,
        alias: StrId,
        env: u32,
        args: []const NodeId,
        cutoff_di: u32,
    ) Error!Res {
        assert(name != invalid);
        assert(cutoff_di == invalid or cutoff_di < self.drivers.items.len);
        var r = try self.resolve(name, alias, env, args);
        const skip = r.skip;
        var hops: u32 = 0;
        while (r.kind == .sym and (r.sym.kind == .constant or r.sym.kind == .variable)) {
            const sc = self.scopes.items[r.scope];
            if (sc.inst == invalid) break;
            if (cutoff_di != invalid and r.sym.kind == .variable and
                self.is_enabled_cutoff(r.scope, cutoff_di)) break;
            hops += 1;
            if (hops > hops_max) return self.fail(
                "The substitutions for {s} do not end.",
                .{self.name_text(name)},
            );
            r = try self.subst_res(r, sc);
            r.skip = skip;
            r.followed = true;
        }
        assert(r.skip <= args.len);
        return r;
    }

    /// Whether instance scope `sc` was already active when `ENABLED` driver `en_di` started.
    fn is_enabled_cutoff(self: *const ModelEnv, sc: u32, en_di: u32) bool {
        assert(sc < self.scopes.items.len);
        assert(en_di < self.drivers.items.len);
        const target = self.scopes.items[sc].base;
        var cur = self.drivers.items[en_di].en_scope;
        var hops: u32 = 0;
        while (cur != invalid and hops <= hops_max) : (hops += 1) {
            const b = self.scopes.items[cur].base;
            if (b == target) return true;
            const s = self.scopes.items[b];
            if (s.inst == invalid) return false;
            cur = self.scope_of(s.subst_env);
        }
        return false;
    }

    fn is_enabled_state(offset: u32) bool {
        return offset >= enabled_state_base and offset != invalid;
    }

    fn enabled_cutoff_driver(self: *const ModelEnv) u32 {
        assert(self.drivers.items.len < (1 << 20));
        if (!is_enabled_state(self.cur)) return invalid;
        const di = self.cur - enabled_state_base;
        assert(di < self.drivers.items.len and self.drivers.items[di].mode == .enabled);
        return di;
    }

    fn lookup_enabled(self: *const ModelEnv, di: u32, name: StrId) ?ValueId {
        assert(di < self.drivers.items.len);
        assert(name != invalid);
        const d = self.drivers.items[di];
        assert(d.mode == .enabled and d.trail_base <= self.enabled_binds.items.len);
        const slice = self.enabled_binds.items[d.trail_base..];
        var k = slice.len;
        while (k > 0) {
            k -= 1;
            if (slice[k].name == name) return slice[k].val;
        }
        return null;
    }

    /// What the substitution of instance scope `r.scope` (= `sc`) for `r.name` denotes.
    fn subst_res(self: *ModelEnv, r: Res, sc: Scope) Error!Res {
        assert(r.kind == .sym);
        assert(sc.inst != invalid);
        const expr = self.subst_of(r.scope, r.name) orelse {
            return self.resolve(r.name, invalid, sc.subst_env, &.{});
        };
        switch (self.node(expr)) {
            .ident => |i| return self.resolve(i.name, i.module_alias, sc.subst_env, &.{}),
            .apply => |a| if (a.args.len == 0) {
                return self.resolve(a.op_name, a.module_alias, sc.subst_env, &.{});
            },
            .lambda => return .{
                .kind = .lambda,
                .name = r.name,
                .node = expr,
                .env = sc.subst_env,
            },
            else => {},
        }
        return .{ .kind = .expr, .name = r.name, .node = expr, .env = sc.subst_env };
    }

    fn builtin_index(text: []const u8) ?u32 {
        comptime assert(stdlib.table.len > 0);
        assert(text.len <= std.math.maxInt(u32));
        for (stdlib.table, 0..) |entry, k| {
            if (std.mem.eql(u8, entry.name, text)) return @intCast(k);
        }
        return null;
    }

    const AliasTarget = struct {
        scope: u32,
        skip: u32,
        std_mask: u32 = 0,
        label_node: NodeId = invalid,
        label_env: u32 = invalid,
    };

    /// The scope that the instance chain `A!B!...` names from `env`, or a labeled subexpression
    /// reached through a definition (`Op(a)!lab(x)!label2`). Parameterized instances and
    /// definitions take their arguments from the front of `args`, evaluated in `env`.
    fn alias_target(
        self: *ModelEnv,
        alias: StrId,
        final_name: StrId,
        env: u32,
        args: []const NodeId,
    ) Error!AliasTarget {
        assert(alias != invalid);
        assert(env < self.cells.items.len);
        var it = std.mem.splitScalar(u8, self.name_text(alias), '!');
        var cur = env;
        var first = true;
        var skip: u32 = 0;
        var sc: u32 = invalid;
        var std_mask: u32 = 0;
        while (it.next()) |part| : (first = false) {
            if (!first and sc == invalid) return self.undefined_ident(alias);
            const pid = self.strings.lookup(part) orelse return self.undefined_ident(alias);
            const ni = self.try_named_inst(pid, cur, first) catch |err| return err;
            if (ni == null) {
                return self.alias_label(pid, it.rest(), final_name, cur, env, args, skip);
            }
            const in = self.store.insts.items[ni.?.inst];
            const params = AstStore.get_slice(ast.Param, &self.store.params, in.params);
            if (skip + params.len > args.len) return self.fail(
                "The instance {s} requires {d} arguments.",
                .{ part, params.len },
            );
            var penv = ni.?.env;
            for (params, args[skip..][0..params.len]) |prm, a| {
                penv = try self.bind_arg(penv, prm, a, env);
            }
            skip += @intCast(params.len);
            sc = invalid;
            std_mask = 0;
            if (self.module_by_name(in.module_name) != null) {
                sc = try self.inst_scope(ni.?.inst, penv);
                cur = self.scopes.items[sc].root;
                std_mask = self.env_std_mask(cur);
            } else if (stdlib.is_std_module(self.name_text(in.module_name))) {
                std_mask = stdlib.std_module_mask(self.name_text(in.module_name));
            } else {
                return self.fail(
                    "Cannot find source file for module {s}.",
                    .{self.name_text(in.module_name)},
                );
            }
        }
        assert(!first);
        return .{ .scope = sc, .skip = skip, .std_mask = std_mask };
    }

    fn try_named_inst(self: *ModelEnv, part: StrId, env: u32, first: bool) Error!?NamedInst {
        assert(env < self.cells.items.len);
        assert(part != invalid);
        if (first) {
            if (self.lookup_local(env, part)) |c| {
                const cell = self.cells.items[c];
                if (cell.kind == .inst_def) return .{ .inst = cell.a, .env = cell.b };
                if (cell.kind != .inst_open) return null;
                return self.try_scope_inst(part, try self.inst_scope(cell.a, cell.b));
            }
        }
        return self.try_scope_inst(part, self.scope_of(env));
    }

    fn try_scope_inst(self: *ModelEnv, part: StrId, sc: u32) Error!?NamedInst {
        assert(sc < self.scopes.items.len);
        assert(part != invalid);
        const r = try self.scope_res(.{ .kind = .missing, .name = part }, sc);
        if (r.kind != .sym) return null;
        const inst = self.sym_inst(r.sym) orelse return null;
        return .{ .inst = inst, .env = self.scopes.items[r.scope].root };
    }

    /// Resolves `Def(args)!lab1(args)!...final_name(args)` when `part` names a definition
    /// instead of a named INSTANCE (K10 subexpression label selectors).
    fn alias_label(
        self: *ModelEnv,
        def_name: StrId,
        rest: []const u8,
        final_name: StrId,
        cur_env: u32,
        caller: u32,
        args: []const NodeId,
        skip0: u32,
    ) Error!AliasTarget {
        assert(def_name != invalid);
        assert(final_name != invalid);
        var pos: usize = skip0;
        var sr = try self.subexpr_start_def(def_name, cur_env, args, &.{}, caller, &pos);
        if (rest.len > 0) {
            var it = std.mem.splitScalar(u8, rest, '!');
            while (it.next()) |seg| {
                const sid = self.strings.lookup(seg) orelse return self.undefined_ident(def_name);
                sr = try self.subexpr_find_name(sr, sid, &.{}, args, &.{}, caller, &pos);
            }
        }
        sr = try self.subexpr_find_name(sr, final_name, &.{}, args, &.{}, caller, &pos);
        return .{
            .scope = invalid,
            .skip = @intCast(pos),
            .label_node = sr.node,
            .label_env = sr.env,
        };
    }

    const NamedInst = struct { inst: InstId, env: u32 };

    /// The substitution of instance scope `sc` for `name`, or null for an implicit one.
    fn subst_of(self: *const ModelEnv, sc: u32, name: StrId) ?NodeId {
        assert(name != invalid);
        const scope = self.scopes.items[sc];
        assert(scope.inst != invalid);
        const inst = self.store.insts.items[scope.inst];
        for (AstStore.get_slice(ast.Subst, &self.store.substs, inst.substs)) |s| {
            if (s.target == name) return s.expr;
        }
        return null;
    }

    // ================================================================ binding helpers

    /// Binds the parameters of definition `d` (in `denv`) to the argument expressions `args`
    /// (evaluated lazily in `caller`).
    fn bind_args(
        self: *ModelEnv,
        d: DefId,
        denv: u32,
        args: []const NodeId,
        caller: u32,
    ) Error!u32 {
        const params = self.def_params(d);
        assert(params.len == args.len);
        var env = denv;
        for (params, args) |prm, a| env = try self.bind_arg(env, prm, a, caller);
        assert(env < self.cells.items.len);
        return env;
    }

    fn bind_arg(self: *ModelEnv, env: u32, prm: ast.Param, a: NodeId, caller: u32) Error!u32 {
        assert(env < self.cells.items.len);
        assert(prm.name != invalid);
        if (prm.arity > 0) return self.bind_op_arg(env, prm.name, a, caller);
        return self.bind_value_arg(env, prm.name, a, caller);
    }

    /// A value parameter: literals and bound values directly, anything else as a thunk.
    fn bind_value_arg(self: *ModelEnv, env: u32, name: StrId, a: NodeId, caller: u32) Error!u32 {
        assert(env < self.cells.items.len);
        assert(caller < self.cells.items.len);
        switch (self.node(a)) {
            .int_lit => |x| return self.bind_val(env, name, try self.mk_int_lit(x)),
            .bool_lit => |x| return self.bind_val(env, name, self.pool.mk_bool(x)),
            .str_lit => |x| return self.bind_val(env, name, try self.pool.mk_str(x)),
            .ident => |i| if (i.module_alias == invalid) {
                if (self.lookup_local(caller, i.name)) |c| {
                    const cell = self.cells.items[c];
                    if (cell.kind == .val) return self.bind_val(env, name, cell.a);
                }
            },
            else => {},
        }
        return self.bind(env, .thunk, name, a, caller);
    }

    /// An operator argument: a name of an operator (also through instances, substitutions and
    /// configuration overrides), a LAMBDA, a subexpression selector, or a builtin.
    fn bind_op_arg(self: *ModelEnv, env: u32, name: StrId, a: NodeId, caller: u32) Error!u32 {
        assert(env < self.cells.items.len);
        assert(name != invalid);
        const e = self.node(a);
        if (e == .lambda) return self.bind(env, .op_lambda, name, a, caller);
        if (e == .subexpr) return self.bind(env, .op_subexpr, name, a, caller);
        const nm, const alias, const args_r = switch (e) {
            .ident => |i| .{ i.name, i.module_alias, RangeSlice{} },
            .apply => |ap| .{ ap.op_name, ap.module_alias, ap.args },
            else => return self.fail(
                "An operator argument must be the name of an operator or a LAMBDA.",
                .{},
            ),
        };
        const args: []const NodeId = if (alias != invalid) self.node_ids(args_r) else &.{};
        const res = try self.resolve_ref(nm, alias, caller, args);
        if (res.skip != args.len) return self.fail(
            "An operator argument must be the name of an operator or a LAMBDA.",
            .{},
        );
        switch (res.kind) {
            .local => {
                const c = self.cells.items[res.cell];
                return self.bind(env, c.kind, name, c.a, c.b);
            },
            .sym => if (self.res_override_in(res, self.scope_of(caller), alias != invalid)) |ov| {
                if (ov.def != invalid) {
                    return self.bind(env, .op_def, name, ov.def, self.over_env(ov));
                }
                if (ov.builtin != invalid) return self.bind(env, .op_builtin, name, ov.builtin, 0);
            } else if (res.sym.kind == .def and self.def_of(res.sym.id).inst_id == invalid) {
                return self.bind(env, .op_def, name, res.sym.id, self.scopes.items[res.scope].root);
            },
            .builtin => return self.bind(env, .op_builtin, name, res.builtin, 0),
            .lambda => return self.bind(env, .op_lambda, name, res.node, res.env),
            .expr => if (self.node(res.node) == .subexpr) {
                return self.bind(env, .op_subexpr, name, res.node, res.env);
            },
            .value, .missing => {},
        }
        return self.undefined_ident(nm);
    }

    pub fn override_applies(
        self: *const ModelEnv,
        ov: Override,
        caller_scope: u32,
        qualified: bool,
    ) bool {
        assert(caller_scope < self.scopes.items.len);
        assert(ov.val != none or ov.def != invalid or ov.builtin != invalid or ov.table_len > 0);
        if (ov.root_only) return !qualified and !self.in_instance(caller_scope);
        if (ov.skip_qualified and qualified) return false;
        return true;
    }

    /// The configuration override of a resolved definition or constant in `caller_scope`, or null.
    fn res_override_in(
        self: *const ModelEnv,
        res: Res,
        caller_scope: u32,
        qualified: bool,
    ) ?Override {
        assert(res.kind == .sym);
        assert(res.sym.id != invalid);
        return switch (res.sym.kind) {
            .def => blk: {
                const ov = self.def_over.get(res.sym.id) orelse break :blk null;
                if (!self.override_applies(ov, caller_scope, qualified)) break :blk null;
                break :blk ov;
            },
            .constant => self.const_vals.get(res.name),
            else => null,
        };
    }

    // ================================================================ subexpression selectors

    const CaseArmRef = struct {
        guard: NodeId,
        body: NodeId,
    };

    const SubRes = struct {
        node: NodeId,
        env: u32,
        lit_str: StrId = invalid,
        is_statement: bool = false,
        case_arm: ?CaseArmRef = null,
    };

    const SubStep = union(enum) {
        part: ast.SubexprPart,
        apply_args: RangeSlice,
    };

    fn resolve_subexpr(self: *ModelEnv, n: NodeId, env: u32) Error!SubRes {
        assert(n != invalid);
        assert(env < self.cells.items.len);
        return self.resolve_subexpr_apply(n, env, &.{}, &.{}, env);
    }

    /// Iteratively resolves a chain of `.subexpr` / `.apply_expr` selectors starting from `n`,
    /// consuming any unbound operator arguments from `extra_nodes` or `extra_vals` (K10).
    fn resolve_subexpr_apply(
        self: *ModelEnv,
        n: NodeId,
        base_env: u32,
        extra_nodes: []const NodeId,
        extra_vals: []const ValueId,
        caller: u32,
    ) Error!SubRes {
        assert(n != invalid);
        assert(extra_nodes.len == 0 or extra_vals.len == 0);
        var steps: std.ArrayList(SubStep) = .empty;
        defer steps.deinit(self.gpa);
        var base = n;
        var guard: u32 = 0;
        while (guard < hops_max) : (guard += 1) {
            switch (self.node(base)) {
                .subexpr => |se| {
                    try steps.append(self.gpa, .{ .part = se.part });
                    base = se.base;
                },
                .apply_expr => |ae| {
                    if (self.node(ae.callee) != .subexpr) break;
                    try steps.append(self.gpa, .{ .apply_args = ae.args });
                    base = ae.callee;
                },
                else => break,
            }
        }
        var pos: usize = 0;
        var cur = try self.subexpr_start(base, base_env, extra_nodes, extra_vals, caller, &pos);
        var k: usize = steps.items.len;
        while (k > 0) {
            k -= 1;
            const st = steps.items[k];
            switch (st) {
                .part => |part| {
                    var call_args: []const NodeId = &.{};
                    if (part == .name and k > 0 and steps.items[k - 1] == .apply_args) {
                        k -= 1;
                        call_args = self.node_ids(steps.items[k].apply_args);
                    }
                    cur = try self.subexpr_step(
                        cur,
                        part,
                        call_args,
                        base_env,
                        extra_nodes,
                        extra_vals,
                        caller,
                        &pos,
                    );
                },
                .apply_args => |ar| {
                    cur = try self.subexpr_bind_node(
                        cur,
                        self.node_ids(ar),
                        base_env,
                        extra_nodes,
                        extra_vals,
                        caller,
                        &pos,
                        false,
                    );
                },
            }
        }
        return cur;
    }

    fn subexpr_start(
        self: *ModelEnv,
        base: NodeId,
        env: u32,
        extra_nodes: []const NodeId,
        extra_vals: []const ValueId,
        caller: u32,
        pos: *usize,
    ) Error!SubRes {
        assert(base != invalid);
        assert(env < self.cells.items.len);
        const e = self.node(base);
        if (e == .ident) {
            if (e.ident.module_alias != invalid) {
                return self.subexpr_start_alias(
                    e.ident.module_alias,
                    e.ident.name,
                    env,
                    &.{},
                    extra_nodes,
                    extra_vals,
                    caller,
                    pos,
                );
            }
            if (try self.expand_goal(base, env)) |exp| return .{
                .node = exp.node,
                .env = exp.env,
                .is_statement = exp.def != invalid and self.def_of(exp.def).is_statement,
            };
            return self.subexpr_start_def(e.ident.name, env, extra_nodes, extra_vals, caller, pos);
        }
        if (e == .apply) {
            if (try self.expand_goal(base, env)) |exp| return .{
                .node = exp.node,
                .env = exp.env,
                .is_statement = exp.def != invalid and self.def_of(exp.def).is_statement,
            };
            return self.subexpr_start_alias(
                e.apply.module_alias,
                e.apply.op_name,
                env,
                self.node_ids(e.apply.args),
                extra_nodes,
                extra_vals,
                caller,
                pos,
            );
        }
        return .{ .node = base, .env = env };
    }

    fn subexpr_start_alias(
        self: *ModelEnv,
        alias: StrId,
        name: StrId,
        env: u32,
        call_args: []const NodeId,
        extra_nodes: []const NodeId,
        extra_vals: []const ValueId,
        caller: u32,
        pos: *usize,
    ) Error!SubRes {
        assert(name != invalid);
        assert(env < self.cells.items.len);
        if (alias == invalid) {
            return self.subexpr_start_def(name, env, extra_nodes, extra_vals, caller, pos);
        }
        var it = std.mem.splitScalar(u8, self.name_text(alias), '!');
        var cur_env = env;
        var first = true;
        var skip: usize = 0;
        while (it.next()) |part| : (first = false) {
            const pid = self.strings.lookup(part) orelse return self.undefined_ident(alias);
            const ni = try self.try_named_inst(pid, cur_env, first);
            if (ni == null) {
                return self.subexpr_start_label_chain(
                    alias,
                    pid,
                    it.rest(),
                    name,
                    cur_env,
                    extra_nodes,
                    extra_vals,
                    caller,
                    pos,
                );
            }
            const in = self.store.insts.items[ni.?.inst];
            const params = AstStore.get_slice(ast.Param, &self.store.params, in.params);
            var penv = ni.?.env;
            for (params) |prm| {
                if (skip < call_args.len) {
                    penv = try self.bind_arg(penv, prm, call_args[skip], env);
                    skip += 1;
                } else {
                    penv = try self.subexpr_bind_one(
                        penv,
                        prm,
                        extra_nodes,
                        extra_vals,
                        caller,
                        pos,
                    );
                }
            }
            const sc = try self.inst_scope(ni.?.inst, penv);
            cur_env = self.scopes.items[sc].root;
        }
        return self.subexpr_start_def(name, cur_env, extra_nodes, extra_vals, caller, pos);
    }

    fn subexpr_start_label_chain(
        self: *ModelEnv,
        alias: StrId,
        pid: StrId,
        rest: []const u8,
        name: StrId,
        cur_env: u32,
        extra_nodes: []const NodeId,
        extra_vals: []const ValueId,
        caller: u32,
        pos: *usize,
    ) Error!SubRes {
        assert(pid != invalid);
        assert(name != invalid);
        var sr = try self.subexpr_start_def(pid, cur_env, extra_nodes, extra_vals, caller, pos);
        if (rest.len > 0) {
            var rit = std.mem.splitScalar(u8, rest, '!');
            while (rit.next()) |seg| {
                const sid = self.strings.lookup(seg) orelse return self.undefined_ident(alias);
                sr = try self.subexpr_find_name(
                    sr,
                    sid,
                    &.{},
                    extra_nodes,
                    extra_vals,
                    caller,
                    pos,
                );
            }
        }
        return self.subexpr_find_name(sr, name, &.{}, extra_nodes, extra_vals, caller, pos);
    }

    fn subexpr_start_def(
        self: *ModelEnv,
        name: StrId,
        env: u32,
        extra_nodes: []const NodeId,
        extra_vals: []const ValueId,
        caller: u32,
        pos: *usize,
    ) Error!SubRes {
        assert(name != invalid);
        assert(env < self.cells.items.len);
        const r = try self.resolve_ref(name, invalid, env, &.{});
        var d: DefId = invalid;
        var denv: u32 = invalid;
        switch (r.kind) {
            .local => {
                const c = self.cells.items[r.cell];
                if (c.kind == .let_val or c.kind == .op_let or c.kind == .op_def) {
                    d = c.a;
                    denv = c.b;
                } else if (c.kind == .thunk) {
                    return .{ .node = c.a, .env = c.b };
                }
            },
            .sym => if (self.res_override_in(r, self.scope_of(env), false)) |ov| {
                if (ov.def != invalid) {
                    d = ov.def;
                    denv = self.over_env(ov);
                }
            } else if (r.sym.kind == .def and self.def_of(r.sym.id).inst_id == invalid) {
                d = r.sym.id;
                denv = self.scopes.items[r.scope].root;
            },
            .expr => return .{ .node = r.node, .env = r.env },
            else => {},
        }
        if (d == invalid or self.def_of(d).body == invalid) return self.undefined_ident(name);
        var benv = denv;
        for (self.def_params(d)) |prm| {
            benv = try self.subexpr_bind_one(benv, prm, extra_nodes, extra_vals, caller, pos);
        }
        return .{
            .node = self.def_of(d).body,
            .env = benv,
            .is_statement = self.def_of(d).is_statement,
        };
    }

    fn subexpr_bind_one(
        self: *ModelEnv,
        env: u32,
        prm: ast.Param,
        extra_nodes: []const NodeId,
        extra_vals: []const ValueId,
        caller: u32,
        pos: *usize,
    ) Error!u32 {
        assert(env < self.cells.items.len);
        assert(prm.name != invalid);
        if (extra_nodes.len > 0) {
            if (pos.* >= extra_nodes.len) return self.fail(
                "Subexpression selector missing argument for {s}.",
                .{self.name_text(prm.name)},
            );
            const a = extra_nodes[pos.*];
            pos.* += 1;
            return self.bind_arg(env, prm, a, caller);
        }
        if (pos.* >= extra_vals.len) return self.fail(
            "Subexpression selector missing argument for {s}.",
            .{self.name_text(prm.name)},
        );
        const v = extra_vals[pos.*];
        pos.* += 1;
        return self.bind_val(env, prm.name, v);
    }

    fn subexpr_step(
        self: *ModelEnv,
        cur0: SubRes,
        part: ast.SubexprPart,
        call_args: []const NodeId,
        base_env: u32,
        extra_nodes: []const NodeId,
        extra_vals: []const ValueId,
        caller: u32,
        pos: *usize,
    ) Error!SubRes {
        assert(cur0.node != invalid);
        assert(cur0.env < self.cells.items.len);
        var cur = cur0;
        if (cur.case_arm) |arm| return self.subexpr_case_part(arm, cur.env, part);
        if (part != .name) {
            while (self.node(cur.node) == .label) cur.node = self.node(cur.node).label.body;
        }
        return switch (part) {
            .index, .left, .right, .body => self.subexpr_struct_part(cur, part),
            .at => self.subexpr_bind_node(
                cur,
                &.{},
                base_env,
                extra_nodes,
                extra_vals,
                caller,
                pos,
                true,
            ),
            .bind_args => |ar| self.subexpr_bind_node(
                cur,
                self.node_ids(ar),
                base_env,
                extra_nodes,
                extra_vals,
                caller,
                pos,
                false,
            ),
            .name => |nm| self.subexpr_find_name(
                cur,
                nm,
                call_args,
                extra_nodes,
                extra_vals,
                if (call_args.len > 0) base_env else caller,
                pos,
            ),
        };
    }

    fn subexpr_struct_part(self: *ModelEnv, cur: SubRes, part: ast.SubexprPart) Error!SubRes {
        assert(cur.node != invalid);
        assert(cur.env < self.cells.items.len);
        return switch (part) {
            .index => |k| {
                if (self.node(cur.node) == .case_expr) return self.subexpr_case_arm(cur, k);
                if (self.node(cur.node) == .let_in and k == 1) {
                    const l = self.node(cur.node).let_in;
                    return .{ .node = l.body, .env = try self.bind_let(l.defs, l.insts, cur.env) };
                }
                if (self.node(cur.node) == .field_access and k == 2) {
                    return .{
                        .node = cur.node,
                        .env = cur.env,
                        .lit_str = self.node(cur.node).field_access.field,
                    };
                }
                return .{ .node = try self.subexpr_child(cur.node, k), .env = cur.env };
            },
            .left => .{ .node = try self.subexpr_child(cur.node, 1), .env = cur.env },
            .right => if (self.node(cur.node) == .field_access)
                .{
                    .node = cur.node,
                    .env = cur.env,
                    .lit_str = self.node(cur.node).field_access.field,
                }
            else
                .{ .node = try self.subexpr_right(cur.node), .env = cur.env },
            .body => if (cur.is_statement)
                .{ .node = cur.node, .env = cur.env }
            else switch (self.node(cur.node)) {
                .quant => |q| .{ .node = q.body, .env = cur.env },
                .choose => |c| .{ .node = c.body, .env = cur.env },
                .set_filter => |sf| .{ .node = sf.pred, .env = cur.env },
                .set_map => |sm| .{ .node = sm.elem, .env = cur.env },
                .fcn_def => |fd| .{ .node = fd.body, .env = cur.env },
                .lambda => |lm| .{ .node = lm.body, .env = cur.env },
                .temporal_quant => |tq| .{ .node = tq.body, .env = cur.env },
                else => cur,
            },
            else => unreachable,
        };
    }

    fn subexpr_case_arm(self: *ModelEnv, cur: SubRes, k1: u32) Error!SubRes {
        assert(cur.node != invalid);
        assert(k1 >= 1);
        const ce = self.node(cur.node).case_expr;
        const arms = AstStore.get_slice(ast.CaseArm, &self.store.case_arms, ce.arms);
        const idx: usize = k1 - 1;
        if (idx < arms.len) return .{
            .node = cur.node,
            .env = cur.env,
            .case_arm = .{ .guard = arms[idx].guard, .body = arms[idx].body },
        };
        if (idx == arms.len and ce.other != invalid) return .{
            .node = cur.node,
            .env = cur.env,
            .case_arm = .{ .guard = invalid, .body = ce.other },
        };
        return self.fail("Subexpression index !{d} is out of range.", .{k1});
    }

    fn subexpr_case_part(
        self: *ModelEnv,
        arm: CaseArmRef,
        env: u32,
        part: ast.SubexprPart,
    ) Error!SubRes {
        assert(arm.body != invalid);
        assert(env < self.cells.items.len);
        return switch (part) {
            .left => if (arm.guard != invalid)
                .{ .node = arm.guard, .env = env }
            else
                self.fail("Subexpression selector !<< invalid on OTHER arm.", .{}),
            .right => .{ .node = arm.body, .env = env },
            .index => |k| if (k == 1 and arm.guard != invalid)
                .{ .node = arm.guard, .env = env }
            else if (k == 2)
                .{ .node = arm.body, .env = env }
            else
                self.fail("Subexpression index !{d} is out of range.", .{k}),
            else => self.fail("Unsupported subexpression selector on CASE arm.", .{}),
        };
    }

    fn subexpr_child(self: *ModelEnv, n: NodeId, k1: u32) Error!NodeId {
        assert(n != invalid);
        assert(k1 >= 1);
        const idx: usize = k1 - 1;
        switch (self.node(n)) {
            .op => |o| {
                const args = self.node_ids(o.args);
                if (idx < args.len) return args[idx];
            },
            .apply => |a| {
                const args = self.node_ids(a.args);
                if (idx < args.len) return args[idx];
            },
            .apply_expr => |a| {
                const args = self.node_ids(a.args);
                if (idx < args.len) return args[idx];
            },
            .fcn_apply => |fa| {
                if (idx == 0) return fa.fcn;
                const args = self.node_ids(fa.args);
                if (idx - 1 < args.len) return args[idx - 1];
            },
            .if_expr => |ie| {
                if (idx == 0) return ie.cond;
                if (idx == 1) return ie.then_br;
                if (idx == 2) return ie.else_br;
            },
            .case_expr => |ce| {
                const arms = AstStore.get_slice(ast.CaseArm, &self.store.case_arms, ce.arms);
                if (idx < arms.len) return arms[idx].body;
                if (idx == arms.len and ce.other != invalid) return ce.other;
            },
            .record, .record_set => |r| {
                const fds = AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, r);
                if (idx < fds.len) return fds[idx].node;
            },
            .quant => |q| {
                const bs = AstStore.get_slice(ast.Bound, &self.store.bounds, q.bounds);
                if (idx < bs.len and bs[idx].set_node != invalid) return bs[idx].set_node;
            },
            .set_map => |sm| {
                const bs = AstStore.get_slice(ast.Bound, &self.store.bounds, sm.bounds);
                if (idx < bs.len and bs[idx].set_node != invalid) return bs[idx].set_node;
            },
            .fcn_def => |fd| {
                const bs = AstStore.get_slice(ast.Bound, &self.store.bounds, fd.bounds);
                if (idx < bs.len and bs[idx].set_node != invalid) return bs[idx].set_node;
            },
            .choose => |c| if (idx == 0 and c.bound.set_node != invalid) return c.bound.set_node,
            .set_filter => |sf| {
                if (idx == 0 and sf.bound.set_node != invalid) return sf.bound.set_node;
            },
            .except => |ex| {
                if (idx == 0) return ex.base;
                const ups = AstStore.get_slice(
                    ast.ExceptUpdate,
                    &self.store.except_updates,
                    ex.updates,
                );
                if (idx - 1 < ups.len) return ups[idx - 1].value;
            },
            .field_access => |fa| if (idx == 0) return fa.rec,
            else => {},
        }
        return self.fail("Subexpression index !{d} is out of range.", .{k1});
    }

    fn subexpr_right(self: *ModelEnv, n: NodeId) Error!NodeId {
        assert(n != invalid);
        assert(n < self.store.nodes.items.len);
        switch (self.node(n)) {
            .op => |o| {
                const args = self.node_ids(o.args);
                if (args.len >= 2) return args[args.len - 1];
                if (args.len == 1) return args[0];
            },
            .fcn_apply => |fa| {
                const args = self.node_ids(fa.args);
                if (args.len > 0) return args[args.len - 1];
            },
            .apply => |a| {
                const args = self.node_ids(a.args);
                if (args.len > 0) return args[args.len - 1];
            },
            else => return self.subexpr_child(n, 2),
        }
        return self.fail("Subexpression selector !>> has no right operand.", .{});
    }

    fn subexpr_bind_node(
        self: *ModelEnv,
        cur: SubRes,
        arg_nodes: []const NodeId,
        base_env: u32,
        extra_nodes: []const NodeId,
        extra_vals: []const ValueId,
        caller: u32,
        pos: *usize,
        use_extra: bool,
    ) Error!SubRes {
        assert(cur.node != invalid);
        assert(cur.env < self.cells.items.len);
        const body: NodeId, const names = switch (self.node(cur.node)) {
            .quant => |q| .{ q.body, try self.bound_var_names(q.bounds) },
            .set_map => |sm| .{ sm.elem, try self.bound_var_names(sm.bounds) },
            .fcn_def => |fd| .{ fd.body, try self.bound_var_names(fd.bounds) },
            .choose => |c| .{ c.body, try self.single_bound_names(c.bound) },
            .set_filter => |sf| .{ sf.pred, try self.single_bound_names(sf.bound) },
            .temporal_quant => |tq| blk: {
                var out: std.ArrayList(StrId) = .empty;
                errdefer out.deinit(self.gpa);
                try out.appendSlice(self.gpa, self.str_ids(tq.names));
                break :blk .{ tq.body, out };
            },
            .lambda => |lm| {
                const prms = AstStore.get_slice(ast.Param, &self.store.params, lm.params);
                var benv = cur.env;
                for (prms, 0..) |prm, k| {
                    benv = if (use_extra)
                        try self.subexpr_bind_one(benv, prm, extra_nodes, extra_vals, caller, pos)
                    else blk: {
                        if (k >= arg_nodes.len) return self.fail(
                            "Subexpression selector argument count mismatch.",
                            .{},
                        );
                        break :blk try self.bind_arg(benv, prm, arg_nodes[k], base_env);
                    };
                }
                return .{ .node = lm.body, .env = benv };
            },
            else => return self.fail("Cannot apply subexpression arguments here.", .{}),
        };
        var name_list = names;
        defer name_list.deinit(self.gpa);
        var benv = cur.env;
        for (name_list.items, 0..) |nm, k| {
            const prm: ast.Param = .{ .name = nm, .arity = 0 };
            benv = if (use_extra)
                try self.subexpr_bind_one(benv, prm, extra_nodes, extra_vals, caller, pos)
            else blk: {
                if (k >= arg_nodes.len) return self.fail(
                    "Subexpression selector argument count mismatch.",
                    .{},
                );
                break :blk try self.bind_value_arg(benv, nm, arg_nodes[k], base_env);
            };
        }
        return .{ .node = body, .env = benv };
    }

    fn bound_var_names(self: *ModelEnv, bounds: RangeSlice) Error!std.ArrayList(StrId) {
        assert(@as(u64, bounds.start) + bounds.len <= self.store.bounds.items.len);
        var out: std.ArrayList(StrId) = .empty;
        errdefer out.deinit(self.gpa);
        for (AstStore.get_slice(ast.Bound, &self.store.bounds, bounds)) |b| {
            try out.appendSlice(self.gpa, self.str_ids(b.names));
        }
        assert(out.items.len <= 1024);
        return out;
    }

    fn single_bound_names(self: *ModelEnv, b: ast.Bound) Error!std.ArrayList(StrId) {
        assert(b.names.len > 0);
        var out: std.ArrayList(StrId) = .empty;
        errdefer out.deinit(self.gpa);
        try out.appendSlice(self.gpa, self.str_ids(b.names));
        assert(out.items.len == b.names.len);
        return out;
    }

    fn subexpr_find_name(
        self: *ModelEnv,
        cur0: SubRes,
        nm: StrId,
        call_args: []const NodeId,
        extra_nodes: []const NodeId,
        extra_vals: []const ValueId,
        caller: u32,
        pos: *usize,
    ) Error!SubRes {
        assert(cur0.node != invalid);
        assert(nm != invalid);
        var cur = cur0;
        if (self.node(cur.node) == .label and self.node(cur.node).label.name != nm) {
            cur.node = self.node(cur.node).label.body;
        }
        if (self.node(cur.node) == .let_in) {
            const l = self.node(cur.node).let_in;
            const lenv = try self.bind_let(l.defs, l.insts, cur.env);
            for (AstStore.get_slice(DefId, &self.store.def_ids, l.defs)) |d| {
                const def = self.def_of(d);
                if (def.name != nm or def.inst_id != invalid) continue;
                var benv = lenv;
                for (self.def_params(d), 0..) |prm, k| {
                    benv = if (call_args.len > 0) blk: {
                        if (k >= call_args.len) return self.fail(
                            "Subexpression operator {s} argument count mismatch.",
                            .{self.name_text(nm)},
                        );
                        break :blk try self.bind_arg(benv, prm, call_args[k], caller);
                    } else try self.subexpr_bind_one(
                        benv,
                        prm,
                        extra_nodes,
                        extra_vals,
                        caller,
                        pos,
                    );
                }
                return .{ .node = def.body, .env = benv };
            }
            cur = .{ .node = l.body, .env = lenv };
        }
        return self.subexpr_search_label(cur, nm, call_args, extra_nodes, extra_vals, caller, pos);
    }

    fn subexpr_search_label(
        self: *ModelEnv,
        cur: SubRes,
        nm: StrId,
        call_args: []const NodeId,
        extra_nodes: []const NodeId,
        extra_vals: []const ValueId,
        caller: u32,
        pos: *usize,
    ) Error!SubRes {
        assert(cur.node != invalid);
        assert(nm != invalid);
        var stack: std.ArrayList(SubRes) = .empty;
        defer stack.deinit(self.gpa);
        var kids: std.ArrayList(NodeId) = .empty;
        defer kids.deinit(self.gpa);
        try stack.append(self.gpa, cur);
        var visits: u32 = 0;
        while (stack.pop()) |item| : (visits += 1) {
            assert(visits < 1 << 20);
            switch (self.node(item.node)) {
                .label => |lb| {
                    if (lb.name == nm) {
                        var benv = item.env;
                        for (self.str_ids(lb.params), 0..) |pnm, k| {
                            const prm: ast.Param = .{ .name = pnm, .arity = 0 };
                            benv = if (call_args.len > 0) blk: {
                                if (k >= call_args.len) return self.fail(
                                    "Label {s} argument count mismatch.",
                                    .{self.name_text(nm)},
                                );
                                break :blk try self.bind_value_arg(benv, pnm, call_args[k], caller);
                            } else try self.subexpr_bind_one(
                                benv,
                                prm,
                                extra_nodes,
                                extra_vals,
                                caller,
                                pos,
                            );
                        }
                        return .{ .node = lb.body, .env = benv };
                    }
                    try stack.append(self.gpa, .{ .node = lb.body, .env = item.env });
                },
                .let_in => |l| {
                    const lenv = try self.bind_let(l.defs, l.insts, item.env);
                    try stack.append(self.gpa, .{ .node = l.body, .env = lenv });
                },
                else => {
                    kids.clearRetainingCapacity();
                    try self.node_children(item.node, &kids);
                    var j = kids.items.len;
                    while (j > 0) {
                        j -= 1;
                        try stack.append(self.gpa, .{ .node = kids.items[j], .env = item.env });
                    }
                },
            }
        }
        return self.fail("Unknown subexpression label {s}.", .{self.name_text(nm)});
    }

    /// LET definitions: zero-arity ones are evaluated lazily (and cached), the others are
    /// operators; named instances become instance cells, unnamed ones open their module's
    /// definitions. All of them see the whole LET group.
    fn bind_let(self: *ModelEnv, defs: RangeSlice, insts: RangeSlice, env: u32) Error!u32 {
        assert(@as(u64, defs.start) + defs.len <= std.math.maxInt(u32));
        assert(env < self.cells.items.len);
        return self.bind_let_impl(false, defs, insts, env);
    }

    /// Binds only the instance cells of a LET block into scratch cells (used by general_ir).
    pub fn bind_let_insts(
        self: *ModelEnv,
        defs: RangeSlice,
        insts: RangeSlice,
        env: u32,
    ) Error!u32 {
        assert(@as(u64, defs.start) + defs.len <= std.math.maxInt(u32));
        assert(env < self.cells.items.len);
        return self.bind_let_impl(true, defs, insts, env);
    }

    fn bind_let_impl(
        self: *ModelEnv,
        comptime insts_only: bool,
        defs: RangeSlice,
        insts: RangeSlice,
        env: u32,
    ) Error!u32 {
        assert(@as(u64, defs.start) + defs.len <= std.math.maxInt(u32));
        assert(env < self.cells.items.len);
        var head = env;
        const first: u32 = @intCast(self.cells.items.len);
        const def_list = AstStore.get_slice(DefId, &self.store.def_ids, defs);
        for (def_list) |d| {
            const def = self.def_of(d);
            if (def.inst_id != invalid) {
                head = try self.bind(head, .inst_def, def.name, def.inst_id, 0);
                continue;
            }
            if (insts_only) continue;
            const kind: CellKind = if (self.def_params(d).len == 0) .let_val else .op_let;
            head = try self.bind(head, kind, def.name, d, 0);
        }
        for (AstStore.get_slice(InstId, &self.store.inst_ids, insts)) |i| {
            const alias = self.store.insts.items[i].alias;
            if (alias == invalid) {
                head = try self.bind(head, .inst_open, open_name, i, 0);
            } else if (!self.let_def_inst(def_list, i)) {
                head = try self.bind(head, .inst_def, alias, i, 0);
            }
        }
        var c = first;
        while (c < self.cells.items.len) : (c += 1) self.cells.items[c].b = head;
        assert(head >= env);
        return head;
    }

    fn let_def_inst(self: *const ModelEnv, defs: []const DefId, inst: InstId) bool {
        assert(inst < self.store.insts.items.len);
        assert(defs.len <= self.store.defs.items.len);
        for (defs) |d| {
            if (self.def_of(d).inst_id == inst) return true;
        }
        return false;
    }

    /// Adds one binder per bound variable of bound `bidx` ranging over set `s`.
    fn add_binders(self: *ModelEnv, bidx: u32, s: ValueId) Error!void {
        assert(s != none);
        const b = self.bound_at(bidx);
        if (!self.pool.is_set(s)) return self.pool.fail_value(
            "Attempted to quantify over the non-set value ",
            s,
            "",
        );
        const c = try self.pool.elems(s);
        const n = self.pool.elem_count(c);
        if (b.is_tuple) {
            try self.aux.appendSlice(self.gpa, &.{ bidx, invalid, c, 0, n });
            return;
        }
        var k: u32 = 0;
        while (k < b.names.len) : (k += 1) try self.aux.appendSlice(
            self.gpa,
            &.{ bidx, k, c, 0, n },
        );
        assert(b.names.len > 0);
    }

    /// Resets the odometer; false when some binder ranges over the empty set.
    fn binders_start(self: *ModelEnv, base: u32, count: u32) bool {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(base + count * binder_width <= self.aux.items.len);
        var k: u32 = 0;
        var any_empty = false;
        while (k < count) : (k += 1) {
            const o = base + k * binder_width;
            self.aux.items[o + 3] = 0;
            if (self.aux.items[o + 4] == 0) any_empty = true;
        }
        return !any_empty;
    }

    /// Advances the odometer: the first binder fastest (`first_fastest`) or the last one.
    fn binders_next(self: *ModelEnv, base: u32, count: u32, first_fastest: bool) bool {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(base + count * binder_width <= self.aux.items.len);
        var j: u32 = 0;
        while (j < count) : (j += 1) {
            const k = if (first_fastest) j else count - 1 - j;
            const o = base + k * binder_width;
            self.aux.items[o + 3] += 1;
            if (self.aux.items[o + 3] < self.aux.items[o + 4]) return true;
            self.aux.items[o + 3] = 0;
        }
        return false;
    }

    fn binder_value(self: *const ModelEnv, base: u32, k: u32) ValueId {
        assert(self.cells.items.len >= self.cells_frozen);
        const o = base + k * binder_width;
        assert(o + 4 < self.aux.items.len);
        return self.pool.elem_at(self.aux.items[o + 2], self.aux.items[o + 3]);
    }

    fn binders_env(self: *ModelEnv, base: u32, count: u32, env: u32) Error!u32 {
        assert(env < self.cells.items.len);
        var e = env;
        var k: u32 = 0;
        while (k < count) : (k += 1) {
            const o = base + k * binder_width;
            const b = self.bound_at(self.aux.items[o]);
            const v = self.binder_value(base, k);
            if (self.aux.items[o + 1] == invalid) {
                e = try self.bind_tuple(e, b.names, v);
            } else {
                e = try self.bind_val(e, self.str_ids(b.names)[self.aux.items[o + 1]], v);
            }
        }
        assert(e < self.cells.items.len);
        return e;
    }

    fn bind_tuple(self: *ModelEnv, env: u32, names_r: RangeSlice, v: ValueId) Error!u32 {
        assert(env < self.cells.items.len);
        const names = self.str_ids(names_r);
        const p = &self.pool;
        if (p.tag(v) != .tuple or p.fcn_len(v) != names.len) {
            p.msg_reset();
            try p.msg_text("Attempted to match the tuple pattern <<");
            for (names, 0..) |n, k| {
                if (k > 0) try p.msg_text(", ");
                try p.msg_text(self.name_text(n));
            }
            try p.msg_text(">> against the value ");
            try p.msg_val(v);
            return error.EvalFailed;
        }
        var e = env;
        for (names, 0..) |n, k| e = try self.bind_val(e, n, p.kid(v, @intCast(k)));
        assert(e < self.cells.items.len);
        return e;
    }

    // ================================================================ the machine

    noinline fn push_overflow(self: *ModelEnv) Error!void {
        assert(self.frames.items.len >= frames_max);
        return self.fail(
            "Stack overflow while evaluating the specification (recursion too deep).",
            .{},
        );
    }

    inline fn push(self: *ModelEnv, f: Frame) Error!void {
        if (self.frames.items.len >= frames_max) return self.push_overflow();
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase == self.aux.items.len);
        const slot = try self.frames.addOne(self.gpa);
        slot.* = f;
    }

    fn push_eval_mode(
        self: *ModelEnv,
        n: NodeId,
        env: u32,
        lazy: bool,
        set_lazy: bool,
    ) Error!void {
        assert(n != invalid);
        assert(env < self.cells.items.len);
        try self.push(.{
            .op = .eval,
            .lazy = lazy,
            .set_lazy = set_lazy,
            .node = n,
            .env = env,
            .vbase = @intCast(self.vstack.items.len),
            .abase = @intCast(self.aux.items.len),
        });
    }

    fn push_eval(self: *ModelEnv, n: NodeId, env: u32, lazy: bool) Error!void {
        return self.push_eval_mode(n, env, lazy, false);
    }

    fn push_op(self: *ModelEnv, op: Op, lazy: bool, a: u32, b: u32) Error!void {
        assert(op != .eval);
        assert(self.frames.items.len <= frames_max);
        try self.push(.{
            .op = op,
            .lazy = lazy,
            .vbase = @intCast(self.vstack.items.len),
            .abase = @intCast(self.aux.items.len),
            .a = a,
            .b = b,
        });
    }

    fn top(self: *ModelEnv) *Frame {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(self.frames.items.len > 0);
        return &self.frames.items[self.frames.items.len - 1];
    }

    /// The result of the child frame that just finished.
    fn take(self: *ModelEnv) ValueId {
        assert(self.vstack.items.len > self.top().vbase);
        const v = self.vstack.pop().?;
        assert(v != none);
        return v;
    }

    /// Ends the top frame with result `v`. A lazy function that its consumer cannot use lazily
    /// is forced first (the frame turns into a `force` frame).
    fn finish(self: *ModelEnv, v: ValueId) Error!void {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(v != none);
        const f = self.top();
        value.truncate_list(&self.vstack, f.vbase);
        value.truncate_list(&self.aux, f.abase);
        const keep_filter = f.set_lazy and self.pool.tag(v) == .filter_set;
        if (!f.lazy and !keep_filter and f.op != .force and
            self.pool.has_lazy(v) and !self.is_domain_apply(v))
        {
            f.* = .{ .op = .force, .vbase = f.vbase, .abase = f.abase, .a = v };
            return;
        }
        _ = self.frames.pop();
        try self.vstack.append(self.gpa, v);
    }

    /// Runs until the frame stack is back to `depth` frames, or a top-level driver yields.
    pub fn run(self: *ModelEnv, depth: usize) Error!RunResult {
        assert(self.frames.items.len >= depth);
        var steps: u64 = 0;
        while (self.frames.items.len > depth) : (steps += 1) {
            assert(steps < std.math.maxInt(u64));
            if (self.step_budget) |*rem| {
                if (rem.* == 0) return error.EvalFailed;
                rem.* -= 1;
            }
            const fi = self.frames.items.len - 1;
            self.step(fi) catch |err| {
                if (err == error.EvalFailed and try self.catch_assert_error(depth)) continue;
                if (self.frames.items.len > fi) self.err_node = self.frames.items[fi].node;
                self.err_nested = self.frames.items.len > depth + 1;
                return err;
            };
            if (self.yielded) {
                self.yielded = false;
                return .solution;
            }
        }
        return .done;
    }

    fn catch_assert_error(self: *ModelEnv, depth: usize) Error!bool {
        assert(depth <= self.frames.items.len);
        var idx = self.frames.items.len;
        while (idx > depth) {
            idx -= 1;
            if (self.frames.items[idx].op != .assert_error) continue;
            const af = self.frames.items[idx];
            while (self.hos.items.len > af.b) {
                var h = self.hos.pop().?;
                h.deinit(self.gpa);
            }
            const cursor_base: usize = @intCast((af.y >> 1) & 0x7FFF_FFFF);
            while (self.cursors.items.len > cursor_base) {
                var cur = self.cursors.pop().?;
                cur.deinit(self.gpa);
            }
            self.unwind_eval_marks(idx + 1);
            while (self.drivers.items.len > af.c) {
                self.drv_cleanup(@intCast(self.drivers.items.len - 1));
            }
            self.pool.mem_stack.shrinkRetainingCapacity(af.d);
            self.frames.shrinkRetainingCapacity(idx + 1);
            self.vstack.shrinkRetainingCapacity(af.vbase);
            self.aux.shrinkRetainingCapacity(af.abase);
            self.cur = @truncate(af.x);
            self.nxt = @truncate(af.x >> 32);
            self.init_mode = (af.y & 1) != 0;
            self.prime_depth = @truncate(af.y >> 32);
            self.ctx.prime_depth = self.prime_depth;
            self.ctx.assert_failed = false;
            self.except_miss = false;
            const expected = self.strings.get(self.pool.get(af.a).a);
            const actual = self.pool.error_text();
            const ok = assert_error_matches(expected, actual);
            try self.finish(self.pool.mk_bool(ok));
            return true;
        }
        return false;
    }

    fn assert_error_matches(expected: []const u8, actual: []const u8) bool {
        assert(expected.len <= std.math.maxInt(u32));
        assert(actual.len <= std.math.maxInt(u32));
        if (std.mem.eql(u8, expected, actual)) return true;
        const marker = "but it produced the following error:\n";
        const core = if (std.mem.indexOf(u8, expected, marker)) |pos|
            expected[pos + marker.len ..]
        else
            expected;
        if (std.mem.eql(u8, core, actual)) return true;
        if (std.mem.indexOf(u8, core, "\nline ")) |lpos| {
            if (std.mem.eql(u8, core[0..lpos], actual)) return true;
        }
        return false;
    }

    fn step(self: *ModelEnv, fi: usize) Error!void {
        assert(self.cells.items.len >= self.cells_frozen);
        const f = self.frames.items[fi];
        assert(fi == self.frames.items.len - 1);
        switch (f.op) {
            .eval => try self.step_eval(f),
            .force => try self.step_force(f),
            .apply_lazy => try self.step_apply_lazy(f),
            .call_op => try self.step_call_op(f),
            .ho => try self.step_ho(f),
            .driver => try self.step_driver(f),
            .unch => try self.step_unch(f),
            .mem => try self.step_mem(f),
            .assert_error => try self.finish(self.pool.mk_bool(false)),
            .set_filter_bin => try self.step_set_filter_bin(f),
            .cdot_eval => try self.step_cdot_eval(f),
            .memo_call => try self.step_memo_call(f),
        }
    }

    /// Evaluates `n` in `env` to completion.
    pub fn eval(self: *ModelEnv, n: NodeId, env: u32) Error!ValueId {
        const depth = self.frames.items.len;
        const vlen = self.vstack.items.len;
        try self.push_eval(n, env, false);
        const r = try self.run(depth);
        assert(r == .done);
        assert(self.vstack.items.len == vlen + 1);
        return self.vstack.pop().?;
    }

    // ================================================================ expression frames

    fn step_eval(self: *ModelEnv, f: Frame) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.op == .eval);
        switch (self.node(f.node)) {
            .bool_lit => |b| try self.finish(self.pool.mk_bool(b)),
            .int_lit => |x| try self.finish(try self.mk_int_lit(x)),
            .str_lit => |s| try self.finish(try self.pool.mk_str(s)),
            .ident => |i| try self.ev_name(f, i.name, i.module_alias, .{}),
            .apply => |a| try self.ev_name(f, a.op_name, a.module_alias, a.args),
            .at_val => {
                const c = self.lookup_local(f.env, at_name) orelse return self.fail(
                    "@ used outside an EXCEPT.",
                    .{},
                );
                try self.finish(self.cells.items[c].a);
            },
            .op => |o| try self.ev_op(f, o.kind, o.args),
            .apply_expr => |a| try self.ev_apply_expr(f, a.callee, a.args),
            .fcn_apply => |a| try self.ev_fcn_apply(f, a.fcn, self.node_ids(a.args)),
            .field_access => |fa| try self.ev_field(f, fa.rec, fa.field),
            .if_expr => |i| try self.ev_if(f, i.cond, i.then_br, i.else_br),
            .case_expr => |c| try self.ev_case(f, c.arms, c.other),
            .let_in => |l| {
                if (f.step == 1) return self.finish(self.take());
                self.top().step = 1;
                try self.push_eval_mode(
                    l.body,
                    try self.bind_let(l.defs, l.insts, f.env),
                    f.lazy,
                    f.set_lazy,
                );
            },
            .quant => |q| try self.ev_quant(f, q.is_forall, q.bounds, q.body),
            .choose => |c| try self.ev_choose(f, c.bound, c.body),
            .set_filter => |sf| try self.ev_set_filter(f, sf.bound, sf.pred),
            .set_map => |sm| try self.ev_set_map(f, sm.elem, sm.bounds),
            .fcn_def => |fd| try self.ev_fcn_def(f, fd.bounds, fd.body, fd.rec_name),
            .record => |r| try self.ev_record(f, r),
            .record_set => |r| try self.ev_record_set(f, r),
            .except => |x| try self.ev_except(f, x.base, x.updates),
            .lambda => return self.fail(
                "A LAMBDA expression can only be an argument of an operator.",
                .{},
            ),
            .temporal_quant => return self.temporal_error(),
            .label => |lb| {
                if (f.step == 1) return self.finish(self.take());
                self.top().step = 1;
                try self.push_eval_mode(lb.body, f.env, f.lazy, f.set_lazy);
            },
            .subexpr => {
                if (f.step == 1) return self.finish(self.take());
                const sub = try self.resolve_subexpr(f.node, f.env);
                if (sub.lit_str != invalid) return self.finish(try self.pool.mk_str(sub.lit_str));
                self.top().step = 1;
                try self.push_eval_mode(sub.node, sub.env, f.lazy, f.set_lazy);
            },
        }
    }

    fn temporal_error(self: *ModelEnv) Error {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(self.frames.items.len > 0);
        return self.fail(
            "TLC attempted to evaluate a temporal formula where a state or action-lev" ++
                "el expression was expected.",
            .{},
        );
    }

    /// Evaluates child `k` of a frame that collects its children's values (all on the stack).
    fn collect(self: *ModelEnv, f: Frame, kids: []const NodeId) Error!bool {
        assert(f.step <= kids.len);
        assert(f.vbase <= self.vstack.items.len);
        return self.collect_lazy(f, kids, false);
    }

    const CollectForce = enum { deep, top_fcn };

    /// Collects child expressions propagating `f.lazy` (matching TLC's `EvalControl.KeepLazy`),
    /// then forces any result that still holds a lazy function when required by the consumer.
    fn collect_lazy_force(
        self: *ModelEnv,
        f: Frame,
        kids: []const NodeId,
        mode: CollectForce,
    ) Error!bool {
        assert(f.vbase <= self.vstack.items.len);
        assert(kids.len < 96);
        if (f.step < kids.len) {
            self.top().step = f.step + 1;
            try self.push_eval(kids[f.step], f.env, f.lazy);
            return false;
        }
        var start_k: usize = 0;
        if (f.step > kids.len) {
            self.vstack.items[f.vbase + f.c] = self.take();
            start_k = f.c + 1;
        }
        assert(self.vstack.items.len == f.vbase + kids.len);
        var k: usize = start_k;
        while (k < kids.len) : (k += 1) {
            const v = self.vstack.items[f.vbase + k];
            const need = switch (mode) {
                .deep => self.pool.has_lazy(v),
                .top_fcn => self.pool.tag(v) == .lazy_fcn,
            };
            if (need) {
                const t = self.top();
                t.c = @intCast(k);
                t.step = @intCast(kids.len + 1);
                try self.push_op(.force, false, v, 0);
                return false;
            }
        }
        return true;
    }

    fn collect_lazy(self: *ModelEnv, f: Frame, kids: []const NodeId, lazy: bool) Error!bool {
        assert(f.step <= kids.len);
        if (f.step < kids.len) {
            self.top().step = f.step + 1;
            try self.push_eval(kids[f.step], f.env, lazy);
            return false;
        }
        assert(self.vstack.items.len == f.vbase + kids.len);
        return true;
    }

    fn args_slice(self: *ModelEnv, f: Frame) []const ValueId {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        return self.vstack.items[f.vbase..];
    }

    // ---------------------------------------------------------------- names and calls

    /// An identifier or an operator application.
    fn ev_name(
        self: *ModelEnv,
        f: Frame,
        name: StrId,
        alias: StrId,
        args_r: RangeSlice,
    ) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        if (f.step >= 100) return self.ev_name_done(f);
        const args = self.node_ids(args_r);
        var has_inst_open = false;
        if (alias == invalid and self.cells.items[f.env].kind != .root) {
            if (self.lookup_local(f.env, name)) |c| {
                if (self.cells.items[c].kind != .inst_open) return self.ev_local(f, c, args);
                has_inst_open = true;
            }
        }
        const sc = self.cells.items[f.env].scope;
        const can_cache = self.frozen and !has_inst_open and sc < self.scopes_frozen and
            !is_enabled_state(self.cur) and f.node < self.node_cache.items.len;
        if (can_cache) {
            const hit = self.node_cache.items[f.node];
            if (hit.kind != .empty and hit.scope == sc) {
                const shadowed = alias != invalid and self.cells.items[f.env].kind != .root and
                    self.lookup_local(f.env, hit.alias_head) != null;
                if (!shadowed) return self.ev_cached_node(f, hit, args);
            }
        }
        const res = try self.resolve_ref_cutoff(
            name,
            alias,
            f.env,
            args,
            self.enabled_cutoff_driver(),
        );
        if (can_cache and res.skip == 0) {
            self.cache_node_res(f.node, sc, f.env, alias, res, args.len);
        }
        try self.ev_res(f, res, args[res.skip..], alias != invalid);
    }

    fn alias_head_id(self: *const ModelEnv, alias: StrId) StrId {
        assert(alias != invalid);
        assert(self.frozen);
        const text = self.name_text(alias);
        const bang = std.mem.indexOfScalar(u8, text, '!') orelse return alias;
        return self.strings.lookup(text[0..bang]) orelse invalid;
    }

    fn ev_cached_node(
        self: *ModelEnv,
        f: Frame,
        hit: NodeCache,
        args: []const NodeId,
    ) Error!void {
        assert(hit.kind != .empty);
        assert(f.vbase <= self.vstack.items.len);
        switch (hit.kind) {
            .value => {
                assert(args.len == 0);
                return self.finish(hit.a);
            },
            .variable => {
                assert(args.len == 0);
                if (self.cur == invalid) return self.fail(
                    "Attempted to read the variable {s} where no state is available.",
                    .{self.name_text(hit.b)},
                );
                const v = self.state_mem.items[self.cur + hit.a];
                if (v == none) return self.undefined_ident(hit.b);
                if (self.prime_depth > 0) self.reads_nxt += 1 else self.reads_cur += 1;
                return self.finish(v);
            },
            .user_def => return self.call_user_def(f, hit.a, hit.b, args),
            .builtin => return self.ev_builtin(f, hit.a, args),
            .expr => {
                assert(args.len == 0);
                return self.push_body(f, hit.a, hit.b, 100, 0, 0);
            },
            .lambda => return self.call_lambda(f, hit.a, hit.b, args),
            .empty => unreachable,
        }
    }

    fn cache_node_res(
        self: *ModelEnv,
        nid: NodeId,
        sc: u32,
        env: u32,
        alias: StrId,
        res: Res,
        argc: usize,
    ) void {
        assert(nid < self.node_cache.items.len);
        assert(sc < self.scopes_frozen);
        var ah: StrId = invalid;
        if (alias != invalid) {
            ah = self.alias_head_id(alias);
            if (ah == invalid) return;
            if (self.cells.items[env].kind != .root and self.lookup_local(env, ah) != null) return;
        }
        var entry: NodeCache = .{ .scope = sc, .alias_head = ah };
        switch (res.kind) {
            .sym => switch (res.sym.kind) {
                .variable => {
                    if (argc != 0) return;
                    const idx = self.var_index.get(res.name) orelse return;
                    entry.kind = .variable;
                    entry.a = idx;
                    entry.b = res.name;
                },
                .constant => {
                    const ov = self.const_vals.get(res.name) orelse return;
                    if (!self.fill_override_cache(&entry, ov, argc)) return;
                },
                .def => if (!self.fill_def_cache(
                    &entry,
                    res.sym.id,
                    res.scope,
                    sc,
                    alias != invalid,
                    argc,
                )) return,
                .inst, .builtin => return,
            },
            .builtin => {
                entry.kind = .builtin;
                entry.a = res.builtin;
            },
            .value => {
                if (argc != 0 or ValuePool.is_scratch(res.node)) return;
                entry.kind = .value;
                entry.a = res.node;
            },
            .expr => {
                if (argc != 0 or res.env >= self.cells_frozen) return;
                entry.kind = .expr;
                entry.a = res.node;
                entry.b = res.env;
            },
            .lambda => {
                if (res.env >= self.cells_frozen) return;
                entry.kind = .lambda;
                entry.a = res.node;
                entry.b = res.env;
            },
            .local, .missing => return,
        }
        self.node_cache.items[nid] = entry;
    }

    fn fill_def_cache(
        self: *const ModelEnv,
        entry: *NodeCache,
        d: DefId,
        scope: u32,
        caller_scope: u32,
        qualified: bool,
        argc: usize,
    ) bool {
        assert(entry.kind == .empty);
        assert(d < self.store.defs.items.len);
        if (scope >= self.scopes_frozen) return false;
        if (self.def_over.get(d)) |ov| {
            if (self.override_applies(ov, caller_scope, qualified)) {
                return self.fill_override_cache(entry, ov, argc);
            }
        }
        const def = self.def_of(d);
        if (def.inst_id != invalid or def.body == invalid) return false;
        if (argc == 0 and self.def_params(d).len == 0) {
            const key = (@as(u64, d) << 32) | scope;
            if (self.def_cache.get(key)) |v| {
                entry.kind = .value;
                entry.a = v;
                return true;
            }
            if (self.def_level.items[d] == 0 and !self.def_impure.items[d]) return false;
        }
        entry.kind = .user_def;
        entry.a = d;
        entry.b = self.scopes.items[scope].root;
        return true;
    }

    fn fill_override_cache(
        self: *const ModelEnv,
        entry: *NodeCache,
        ov: Override,
        argc: usize,
    ) bool {
        assert(ov.val != none or ov.def != invalid or ov.builtin != invalid or ov.table_len > 0);
        assert(entry.kind == .empty);
        if (ov.table_len > 0 or ov.from_def) return false;
        if (ov.val != none) {
            if (argc != 0 or ValuePool.is_scratch(ov.val)) return false;
            entry.kind = .value;
            entry.a = ov.val;
            return true;
        }
        if (ov.builtin != invalid) {
            entry.kind = .builtin;
            entry.a = ov.builtin;
            return true;
        }
        const ov_sc = self.over_scope(ov);
        if (ov_sc >= self.scopes_frozen) return false;
        if (argc == 0 and self.def_params(ov.def).len == 0) {
            const key = (@as(u64, ov.def) << 32) | ov_sc;
            if (self.def_cache.get(key)) |v| {
                entry.kind = .value;
                entry.a = v;
                return true;
            }
            if (self.def_level.items[ov.def] == 0 and !self.def_impure.items[ov.def]) return false;
        }
        entry.kind = .user_def;
        entry.a = ov.def;
        entry.b = self.scopes.items[ov_sc].root;
        return true;
    }

    /// Evaluates what a name resolved to, applied to `args` (evaluated lazily in `f.env`).
    fn ev_res(
        self: *ModelEnv,
        f: Frame,
        res: Res,
        args: []const NodeId,
        qualified: bool,
    ) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(res.name != invalid);
        switch (res.kind) {
            .local => try self.ev_local(f, res.cell, args),
            .sym => switch (res.sym.kind) {
                .def => try self.ev_def_call(f, res.sym.id, res.scope, args, qualified),
                .variable => try self.ev_variable(f, res.name, args),
                .constant => try self.ev_constant(f, res.name, args),
                .inst => return self.fail(
                    "The instance {s} is not a value.",
                    .{self.name_text(res.name)},
                ),
                .builtin => unreachable,
            },
            .builtin => try self.ev_builtin(f, res.builtin, args),
            .expr => {
                if (args.len > 0) {
                    if (self.node(res.node) == .subexpr) {
                        const sr = try self.resolve_subexpr_apply(
                            res.node,
                            res.env,
                            args,
                            &.{},
                            f.env,
                        );
                        return self.push_body(f, sr.node, sr.env, 100, 0, 0);
                    }
                    return self.not_operator(res.name);
                }
                try self.push_body(f, res.node, res.env, 100, 0, 0);
            },
            .lambda => try self.call_lambda(f, res.node, res.env, args),
            .value => {
                if (args.len > 0) return self.not_operator(res.name);
                try self.finish(res.node);
            },
            .missing => return self.undefined_ident(res.name),
        }
    }

    fn not_operator(self: *ModelEnv, name: StrId) Error {
        assert(name != invalid);
        assert(self.frames.items.len > 0);
        return self.fail(
            "The substitution or value of {s} is not an operator, but is applied to arguments.",
            .{self.name_text(name)},
        );
    }

    /// Step >= 100: the body (or argument) pushed by `ev_name` has finished.
    fn ev_name_done(self: *ModelEnv, f: Frame) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.step >= 100);
        const v = self.take();
        if (f.step == 101) try self.store_cell_cache(f, v);
        if (f.step == 102) try self.store_def_cache(f, v);
        if (f.step == 103) try self.store_op_memo(f, v);
        try self.finish(v);
    }

    fn cache_valid(self: *const ModelEnv, c: Cell) bool {
        assert(c.scope < self.scopes.items.len);
        assert(c.kind == .thunk or c.kind == .let_val);
        return self.prime_depth == 0 and c.cache != none and c.epoch == self.epoch;
    }

    fn store_cell_cache(self: *ModelEnv, f: Frame, v: ValueId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.a < self.cells.items.len);
        if (f.a < self.cells_frozen) return self.store_frozen_cell_cache(f, v);
        if (self.reads_nxt != f.x) return;
        if (self.init_mode and self.reads_cur != f.y) return;
        const tag = self.pool.tag(v);
        if (tag == .lazy_fcn or tag == .filter_set) return;
        const c = &self.cells.items[f.a];
        c.cache = v;
        c.epoch = self.epoch;
        self.pin_marks_for_cache(f.a);
    }

    fn store_frozen_cell_cache(self: *ModelEnv, f: Frame, v: ValueId) Error!void {
        assert(f.a < self.cells_frozen);
        assert(v != none);
        if (self.is_worker or !self.frozen or self.prime_depth != 0) return;
        if (self.reads_nxt != f.x or self.reads_cur != f.y) return;
        if (@as(u32, @truncate(self.impure_calls)) != f.c) return;
        if (self.cells.items[f.a].kind != .let_val) return;
        if (self.lazy_fns.items.len > self.lazy_frozen and
            self.pool.has_lazy_above(v, self.lazy_frozen)) return;
        const kept = self.pool.promote_keep_lazy(v) catch |err| switch (err) {
            error.EvalFailed => return,
            else => |e| return e,
        };
        const key = (@as(u64, 1) << 63) | f.a;
        try self.def_cache.put(self.gpa, key, kept);
        assert(!ValuePool.is_scratch(kept));
    }

    fn store_def_cache(self: *ModelEnv, f: Frame, v: ValueId) Error!void {
        assert(f.a != invalid);
        if (self.is_worker) return;
        if (self.reads_nxt != f.x or self.reads_cur != f.y) return;
        if (self.lazy_fns.items.len > self.lazy_frozen and
            self.pool.has_lazy_above(v, self.lazy_frozen)) return;
        const kept = self.pool.promote_keep_lazy(v) catch |err| switch (err) {
            error.EvalFailed => return,
            else => |e| return e,
        };
        try self.def_cache.put(self.gpa, (@as(u64, f.a) << 32) | f.b, kept);
        assert(!ValuePool.is_scratch(kept));
    }

    /// Pushes `n` in `env` as the body of the current frame; `mode` 100 plain, 101 cache into cell
    /// `a`, 102 cache as definition `a` in scope `b`.
    fn push_body(
        self: *ModelEnv,
        f: Frame,
        n: NodeId,
        env: u32,
        mode: u32,
        a: u32,
        b: u32,
    ) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(mode >= 100 and mode <= 103);
        const t = self.top();
        t.step = mode;
        t.a = a;
        t.b = b;
        t.c = @truncate(self.impure_calls);
        t.x = self.reads_nxt;
        t.y = self.reads_cur;
        try self.push_eval_mode(n, env, f.lazy, f.set_lazy);
    }

    fn ev_local(self: *ModelEnv, f: Frame, cell_id: u32, args: []const NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        const c = self.cells.items[cell_id];
        switch (c.kind) {
            .val => {
                if (args.len > 0) return self.fail(
                    "The value {s} is not an operator.",
                    .{self.name_text(c.name)},
                );
                try self.finish(c.a);
            },
            .thunk => {
                if (args.len > 0) return self.fail(
                    "The parameter {s} is not an operator.",
                    .{self.name_text(c.name)},
                );
                if (self.cache_usable(c, f.lazy)) return self.finish(c.cache);
                try self.push_body(f, c.a, c.b, 101, cell_id, 0);
            },
            .let_val => {
                if (args.len > 0) return self.fail(
                    "The definition {s} takes no arguments.",
                    .{self.name_text(c.name)},
                );
                if (cell_id < self.cells_frozen and self.prime_depth == 0) {
                    const key = (@as(u64, 1) << 63) | cell_id;
                    if (self.def_cache.get(key)) |cv| return self.finish(cv);
                }
                if (self.cache_usable(c, f.lazy)) return self.finish(c.cache);
                try self.push_body(f, self.def_of(c.a).body, c.b, 101, cell_id, 0);
            },
            .op_let, .op_def => try self.call_user_def(f, c.a, c.b, args),
            .op_lambda => try self.call_lambda(f, c.a, c.b, args),
            .op_builtin => try self.ev_builtin(f, c.a, args),
            .op_subexpr => {
                const sr = try self.resolve_subexpr_apply(c.a, c.b, args, &.{}, f.env);
                try self.push_body(f, sr.node, sr.env, 100, 0, 0);
            },
            .inst_def, .inst_open => return self.fail(
                "The instance {s} is not a value.",
                .{self.name_text(c.name)},
            ),
            .root => unreachable,
        }
    }

    const StrictFrame = struct {
        node: NodeId,
        env: u32,
        n_params: u8,
        pnames: [4]StrId,
        pbits: [4]u8,
        n_lets: u8,
        lnames: [6]StrId,
        lnodes: [6]NodeId,
        depth: u8,
    };

    fn strict_push_node(stk: *[48]StrictFrame, sp: *usize, base: StrictFrame, n: NodeId) void {
        assert(sp.* <= stk.len);
        assert(base.depth <= 6);
        if (n == invalid or sp.* >= stk.len) return;
        var item = base;
        item.node = n;
        stk[sp.*] = item;
        sp.* += 1;
    }

    fn strict_step_apply(
        self: *ModelEnv,
        stk: *[48]StrictFrame,
        sp: *usize,
        cur: StrictFrame,
        op_name: StrId,
        alias: StrId,
        args_r: RangeSlice,
    ) void {
        assert(sp.* <= stk.len);
        assert(op_name != invalid);
        const cargs = self.node_ids(args_r);
        if (cargs.len == 0 or cargs.len > 4 or cur.depth >= 5) return;
        const res = self.resolve_ref_cutoff(op_name, alias, cur.env, cargs, invalid) catch return;
        if (res.kind == .builtin) {
            for (cargs) |a| strict_push_node(stk, sp, cur, a);
            return;
        }
        if (res.kind != .sym or res.sym.kind != .def or res.skip != 0) return;
        const cd = res.sym.id;
        if (self.def_over.contains(cd)) return;
        const cdef = self.def_of(cd);
        const cprms = self.def_params(cd);
        if (cdef.body == invalid or cprms.len != cargs.len or sp.* >= stk.len) return;
        var nf: StrictFrame = .{
            .node = cdef.body,
            .env = self.scopes.items[res.scope].root,
            .n_params = @intCast(cprms.len),
            .pnames = @splat(invalid),
            .pbits = @splat(0),
            .n_lets = 0,
            .lnames = @splat(invalid),
            .lnodes = @splat(invalid),
            .depth = cur.depth + 1,
        };
        var any: u8 = 0;
        for (cprms, cargs, 0..) |prm, ca, j| {
            nf.pnames[j] = prm.name;
            if (prm.arity != 0) continue;
            const e = self.node(ca);
            if (e != .ident or e.ident.module_alias != invalid) continue;
            for (0..cur.n_params) |p| {
                if (cur.pnames[p] == e.ident.name) {
                    nf.pbits[j] = cur.pbits[p];
                    any |= cur.pbits[p];
                    break;
                }
            }
        }
        if (any != 0) {
            stk[sp.*] = nf;
            sp.* += 1;
        }
    }

    fn is_let_fcn_node(self: *const ModelEnv, cur: StrictFrame, n: NodeId) bool {
        assert(n != invalid);
        assert(cur.n_lets <= cur.lnames.len);
        const e = self.node(n);
        if (e != .ident or e.ident.module_alias != invalid) return false;
        for (0..cur.n_lets) |k| {
            if (cur.lnames[k] == e.ident.name) return self.node(cur.lnodes[k]) == .fcn_def;
        }
        return false;
    }

    fn strict_step_node(
        self: *ModelEnv,
        stk: *[48]StrictFrame,
        sp: *usize,
        cur: StrictFrame,
        mask: *u8,
    ) void {
        assert(sp.* <= stk.len);
        assert(cur.node != invalid);
        switch (self.node(cur.node)) {
            .ident => |id| if (id.module_alias == invalid) {
                for (0..cur.n_lets) |k| {
                    if (cur.lnames[k] == id.name) {
                        strict_push_node(stk, sp, cur, cur.lnodes[k]);
                        return;
                    }
                }
                for (0..cur.n_params) |p| {
                    if (cur.pnames[p] == id.name) mask.* |= cur.pbits[p];
                }
            },
            .label => |lb| strict_push_node(stk, sp, cur, lb.body),
            .if_expr => |ie| strict_push_node(stk, sp, cur, ie.cond),
            .field_access => {},
            .fcn_apply => |fa| if (!self.is_let_fcn_node(cur, fa.fcn)) {
                for (self.node_ids(fa.args)) |a| strict_push_node(stk, sp, cur, a);
            },
            .op => |o| {
                const oargs = self.node_ids(o.args);
                if (oargs.len == 0) return;
                const sc_op = o.kind == .and_op or o.kind == .conj_list or
                    o.kind == .or_op or o.kind == .disj_list or o.kind == .imp;
                if (o.kind == .domain) {
                    // DOMAIN only inspects a lazy function's domain, not its body values.
                } else if (sc_op) {
                    strict_push_node(stk, sp, cur, oargs[0]);
                } else {
                    for (oargs) |a| strict_push_node(stk, sp, cur, a);
                }
            },
            .quant => |q| if (q.bounds.len > 0) {
                strict_push_node(stk, sp, cur, self.bound_at(q.bounds.start).set_node);
            },
            .choose => |c| strict_push_node(stk, sp, cur, c.bound.set_node),
            .set_filter => |sf| strict_push_node(stk, sp, cur, sf.bound.set_node),
            .set_map => |sm| if (sm.bounds.len > 0) {
                strict_push_node(stk, sp, cur, self.bound_at(sm.bounds.start).set_node);
            },
            .fcn_def => |fd| if (fd.bounds.len > 0) {
                strict_push_node(stk, sp, cur, self.bound_at(fd.bounds.start).set_node);
            },
            .let_in => |l| {
                var nf = cur;
                const defs = AstStore.get_slice(ast.DefId, &self.store.def_ids, l.defs);
                for (defs) |ld| {
                    const dnode = self.def_of(ld);
                    if (self.def_params(ld).len == 0 and dnode.body != invalid and nf.n_lets < 6) {
                        nf.lnames[nf.n_lets] = dnode.name;
                        nf.lnodes[nf.n_lets] = dnode.body;
                        nf.n_lets += 1;
                    }
                }
                strict_push_node(stk, sp, nf, l.body);
            },
            .apply => |a| self.strict_step_apply(stk, sp, cur, a.op_name, a.module_alias, a.args),
            else => {},
        }
    }

    fn get_def_strict_mask(self: *ModelEnv, d: DefId, denv: u32) Error!u16 {
        assert(d < self.store.defs.items.len);
        assert(denv < self.cells.items.len);
        if (self.def_strict_mask.items.len <= d) {
            const old_len = self.def_strict_mask.items.len;
            try self.def_strict_mask.resize(self.gpa, self.store.defs.items.len);
            @memset(self.def_strict_mask.items[old_len..], 0);
        }
        const cur_v = self.def_strict_mask.items[d];
        if ((cur_v & 0x80) != 0) return cur_v;
        const prms = self.def_params(d);
        if (prms.len == 0 or prms.len > 4) {
            self.def_strict_mask.items[d] = 0x80;
            return 0x80;
        }
        var root: StrictFrame = .{
            .node = self.def_of(d).body,
            .env = denv,
            .n_params = @intCast(prms.len),
            .pnames = @splat(invalid),
            .pbits = .{ 1, 2, 4, 8 },
            .n_lets = 0,
            .lnames = @splat(invalid),
            .lnodes = @splat(invalid),
            .depth = 0,
        };
        for (prms, 0..) |prm, j| root.pnames[j] = prm.name;
        var stk: [48]StrictFrame = undefined;
        var sp: usize = 1;
        stk[0] = root;
        var mask: u8 = 0;
        var steps: u32 = 0;
        while (sp > 0 and steps < 48) : (steps += 1) {
            sp -= 1;
            self.strict_step_node(&stk, &sp, stk[sp], &mask);
        }
        const out: u16 = 0x80 | (mask & 0x0F);
        self.def_strict_mask.items[d] = out;
        return out;
    }

    fn arg_is_eager_safe(self: *const ModelEnv, arg: NodeId, caller: u32) bool {
        assert(arg != invalid and caller < self.cells.items.len);
        switch (self.node(arg)) {
            .int_lit, .bool_lit, .str_lit => return true,
            .ident => |id| {
                if (id.module_alias == invalid) {
                    if (self.cells.items[caller].kind != .root) {
                        if (self.lookup_local(caller, id.name)) |c| {
                            const cell = self.cells.items[c];
                            if (cell.kind == .val) return true;
                            if (cell.kind == .thunk and self.cache_valid(cell)) return true;
                            return false;
                        }
                    }
                    if (arg < self.node_cache.items.len) {
                        const hit = self.node_cache.items[arg];
                        const sc = self.cells.items[caller].scope;
                        if (hit.scope == sc and hit.kind == .value) return true;
                        if (hit.scope == sc and hit.kind == .variable and self.cur != invalid and
                            self.state_mem.items[self.cur + hit.a] != none) return true;
                    }
                }
                return false;
            },
            else => return false,
        }
    }

    fn can_memo_def_entry(
        self: *ModelEnv,
        f: Frame,
        d: DefId,
        denv: u32,
        args: []const NodeId,
    ) Error!bool {
        assert(d < self.store.defs.items.len);
        assert(args.len == self.def_params(d).len);
        if (!self.frozen or self.is_worker or f.lazy or self.prime_depth != 0 or
            self.step_budget != null or is_enabled_state(self.cur) or
            denv >= self.cells_frozen or args.len == 0 or args.len > 3) return false;
        if (self.def_impure.items[d]) return false;
        if (self.def_level.items[d] != 0 and !self.in_instance(self.scope_of(denv))) return false;
        const sm = try self.get_def_strict_mask(d, denv);
        if ((sm & 0x40) != 0) return false;
        for (self.def_params(d)) |prm| {
            if (prm.arity != 0) return false;
        }
        for (args, 0..) |a, i| {
            if ((sm & (@as(u8, 1) << @intCast(i))) != 0) continue;
            if (!self.arg_is_eager_safe(a, f.env)) return false;
        }
        return true;
    }

    const OpMemoProbe = struct {
        active: bool = false,
        hit: ValueId = none,
        slot: u16 = 0,
        key_fp: value.Fp128 = value.Fp128.zero,
    };

    fn probe_op_memo(
        self: *ModelEnv,
        d: DefId,
        denv: u32,
        av: []const ValueId,
    ) Error!OpMemoProbe {
        assert(av.len >= 1 and av.len <= 3);
        assert(d < self.store.defs.items.len);
        if (d < self.def_strict_mask.items.len and
            (self.def_strict_mask.items[d] & 0x40) != 0) return .{};
        for (av) |v| {
            if (self.pool.has_lazy(v)) return .{};
        }
        var key_fp: value.Fp128 = .{
            .lo = (@as(u64, d) *% 0x9E37_79B9_7F4A_7C15) ^
                (@as(u64, denv) *% 0xBF58_476D_1CE4_E5B9),
            .hi = 0x4F50_4D45_4D4F_0001 ^ (@as(u64, av.len) << 56),
        };
        for (av) |v| {
            const vf = self.pool.value_fp(v) catch |err| switch (err) {
                error.EvalFailed => return .{},
                else => |e| return e,
            };
            key_fp.lo = (key_fp.lo ^ vf.lo) *% 0x9E37_79B9_7F4A_7C15;
            key_fp.hi = (key_fp.hi ^ vf.hi) *% 0xBF58_476D_1CE4_E5B9;
        }
        if (self.op_memo.len == 0) {
            const mem = try self.gpa.alloc(OpMemoSlot, op_memo_size);
            @memset(mem, .{});
            self.op_memo = mem;
        }
        self.op_memo_probes +%= 1;
        const s0: usize = @intCast(key_fp.lo & op_memo_mask);
        const s1 = s0 ^ 1;
        for ([_]usize{ s0, s1 }) |idx| {
            const sl = &self.op_memo[idx];
            if (sl.def_id == d and sl.denv == denv and sl.key_fp.eql(key_fp)) {
                return .{ .hit = sl.res };
            }
        }
        const victim = if (self.op_memo[s0].def_id == invalid)
            s0
        else if (self.op_memo[s1].def_id == invalid)
            s1
        else if ((self.op_memo_probes & 1) == 0)
            s0
        else
            s1;
        return .{ .active = true, .slot = @intCast(victim), .key_fp = key_fp };
    }

    fn step_memo_user_def(
        self: *ModelEnv,
        f: Frame,
        d: DefId,
        denv: u32,
        args: []const NodeId,
    ) Error!void {
        assert(args.len >= 1 and args.len <= 3);
        assert(f.vbase <= self.vstack.items.len);
        if (!try self.collect(f, args)) return;
        const av = self.args_slice(f);
        const pr = try self.probe_op_memo(d, denv, av);
        if (pr.hit != none) return self.finish(pr.hit);
        const prms = self.def_params(d);
        var env = denv;
        for (prms, av) |prm, v| env = try self.bind_val(env, prm.name, v);
        value.truncate_list(&self.vstack, f.vbase);
        if (pr.active) {
            const pidx: u32 = @intCast(self.op_memo_pending.items.len);
            try self.op_memo_pending.append(self.gpa, .{
                .key_fp = pr.key_fp,
                .def_id = d,
                .denv = denv,
                .slot = pr.slot,
                .scratch_before = @intCast(self.pool.arenas[1].entries.items.len),
            });
            try self.push_body(f, self.def_of(d).body, env, 103, pidx, 0);
            return;
        }
        try self.push_body(f, self.def_of(d).body, env, 100, 0, 0);
    }

    fn store_op_memo(self: *ModelEnv, f: Frame, v: ValueId) Error!void {
        assert(f.a < self.op_memo_pending.items.len);
        assert(v != none);
        const p = self.op_memo_pending.items[f.a];
        value.truncate_list(&self.op_memo_pending, f.a);
        const impure = self.reads_cur != f.y or self.reads_nxt != f.x or
            @as(u32, @truncate(self.impure_calls)) != f.c;
        if (impure) {
            if (p.def_id < self.def_strict_mask.items.len) {
                self.def_strict_mask.items[p.def_id] |= 0x40;
            }
            return;
        }
        const scratch_now: u32 = @intCast(self.pool.arenas[1].entries.items.len);
        const work = scratch_now -| p.scratch_before;
        if (work < 32) {
            if (p.def_id < self.def_strict_mask.items.len) {
                const m = &self.def_strict_mask.items[p.def_id];
                if ((m.* & 0x60) == 0) {
                    const streak: u16 = @min((m.* >> 8) + 1, 16);
                    m.* = (m.* & 0xFF) | (streak << 8);
                    if (streak >= 16) m.* |= 0x40;
                }
            }
            return;
        }
        if (p.def_id < self.def_strict_mask.items.len) self.def_strict_mask.items[p.def_id] |= 0x20;
        if (self.op_memo.len == 0 or self.pool.has_lazy(v)) return;
        const e = self.pool.get(v);
        const is_scalar = e.tag == .bool_v or e.tag == .int_v or e.tag == .str_v or
            e.tag == .model_v;
        if (!is_scalar and (self.op_memo_promotes >= 4096 or e.n > 32)) return;
        const kept = self.pool.promote_keep_lazy(v) catch |err| switch (err) {
            error.EvalFailed => return,
            else => |er| return er,
        };
        if (ValuePool.is_scratch(kept)) return;
        if (self.lazy_fns.items.len > self.lazy_frozen and
            self.pool.has_lazy_above(kept, self.lazy_frozen)) return;
        if (!is_scalar) self.op_memo_promotes += 1;
        self.op_memo[p.slot] = .{
            .key_fp = p.key_fp,
            .def_id = p.def_id,
            .denv = p.denv,
            .res = kept,
        };
    }

    fn call_user_def(
        self: *ModelEnv,
        f: Frame,
        d: DefId,
        denv: u32,
        args: []const NodeId,
    ) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        if (self.def_params(d).len != args.len) {
            return self.fail(
                "The operator {s} requires {d} arguments, but is applied to {d}.",
                .{ self.name_text(self.def_of(d).name), self.def_params(d).len, args.len },
            );
        }
        if (self.def_of(d).body == invalid) return self.fail(
            "The operator {s} has no definition.",
            .{self.name_text(self.def_of(d).name)},
        );
        if (f.step == 0 and !f.lazy and self.can_memo_const_call(d, denv, args)) {
            return self.start_memo_call(f, d, denv, args);
        }
        if (f.step > 0 or try self.can_memo_def_entry(f, d, denv, args)) {
            return self.step_memo_user_def(f, d, denv, args);
        }
        const env = try self.bind_args(d, denv, args, f.env);
        assert(env < self.cells.items.len);
        try self.push_body(f, self.def_of(d).body, env, 100, 0, 0);
    }

    fn can_memo_const_call(
        self: *const ModelEnv,
        d: DefId,
        denv: u32,
        args: []const NodeId,
    ) bool {
        assert(d < self.store.defs.items.len);
        assert(denv < self.cells.items.len);
        if (self.is_worker or !self.frozen or self.step_budget != null) return false;
        if (self.has_cur_state or self.nxt != invalid or self.init_mode) return false;
        if (args.len == 0 or args.len > 4) return false;
        if (d >= self.def_level.items.len) return false;
        if (self.def_level.items[d] != 0 or self.def_impure.items[d]) return false;
        if (d < self.op_memo_stats.items.len and self.op_memo_stats.items[d].disabled) return false;
        if (self.cells.items[denv].kind != .root) return false;
        for (self.def_params(d)) |prm| {
            if (prm.arity != 0) return false;
        }
        return true;
    }

    fn start_memo_call(
        self: *ModelEnv,
        f: Frame,
        d: DefId,
        denv: u32,
        args: []const NodeId,
    ) Error!void {
        assert(args.len >= 1 and args.len <= 4);
        assert(f.vbase <= self.vstack.items.len);
        self.top().step = 100;
        try self.push_op(.memo_call, f.lazy, d, denv);
        const t = self.top();
        t.env = f.env;
        t.d = @intCast(args.len);
        try self.aux.appendSlice(self.gpa, args);
    }

    fn memo_val_small(self: *const ModelEnv, root: ValueId, budget: u32) bool {
        assert(root != none);
        assert(budget > 0);
        const p = &self.pool;
        if (p.has_lazy_above(root, 0)) return false;
        const FrameItem = struct { id: ValueId, idx: u32, end: u32 };
        var stack: [32]FrameItem = undefined;
        var sp: usize = 0;
        var cur: ValueId = root;
        var rem: u32 = budget;
        while (true) {
            if (rem == 0) return false;
            rem -= 1;
            const e = p.get(cur);
            switch (e.tag) {
                .bool_v, .int_v, .str_v, .model_v => {},
                .set_enum, .tuple => if (e.n > 0) {
                    if (e.n > rem or sp >= stack.len) return false;
                    stack[sp] = .{ .id = cur, .idx = 0, .end = e.n };
                    sp += 1;
                },
                .record => if (e.n > 0) {
                    if (e.n > rem or sp >= stack.len) return false;
                    stack[sp] = .{ .id = cur, .idx = e.n, .end = e.n * 2 };
                    sp += 1;
                },
                .fcn => if (e.n > 0) {
                    if (e.n * 2 > rem or sp >= stack.len) return false;
                    stack[sp] = .{ .id = cur, .idx = 0, .end = e.n * 2 };
                    sp += 1;
                },
                .interval, .subset, .fcn_set, .rec_set, .cross => {
                    const sz = p.known_size(cur);
                    if (sz < 0 or sz > rem) return false;
                    rem -= @intCast(sz);
                },
                .union_set => if (e.n > 0) {
                    if (e.n > rem or sp >= stack.len) return false;
                    stack[sp] = .{ .id = cur, .idx = 0, .end = e.n };
                    sp += 1;
                },
                .cup, .cap, .diff => {
                    if (sp + 2 > stack.len) return false;
                    stack[sp] = .{ .id = e.b, .idx = 0, .end = 0 };
                    sp += 1;
                    cur = e.a;
                    continue;
                },
                else => return false,
            }
            while (sp > 0) {
                const top_f = &stack[sp - 1];
                if (top_f.end == 0) {
                    cur = top_f.id;
                    sp -= 1;
                    break;
                }
                if (top_f.idx < top_f.end) {
                    cur = p.kid(top_f.id, top_f.idx);
                    top_f.idx += 1;
                    break;
                }
                sp -= 1;
            } else return true;
        }
    }

    fn note_memo_probe(self: *ModelEnv, d: DefId, is_hit: bool) Error!void {
        assert(d < self.store.defs.items.len);
        if (d >= self.op_memo_stats.items.len) {
            const old = self.op_memo_stats.items.len;
            try self.op_memo_stats.resize(self.gpa, self.store.defs.items.len);
            @memset(self.op_memo_stats.items[old..], .{});
        }
        const st = &self.op_memo_stats.items[d];
        assert(!st.disabled);
        st.probes += 1;
        if (is_hit) st.hits += 1;
        if (st.probes >= 1024 and st.hits * 8 < st.probes) st.disabled = true;
    }

    fn memo_args_hash(
        self: *ModelEnv,
        d: DefId,
        denv: u32,
        lazy: bool,
        xs: []const ValueId,
    ) Error!?u64 {
        assert(xs.len >= 1 and xs.len <= 4);
        assert(d < self.store.defs.items.len);
        var h: u64 = (@as(u64, d) *% 0x9E37_79B9_7F4A_7C15) ^
            (@as(u64, denv) *% 0xBF58_476D_1CE4_E5B9) ^
            @intFromBool(lazy);
        for (xs) |x| {
            if (!self.memo_val_small(x, 256)) return null;
            const fp = self.pool.value_fp(x) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return null,
            };
            h = (h ^ fp.lo) *% 0x94D0_49BB_1331_11EB;
            h = (h ^ fp.hi) *% 0xBF58_476D_1CE4_E5B9;
        }
        return h;
    }

    fn memo_lookup(self: *ModelEnv, key: OpMemoKey, xs: []const ValueId) Error!?ValueId {
        assert(xs.len == key.argc);
        assert(xs.len >= 1 and xs.len <= 4);
        const hit = if (key.denv < self.cells_frozen)
            self.perm_op_memo.get(key)
        else
            self.scratch_op_memo.get(key);
        const val = hit orelse return null;
        for (xs, 0..) |x, i| {
            if (!try self.pool.value_eq(val.args[i], x)) return null;
        }
        return val.result;
    }

    fn memo_store(self: *ModelEnv, key: OpMemoKey, xs: []const ValueId, res: ValueId) Error!void {
        assert(xs.len == key.argc);
        assert(res != none);
        if (self.pool.has_lazy_above(res, 0)) return;
        const rtag = self.pool.tag(res);
        if (rtag == .lazy_fcn or rtag == .filter_set) return;
        if (key.denv < self.cells_frozen) {
            if (self.perm_op_memo.count() >= 4096) return;
            if (!self.memo_val_small(res, 4096)) return;
            var pargs: [4]ValueId = .{ none, none, none, none };
            for (xs, 0..) |x, i| {
                pargs[i] = self.pool.promote(x) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return,
                };
            }
            const pres = self.pool.promote(res) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return,
            };
            try self.perm_op_memo.put(self.gpa, key, .{ .args = pargs, .result = pres });
            return;
        }
        if (self.scratch_op_memo.len >= 16384) return;
        var sargs: [4]ValueId = .{ none, none, none, none };
        for (xs, 0..) |x, i| sargs[i] = x;
        try self.scratch_op_memo.put(self.gpa, key, .{ .args = sargs, .result = res });
    }

    fn step_memo_call(self: *ModelEnv, f: Frame) Error!void {
        assert(f.op == .memo_call);
        assert(f.d >= 1 and f.d <= 4);
        if (f.step == 2) return self.finish(self.take());
        if (f.step == 1) {
            const res = self.take();
            const xs = self.vstack.items[f.vbase .. f.vbase + f.d];
            if (self.impure_calls == f.x) {
                const key: OpMemoKey = .{
                    .def = f.a,
                    .denv = f.b,
                    .lazy = @intFromBool(f.lazy),
                    .argc = @intCast(f.d),
                    .hash = f.y,
                };
                try self.memo_store(key, xs, res);
            }
            return self.finish(res);
        }
        const have: u32 = @intCast(self.vstack.items.len - f.vbase);
        if (have < f.d) return self.push_eval(self.aux.items[f.abase + have], f.env, true);
        const xs = self.vstack.items[f.vbase .. f.vbase + f.d];
        const h_opt = try self.memo_args_hash(f.a, f.b, f.lazy, xs);
        if (h_opt) |h| {
            const key: OpMemoKey = .{
                .def = f.a,
                .denv = f.b,
                .lazy = @intFromBool(f.lazy),
                .argc = @intCast(f.d),
                .hash = h,
            };
            if (try self.memo_lookup(key, xs)) |cached| {
                try self.note_memo_probe(f.a, true);
                return self.finish(cached);
            }
            try self.note_memo_probe(f.a, false);
        }
        var env = f.b;
        const params = self.def_params(f.a);
        for (params, xs) |prm, v| env = try self.bind_val(env, prm.name, v);
        const t = self.top();
        if (h_opt) |h| {
            t.step = 1;
            t.x = self.impure_calls;
            t.y = h;
        } else {
            t.step = 2;
        }
        try self.push_eval(self.def_of(f.a).body, env, f.lazy);
    }

    fn call_lambda(
        self: *ModelEnv,
        f: Frame,
        lam: NodeId,
        lenv: u32,
        args: []const NodeId,
    ) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        const l = self.node(lam).lambda;
        const params = AstStore.get_slice(ast.Param, &self.store.params, l.params);
        if (params.len != args.len) return self.fail(
            "A LAMBDA with {d} parameters is applied to {d} arguments.",
            .{ params.len, args.len },
        );
        var env = lenv;
        for (params, args) |prm, a| env = try self.bind_arg(env, prm, a, f.env);
        assert(env < self.cells.items.len);
        try self.push_body(f, l.body, env, 100, 0, 0);
    }

    fn cache_usable(self: *const ModelEnv, c: Cell, lazy: bool) bool {
        assert(c.scope < self.scopes.items.len);
        assert(c.kind == .thunk or c.kind == .let_val);
        if (!self.cache_valid(c)) return false;
        const tag = self.pool.tag(c.cache);
        return lazy or (tag != .lazy_fcn and tag != .filter_set);
    }

    fn is_small_const_interval_fcn(self: *ModelEnv, body: NodeId, env: u32) bool {
        assert(body != invalid);
        assert(env < self.cells.items.len);
        const e = self.node(body);
        if (e != .fcn_def) return false;
        if (e.fcn_def.rec_name != invalid or e.fcn_def.bounds.len != 1) return false;
        const b = self.bound_at(e.fcn_def.bounds.start);
        if (b.is_tuple or b.names.len != 1 or b.set_node == invalid) return false;
        const sv = self.eval_const_simple(b.set_node, env) orelse return false;
        if (self.pool.tag(sv) != .interval) return false;
        const sz = self.pool.known_size(sv);
        return sz >= 0 and sz <= 4096;
    }

    fn ev_def_call(
        self: *ModelEnv,
        f: Frame,
        d: DefId,
        scope: u32,
        args: []const NodeId,
        qualified: bool,
    ) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        if (self.def_over.get(d)) |ov| {
            if (self.override_applies(ov, self.scope_of(f.env), qualified)) {
                return self.ev_override(f, ov, self.def_of(d).name, args);
            }
        }
        return self.ev_def_call_no_over(f, d, scope, args);
    }

    fn ev_def_call_no_over(
        self: *ModelEnv,
        f: Frame,
        d: DefId,
        scope: u32,
        args: []const NodeId,
    ) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(d < self.store.defs.items.len);
        const def = self.def_of(d);
        if (def.inst_id != invalid) return self.fail(
            "The instance {s} is not a value.",
            .{self.name_text(def.name)},
        );
        const denv = self.scopes.items[scope].root;
        if (args.len == 0 and self.def_params(d).len == 0) {
            const key = (@as(u64, d) << 32) | scope;
            if (self.def_cache.get(key)) |v| return self.finish(v);
            const constant = self.def_level.items[d] == 0 and !self.def_impure.items[d];
            const persistent = self.consts_ready and (!self.frozen or scope < self.scopes_frozen);
            const cacheable = persistent and constant;
            if (def.body == invalid) return self.fail(
                "The operator {s} has no definition.",
                .{self.name_text(def.name)},
            );
            if (cacheable) {
                if (!self.is_worker and !f.lazy and self.frozen and self.step_budget == null) {
                    const b = self.node(def.body);
                    const try_ir = switch (b) {
                        .set_map => true,
                        .set_filter => |sf| !self.filter_prefers_stream(sf.pred),
                        else => false,
                    };
                    if (try_ir) {
                        if (try general_ir.eval_const_node(self, def.body, denv)) |v| {
                            const kept = self.pool.promote_keep_lazy(v) catch |err| switch (err) {
                                error.EvalFailed => v,
                                else => |e| return e,
                            };
                            const has_scratch_lazy =
                                self.lazy_fns.items.len > self.lazy_frozen and
                                self.pool.has_lazy_above(kept, self.lazy_frozen);
                            if (!ValuePool.is_scratch(kept) and !has_scratch_lazy) {
                                try self.def_cache.put(self.gpa, key, kept);
                            }
                            return self.finish(kept);
                        }
                    }
                }
                var call_f = f;
                if (!self.is_worker and f.lazy and
                    self.is_small_const_interval_fcn(def.body, denv))
                {
                    call_f.lazy = false;
                }
                return self.push_body(call_f, def.body, denv, 102, d, scope);
            }
        }
        try self.call_user_def(f, d, denv, args);
    }

    /// A use of `name` that the configuration overrides with a value, table, builtin, or operator.
    fn ev_override(
        self: *ModelEnv,
        f: Frame,
        ov: Override,
        name: StrId,
        args: []const NodeId,
    ) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(ov.val != none or ov.def != invalid or ov.builtin != invalid or ov.table_len > 0);
        if (ov.table_len > 0) return self.ev_op_table(f, ov, name, args);
        if (ov.val != none) {
            if (args.len > 0 and !ov.from_def) return self.not_operator(name);
            return self.finish(ov.val);
        }
        if (ov.builtin != invalid) return self.ev_builtin(f, ov.builtin, args);
        try self.ev_def_call_no_over(f, ov.def, self.over_scope(ov), args);
    }

    fn ev_op_table(
        self: *ModelEnv,
        f: Frame,
        ov: Override,
        name: StrId,
        args: []const NodeId,
    ) Error!void {
        assert(ov.table_len > 0);
        assert(f.vbase <= self.vstack.items.len);
        if (!try self.collect(f, args)) return;
        const xs = self.args_slice(f);
        const entries = self.const_op_entries.items[ov.table_start..][0..ov.table_len];
        for (entries) |ent| {
            if (ent.arity != xs.len) continue;
            const eargs = self.const_op_vals.items[ent.args_start .. ent.args_start + ent.arity];
            var match = true;
            for (eargs, xs) |ea, x| {
                if (!try self.pool.value_eq(ea, x)) {
                    match = false;
                    break;
                }
            }
            if (match) return self.finish(ent.val);
        }
        return self.fail(
            "Operator {s} is not defined in the configuration for the given arguments.",
            .{self.name_text(name)},
        );
    }

    fn read_var(self: *ModelEnv, name: StrId) Error!ValueId {
        assert(name != invalid);
        if (is_enabled_state(self.cur)) {
            const di = self.cur - enabled_state_base;
            const v = self.lookup_enabled(di, name) orelse return self.undefined_ident(name);
            self.reads_nxt += 1;
            return v;
        }
        const idx = self.var_index.get(name) orelse return self.undefined_ident(name);
        assert(idx < self.var_count());
        if (self.cur == invalid) return self.fail(
            "Attempted to read the variable {s} where no state is available.",
            .{self.name_text(name)},
        );
        const v = self.state_mem.items[self.cur + idx];
        if (v == none) return self.undefined_ident(name);
        if (self.prime_depth > 0) self.reads_nxt += 1 else self.reads_cur += 1;
        return v;
    }

    /// A state variable (substitutions were already followed by `resolve_ref`).
    fn ev_variable(self: *ModelEnv, f: Frame, name: StrId, args: []const NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        if (args.len > 0) return self.fail(
            "The variable {s} is not an operator.",
            .{self.name_text(name)},
        );
        return self.finish(try self.read_var(name));
    }

    /// A CONSTANT of the specification: its configuration value, or the operator the
    /// configuration substitutes for it, applied to `args`.
    fn ev_constant(self: *ModelEnv, f: Frame, name: StrId, args: []const NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(name != invalid);
        const ov = self.const_vals.get(name) orelse return self.undefined_ident(name);
        try self.ev_override(f, ov, name, args);
    }

    // ---------------------------------------------------------------- builtins

    fn ev_builtin(self: *ModelEnv, f: Frame, bi: u32, args: []const NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(bi < stdlib.table.len);
        if (self.builtin_over.count() > 0) {
            if (self.builtin_over.get(bi)) |ov| {
                if (ov.table_len > 0) {
                    const nm = if (self.is_worker)
                        self.strings.lookup(stdlib.table[bi].name) orelse {
                            self.pool.need_serial = true;
                            return error.EvalFailed;
                        }
                    else
                        try self.strings.intern(self.gpa, stdlib.table[bi].name);
                    return self.ev_op_table(f, ov, nm, args);
                }
            }
        }
        const info = stdlib.table[bi].info;
        if (info.kind == .constant) {
            if (args.len > 0) return self.fail("{s} takes no arguments.", .{stdlib.table[bi].name});
            if (is_impure(info.id)) self.impure_calls +%= 1;
            return self.finish(try stdlib.call(&self.ctx, info.id, &.{}));
        }
        if (args.len != info.arity) {
            return self.fail(
                "The operator {s} requires {d} arguments, but is applied to {d}.",
                .{ stdlib.table[bi].name, info.arity, args.len },
            );
        }
        if (info.id == .tlc_cache) return self.ev_tlc_cache(f, args);
        if (info.id == .assert_error) return self.ev_assert_error(f, args);
        if (info.kind == .higher_order) return self.start_ho(f, info, args);
        switch (info.id) {
            .head, .tail, .len, .sub_seq, .append => {
                if (!try self.collect_lazy_force(f, args, .top_fcn)) return;
            },
            .is_finite_set => {
                if (!try self.collect_lazy(f, args, f.lazy)) return;
            },
            .cardinality => {
                if (f.step < 2) {
                    if (!try self.collect_lazy(f, args, f.lazy)) return;
                    const s = self.args_slice(f)[0];
                    if (self.pool.is_raw_set(s) and self.pool.has_lazy(s)) {
                        _ = self.take();
                        self.top().step = 2;
                        return self.push_op(.force, false, s, 0);
                    }
                }
            },
            else => {
                if (!try self.collect_lazy_force(f, args, .deep)) return;
            },
        }
        const v = try self.call_builtin(info.id, self.args_slice(f));
        try self.finish(v);
    }

    fn ev_tlc_cache(self: *ModelEnv, f: Frame, args: []const NodeId) Error!void {
        assert(args.len == 2);
        assert(f.vbase <= self.vstack.items.len);
        if (self.is_worker) {
            self.pool.need_serial = true;
            return error.EvalFailed;
        }
        switch (f.step) {
            0 => {
                self.top().step = 1;
                return self.push_eval(args[1], f.env, false);
            },
            1 => {
                const deps_v = self.take();
                const fp = (try self.pool.value_fp(deps_v)).fold64();
                const key = ValuePool.mix_add(@as(u64, f.node) *% 0x9e3779b97f4a7c15, fp);
                if (self.tlc_cache.get(key)) |cached| return self.finish(cached);
                const t = self.top();
                t.x = key;
                t.step = 2;
                return self.push_eval(args[0], f.env, false);
            },
            else => {
                const v = self.take();
                const kept = self.pool.promote_keep_lazy(v) catch |err| switch (err) {
                    error.EvalFailed => return self.finish(v),
                    else => |e| return e,
                };
                try self.tlc_cache.put(self.gpa, f.x, kept);
                return self.finish(kept);
            },
        }
    }

    fn ev_assert_error(self: *ModelEnv, f: Frame, args: []const NodeId) Error!void {
        assert(args.len == 2);
        assert(f.vbase <= self.vstack.items.len);
        if (f.step == 0) {
            self.top().step = 1;
            return self.push_eval(args[0], f.env, false);
        }
        const exp = self.take();
        if (self.pool.tag(exp) != .str_v) return self.pool.fail_value(
            "The first argument of AssertError must be a string, got ",
            exp,
            "",
        );
        const t = self.top();
        t.op = .assert_error;
        t.a = exp;
        self.impure_calls +%= 1;
        t.b = @intCast(self.hos.items.len);
        t.c = @intCast(self.drivers.items.len);
        t.d = @intCast(self.pool.mem_stack.items.len);
        t.x = @as(u64, self.cur) | (@as(u64, self.nxt) << 32);
        const cur_len: u64 = @intCast(self.cursors.items.len);
        assert(cur_len <= 0x7FFF_FFFF);
        t.y = @as(u64, @intFromBool(self.init_mode)) |
            (cur_len << 1) |
            (@as(u64, self.prime_depth) << 32);
        return self.push_eval(args[1], f.env, false);
    }

    fn call_builtin(self: *ModelEnv, id: stdlib.Fn, args: []const ValueId) Error!ValueId {
        assert(args.len <= 5);
        var copy: [5]ValueId = undefined;
        @memcpy(copy[0..args.len], args);
        if (is_impure(id)) self.impure_calls +%= 1;
        self.ctx.assert_failed = false;
        self.ctx.prime_depth = self.prime_depth;
        const v = try stdlib.call(&self.ctx, id, copy[0..args.len]);
        assert(v != none);
        return v;
    }

    /// A higher-order builtin: operator arguments become op cells, the others are evaluated;
    /// then the frame turns into an `ho` frame that drives `stdlib.ho_step`.
    fn start_ho(self: *ModelEnv, f: Frame, info: stdlib.Info, args: []const NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        if (is_impure(info.id)) self.impure_calls +%= 1;
        var k: u32 = f.step;
        while (k < args.len and (info.ops >> @intCast(k)) & 1 == 1) : (k += 1) {
            const cell = try self.bind_op_arg(f.env, param_name, args[k], f.env);
            try self.vstack.append(self.gpa, cell);
        }
        if (k < args.len) {
            self.top().step = k + 1;
            return self.push_eval(args[k], f.env, false);
        }
        assert(self.vstack.items.len == f.vbase + args.len);
        const hi: u32 = @intCast(self.hos.items.len);
        try self.hos.append(self.gpa, .{ .id = info.id });
        const t = self.top();
        t.op = .ho;
        t.a = hi;
        t.b = info.ops;
        t.c = @intCast(args.len);
        t.step = 0;
    }

    fn step_ho(self: *ModelEnv, f: Frame) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        const argc = f.c;
        assert(f.a == self.hos.items.len - 1);
        var last_v: ValueId = none;
        if (f.step == 1) last_v = self.take();
        var vals: [5]ValueId = undefined;
        var k: u32 = 0;
        while (k < argc) : (k += 1) {
            const op_pos = (f.b >> @intCast(k)) & 1 == 1;
            vals[k] = if (op_pos) none else self.vstack.items[f.vbase + k];
        }
        const r = try stdlib.ho_step(&self.ctx, &self.hos.items[f.a], vals[0..argc], last_v);
        switch (r) {
            .done => |v| {
                var h = self.hos.pop().?;
                h.deinit(self.gpa);
                try self.finish(v);
            },
            .call => |c| {
                self.top().step = 1;
                const cell = self.vstack.items[f.vbase + c.op];
                try self.vstack.appendSlice(self.gpa, c.argv[0..c.argc]);
                try self.push(.{
                    .op = .call_op,
                    .vbase = @intCast(self.vstack.items.len - c.argc),
                    .abase = @intCast(self.aux.items.len),
                    .a = cell,
                    .b = c.argc,
                });
            },
        }
    }

    /// Applies op cell `a` to the `b` values on the stack.
    fn step_call_op(self: *ModelEnv, f: Frame) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        if (f.step == 1) return self.finish(self.take());
        const c = self.cells.items[f.a];
        const vals = self.args_slice(f);
        assert(vals.len == f.b);
        switch (c.kind) {
            .op_builtin => {
                const info = stdlib.table[c.a].info;
                if (info.kind == .higher_order) return self.fail(
                    "A higher-order builtin cannot be passed as an operator argument here.",
                    .{},
                );
                return self.finish(try self.call_builtin(info.id, vals));
            },
            .op_def, .op_let => {
                const params = self.def_params(c.a);
                if (params.len != vals.len) return self.fail(
                    "The operator argument expects {d} arguments, but is applied to {d}.",
                    .{ params.len, vals.len },
                );
                var env = c.b;
                for (params, vals) |prm, v| env = try self.bind_val(env, prm.name, v);
                self.top().step = 1;
                return self.push_eval(self.def_of(c.a).body, env, false);
            },
            .op_lambda => {
                const l = self.node(c.a).lambda;
                const params = AstStore.get_slice(ast.Param, &self.store.params, l.params);
                if (params.len != vals.len) return self.fail(
                    "A LAMBDA with {d} parameters is applied to {d} arguments.",
                    .{ params.len, vals.len },
                );
                var env = c.b;
                for (params, vals) |prm, v| env = try self.bind_val(env, prm.name, v);
                self.top().step = 1;
                return self.push_eval(l.body, env, false);
            },
            .op_subexpr => {
                const sr = try self.resolve_subexpr_apply(c.a, c.b, &.{}, vals, c.b);
                self.top().step = 1;
                return self.push_eval(sr.node, sr.env, false);
            },
            else => return self.fail(
                "The argument {s} is not an operator.",
                .{self.name_text(c.name)},
            ),
        }
    }

    fn ev_apply_expr(self: *ModelEnv, f: Frame, callee: NodeId, args_r: RangeSlice) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        if (f.step >= 100) return self.ev_name_done(f);
        const e = self.node(callee);
        if (e == .subexpr) {
            const sr = try self.resolve_subexpr_apply(
                f.node,
                f.env,
                &.{},
                &.{},
                f.env,
            );
            return self.push_body(f, sr.node, sr.env, 100, 0, 0);
        }
        if (e != .lambda) return self.fail(
            "Only a LAMBDA expression can be applied to arguments here.",
            .{},
        );
        assert(callee != invalid);
        try self.call_lambda(f, callee, f.env, self.node_ids(args_r));
    }

    // ---------------------------------------------------------------- operators

    fn shadowed_spellings(kind: ast.OpKind) []const []const u8 {
        return switch (kind) {
            .add => &.{"+"},
            .sub => &.{"-"},
            .mul => &.{"*"},
            .div_floor => &.{"\\div"},
            .div_real => &.{"/"},
            .mod_op => &.{"%"},
            .pow_op => &.{"^"},
            .lt => &.{"<"},
            .le => &.{ "<=", "=<", "\\leq" },
            .gt => &.{">"},
            .ge => &.{ ">=", "\\geq" },
            .dot_dot => &.{".."},
            .neg => &.{"-."},
            .cup => &.{ "\\cup", "\\union" },
            .cap => &.{ "\\cap", "\\intersect" },
            .set_diff => &.{"\\"},
            .subseteq => &.{"\\subseteq"},
            .seq_cat => &.{ "\\o", "\\circ" },
            .fcn_single => &.{":>"},
            .fcn_combine => &.{"@@"},
            .cdot => &.{"\\cdot"},
            else => &.{},
        };
    }

    fn find_shadowed_op(self: *ModelEnv, kind: ast.OpKind, env: u32) Error!?StrId {
        assert(env < self.cells.items.len);
        const bit = shadowable_op_bit(kind) orelse return null;
        if ((self.any_shadowed_ops & (@as(u64, 1) << bit)) == 0) return null;
        const sc = self.scope_of(env);
        for (shadowed_spellings(kind)) |sp| {
            const sid = self.strings.lookup(sp) orelse continue;
            if (self.lookup_local(env, sid)) |c| {
                const cell = self.cells.items[c];
                if (cell.kind != .inst_open) return sid;
                const isc = try self.inst_scope(cell.a, cell.b);
                const r = try self.scope_res(.{ .kind = .missing, .name = sid }, isc);
                if (r.kind == .sym) return sid;
            }
            const r = try self.scope_res(.{ .kind = .missing, .name = sid }, sc);
            if (r.kind == .sym) return sid;
            if (self.builtin_over.count() > 0) {
                if (self.builtin_names.get(sid) orelse builtin_index(sp)) |bi| {
                    if (self.builtin_over.contains(bi)) return sid;
                }
            }
        }
        return null;
    }

    fn ev_op(self: *ModelEnv, f: Frame, kind: ast.OpKind, args_r: RangeSlice) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        if (self.any_shadowed_ops != 0) {
            if (f.step >= 100) return self.ev_name_done(f);
            if (try self.find_shadowed_op(kind, f.env)) |sid| {
                return self.ev_name(f, sid, invalid, args_r);
            }
        }
        const args = self.node_ids(args_r);
        switch (kind) {
            .and_op, .conj_list, .or_op, .disj_list => return self.ev_junction(f, kind, args),
            .not_op => {
                if (!try self.collect_lazy(f, args, f.lazy)) return;
                return self.finish(
                    self.pool.mk_bool(!try self.want_bool(self.args_slice(f)[0], "~")),
                );
            },
            .imp => return self.ev_implies(f, args),
            .eqv => {
                if (!try self.collect_lazy(f, args, f.lazy)) return;
                const a = try self.want_bool(self.args_slice(f)[0], "<=>");
                const b = try self.want_bool(self.args_slice(f)[1], "<=>");
                return self.finish(self.pool.mk_bool(a == b));
            },
            .eq, .ne => {
                if (!try self.collect_lazy_force(f, args, .deep)) return;
                const xs = self.args_slice(f);
                const eq = try self.pool.value_eq(xs[0], xs[1]);
                return self.finish(self.pool.mk_bool(eq == (kind == .eq)));
            },
            .in_set, .not_in_set => return self.ev_membership(f, kind == .in_set, args),
            .subseteq => return self.ev_subseteq(f, args),
            .cap, .set_diff => {
                if (!try self.collect_lazy_force(f, args, .deep)) return;
                const xs = self.args_slice(f);
                if (try self.maybe_set_filter_bin(kind, xs[0], xs[1])) return;
                return self.finish(try self.op_values(kind, xs));
            },
            .prime => return self.ev_prime(f, args[0]),
            .unchanged => {
                if (f.step == 1) return self.finish(self.take());
                self.top().step = 1;
                return self.push_unch(args[0], f.env, false);
            },
            .enabled => return self.ev_enabled(f, args[0]),
            .box_act, .angle_act => return self.ev_act(f, kind, args),
            .always, .eventually, .leads_to, .wf, .sf, .guarantee => return self.temporal_error(),
            .cdot => return self.ev_cdot(f, args[0], args[1]),
            .domain => return self.ev_domain(f, args[0]),
            .big_union => return self.ev_big_union(f, args),
            .set_enum, .tuple => {
                if (!try self.collect_lazy(f, args, f.lazy)) return;
                const xs = try self.copy_vals(self.args_slice(f));
                return self.finish(if (kind == .tuple)
                    try self.pool.mk_tuple(xs)
                else
                    try self.pool.mk_set_raw(xs));
            },
            else => {
                const mode: CollectForce = if (kind == .seq_cat) .top_fcn else .deep;
                if (!try self.collect_lazy_force(f, args, mode)) return;
                return self.finish(try self.op_values(kind, self.args_slice(f)));
            },
        }
    }

    fn ev_big_union(self: *ModelEnv, f: Frame, args: []const NodeId) Error!void {
        assert(args.len == 1);
        assert(f.vbase <= self.vstack.items.len);
        const inner = self.node(args[0]);
        if (inner == .op and inner.op.kind == .set_enum) {
            if (!try self.collect_lazy_force(f, self.node_ids(inner.op.args), .deep)) return;
            const parts = try self.copy_vals(self.args_slice(f));
            return self.finish(try stdlib.big_union_parts(&self.pool, parts));
        }
        if (inner == .set_map) {
            if (f.step == 0) {
                self.top().step = 1;
                return self.push_eval_mode(args[0], f.env, f.lazy, true);
            }
            const v = self.take();
            if (f.step == 1 and self.pool.has_lazy(v)) {
                self.top().step = 2;
                return self.push_op(.force, false, v, 0);
            }
            return self.finish(try stdlib.big_union(&self.pool, v));
        }
        if (!try self.collect_lazy_force(f, args, .deep)) return;
        return self.finish(try stdlib.big_union(&self.pool, self.args_slice(f)[0]));
    }

    fn maybe_set_filter_bin(
        self: *ModelEnv,
        kind: ast.OpKind,
        a: ValueId,
        b: ValueId,
    ) Error!bool {
        assert(kind == .cap or kind == .set_diff);
        const p = &self.pool;
        if (!p.is_set(a) or !p.is_set(b)) return false;
        const a_en = p.enumerable(a);
        const b_en = p.enumerable(b);
        if (a_en and !b_en) {
            const t = self.top();
            t.op = .set_filter_bin;
            t.a = try p.elems(a);
            t.b = b;
            t.c = 0;
            t.d = @intFromBool(kind == .cap);
            t.step = 0;
            return true;
        }
        if (kind == .cap and !a_en and b_en) {
            const t = self.top();
            t.op = .set_filter_bin;
            t.a = try p.elems(b);
            t.b = a;
            t.c = 0;
            t.d = 1;
            t.step = 0;
            return true;
        }
        return false;
    }

    fn step_set_filter_bin(self: *ModelEnv, f: Frame) Error!void {
        assert(f.op == .set_filter_bin);
        assert(f.abase <= self.aux.items.len);
        const p = &self.pool;
        const want_in = f.d == 1;
        if (f.step == 1) {
            const yes = p.bool_of(self.take());
            if (yes == want_in) try self.aux.append(self.gpa, p.elem_at(f.a, f.c));
            const t = self.top();
            t.c += 1;
            t.step = 0;
        }
        const t = self.top();
        const n = p.elem_count(t.a);
        while (t.c < n) : (t.c += 1) {
            const x = p.elem_at(t.a, t.c);
            if (try p.try_fast_contains(t.b, x)) |yes| {
                if (yes == want_in) try self.aux.append(self.gpa, x);
                continue;
            }
            const base = try p.mem_begin(t.b, x);
            switch (try p.mem_step(base, null)) {
                .done => |yes| if (yes == want_in) try self.aux.append(self.gpa, x),
                .filter => |flt| {
                    t.step = 1;
                    return self.push_mem_resumed(base, flt.handle, flt.val, flt.dom);
                },
            }
        }
        const kept = try self.copy_vals(self.aux.items[t.abase..]);
        return self.finish(try p.mk_set_sorted(.scratch, kept));
    }

    fn op_values(self: *ModelEnv, kind: ast.OpKind, xs: []const ValueId) Error!ValueId {
        const p = &self.pool;
        assert(p.consistent());
        assert(xs.len > 0 or kind == .set_enum or kind == .tuple);
        return switch (kind) {
            .add => stdlib.arith(p, .plus, xs[0], xs[1]),
            .sub => stdlib.arith(p, .minus, xs[0], xs[1]),
            .mul => stdlib.arith(p, .times, xs[0], xs[1]),
            .div_floor => stdlib.arith(p, .div_floor, xs[0], xs[1]),
            .div_real => stdlib.arith(p, .div_real, xs[0], xs[1]),
            .mod_op => stdlib.arith(p, .mod_op, xs[0], xs[1]),
            .pow_op => stdlib.arith(p, .pow_op, xs[0], xs[1]),
            .lt => stdlib.arith(p, .lt, xs[0], xs[1]),
            .le => stdlib.arith(p, .le, xs[0], xs[1]),
            .gt => stdlib.arith(p, .gt, xs[0], xs[1]),
            .ge => stdlib.arith(p, .ge, xs[0], xs[1]),
            .dot_dot => stdlib.arith(p, .dot_dot, xs[0], xs[1]),
            .neg => stdlib.negate(p, xs[0]),
            .subseteq => stdlib.subseteq(p, xs[0], xs[1]),
            .cup => stdlib.set_union(p, xs[0], xs[1]),
            .cap => stdlib.set_intersect(p, xs[0], xs[1]),
            .set_diff => stdlib.set_difference(p, xs[0], xs[1]),
            .powerset => self.set_op1(xs[0], .subset),
            .big_union => stdlib.big_union(p, xs[0]),
            .set_enum => p.mk_set_raw(try self.copy_vals(xs)),
            .tuple => p.mk_tuple(try self.copy_vals(xs)),
            .cross => self.cross(xs),
            .fcn_set => self.fcn_set(xs[0], xs[1]),
            .seq_cat => stdlib.seq_concat(p, xs[0], xs[1]),
            .fcn_combine => stdlib.at_at(p, xs[0], xs[1]),
            .fcn_single => stdlib.colon_gt(p, xs[0], xs[1]),
            else => self.fail("Internal error: unexpected operator {s}.", .{@tagName(kind)}),
        };
    }

    /// Copies values off the value stack (the pool must not read its own buffers).
    fn copy_vals(self: *ModelEnv, xs: []const ValueId) Error![]const ValueId {
        assert(xs.len <= std.math.maxInt(u32));
        self.scratch_list.clearRetainingCapacity();
        try self.scratch_list.appendSlice(self.gpa, xs);
        assert(self.scratch_list.items.len == xs.len);
        return self.scratch_list.items;
    }

    fn set_op1(self: *ModelEnv, s: ValueId, t: value.Tag) Error!ValueId {
        assert(s != none);
        assert(t == .subset);
        if (!self.pool.is_set(s)) return self.pool.fail_value(
            "Attempted to compute SUBSET of the non-set value ",
            s,
            "",
        );
        return self.pool.mk_subset(s);
    }

    fn cross(self: *ModelEnv, xs: []const ValueId) Error!ValueId {
        assert(xs.len <= std.math.maxInt(u32));
        for (xs) |s| {
            if (!self.pool.is_set(s)) return self.pool.fail_value(
                "Attempted to compute the cartesian product with the non-set value ",
                s,
                "",
            );
        }
        assert(xs.len >= 2);
        return self.pool.mk_cross(try self.copy_vals(xs));
    }

    fn fcn_set(self: *ModelEnv, d: ValueId, r: ValueId) Error!ValueId {
        assert(r != none);
        if (!self.pool.is_set(d)) return self.pool.fail_value(
            "Attempted to form a set of functions from the non-set value ",
            d,
            "",
        );
        if (!self.pool.is_set(r)) return self.pool.fail_value(
            "Attempted to form a set of functions to the non-set value ",
            r,
            "",
        );
        assert(d != none);
        return self.pool.mk_fcn_set(d, r);
    }

    /// /\ and \/ (n-ary), short-circuiting left to right: untaken operands are never evaluated.
    fn ev_junction(self: *ModelEnv, f: Frame, kind: ast.OpKind, args: []const NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        const is_and = kind == .and_op or kind == .conj_list;
        if (f.step > 0) {
            const b = try self.want_bool(self.take(), if (is_and) "/\\" else "\\/");
            if (b != is_and) return self.finish(self.pool.mk_bool(b));
        }
        if (f.step == args.len) return self.finish(self.pool.mk_bool(is_and));
        assert(f.step < args.len);
        self.top().step = f.step + 1;
        try self.push_eval(args[f.step], f.env, f.lazy);
    }

    fn ev_implies(self: *ModelEnv, f: Frame, args: []const NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(args.len == 2);
        switch (f.step) {
            0 => {
                self.top().step = 1;
                try self.push_eval(args[0], f.env, f.lazy);
            },
            1 => {
                if (!try self.want_bool(self.take(), "=>")) return self.finish(
                    self.pool.mk_bool(true),
                );
                self.top().step = 2;
                try self.push_eval(args[1], f.env, f.lazy);
            },
            else => try self.finish(self.pool.mk_bool(try self.want_bool(self.take(), "=>"))),
        }
    }

    fn ev_membership(self: *ModelEnv, f: Frame, in: bool, args: []const NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        if (f.step == 4) return self.pool.fail_value(
            "Attempted to check membership in the non-set value\n",
            self.take(),
            "",
        );
        if (f.step == 5) {
            self.vstack.items[f.vbase] = self.take();
            self.top().d |= 1;
            self.top().step = 2;
        } else if (f.step == 6) {
            self.vstack.items[f.vbase + 1] = self.take();
            self.top().d |= 2;
            self.top().step = 2;
        }
        if (f.step < 2) {
            // Keep filtered sets lazy on the RHS while propagating KeepLazy to both sides.
            self.top().step = f.step + 1;
            const rhs = f.step == 1;
            return self.push_eval_mode(args[f.step], f.env, f.lazy, rhs);
        }
        assert(self.vstack.items.len == f.vbase + 2);
        const xs = self.args_slice(f);
        const x = xs[0];
        const s = xs[1];
        if (self.pool.tag(s) == .lazy_fcn) {
            // Not a set: force it (as an eager evaluation would) for the error message.
            self.top().step = 4;
            return self.push_op(.force, false, s, 0);
        }
        const forced_bits = self.top().d;
        if ((forced_bits & 1) == 0 and self.pool.tag(s) != .fcn_set and
            self.pool.has_lazy(x))
        {
            self.top().step = 5;
            return self.push_op(.force, false, x, 0);
        }
        if ((forced_bits & 2) == 0 and self.pool.tag(s) == .set_enum and self.pool.has_lazy(s)) {
            self.top().step = 6;
            return self.push_op(.force, false, s, 0);
        }
        if (self.pool.tag(x) == .lazy_fcn and self.pool.tag(s) == .fcn_set) {
            const ex = self.pool.get(x);
            if (ex.i > 0 and ex.i != none) {
                const dom: ValueId = @intCast(ex.i);
                _ = try self.pool.set_size(dom);
            }
        }
        if (try self.pool.try_fast_contains(s, x)) |yes| {
            return self.finish(self.pool.mk_bool(yes == in));
        }
        const base = try self.pool.mem_begin(s, x);
        switch (try self.pool.mem_step(base, null)) {
            .done => |yes| return self.finish(self.pool.mk_bool(yes == in)),
            .filter => |flt| {
                const t = self.top();
                t.op = .mem;
                t.a = @intCast(base);
                t.x = @intFromBool(!in);
                t.step = 1;
                return self.push_filter_pred(flt.handle, flt.val, flt.dom);
            },
        }
    }

    /// Starts the predicate of lazy filter `handle` on `val`, an element of its domain `dom`.
    /// A tuple of another length in an enumerated domain fails the predicate without binding,
    /// as the eager filter skips it (`filter_skip_arity`).
    fn push_filter_pred(self: *ModelEnv, handle: u32, val: ValueId, dom: ValueId) Error!void {
        assert(handle < self.lazy_fns.items.len);
        assert(val != none);
        const lf = self.lazy_fns.items[handle];
        const sf = self.node(lf.node).set_filter;
        const skip_len = if (dom == none) 0 else self.filter_skip_arity(dom, sf.bound);
        if (self.is_tuple_of_other_len(val, skip_len)) {
            return self.vstack.append(self.gpa, self.pool.mk_bool(false));
        }
        const env = try self.bind_bound(lf.env, sf.bound, val);
        try self.push_eval(sf.pred, env, false);
    }

    fn push_mem_resumed(
        self: *ModelEnv,
        base: usize,
        handle: u32,
        val: ValueId,
        dom: ValueId,
    ) Error!void {
        assert(base <= self.pool.mem_stack.items.len);
        assert(handle < self.lazy_fns.items.len and val != none);
        try self.push(.{
            .op = .mem,
            .step = 1,
            .vbase = @intCast(self.vstack.items.len),
            .abase = @intCast(self.aux.items.len),
            .a = @intCast(base),
            .x = 0,
        });
        try self.push_filter_pred(handle, val, dom);
    }

    fn step_mem(self: *ModelEnv, f: Frame) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.op == .mem);
        const ok: ?bool = if (f.step == 1) try self.want_bool(
            self.take(),
            "set filter predicate",
        ) else null;
        switch (try self.pool.mem_step(f.a, ok)) {
            .done => |yes| try self.finish(self.pool.mk_bool(yes != (f.x == 1))),
            .filter => |flt| {
                self.top().step = 1;
                try self.push_filter_pred(flt.handle, flt.val, flt.dom);
            },
        }
    }

    /// A \subseteq B: handles nested lazy `filter_set`s in B via `mem_step`.
    fn ev_subseteq(self: *ModelEnv, f: Frame, args: []const NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(args.len == 2);
        const p = &self.pool;
        if (f.step < 10) {
            if (!try self.collect_lazy_force(f, args, .deep)) return;
            const xs = self.args_slice(f);
            var a = xs[0];
            var b = xs[1];
            if (!p.is_set(a) or !p.is_set(b)) return self.finish(try stdlib.subseteq(p, a, b));
            while (p.tag(a) == .subset and p.tag(b) == .subset) {
                a = p.get(a).a;
                b = p.get(b).a;
            }
            if (!p.enumerable(a) or (p.tag(a) == .interval and p.tag(b) == .interval)) {
                return self.finish(try stdlib.subseteq(p, a, b));
            }
            const t = self.top();
            t.a = try p.elems(a);
            t.b = b;
            t.c = 0;
            t.step = 10;
        } else if (f.step == 11) {
            if (!p.bool_of(self.take())) return self.finish(p.mk_bool(false));
            const t = self.top();
            t.c += 1;
            t.step = 10;
        }
        const t = self.top();
        const n = p.elem_count(t.a);
        while (t.c < n) : (t.c += 1) {
            const x = p.elem_at(t.a, t.c);
            if (try p.try_fast_contains(t.b, x)) |yes| {
                if (!yes) return self.finish(p.mk_bool(false));
                continue;
            }
            const base = try p.mem_begin(t.b, x);
            switch (try p.mem_step(base, null)) {
                .done => |yes| if (!yes) return self.finish(p.mk_bool(false)),
                .filter => |flt| {
                    t.step = 11;
                    return self.push_mem_resumed(base, flt.handle, flt.val, flt.dom);
                },
            }
        }
        return self.finish(p.mk_bool(true));
    }

    fn bind_bound(self: *ModelEnv, env: u32, b: ast.Bound, v: ValueId) Error!u32 {
        assert(v != none);
        if (b.is_tuple) return self.bind_tuple(env, b.names, v);
        assert(b.names.len >= 1);
        return self.bind_val(env, self.str_ids(b.names)[0], v);
    }

    fn save_ctx(self: *ModelEnv) void {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(self.frames.items.len > 0);
        const t = self.top();
        t.a = self.cur;
        t.b = self.nxt;
        t.c = @intFromBool(self.init_mode);
    }

    fn restore_ctx(self: *ModelEnv, f: Frame) void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.c <= 1);
        self.cur = f.a;
        self.nxt = f.b;
        self.init_mode = f.c == 1;
        self.prime_depth -= 1;
    }

    fn enter_primed(self: *ModelEnv) Error!void {
        assert(self.cells.items.len >= self.cells_frozen);
        if (self.nxt == invalid) {
            return self.fail(
                "Attempted to evaluate a primed expression where no next state is ava" ++
                    "ilable (the expression is not a state-level expression).",
                .{},
            );
        }
        self.save_ctx();
        self.cur = self.nxt;
        self.nxt = invalid;
        self.init_mode = false;
        self.prime_depth += 1;
        assert(self.cur != invalid);
    }

    fn ev_prime(self: *ModelEnv, f: Frame, arg: NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        if (f.step == 1) {
            self.restore_ctx(f);
            return self.finish(self.take());
        }
        try self.enter_primed();
        self.top().step = 1;
        try self.push_eval(arg, f.env, f.lazy);
    }

    /// UNCHANGED e (or, with `negate`, its negation) as a child frame.
    fn push_unch(self: *ModelEnv, n: NodeId, env: u32, negate: bool) Error!void {
        assert(n != invalid);
        assert(env < self.cells.items.len);
        try self.push(.{
            .op = .unch,
            .node = n,
            .env = env,
            .vbase = @intCast(self.vstack.items.len),
            .abase = @intCast(self.aux.items.len),
            .x = @intFromBool(negate),
        });
    }

    /// e in this state, then e in the next state, then compare.
    fn step_unch(self: *ModelEnv, f: Frame) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.op == .unch);
        switch (f.step) {
            0 => {
                if (self.nxt == invalid) return self.fail(
                    "Attempted to evaluate UNCHANGED where no next state is available.",
                    .{},
                );
                self.top().step = 1;
                try self.push_eval(f.node, f.env, false);
            },
            1 => {
                self.top().d = self.take();
                try self.enter_primed();
                self.top().step = 2;
                try self.push_eval(f.node, f.env, false);
            },
            else => {
                const v1 = self.take();
                self.restore_ctx(f);
                const same = try self.pool.value_eq(f.d, v1);
                try self.finish(self.pool.mk_bool(same != (f.x == 1)));
            },
        }
    }

    /// [A]_v and <<A>>_v as predicates on a pair of states.
    fn ev_act(self: *ModelEnv, f: Frame, kind: ast.OpKind, args: []const NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(args.len == 2);
        if (f.step == 0) {
            self.top().step = 1;
            return self.push_eval(args[0], f.env, false);
        }
        if (f.step == 1) {
            const a = try self.want_bool(self.take(), "action");
            if (kind == .box_act and a) return self.finish(self.pool.mk_bool(true));
            if (kind == .angle_act and !a) return self.finish(self.pool.mk_bool(false));
            self.top().step = 2;
            return self.push_unch(args[1], f.env, kind == .angle_act);
        }
        try self.finish(self.take());
    }

    fn ev_enabled(self: *ModelEnv, f: Frame, arg: NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        if (f.step == 1) return self.finish(self.take());
        if (!self.frozen) return self.fail(
            "Cannot evaluate ENABLED during specification setup.",
            .{},
        );
        self.top().step = 1;
        try self.start_driver(.enabled, arg, f.env, invalid);
        assert(self.top().op == .driver);
    }

    fn bump_epoch(self: *ModelEnv) void {
        assert(self.cells.items.len >= self.cells_frozen);
        self.epoch +%= 1;
        if (self.epoch == 0) self.epoch = 1;
        assert(self.epoch != 0);
    }

    fn alloc_cdot_buf(self: *ModelEnv) Error!u32 {
        assert(self.cdot_bufs.items.len < invalid);
        const idx: u32 = @intCast(self.cdot_bufs.items.len);
        try self.cdot_bufs.append(self.gpa, .empty);
        assert(self.cdot_bufs.items.len == idx + 1);
        return idx;
    }

    fn truncate_cdot_bufs(self: *ModelEnv, to: u32) void {
        assert(to <= self.cdot_bufs.items.len);
        while (self.cdot_bufs.items.len > to) {
            var cb = self.cdot_bufs.pop().?;
            cb.deinit(self.gpa);
        }
        assert(self.cdot_bufs.items.len == to);
    }

    /// Evaluates `(A \cdot B)(s, t)` as a boolean: TRUE iff some complete state `u` satisfies
    /// `A(s, u)` and `B(u, t)`.
    fn ev_cdot(self: *ModelEnv, f: Frame, lhs: NodeId, rhs: NodeId) Error!void {
        assert(lhs != invalid and rhs != invalid);
        assert(f.vbase <= self.vstack.items.len);
        const buf_idx = try self.alloc_cdot_buf();
        self.top().* = .{
            .op = .cdot_eval,
            .node = rhs,
            .env = f.env,
            .step = 0,
            .vbase = f.vbase,
            .abase = f.abase,
            .a = buf_idx,
            .c = self.cur,
        };
        try self.start_cdot_lhs(lhs, f.env, buf_idx);
    }

    fn step_cdot_eval(self: *ModelEnv, f: Frame) Error!void {
        assert(f.op == .cdot_eval);
        assert(f.a < self.cdot_bufs.items.len);
        const n = self.var_count();
        const step_w = @max(n, 1);
        if (f.step == 0) {
            _ = self.take();
            const count: u32 = @intCast(self.cdot_bufs.items[f.a].items.len / step_w);
            if (count == 0) {
                self.truncate_cdot_bufs(f.a);
                return self.finish(self.pool.mk_bool(false));
            }
            const u_slot: u32 = @intCast(self.state_mem.items.len);
            try self.state_mem.resize(self.gpa, u_slot + n);
            const t = self.top();
            t.step = 1;
            t.b = 0;
            t.d = u_slot;
            t.x = count;
        } else {
            const ok = try self.want_bool(self.take(), "\\cdot");
            if (ok or f.b >= f.x) {
                self.cur = f.c;
                self.bump_epoch();
                value.truncate_list(&self.state_mem, f.d);
                self.truncate_cdot_bufs(f.a);
                return self.finish(self.pool.mk_bool(ok));
            }
        }
        const t = self.top();
        if (n > 0) {
            const src = self.cdot_bufs.items[t.a].items[@as(usize, t.b) * n ..][0..n];
            @memcpy(self.state_mem.items[t.d .. t.d + n], src);
        }
        self.cur = t.d;
        self.bump_epoch();
        t.b += 1;
        try self.push_eval(f.node, f.env, false);
    }

    fn ev_domain(self: *ModelEnv, f: Frame, arg: NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        if (f.step == 0) {
            self.top().step = 1;
            return self.push_eval(arg, f.env, f.lazy);
        }
        if (f.step == 2) return self.finish(self.take());
        const v = self.take();
        if (self.pool.tag(v) != .lazy_fcn) return self.finish(try self.pool.domain(v));
        self.top().step = 2;
        try self.push_op(.force, true, v, 1);
    }

    // ---------------------------------------------------------------- functions and records

    fn ev_fcn_apply(self: *ModelEnv, f: Frame, fcn: NodeId, args: []const NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        if (f.step == 0) {
            self.top().step = 1;
            return self.push_eval(fcn, f.env, true);
        }
        if (f.step == 100) return self.finish(self.take());
        if (f.step != 101 and f.step <= args.len) {
            const fv0 = self.args_slice(f)[0];
            const rec_fcn = self.pool.tag(fv0) == .lazy_fcn and
                self.lazy_parts(fv0).rec != invalid;
            self.top().step = f.step + 1;
            return self.push_eval(args[f.step - 1], f.env, f.lazy or rec_fcn);
        }
        const xs = self.args_slice(f);
        const fv = xs[0];
        const arg = if (f.step == 101)
            self.take()
        else if (args.len == 1)
            xs[1]
        else
            try self.pool.mk_tuple(try self.copy_vals(xs[1..]));
        if (f.step != 101 and self.pool.has_lazy(arg)) {
            self.top().step = 101;
            return self.push_op(.force, false, arg, 0);
        }
        if (self.pool.tag(fv) == .lazy_fcn) {
            self.top().step = 100;
            return self.push_apply_lazy(fv, arg, f.lazy);
        }
        if (!self.pool.is_fcn_like(fv)) {
            if (self.pool.is_set(fv) or self.pool.tag(fv) == .int_v) return self.pool.fail_value(
                "A non-function (",
                fv,
                ") was applied as a function.",
            );
        }
        try self.finish(try self.pool.fcn_apply(fv, arg));
    }

    fn push_apply_lazy(self: *ModelEnv, fv: ValueId, arg: ValueId, lazy: bool) Error!void {
        assert(self.pool.tag(fv) == .lazy_fcn);
        assert(arg != none);
        try self.push_op(.apply_lazy, lazy, fv, arg);
    }

    fn ev_field(self: *ModelEnv, f: Frame, rec: NodeId, field: StrId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        if (f.step == 0) {
            self.top().step = 1;
            return self.push_eval(rec, f.env, true);
        }
        const r = self.take();
        const p = &self.pool;
        if (p.tag(r) == .record) {
            var k: u32 = 0;
            while (k < p.fcn_len(r)) : (k += 1) {
                if (p.kid(r, k) == field) return self.finish(p.fcn_val_at(r, k));
            }
            p.msg_reset();
            try p.msg_print(
                "Attempted to access nonexistent field '{s}' of record\n",
                .{self.name_text(field)},
            );
            try p.msg_val(r);
            return error.EvalFailed;
        }
        p.msg_reset();
        try p.msg_print(
            "Attempted to select field '{s}' from the non-record value ",
            .{self.name_text(field)},
        );
        try p.msg_val(r);
        return error.EvalFailed;
    }

    fn ev_if(self: *ModelEnv, f: Frame, c: NodeId, t: NodeId, e: NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        switch (f.step) {
            0 => {
                self.top().step = 1;
                try self.push_eval(c, f.env, f.lazy);
            },
            1 => {
                const b = try self.want_bool(self.take(), "IF condition");
                self.top().step = 2;
                try self.push_eval_mode(if (b) t else e, f.env, f.lazy, f.set_lazy);
            },
            else => try self.finish(self.take()),
        }
    }

    fn ev_case(self: *ModelEnv, f: Frame, arms_r: RangeSlice, other: NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        const arms = AstStore.get_slice(ast.CaseArm, &self.store.case_arms, arms_r);
        if (f.step == 1000) return self.finish(self.take());
        if (f.step > 0) {
            if (try self.want_bool(self.take(), "CASE guard")) {
                self.top().step = 1000;
                return self.push_eval(arms[f.step - 1].body, f.env, f.lazy);
            }
        }
        if (f.step < arms.len) {
            self.top().step = f.step + 1;
            return self.push_eval(arms[f.step].guard, f.env, f.lazy);
        }
        if (other == invalid) return self.fail(
            "Attempted to evaluate a CASE expression in which none of the conditions were true.",
            .{},
        );
        self.top().step = 1000;
        try self.push_eval(other, f.env, f.lazy);
    }

    fn ev_record(self: *ModelEnv, f: Frame, r: RangeSlice) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        const fields = AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, r);
        if (f.step < fields.len) {
            self.top().step = f.step + 1;
            return self.push_eval(fields[f.step].node, f.env, f.lazy);
        }
        var names: std.ArrayList(StrId) = .empty;
        defer names.deinit(self.gpa);
        for (fields) |fd| try names.append(self.gpa, fd.name);
        const vals = try self.copy_vals(self.args_slice(f));
        assert(vals.len == names.items.len);
        try self.finish(try self.pool.mk_record(names.items, vals));
    }

    fn ev_record_set(self: *ModelEnv, f: Frame, r: RangeSlice) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        const fields = AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, r);
        if (f.step < fields.len) {
            self.top().step = f.step + 1;
            return self.push_eval(fields[f.step].node, f.env, f.lazy);
        }
        var start_k: usize = 0;
        if (f.step > fields.len) {
            self.vstack.items[f.vbase + f.c] = self.take();
            start_k = f.c + 1;
        }
        var fk: usize = start_k;
        while (fk < fields.len) : (fk += 1) {
            const sv = self.vstack.items[f.vbase + fk];
            if (self.pool.has_lazy(sv)) {
                const t = self.top();
                t.c = @intCast(fk);
                t.step = @intCast(fields.len + 1);
                return self.push_op(.force, false, sv, 0);
            }
        }
        const xs = self.args_slice(f);
        var order: std.ArrayList(u32) = .empty;
        defer order.deinit(self.gpa);
        for (fields, 0..) |fd, k| {
            var j = order.items.len;
            try order.append(self.gpa, @intCast(k));
            while (j > 0 and fields[order.items[j - 1]].name > fd.name) : (j -= 1) {
                order.items[j] = order.items[j - 1];
            }
            order.items[j] = @intCast(k);
        }
        var names: std.ArrayList(StrId) = .empty;
        defer names.deinit(self.gpa);
        var sets: std.ArrayList(ValueId) = .empty;
        defer sets.deinit(self.gpa);
        for (order.items) |o| {
            try names.append(self.gpa, fields[o].name);
            try sets.append(self.gpa, xs[o]);
        }
        try self.finish(try self.pool.mk_rec_set(names.items, sets.items));
    }

    // ---------------------------------------------------------------- binders

    /// Evaluates the sets of `bounds` one per step (frame field `c` counts them); returns the
    /// number of binders once all are in the aux stack, or null while still evaluating.
    fn eval_bound_sets(self: *ModelEnv, f: Frame, bounds: RangeSlice, lazy_ok: bool) Error!?u32 {
        assert(f.vbase <= self.vstack.items.len);
        if (f.c > 0) {
            const s = self.take();
            if (f.y != f.c and self.pool.is_raw_set(s) and self.pool.has_lazy(s) and
                (!lazy_ok or self.pool.enumerable(s)))
            {
                self.top().y = f.c;
                try self.push_op(.force, false, s, 0);
                return null;
            }
            if (lazy_ok and self.pool.is_set(s) and !self.pool.enumerable(s)) {
                self.top().x = 1;
                if (self.top().d == 0) self.top().d = s;
            } else try self.add_binders(bounds.start + f.c - 1, s);
        }
        if (f.c < bounds.len) {
            const b = self.bound_at(bounds.start + f.c);
            if (b.set_node == invalid) return self.fail(
                "TLC cannot handle unbounded quantification.",
                .{},
            );
            self.top().c = f.c + 1;
            try self.push_eval(b.set_node, f.env, f.lazy);
            return null;
        }
        const count: u32 = (@as(u32, @intCast(self.aux.items.len)) - f.abase) / binder_width;
        assert((self.aux.items.len - f.abase) % binder_width == 0);
        return count;
    }

    fn push_cursor(self: *ModelEnv, c: value.ProductCursor) Error!u32 {
        assert(self.cursors.items.len < invalid);
        const idx: u32 = @intCast(self.cursors.items.len);
        try self.cursors.append(self.gpa, c);
        assert(self.cursors.items.len == idx + 1);
        return idx;
    }

    fn pop_cursor(self: *ModelEnv, idx: u32) void {
        assert(self.cursors.items.len > 0);
        assert(idx + 1 == self.cursors.items.len);
        var c = self.cursors.pop().?;
        c.deinit(self.gpa);
    }

    const PrunePlan = struct {
        range_override: ValueId = none,
        prune: value.IntPrune = .{},
    };

    const CellAtomKind = enum(u8) { card_cmp, val_cmp, in_set, not_in_set, subseteq };
    const CellAtom = struct {
        kind: CellAtomKind,
        op: ast.OpKind = .eq,
        rhs: ValueId = none,
    };

    pub fn eval_const_simple(self: *ModelEnv, root: NodeId, env: u32) ?ValueId {
        assert(root != invalid);
        assert(env < self.cells.items.len);
        const err_len = self.pool.err_msg.items.len;
        defer self.pool.restore_err_len(err_len);
        var work: [32]struct { node: NodeId, step: u8 } = undefined;
        var vals: [32]ValueId = undefined;
        var wsp: usize = 0;
        var vsp: usize = 0;
        work[0] = .{ .node = root, .step = 0 };
        wsp = 1;
        var steps: u32 = 0;
        while (wsp > 0 and steps < 128) : (steps += 1) {
            const top_w = &work[wsp - 1];
            const e = self.node(top_w.node);
            switch (e) {
                .bool_lit => |b| {
                    wsp -= 1;
                    vals[vsp] = self.pool.mk_bool(b);
                    vsp += 1;
                },
                .int_lit => |x| {
                    if (x < value.tlc_int_min or x > value.tlc_int_max) return null;
                    wsp -= 1;
                    vals[vsp] = self.pool.mk_int(x) catch return null;
                    vsp += 1;
                },
                .str_lit => |s| {
                    wsp -= 1;
                    vals[vsp] = self.pool.mk_str(s) catch return null;
                    vsp += 1;
                },
                .ident => |id| {
                    if (id.module_alias != invalid) return null;
                    const v = self.const_ident_val(id.name, env) orelse return null;
                    wsp -= 1;
                    vals[vsp] = v;
                    vsp += 1;
                },
                .op => |o| {
                    const args = self.node_ids(o.args);
                    if (!self.step_const_op(o.kind, args, &work, &wsp, &vals, &vsp)) return null;
                },
                else => return null,
            }
        }
        if (wsp != 0 or vsp != 1) return null;
        return vals[0];
    }

    fn const_ident_val(self: *ModelEnv, name: StrId, env: u32) ?ValueId {
        assert(name != invalid);
        assert(env < self.cells.items.len);
        if (self.lookup_local(env, name)) |ci| {
            const cell = self.cells.items[ci];
            return if (cell.kind == .val) cell.a else null;
        }
        const res = self.resolve_ref(name, invalid, env, &.{}) catch return null;
        return switch (res.kind) {
            .value => res.node,
            .sym => switch (res.sym.kind) {
                .constant => if (self.const_vals.get(res.name)) |ov| blk: {
                    if (ov.val != none) break :blk ov.val;
                    if (ov.def != invalid and self.def_params(ov.def).len == 0) {
                        const key = (@as(u64, ov.def) << 32) | self.over_scope(ov);
                        break :blk self.def_cache.get(key);
                    }
                    break :blk null;
                } else null,
                .def => blk: {
                    if (self.def_params(res.sym.id).len != 0) break :blk null;
                    if (self.def_over.get(res.sym.id)) |ov| {
                        break :blk if (ov.val != none) ov.val else null;
                    }
                    const key = (@as(u64, res.sym.id) << 32) | res.scope;
                    break :blk self.def_cache.get(key);
                },
                else => null,
            },
            else => null,
        };
    }

    fn step_const_op(
        self: *ModelEnv,
        kind: ast.OpKind,
        args: []const NodeId,
        work: anytype,
        wsp: *usize,
        vals: []ValueId,
        vsp: *usize,
    ) bool {
        assert(wsp.* > 0);
        assert(vsp.* <= vals.len);
        const top_w = &work[wsp.* - 1];
        if (top_w.step == 0) {
            if (args.len == 0 or args.len > 2 or wsp.* + args.len > work.len) return false;
            switch (kind) {
                .add, .sub, .mul, .neg, .dot_dot => {},
                else => return false,
            }
            top_w.step = 1;
            var k = args.len;
            while (k > 0) {
                k -= 1;
                work[wsp.*] = .{ .node = args[k], .step = 0 };
                wsp.* += 1;
            }
            return true;
        }
        wsp.* -= 1;
        if (kind == .neg) {
            if (vsp.* < 1 or self.pool.tag(vals[vsp.* - 1]) != .int_v) return false;
            const x = -self.pool.int_of(vals[vsp.* - 1]);
            if (x < value.tlc_int_min or x > value.tlc_int_max) return false;
            vals[vsp.* - 1] = self.pool.mk_int(x) catch return false;
            return true;
        }
        if (vsp.* < 2) return false;
        const b = vals[vsp.* - 1];
        const a = vals[vsp.* - 2];
        vsp.* -= 2;
        if (self.pool.tag(a) != .int_v or self.pool.tag(b) != .int_v) return false;
        const ai = self.pool.int_of(a);
        const bi = self.pool.int_of(b);
        const out = switch (kind) {
            .dot_dot => self.pool.mk_interval(ai, bi) catch return false,
            .add, .sub, .mul => blk: {
                const r: i128 = switch (kind) {
                    .add => @as(i128, ai) + bi,
                    .sub => @as(i128, ai) - bi,
                    .mul => @as(i128, ai) * bi,
                    else => unreachable,
                };
                if (r < value.tlc_int_min or r > value.tlc_int_max) return false;
                break :blk self.pool.mk_int(@intCast(r)) catch return false;
            },
            else => return false,
        };
        vals[vsp.*] = out;
        vsp.* += 1;
        return true;
    }

    fn is_ident(self: *const ModelEnv, n: NodeId, target: StrId) bool {
        assert(n != invalid);
        assert(target != invalid);
        return switch (self.node(n)) {
            .ident => |i| i.module_alias == invalid and i.name == target,
            else => false,
        };
    }

    fn is_fcn_at(self: *const ModelEnv, n: NodeId, f_name: StrId, arg_name: StrId) bool {
        assert(n != invalid);
        assert(f_name != invalid);
        const fa = switch (self.node(n)) {
            .fcn_apply => |a| a,
            else => return false,
        };
        const args = self.node_ids(fa.args);
        if (args.len != 1) return false;
        return self.is_ident(fa.fcn, f_name) and self.is_ident(args[0], arg_name);
    }

    fn flatten_conjs(self: *const ModelEnv, root: NodeId, out: *[32]NodeId) usize {
        assert(root != invalid);
        assert(out.len == 32);
        var stack: [32]NodeId = undefined;
        var sp: usize = 1;
        stack[0] = root;
        var count: usize = 0;
        while (sp > 0 and count < out.len) {
            sp -= 1;
            const n = stack[sp];
            const e = self.node(n);
            if (e == .op and (e.op.kind == .and_op or e.op.kind == .conj_list)) {
                const args = self.node_ids(e.op.args);
                if (sp + args.len <= stack.len) {
                    var k = args.len;
                    while (k > 0) {
                        k -= 1;
                        stack[sp] = args[k];
                        sp += 1;
                    }
                    continue;
                }
            }
            out[count] = n;
            count += 1;
        }
        return count;
    }

    fn extract_prefix_prune(
        self: *ModelEnv,
        s: ValueId,
        bound: ast.Bound,
        pred: NodeId,
        env: u32,
    ) Error!PrunePlan {
        assert(s != none);
        assert(pred != invalid);
        var plan: PrunePlan = .{};
        if (bound.is_tuple or bound.names.len != 1 or self.any_shadowed_ops != 0) return plan;
        const tag = self.pool.tag(s);
        if (tag != .fcn_set and tag != .cross) return plan;
        const f_name = self.str_ids(bound.names)[0];
        var conjs: [32]NodeId = undefined;
        const n_conjs = self.flatten_conjs(pred, &conjs);
        if (n_conjs == 0) return plan;
        if (tag == .fcn_set) {
            const e = self.pool.get(s);
            const ov = try self.match_per_cell_filter(e.a, e.b, f_name, conjs[0], env);
            if (ov != none) {
                plan.range_override = ov;
                return plan;
            }
        }
        const shape = self.int_product_shape(s) orelse return plan;
        const sum_safe = @as(i128, shape.n) * @max(@abs(shape.lo), @abs(shape.hi)) <=
            value.tlc_int_max;
        for (conjs[0..n_conjs]) |cj| {
            const m = self.match_mono_conjunct(shape.n, f_name, cj, env);
            if (m != .none) {
                if (plan.prune.mono == .none) plan.prune.mono = m;
                continue;
            }
            if (sum_safe) {
                if (self.match_sum_conjunct(shape.n, f_name, cj, env)) |sb| {
                    plan.prune.has_sum = true;
                    plan.prune.sum_lo = @max(plan.prune.sum_lo, sb.lo);
                    plan.prune.sum_hi = @min(plan.prune.sum_hi, sb.hi);
                    continue;
                }
            }
            break;
        }
        if (plan.prune.mono != .none or plan.prune.has_sum) plan.prune.active = true;
        return plan;
    }

    fn int_product_shape(
        self: *const ModelEnv,
        s: ValueId,
    ) ?struct { n: u32, lo: i64, hi: i64 } {
        assert(s != none);
        assert(self.pool.consistent());
        const e = self.pool.get(s);
        if (e.tag == .fcn_set) {
            const rb = self.pool.int_range_bounds(e.b) orelse return null;
            if (self.pool.tag(e.a) == .interval) {
                const dlo = self.pool.get(e.a).i;
                const dhi = self.pool.interval_hi(e.a);
                if (dlo != 1 or dhi < 2 or dhi > 64) return null;
                return .{ .n = @intCast(dhi), .lo = rb.lo, .hi = rb.hi };
            }
            if (self.pool.is_sorted_set(e.a)) {
                const n = self.pool.get(e.a).n;
                if (n < 2 or n > 64) return null;
                if (!self.pool.is_one_to_n(self.pool.set_kids_slice(e.a))) return null;
                return .{ .n = n, .lo = rb.lo, .hi = rb.hi };
            }
            return null;
        }
        if (e.tag == .cross and e.n >= 2 and e.n <= 64) {
            const f0 = self.pool.kid(s, 0);
            if (self.pool.tag(f0) != .interval) return null;
            const lo = self.pool.get(f0).i;
            const hi = self.pool.interval_hi(f0);
            if (hi < lo or lo < value.tlc_int_min or hi > value.tlc_int_max) return null;
            var k: u32 = 1;
            while (k < e.n) : (k += 1) {
                const fk = self.pool.kid(s, k);
                if (self.pool.tag(fk) != .interval) return null;
                if (self.pool.get(fk).i != lo or self.pool.interval_hi(fk) != hi) return null;
            }
            return .{ .n = e.n, .lo = lo, .hi = hi };
        }
        return null;
    }

    fn match_per_cell_filter(
        self: *ModelEnv,
        dom: ValueId,
        rng: ValueId,
        f_name: StrId,
        conj: NodeId,
        env: u32,
    ) Error!ValueId {
        assert(dom != none and rng != none);
        assert(conj != invalid);
        const q = switch (self.node(conj)) {
            .quant => |qu| qu,
            else => return none,
        };
        if (!q.is_forall or q.bounds.len != 1) return none;
        const b = self.bound_at(q.bounds.start);
        if (b.is_tuple or b.names.len != 1 or b.set_node == invalid) return none;
        const x_name = self.str_ids(b.names)[0];
        if (x_name == f_name) return none;
        const d_val = self.eval_const_simple(b.set_node, env) orelse return none;
        if (!self.pool.is_set(d_val)) return none;
        const same = self.pool.value_eq(d_val, dom) catch return none;
        if (!same) return none;
        const rng_sz = self.pool.known_size(rng);
        if (rng_sz <= 0 or rng_sz > 65536) return none;
        var atoms: [8]CellAtom = undefined;
        const n_atoms = self.extract_cell_atoms(q.body, f_name, x_name, env, &atoms) orelse {
            return none;
        };
        if (n_atoms == 0) return none;
        const r_enum = try self.pool.elems(rng);
        const m = self.pool.get(r_enum).n;
        var kept: std.ArrayList(ValueId) = .empty;
        defer kept.deinit(self.gpa);
        var j: u32 = 0;
        while (j < m) : (j += 1) {
            const v = self.pool.kid(r_enum, j);
            const ok = self.eval_cell_atoms(atoms[0..n_atoms], v) orelse return none;
            if (ok) try kept.append(self.gpa, v);
        }
        return try self.pool.mk_set_sorted(.scratch, kept.items);
    }

    fn extract_cell_atoms(
        self: *ModelEnv,
        body: NodeId,
        f_name: StrId,
        x_name: StrId,
        env: u32,
        out: *[8]CellAtom,
    ) ?usize {
        assert(body != invalid);
        assert(f_name != x_name);
        var conjs: [32]NodeId = undefined;
        const nc = self.flatten_conjs(body, &conjs);
        if (nc == 0 or nc > out.len) return null;
        for (conjs[0..nc], 0..) |cj, i| {
            out[i] = self.match_cell_atom(cj, f_name, x_name, env) orelse return null;
        }
        return nc;
    }

    fn match_cell_atom(
        self: *ModelEnv,
        n: NodeId,
        f_name: StrId,
        x_name: StrId,
        env: u32,
    ) ?CellAtom {
        assert(n != invalid);
        assert(f_name != x_name);
        const o = switch (self.node(n)) {
            .op => |op| op,
            else => return null,
        };
        const args = self.node_ids(o.args);
        if (args.len != 2) return null;
        switch (o.kind) {
            .in_set, .not_in_set, .subseteq => {
                if (!self.is_fcn_at(args[0], f_name, x_name)) return null;
                const s = self.eval_const_simple(args[1], env) orelse return null;
                if (!self.pool.is_set(s) or self.pool.tag(s) == .filter_set) return null;
                const k: CellAtomKind = switch (o.kind) {
                    .in_set => .in_set,
                    .not_in_set => .not_in_set,
                    else => .subseteq,
                };
                return .{ .kind = k, .rhs = s };
            },
            .eq, .ne, .lt, .le, .gt, .ge => {
                if (self.is_card_of_fcn(args[0], f_name, x_name, env)) {
                    const rv = self.eval_const_simple(args[1], env) orelse return null;
                    if (self.pool.tag(rv) != .int_v) return null;
                    return .{ .kind = .card_cmp, .op = o.kind, .rhs = rv };
                }
                if (self.is_card_of_fcn(args[1], f_name, x_name, env)) {
                    const lv = self.eval_const_simple(args[0], env) orelse return null;
                    if (self.pool.tag(lv) != .int_v) return null;
                    return .{ .kind = .card_cmp, .op = flip_cmp(o.kind), .rhs = lv };
                }
                if (self.is_fcn_at(args[0], f_name, x_name)) {
                    const rv = self.eval_const_simple(args[1], env) orelse return null;
                    return .{ .kind = .val_cmp, .op = o.kind, .rhs = rv };
                }
                if (self.is_fcn_at(args[1], f_name, x_name)) {
                    const lv = self.eval_const_simple(args[0], env) orelse return null;
                    return .{ .kind = .val_cmp, .op = flip_cmp(o.kind), .rhs = lv };
                }
                return null;
            },
            else => return null,
        }
    }

    fn is_card_of_fcn(
        self: *ModelEnv,
        n: NodeId,
        f_name: StrId,
        x_name: StrId,
        env: u32,
    ) bool {
        assert(n != invalid);
        assert(f_name != x_name);
        const ap = switch (self.node(n)) {
            .apply => |a| a,
            else => return false,
        };
        const args = self.node_ids(ap.args);
        if (args.len != 1 or !self.is_fcn_at(args[0], f_name, x_name)) return false;
        const res = self.resolve_ref(ap.op_name, ap.module_alias, env, args) catch return false;
        return res.kind == .builtin and stdlib.table[res.builtin].info.id == .cardinality;
    }

    fn flip_cmp(op: ast.OpKind) ast.OpKind {
        assert(op == .eq or op == .ne or op == .lt or op == .le or op == .gt or op == .ge);
        assert(op != .add);
        return switch (op) {
            .lt => .gt,
            .le => .ge,
            .gt => .lt,
            .ge => .le,
            else => op,
        };
    }

    fn eval_cell_atoms(self: *ModelEnv, atoms: []const CellAtom, v: ValueId) ?bool {
        assert(atoms.len > 0);
        assert(v != none);
        const err_len = self.pool.err_msg.items.len;
        defer self.pool.restore_err_len(err_len);
        for (atoms) |a| {
            const ok = switch (a.kind) {
                .card_cmp => blk: {
                    if (!self.pool.is_set(v)) return null;
                    const sz = self.pool.known_size(v);
                    if (sz < 0) return null;
                    const rhs = self.pool.int_of(a.rhs);
                    break :blk cmp_order(std.math.order(sz, rhs), a.op);
                },
                .val_cmp => blk: {
                    if (a.op == .eq or a.op == .ne) {
                        const eq = self.pool.value_eq(v, a.rhs) catch return null;
                        break :blk if (a.op == .eq) eq else !eq;
                    }
                    if (self.pool.tag(v) != .int_v or self.pool.tag(a.rhs) != .int_v) return null;
                    const ord = std.math.order(self.pool.int_of(v), self.pool.int_of(a.rhs));
                    break :blk cmp_order(ord, a.op);
                },
                .in_set => self.pool.contains(a.rhs, v) catch return null,
                .not_in_set => !(self.pool.contains(a.rhs, v) catch return null),
                .subseteq => blk: {
                    const res = stdlib.subseteq(&self.pool, v, a.rhs) catch return null;
                    break :blk self.pool.bool_of(res);
                },
            };
            if (!ok) return false;
        }
        return true;
    }

    fn cmp_order(ord: std.math.Order, op: ast.OpKind) bool {
        assert(op == .eq or op == .ne or op == .lt or op == .le or op == .gt or op == .ge);
        assert(ord == .lt or ord == .eq or ord == .gt);
        return switch (op) {
            .eq => ord == .eq,
            .ne => ord != .eq,
            .lt => ord == .lt,
            .le => ord != .gt,
            .gt => ord == .gt,
            .ge => ord != .lt,
            else => unreachable,
        };
    }

    fn is_interval_1_to(self: *ModelEnv, n: NodeId, target: i64, env: u32) bool {
        assert(n != invalid);
        assert(target >= 1);
        const v = self.eval_const_simple(n, env) orelse return false;
        if (self.pool.tag(v) == .interval) {
            return self.pool.get(v).i == 1 and self.pool.interval_hi(v) == target;
        }
        if (self.pool.is_sorted_set(v) and self.pool.get(v).n == @as(u32, @intCast(target))) {
            return self.pool.is_one_to_n(self.pool.set_kids_slice(v));
        }
        return false;
    }

    fn is_name_plus_one(self: *ModelEnv, n: NodeId, name: StrId, env: u32) bool {
        assert(n != invalid);
        assert(name != invalid);
        const o = switch (self.node(n)) {
            .op => |op| op,
            else => return false,
        };
        if (o.kind != .add) return false;
        const args = self.node_ids(o.args);
        if (args.len != 2) return false;
        if (self.is_ident(args[0], name)) {
            const r = self.eval_const_simple(args[1], env) orelse return false;
            return self.pool.tag(r) == .int_v and self.pool.int_of(r) == 1;
        }
        if (self.is_ident(args[1], name)) {
            const l = self.eval_const_simple(args[0], env) orelse return false;
            return self.pool.tag(l) == .int_v and self.pool.int_of(l) == 1;
        }
        return false;
    }

    fn match_mono_conjunct(
        self: *ModelEnv,
        p_len: u32,
        f_name: StrId,
        conj: NodeId,
        env: u32,
    ) value.MonoKind {
        assert(p_len >= 2);
        assert(conj != invalid);
        const q1 = switch (self.node(conj)) {
            .quant => |q| q,
            else => return .none,
        };
        if (!q1.is_forall or q1.bounds.len != 1) return .none;
        const b1 = self.bound_at(q1.bounds.start);
        if (b1.is_tuple or b1.set_node == invalid) return .none;
        if (b1.names.len == 2) return self.match_mono_pair_quant(p_len, f_name, b1, q1.body, env);
        if (b1.names.len != 1) return .none;
        const i_name = self.str_ids(b1.names)[0];
        if (i_name == f_name) return .none;
        // Form 1: \A i \in 1..P : \A j \in (i+1)..P : f[i] op f[j]
        if (self.is_interval_1_to(b1.set_node, p_len, env)) {
            const q2 = switch (self.node(q1.body)) {
                .quant => |q| q,
                else => return .none,
            };
            if (!q2.is_forall or q2.bounds.len != 1) return .none;
            const b2 = self.bound_at(q2.bounds.start);
            if (b2.is_tuple or b2.names.len != 1 or b2.set_node == invalid) return .none;
            const j_name = self.str_ids(b2.names)[0];
            if (j_name == f_name or j_name == i_name) return .none;
            const d2 = switch (self.node(b2.set_node)) {
                .op => |o| o,
                else => return .none,
            };
            if (d2.kind != .dot_dot) return .none;
            const d2a = self.node_ids(d2.args);
            if (d2a.len != 2 or !self.is_name_plus_one(d2a[0], i_name, env)) return .none;
            const hi_v = self.eval_const_simple(d2a[1], env) orelse return .none;
            if (self.pool.tag(hi_v) != .int_v or self.pool.int_of(hi_v) != p_len) return .none;
            return self.match_order_cmp(q2.body, f_name, i_name, j_name);
        }
        // Form 2: \A i \in 1..(P-1) : f[i] op f[i+1]
        if (self.is_interval_1_to(b1.set_node, p_len - 1, env)) {
            const o = switch (self.node(q1.body)) {
                .op => |op| op,
                else => return .none,
            };
            const args = self.node_ids(o.args);
            if (args.len != 2) return .none;
            const lhs_i = self.is_fcn_at(args[0], f_name, i_name);
            const rhs_next = self.is_fcn_at_plus_one(args[1], f_name, i_name, env);
            if (lhs_i and rhs_next) return op_to_mono(o.kind);
        }
        return .none;
    }

    fn filter_prefers_stream(self: *const ModelEnv, pred: NodeId) bool {
        assert(pred != invalid);
        assert(self.store.nodes.items.len > 0);
        var conjs: [32]NodeId = undefined;
        const nc = self.flatten_conjs(pred, &conjs);
        for (conjs[0..nc]) |cj| {
            if (self.node(cj) == .quant and self.node(cj).quant.is_forall) return true;
        }
        return false;
    }

    fn is_interval_1_to_len_or(
        self: *ModelEnv,
        n: NodeId,
        target: i64,
        f_name: StrId,
        env: u32,
    ) bool {
        assert(n != invalid and target >= 1);
        if (self.is_interval_1_to(n, target, env)) return true;
        const o = switch (self.node(n)) {
            .op => |op| op,
            else => return false,
        };
        if (o.kind != .dot_dot) return false;
        const args = self.node_ids(o.args);
        if (args.len != 2) return false;
        const lo_v = self.eval_const_simple(args[0], env) orelse return false;
        if (self.pool.tag(lo_v) != .int_v or self.pool.int_of(lo_v) != 1) return false;
        const ap = switch (self.node(args[1])) {
            .apply => |a| a,
            else => return false,
        };
        const a_args = self.node_ids(ap.args);
        if (a_args.len != 1 or !self.is_ident(a_args[0], f_name)) return false;
        const res = self.resolve_ref(ap.op_name, ap.module_alias, env, a_args) catch return false;
        return res.kind == .builtin and stdlib.table[res.builtin].info.id == .len;
    }

    /// Form 3: \A i, j \in 1..Len(f) : (i < j) => (f[i] op f[j]).
    fn match_mono_pair_quant(
        self: *ModelEnv,
        p_len: u32,
        f_name: StrId,
        b1: ast.Bound,
        body: NodeId,
        env: u32,
    ) value.MonoKind {
        assert(p_len >= 2 and b1.names.len == 2);
        const nms = self.str_ids(b1.names);
        const i_name = nms[0];
        const j_name = nms[1];
        if (i_name == f_name or j_name == f_name or i_name == j_name) return .none;
        if (!self.is_interval_1_to_len_or(b1.set_node, p_len, f_name, env)) return .none;
        const imp = switch (self.node(body)) {
            .op => |op| op,
            else => return .none,
        };
        if (imp.kind != .imp) return .none;
        const iargs = self.node_ids(imp.args);
        if (iargs.len != 2) return .none;
        const ante = switch (self.node(iargs[0])) {
            .op => |op| op,
            else => return .none,
        };
        const aargs = self.node_ids(ante.args);
        if (aargs.len != 2) return .none;
        const fwd = (ante.kind == .lt and self.is_ident(aargs[0], i_name) and
            self.is_ident(aargs[1], j_name)) or
            (ante.kind == .gt and self.is_ident(aargs[0], j_name) and
                self.is_ident(aargs[1], i_name));
        if (fwd) return self.match_order_cmp(iargs[1], f_name, i_name, j_name);
        const rev = (ante.kind == .lt and self.is_ident(aargs[0], j_name) and
            self.is_ident(aargs[1], i_name)) or
            (ante.kind == .gt and self.is_ident(aargs[0], i_name) and
                self.is_ident(aargs[1], j_name));
        if (rev) return self.match_order_cmp(iargs[1], f_name, j_name, i_name);
        return .none;
    }

    fn is_fcn_at_plus_one(
        self: *ModelEnv,
        n: NodeId,
        f_name: StrId,
        i_name: StrId,
        env: u32,
    ) bool {
        assert(n != invalid);
        assert(f_name != i_name);
        const fa = switch (self.node(n)) {
            .fcn_apply => |a| a,
            else => return false,
        };
        const args = self.node_ids(fa.args);
        if (args.len != 1 or !self.is_ident(fa.fcn, f_name)) return false;
        return self.is_name_plus_one(args[0], i_name, env);
    }

    fn match_order_cmp(
        self: *const ModelEnv,
        n: NodeId,
        f_name: StrId,
        i_name: StrId,
        j_name: StrId,
    ) value.MonoKind {
        assert(n != invalid);
        assert(i_name != j_name);
        const o = switch (self.node(n)) {
            .op => |op| op,
            else => return .none,
        };
        const args = self.node_ids(o.args);
        if (args.len != 2) return .none;
        if (self.is_fcn_at(args[0], f_name, i_name) and self.is_fcn_at(args[1], f_name, j_name)) {
            return op_to_mono(o.kind);
        }
        if (self.is_fcn_at(args[0], f_name, j_name) and self.is_fcn_at(args[1], f_name, i_name)) {
            return op_to_mono(flip_cmp(o.kind));
        }
        return .none;
    }

    fn op_to_mono(kind: ast.OpKind) value.MonoKind {
        assert(kind != .add);
        assert(kind != .sub);
        return switch (kind) {
            .le => .le,
            .lt => .lt,
            .ge => .ge,
            .gt => .gt,
            else => .none,
        };
    }

    fn match_sum_conjunct(
        self: *ModelEnv,
        p_len: u32,
        f_name: StrId,
        conj: NodeId,
        env: u32,
    ) ?struct { lo: i64, hi: i64 } {
        assert(p_len >= 2 and p_len <= 64);
        assert(conj != invalid);
        const o = switch (self.node(conj)) {
            .op => |op| op,
            else => return null,
        };
        switch (o.kind) {
            .eq, .le, .lt, .ge, .gt => {},
            else => return null,
        }
        const args = self.node_ids(o.args);
        if (args.len != 2) return null;
        var op = o.kind;
        var target_node = args[1];
        if (!self.is_certified_sum_expr(args[0], p_len, f_name, env)) {
            if (!self.is_certified_sum_expr(args[1], p_len, f_name, env)) return null;
            op = flip_cmp(o.kind);
            target_node = args[0];
        }
        const tv = self.eval_const_simple(target_node, env) orelse return null;
        if (self.pool.tag(tv) != .int_v) return null;
        const target = self.pool.int_of(tv);
        return switch (op) {
            .eq => .{ .lo = target, .hi = target },
            .le => .{ .lo = std.math.minInt(i64), .hi = target },
            .lt => .{ .lo = std.math.minInt(i64), .hi = target - 1 },
            .ge => .{ .lo = target, .hi = std.math.maxInt(i64) },
            .gt => .{ .lo = target + 1, .hi = std.math.maxInt(i64) },
            else => unreachable,
        };
    }

    fn is_certified_sum_expr(
        self: *ModelEnv,
        n: NodeId,
        p_len: u32,
        f_name: StrId,
        env: u32,
    ) bool {
        assert(p_len >= 2 and p_len <= 64);
        assert(n != invalid);
        if (self.is_explicit_sum(n, p_len, f_name, env)) return true;
        const ap = switch (self.node(n)) {
            .apply => |a| a,
            else => return false,
        };
        const args = self.node_ids(ap.args);
        if (args.len != 2 or !self.is_ident(args[0], f_name)) return false;
        if (!self.is_interval_1_to(args[1], p_len, env)) return false;
        const res = self.resolve_ref(ap.op_name, ap.module_alias, env, args) catch return false;
        if (res.kind != .sym or res.sym.kind != .def) return false;
        if (self.def_over.contains(res.sym.id)) return false;
        return self.is_standard_sum_def(res.sym.id);
    }

    fn is_explicit_sum(
        self: *ModelEnv,
        root: NodeId,
        p_len: u32,
        f_name: StrId,
        env: u32,
    ) bool {
        assert(p_len >= 2 and p_len <= 64);
        assert(root != invalid);
        var stack: [64]NodeId = undefined;
        var sp: usize = 1;
        stack[0] = root;
        var seen: u64 = 0;
        var count: u32 = 0;
        while (sp > 0) {
            sp -= 1;
            const cur = stack[sp];
            const e = self.node(cur);
            if (e == .op and e.op.kind == .add) {
                const args = self.node_ids(e.op.args);
                if (args.len != 2 or sp + 2 > stack.len) return false;
                stack[sp] = args[0];
                stack[sp + 1] = args[1];
                sp += 2;
                continue;
            }
            const fa = switch (e) {
                .fcn_apply => |a| a,
                else => return false,
            };
            const args = self.node_ids(fa.args);
            if (args.len != 1 or !self.is_ident(fa.fcn, f_name)) return false;
            const kv = self.eval_const_simple(args[0], env) orelse return false;
            if (self.pool.tag(kv) != .int_v) return false;
            const k = self.pool.int_of(kv);
            if (k < 1 or k > p_len) return false;
            const bit = @as(u64, 1) << @intCast(k - 1);
            if ((seen & bit) != 0) return false;
            seen |= bit;
            count += 1;
        }
        const full: u64 = if (p_len == 64)
            std.math.maxInt(u64)
        else
            (@as(u64, 1) << @intCast(p_len)) - 1;
        return count == p_len and seen == full;
    }

    /// Certifies standard set-sum recursion:
    /// `Op(f, S) == IF S = {} THEN 0 ELSE LET x == CHOOSE y \in S : TRUE IN f[x] + Op(f, S \ {x})`.
    fn is_standard_sum_def(self: *const ModelEnv, did: DefId) bool {
        assert(did < self.store.defs.items.len);
        const def = self.def_of(did);
        const prms = self.def_params(did);
        assert(def.body != invalid);
        if (prms.len != 2 or prms[0].arity != 0 or prms[1].arity != 0) return false;
        const f_prm = prms[0].name;
        const s_prm = prms[1].name;
        const ie = switch (self.node(def.body)) {
            .if_expr => |i| i,
            else => return false,
        };
        if (!self.is_eq_empty_set(ie.cond, s_prm)) return false;
        if (self.node(ie.then_br) != .int_lit or self.node(ie.then_br).int_lit != 0) return false;
        const lt = switch (self.node(ie.else_br)) {
            .let_in => |l| l,
            else => return false,
        };
        if (lt.insts.len != 0 or lt.defs.len != 1) return false;
        const ld = self.def_of(AstStore.get_slice(DefId, &self.store.def_ids, lt.defs)[0]);
        if (ld.params.len != 0) return false;
        const ch = switch (self.node(ld.body)) {
            .choose => |c| c,
            else => return false,
        };
        if (ch.bound.is_tuple or ch.bound.set_node == invalid) return false;
        if (!self.is_ident(ch.bound.set_node, s_prm)) return false;
        if (self.node(ch.body) != .bool_lit or !self.node(ch.body).bool_lit) return false;
        const add = switch (self.node(lt.body)) {
            .op => |o| o,
            else => return false,
        };
        if (add.kind != .add) return false;
        const aargs = self.node_ids(add.args);
        if (aargs.len != 2) return false;
        const a0_fx = self.is_fcn_at(aargs[0], f_prm, ld.name);
        const a1_fx = self.is_fcn_at(aargs[1], f_prm, ld.name);
        const rec_arg = if (a0_fx) aargs[1] else if (a1_fx) aargs[0] else return false;
        return self.is_sum_rec_call(rec_arg, def.name, f_prm, s_prm, ld.name);
    }

    fn is_eq_empty_set(self: *const ModelEnv, n: NodeId, s_name: StrId) bool {
        assert(n != invalid);
        assert(s_name != invalid);
        const o = switch (self.node(n)) {
            .op => |op| op,
            else => return false,
        };
        if (o.kind != .eq) return false;
        const args = self.node_ids(o.args);
        if (args.len != 2) return false;
        const is_empty_0 = self.node(args[0]) == .op and
            self.node(args[0]).op.kind == .set_enum and self.node(args[0]).op.args.len == 0;
        const is_empty_1 = self.node(args[1]) == .op and
            self.node(args[1]).op.kind == .set_enum and self.node(args[1]).op.args.len == 0;
        return (self.is_ident(args[0], s_name) and is_empty_1) or
            (self.is_ident(args[1], s_name) and is_empty_0);
    }

    fn is_sum_rec_call(
        self: *const ModelEnv,
        n: NodeId,
        op_name: StrId,
        f_prm: StrId,
        s_prm: StrId,
        x_name: StrId,
    ) bool {
        assert(n != invalid);
        assert(op_name != invalid);
        const ap = switch (self.node(n)) {
            .apply => |a| a,
            else => return false,
        };
        if (ap.module_alias != invalid or ap.op_name != op_name) return false;
        const args = self.node_ids(ap.args);
        if (args.len != 2 or !self.is_ident(args[0], f_prm)) return false;
        const diff = switch (self.node(args[1])) {
            .op => |o| o,
            else => return false,
        };
        if (diff.kind != .set_diff) return false;
        const dargs = self.node_ids(diff.args);
        if (dargs.len != 2 or !self.is_ident(dargs[0], s_prm)) return false;
        const sing = switch (self.node(dargs[1])) {
            .op => |o| o,
            else => return false,
        };
        if (sing.kind != .set_enum or sing.args.len != 1) return false;
        return self.is_ident(self.node_ids(sing.args)[0], x_name);
    }

    fn ev_quant(
        self: *ModelEnv,
        f: Frame,
        forall: bool,
        bounds: RangeSlice,
        body: NodeId,
    ) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        if (bounds.len == 1) {
            const b = self.bound_at(bounds.start);
            if (b.is_tuple or b.names.len == 1) {
                return self.ev_quant_single(f, forall, b, body);
            }
        }
        if (f.step == 0) {
            const count = try self.eval_bound_sets(f, bounds, false) orelse return;
            if (!self.binders_start(f.abase, count)) return self.finish(self.pool.mk_bool(forall));
            const t = self.top();
            t.step = 1;
            t.d = count;
            if (self.can_rewind_eval()) {
                try self.push_eval_mark(@intCast(self.frames.items.len - 1));
                t.c = 1;
            }
            return self.push_eval(body, try self.binders_env(f.abase, count, f.env), f.lazy);
        }
        const b = try self.want_bool(self.take(), if (forall) "\\A" else "\\E");
        if (f.c == 1) self.maybe_rewind_quant_mark();
        if (b != forall) {
            if (f.c == 1) self.pop_eval_mark();
            return self.finish(self.pool.mk_bool(b));
        }
        if (!self.binders_next(f.abase, f.d, true)) {
            if (f.c == 1) self.pop_eval_mark();
            return self.finish(self.pool.mk_bool(forall));
        }
        try self.push_eval(body, try self.binders_env(f.abase, f.d, f.env), f.lazy);
    }

    fn ev_quant_single(
        self: *ModelEnv,
        f: Frame,
        forall: bool,
        bound: ast.Bound,
        body: NodeId,
    ) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        if (f.step == 0) {
            if (bound.set_node == invalid) return self.fail(
                "TLC cannot handle unbounded quantification.",
                .{},
            );
            self.top().step = 1;
            return self.push_eval(bound.set_node, f.env, f.lazy);
        }
        if (f.step == 1 or f.step == 10) {
            if (try self.ev_quant_single_init(f, forall, bound, body)) return;
        } else {
            const bv = try self.want_bool(self.take(), if (forall) "\\A" else "\\E");
            if (f.c == 1) self.maybe_rewind_quant_mark();
            if (bv != forall) {
                if (f.c == 1) self.pop_eval_mark();
                if (f.x == 1) self.pop_cursor(f.a);
                return self.finish(self.pool.mk_bool(bv));
            }
        }
        const t = self.top();
        const next_v: ValueId = if (t.x == 1)
            (try self.cursors.items[t.a].next(&self.pool)) orelse {
                if (t.c == 1) self.pop_eval_mark();
                self.pop_cursor(t.a);
                return self.finish(self.pool.mk_bool(forall));
            }
        else blk: {
            if (t.b >= self.pool.elem_count(t.a)) {
                if (t.c == 1) self.pop_eval_mark();
                return self.finish(self.pool.mk_bool(forall));
            }
            const v = self.pool.elem_at(t.a, t.b);
            t.b += 1;
            break :blk v;
        };
        try self.push_eval(body, try self.bind_bound(f.env, bound, next_v), f.lazy);
    }

    fn ev_quant_single_init(
        self: *ModelEnv,
        f: Frame,
        forall: bool,
        bound: ast.Bound,
        body: NodeId,
    ) Error!bool {
        assert(self.frames.items.len > 0);
        const s = self.take();
        if (f.step == 1 and self.pool.is_raw_set(s) and self.pool.has_lazy(s)) {
            self.top().step = 10;
            try self.push_op(.force, false, s, 0);
            return true;
        }
        if (!self.pool.is_set(s)) return self.pool.fail_value(
            "Attempted to quantify over the non-set value ",
            s,
            "",
        );
        const t = self.top();
        if (self.pool.should_stream(s)) {
            const plan = if (!forall)
                try self.extract_prefix_prune(s, bound, body, f.env)
            else
                PrunePlan{};
            var cur = try value.ProductCursor.init(
                &self.pool,
                s,
                plan.range_override,
                plan.prune,
            );
            errdefer cur.deinit(self.gpa);
            t.a = try self.push_cursor(cur);
            t.x = 1;
        } else {
            t.a = try self.pool.elems(s);
            t.b = 0;
            t.x = 0;
        }
        if (self.can_rewind_eval()) {
            try self.push_eval_mark(@intCast(self.frames.items.len - 1));
            t.c = 1;
        }
        t.step = 2;
        return false;
    }

    fn ev_choose(self: *ModelEnv, f: Frame, bound: ast.Bound, body: NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        if (f.step == 0) {
            if (bound.set_node == invalid) return self.fail(
                "TLC attempted to evaluate an unbounded CHOOSE.\nMake sure that the e" ++
                    "xpression is of form CHOOSE x \\in S: P(x).",
                .{},
            );
            self.top().step = 1;
            return self.push_eval(bound.set_node, f.env, f.lazy);
        }
        if (f.step == 1 or f.step == 10) {
            const s = self.take();
            if (f.step == 1 and self.pool.is_raw_set(s) and self.pool.has_lazy(s)) {
                self.top().step = 10;
                return self.push_op(.force, false, s, 0);
            }
            if (!self.pool.is_set(s)) return self.pool.fail_value(
                "Attempted to CHOOSE from the non-set value ",
                s,
                "",
            );
            const t = self.top();
            if (self.pool.should_stream(s)) {
                const plan = try self.extract_prefix_prune(s, bound, body, f.env);
                var cur = try value.ProductCursor.init(
                    &self.pool,
                    s,
                    plan.range_override,
                    plan.prune,
                );
                errdefer cur.deinit(self.gpa);
                t.a = try self.push_cursor(cur);
                t.x = 1;
            } else {
                t.a = try self.pool.elems(s);
                t.b = 0;
                t.x = 0;
            }
            t.step = 2;
        } else {
            if (try self.want_bool(self.take(), "CHOOSE predicate")) {
                if (f.x == 1) {
                    const chosen = f.b;
                    self.pop_cursor(f.a);
                    return self.finish(chosen);
                }
                return self.finish(self.pool.elem_at(f.a, f.b - 1));
            }
        }
        const t = self.top();
        const x: ValueId = if (t.x == 1)
            (try self.cursors.items[t.a].next(&self.pool)) orelse {
                self.pop_cursor(t.a);
                return self.choose_empty_fail(f.node);
            }
        else blk: {
            if (t.b >= self.pool.elem_count(t.a)) return self.choose_empty_fail(f.node);
            const v = self.pool.elem_at(t.a, t.b);
            t.b += 1;
            break :blk v;
        };
        if (t.x == 1) t.b = x;
        try self.push_eval(body, try self.bind_bound(f.env, bound, x), f.lazy);
    }

    fn choose_empty_fail(self: *ModelEnv, node_id: NodeId) Error {
        assert(node_id < self.store.locs.items.len);
        assert(self.frames.items.len > 0);
        const loc = self.store.locs.items[node_id];
        if (loc.line_start > 0 and loc.module_name != invalid) {
            return self.fail(
                "Attempted to compute the value of an expression of form\nCHOOSE x \\" ++
                    "in S: P, but no element of S satisfied P.\nline {d}, col {d} to line " ++
                    "{d}, col {d} of module {s}",
                .{
                    loc.line_start,                    loc.col_start, loc.line_end, loc.col_end,
                    self.strings.get(loc.module_name),
                },
            );
        }
        return self.fail(
            "Attempted to compute the value of an expression of form\nCHOOSE x \\" ++
                "in S: P, but no element of S satisfied P.",
            .{},
        );
    }

    fn can_stream_union(self: *const ModelEnv, s: ValueId) bool {
        assert(s != none);
        assert(self.pool.consistent());
        const e = self.pool.get(s);
        if (e.tag != .union_set or e.n == 0 or !self.pool.enumerable(s)) return false;
        if (self.pool.tag(s) == .union_set and self.pool.get(s).i != -1) return false;
        var k: u32 = 0;
        while (k < e.n) : (k += 1) {
            if (!self.pool.should_stream(self.pool.kid(s, k))) return false;
        }
        return true;
    }

    fn set_filter_open_part(
        self: *ModelEnv,
        part: ValueId,
        bound: ast.Bound,
        pred: NodeId,
        env: u32,
    ) Error!u32 {
        assert(part != none and pred != invalid);
        const plan = try self.extract_prefix_prune(part, bound, pred, env);
        var cur = try value.ProductCursor.init(
            &self.pool,
            part,
            plan.range_override,
            plan.prune,
        );
        errdefer cur.deinit(self.gpa);
        return self.push_cursor(cur);
    }

    fn set_filter_next(self: *ModelEnv, bound: ast.Bound, pred: NodeId, env: u32) Error!?ValueId {
        assert(self.frames.items.len > 0);
        const t = self.top();
        assert(t.x <= 2);
        if (t.x == 0) {
            const n = self.pool.elem_count(t.a);
            while (t.b < n) {
                const v = self.pool.elem_at(t.a, t.b);
                t.b += 1;
                if (!self.is_tuple_of_other_len(v, t.d)) return v;
            }
            return null;
        }
        if (t.x == 1) {
            if (try self.cursors.items[t.a].next(&self.pool)) |v| {
                t.b = v;
                return v;
            }
            self.pop_cursor(t.a);
            return null;
        }
        const n_parts = self.pool.get(t.d).n;
        var guard: u32 = 0;
        while (guard <= n_parts) : (guard += 1) {
            if (try self.cursors.items[t.a].next(&self.pool)) |v| {
                t.b = v;
                return v;
            }
            self.pop_cursor(t.a);
            if (t.c >= n_parts) return null;
            const part = self.pool.kid(t.d, t.c);
            t.c += 1;
            t.a = try self.set_filter_open_part(part, bound, pred, env);
        }
        unreachable;
    }

    fn ev_set_filter(self: *ModelEnv, f: Frame, bound: ast.Bound, pred: NodeId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        if (f.step == 0) {
            if (bound.set_node == invalid) return self.fail(
                "TLC cannot handle unbounded set comprehension.",
                .{},
            );
            self.top().step = 1;
            return self.push_eval(bound.set_node, f.env, f.lazy);
        }
        if (f.step == 1 or f.step == 10) {
            if (try self.ev_set_filter_init(f, bound, pred)) return;
        } else {
            const keep = try self.want_bool(self.take(), "set filter predicate");
            if (keep) {
                const kept_v = if (f.x != 0) f.b else self.pool.elem_at(f.a, f.b - 1);
                try self.aux.append(self.gpa, kept_v);
            }
            if (f.y == 1) self.set_filter_rewind(keep);
        }
        const x = (try self.set_filter_next(bound, pred, f.env)) orelse {
            if (self.top().y == 1) self.pop_eval_mark();
            const kept = try self.copy_vals(self.aux.items[f.abase..]);
            return self.finish(try self.pool.mk_set_filtered(kept));
        };
        if (self.top().y == 1) self.set_filter_note_keep(self.top().x == 1);
        try self.push_eval(pred, try self.bind_bound(f.env, bound, x), f.lazy);
    }

    fn ev_set_filter_init(
        self: *ModelEnv,
        f: Frame,
        bound: ast.Bound,
        pred: NodeId,
    ) Error!bool {
        assert(self.frames.items.len > 0);
        const s = self.take();
        if (!self.pool.is_set(s)) return self.pool.fail_value(
            "Attempted to filter the non-set value ",
            s,
            "",
        );
        if (f.set_lazy or !self.pool.enumerable(s)) {
            try self.finish(try self.pool.mk_filter_set(s, try self.lazy_handle(f.node, f.env)));
            return true;
        }
        if (f.step == 1 and self.pool.is_raw_set(s) and self.pool.has_lazy(s)) {
            self.top().step = 10;
            try self.push_op(.force, false, s, 0);
            return true;
        }
        const t = self.top();
        if (self.pool.should_stream(s)) {
            t.a = try self.set_filter_open_part(s, bound, pred, f.env);
            t.x = 1;
        } else if (self.can_stream_union(s)) {
            t.d = s;
            t.c = 1;
            t.a = try self.set_filter_open_part(self.pool.kid(s, 0), bound, pred, f.env);
            t.x = 2;
        } else {
            t.a = try self.pool.elems(s);
            t.b = 0;
            t.x = 0;
            t.d = self.filter_skip_arity(s, bound);
        }
        if (self.can_rewind_eval() and (t.x != 0 or self.pool.elem_count(t.a) >= 256)) {
            try self.push_eval_mark(@intCast(self.frames.items.len - 1));
            t.y = 1;
        }
        t.step = 2;
        return false;
    }

    /// The tuple length an eager `{<<a, b>> \in S : P}` drops other-length tuples at, or 0.
    /// TLC 1.8.0 (`Tool.evalAppl`, OPCODE_sso, tlaplus ec64e692) filters an enumerated set
    /// eagerly and skips a tuple of another length: `{<<a, b>> \in {<<1, 2, 3>>} : P} = {}`
    /// (Specifying Systems 16.1.6). A lazily represented domain (`\X`, `[S -> T]`, `Seq`, ...)
    /// still refuses such a tuple, and a non-tuple element is refused in every domain.
    fn filter_skip_arity(self: *const ModelEnv, s: ValueId, bound: ast.Bound) u32 {
        assert(s != none);
        assert(bound.names.len > 0);
        if (!bound.is_tuple or self.pool.tag(s) != .set_enum) return 0;
        return bound.names.len;
    }

    /// `v` is a tuple whose length is not `len` (never when `len` is 0).
    fn is_tuple_of_other_len(self: *const ModelEnv, v: ValueId, len: u32) bool {
        assert(v != none);
        assert(len <= std.math.maxInt(u16));
        if (len == 0 or self.pool.tag(v) != .tuple) return false;
        return self.pool.fcn_len(v) != len;
    }

    fn set_filter_note_keep(self: *ModelEnv, can_drop_elem: bool) void {
        assert(self.eval_marks.items.len > 0);
        const m = &self.eval_marks.items[self.eval_marks.items.len - 1];
        assert(self.pool.scratch_rewind_depth > 0);
        if (!can_drop_elem) {
            self.pool.advance_scratch_mark(&m.pool);
            m.cells = @intCast(self.cells.items.len);
            m.scopes = @intCast(self.scopes.items.len);
            m.lazy = @intCast(self.lazy_fns.items.len);
            m.has_keep = false;
            return;
        }
        m.keep_pool = m.pool;
        self.pool.advance_scratch_mark(&m.keep_pool);
        m.keep_cells = @intCast(self.cells.items.len);
        m.keep_scopes = @intCast(self.scopes.items.len);
        m.keep_lazy = @intCast(self.lazy_fns.items.len);
        m.has_keep = true;
    }

    fn set_filter_rewind(self: *ModelEnv, kept: bool) void {
        assert(self.eval_marks.items.len > 0);
        const m = &self.eval_marks.items[self.eval_marks.items.len - 1];
        assert(self.pool.scratch_rewind_depth > 0);
        if (m.pinned) return self.advance_pinned_mark();
        if (kept and m.has_keep) {
            self.rewind_to_state(m.keep_pool, m.keep_cells, m.keep_scopes, m.keep_lazy);
            m.pool = m.keep_pool;
            m.cells = m.keep_cells;
            m.scopes = m.keep_scopes;
            m.lazy = m.keep_lazy;
        } else {
            self.rewind_to_state(m.pool, m.cells, m.scopes, m.lazy);
        }
        m.has_keep = false;
    }

    fn ev_set_map(self: *ModelEnv, f: Frame, elem: NodeId, bounds: RangeSlice) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        if (f.step == 0) {
            const count = try self.eval_bound_sets(f, bounds, false) orelse return;
            if (!self.binders_start(f.abase, count)) return self.finish(self.pool.empty_set);
            const t = self.top();
            t.step = 1;
            t.d = count;
            return self.push_eval(elem, try self.binders_env(f.abase, count, f.env), f.lazy);
        }
        if (self.binders_next(f.abase, f.d, true)) {
            return self.push_eval(elem, try self.binders_env(f.abase, f.d, f.env), f.lazy);
        }
        const vals = try self.copy_vals(self.args_slice(f));
        const res = if (f.lazy or f.set_lazy)
            try self.pool.mk_set_raw(vals)
        else
            try self.pool.mk_set(vals);
        try self.finish(res);
    }

    fn trim_lazy_vals(self: *ModelEnv) void {
        assert(self.lazy_fns.items.len >= self.lazy_frozen);
        assert(self.lazy_state_vals.items.len >= self.lazy_vals_frozen);
        var want: usize = self.lazy_vals_frozen;
        var k = self.lazy_fns.items.len;
        while (k > self.lazy_frozen) {
            k -= 1;
            const lf = self.lazy_fns.items[k];
            if (lf.snap_off != invalid) {
                want = @max(want, @as(usize, lf.snap_off) + lf.snap_len);
                break;
            }
        }
        value.truncate_list(&self.lazy_state_vals, want);
    }

    fn snapshot_lazy_state(self: *ModelEnv) Error!struct { off: u32, len: u16 } {
        const nv = self.var_count();
        assert(nv > 0 and self.cur != invalid and !is_enabled_state(self.cur));
        assert(self.cur + nv <= self.state_mem.items.len);
        const off: u32 = @intCast(self.lazy_state_vals.items.len);
        try self.lazy_state_vals.appendSlice(self.gpa, self.state_mem.items[self.cur..][0..nv]);
        return .{ .off = off, .len = @intCast(nv) };
    }

    fn lazy_handle(self: *ModelEnv, n: NodeId, env: u32) Error!u32 {
        assert(n != invalid and env < self.cells.items.len);
        const nv = self.var_count();
        const has_cur_row = nv > 0 and self.cur != invalid and !is_enabled_state(self.cur);
        if (self.prime_depth > 0) {
            var snap_off: u32 = invalid;
            var snap_len: u16 = 0;
            if (has_cur_row) {
                const sn = try self.snapshot_lazy_state();
                snap_off = sn.off;
                snap_len = sn.len;
            }
            const h: u32 = @intCast(self.lazy_fns.items.len);
            try self.lazy_fns.append(self.gpa, .{
                .node = n,
                .env = env,
                .cur = self.cur,
                .snap_off = snap_off,
                .snap_len = snap_len,
            });
            assert(self.lazy_fns.items[h].node == n);
            return h;
        }
        if (has_cur_row) {
            const body = switch (self.node(n)) {
                .fcn_def => |fd| fd.body,
                .set_filter => |sf| sf.pred,
                else => n,
            };
            if ((try self.node_level_in_env(body, env)) >= 1) {
                const sn = try self.snapshot_lazy_state();
                const h: u32 = @intCast(self.lazy_fns.items.len);
                try self.lazy_fns.append(self.gpa, .{
                    .node = n,
                    .env = env,
                    .cur = invalid,
                    .snap_off = sn.off,
                    .snap_len = sn.len,
                });
                assert(self.lazy_fns.items[h].node == n);
                return h;
            }
        }
        const key = (@as(u64, n) << 32) | env;
        if (self.lazy_index.get(key)) |h| return h;
        const h: u32 = @intCast(self.lazy_fns.items.len);
        try self.lazy_fns.append(self.gpa, .{ .node = n, .env = env });
        try self.lazy_index.put(self.gpa, key, h);
        assert(self.lazy_fns.items[h].node == n);
        return h;
    }

    /// Evaluates domain expressions of a lazy or recursive function definition (matching TLC
    /// `OPCODE_fc` / `OPCODE_rfs`) without forcing or enumerating the domains or body.
    fn ev_lazy_fcn_def(self: *ModelEnv, f: Frame, bounds: RangeSlice) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(bounds.len > 0);
        if (f.c > 0) {
            const s = self.take();
            if (self.pool.is_set(s) and !self.pool.enumerable(s) and self.top().d == 0) {
                self.top().d = s;
            }
        }
        if (f.c < bounds.len) {
            const b = self.bound_at(bounds.start + f.c);
            if (b.set_node == invalid) return self.fail(
                "TLC cannot handle unbounded quantification.",
                .{},
            );
            self.top().c = f.c + 1;
            return self.push_eval(b.set_node, f.env, f.lazy);
        }
        const dom: ValueId = if (self.top().d != 0) self.top().d else none;
        try self.finish(
            try self.pool.mk_lazy_fcn_dom(try self.lazy_handle(f.node, f.env), dom, &.{}, &.{}),
        );
    }

    /// [x \in S |-> e]: explicit when every domain set is enumerable, the function is not
    /// recursive, and the caller does not request lazy evaluation (TLC's `EvalControl.KeepLazy`).
    fn ev_fcn_def(
        self: *ModelEnv,
        f: Frame,
        bounds: RangeSlice,
        body: NodeId,
        rec_name: StrId,
    ) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        if (f.step == 0) {
            if (rec_name != invalid or f.lazy) return self.ev_lazy_fcn_def(f, bounds);
            const count = try self.eval_bound_sets(f, bounds, true) orelse return;
            if (self.top().x == 1) {
                const dom: ValueId = if (self.top().d != 0) self.top().d else none;
                return self.finish(
                    try self.pool.mk_lazy_fcn_dom(
                        try self.lazy_handle(f.node, f.env),
                        dom,
                        &.{},
                        &.{},
                    ),
                );
            }
            if (!self.binders_start(f.abase, count)) return self.finish(self.pool.empty_tuple);
            const t = self.top();
            t.step = 1;
            t.d = count;
            return self.push_eval(body, try self.binders_env(f.abase, count, f.env), false);
        }
        try self.aux.append(self.gpa, try self.binders_key(f.abase, f.d));
        if (self.binders_next(f.abase, f.d, false)) {
            return self.push_eval(body, try self.binders_env(f.abase, f.d, f.env), false);
        }
        const keys = self.aux.items[f.abase + f.d * binder_width ..];
        var dom: std.ArrayList(ValueId) = .empty;
        defer dom.deinit(self.gpa);
        try dom.appendSlice(self.gpa, keys);
        const vals = try self.copy_vals(self.args_slice(f));
        assert(dom.items.len == vals.len);
        try self.finish(try self.pool.mk_fcn_pairs(dom.items, vals));
    }

    /// The domain point of the current binding: the value itself for one binder, else a tuple.
    fn binders_key(self: *ModelEnv, base: u32, count: u32) Error!ValueId {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(count > 0);
        if (count == 1) return self.binder_value(base, 0);
        var xs: std.ArrayList(ValueId) = .empty;
        defer xs.deinit(self.gpa);
        var k: u32 = 0;
        while (k < count) : (k += 1) try xs.append(self.gpa, self.binder_value(base, k));
        return self.pool.mk_tuple(xs.items);
    }

    // ---------------------------------------------------------------- EXCEPT

    /// [f EXCEPT !p1 = e1, !p2 = e2]. Frame fields: a = the function so far, b = update index,
    /// c = path keys evaluated, d = phase (0 keys, 1 waiting for a lazy old value, 2 waiting for
    /// the new value). Path keys live on the value stack, the functions along the path in aux as
    /// (function, position) pairs.
    fn ev_except(self: *ModelEnv, f0: Frame, base: NodeId, updates_r: RangeSlice) Error!void {
        assert(f0.vbase <= self.vstack.items.len);
        const ups = AstStore.get_slice(ast.ExceptUpdate, &self.store.except_updates, updates_r);
        if (f0.step == 0) {
            self.top().step = 1;
            return self.push_eval(base, f0.env, true);
        }
        if (f0.step == 1) {
            const t = self.top();
            t.a = self.take();
            t.b = 0;
            t.c = 0;
            t.d = 0;
            t.step = 2;
        }
        const f = self.top().*;
        if (f.d == 2) return self.except_rebuild(f, self.take());
        if (f.d == 1) {
            const v = self.take();
            if (self.except_miss) {
                self.except_miss = false;
                return self.except_skip(f);
            }
            const path = AstStore.get_slice(
                ast.ExceptPathElem,
                &self.store.except_paths,
                ups[f.b].path,
            );
            const done_k: u32 = @intCast((self.aux.items.len - f.abase) / 2);
            self.top().d = 0;
            return self.except_descend(self.top().*, @intCast(path.len), ups[f.b], done_k, v);
        }
        if (f.b == ups.len) return self.finish(f.a);
        const path = AstStore.get_slice(
            ast.ExceptPathElem,
            &self.store.except_paths,
            ups[f.b].path,
        );
        assert(path.len > 0);
        if (f.c > 0) {
            const fkey: u64 = (@as(u64, f.b) << 32) | f.c;
            const prev = self.vstack.items[f.vbase + f.c - 1];
            if (f.x != fkey and self.pool.has_lazy(prev)) {
                self.top().x = fkey;
                _ = self.take();
                return self.push_op(.force, false, prev, 0);
            }
        }
        if (f.c < path.len) {
            const elem = path[f.c];
            self.top().c = f.c + 1;
            if (elem.is_field) return self.vstack.append(
                self.gpa,
                try self.pool.mk_str(elem.field_name),
            );
            return self.push_eval(elem.key_node, f.env, f.lazy);
        }
        try self.except_descend(f, @intCast(path.len), ups[f.b], 0, f.a);
    }

    /// Walks the path down to the point being replaced and asks for the new value.
    fn except_descend(
        self: *ModelEnv,
        f: Frame,
        m: u32,
        up: ast.ExceptUpdate,
        start_k: u32,
        start_v: ValueId,
    ) Error!void {
        assert(m > 0);
        assert(self.vstack.items.len == f.vbase + m);
        var v = start_v;
        var k: u32 = start_k;
        while (k < m) : (k += 1) {
            const key = self.vstack.items[f.vbase + k];
            if (self.pool.tag(v) == .lazy_fcn) {
                try self.aux.appendSlice(self.gpa, &.{ v, invalid });
                self.top().d = 1;
                try self.push_apply_lazy(v, key, true);
                self.top().d = 2;
                return;
            }
            if (!self.pool.is_fcn_like(v)) return self.pool.fail_value(
                "Attempted to apply EXCEPT to the non-function value\n",
                v,
                "",
            );
            const pos = try self.pool.fcn_find(v, key) orelse return self.except_skip(f);
            try self.aux.appendSlice(self.gpa, &.{ v, pos });
            v = self.pool.fcn_val_at(v, pos);
        }
        try self.except_value(f, up, v);
    }

    /// A key outside the domain leaves the function unchanged (the new value is not evaluated).
    fn except_skip(self: *ModelEnv, f: Frame) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.op == .eval);
        value.truncate_list(&self.vstack, f.vbase);
        value.truncate_list(&self.aux, f.abase);
        const t = self.top();
        t.b = f.b + 1;
        t.c = 0;
        t.d = 0;
    }

    fn except_value(self: *ModelEnv, f: Frame, up: ast.ExceptUpdate, old: ValueId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(old != none);
        const env = try self.bind_val(f.env, at_name, old);
        self.top().d = 2;
        try self.push_eval(up.value, env, f.lazy);
    }

    fn except_rebuild(self: *ModelEnv, f: Frame, new_v: ValueId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        const pairs = self.aux.items[f.abase..];
        assert(pairs.len % 2 == 0);
        var v = new_v;
        var k: usize = pairs.len / 2;
        while (k > 0) {
            k -= 1;
            const g = pairs[2 * k];
            const pos = pairs[2 * k + 1];
            if (pos == invalid) {
                v = try self.lazy_override(g, self.vstack.items[f.vbase + k], v);
            } else v = try self.pool.fcn_replace(g, pos, v);
        }
        value.truncate_list(&self.vstack, f.vbase);
        value.truncate_list(&self.aux, f.abase);
        const t = self.top();
        t.a = v;
        t.b = f.b + 1;
        t.c = 0;
        t.d = 0;
    }

    fn lazy_override(self: *ModelEnv, lf: ValueId, key: ValueId, v: ValueId) Error!ValueId {
        const e = self.pool.get(lf);
        assert(e.tag == .lazy_fcn);
        if (e.n < 16) {
            var kbuf: [16]ValueId = undefined;
            var vbuf: [16]ValueId = undefined;
            var k: u32 = 0;
            while (k < e.n) : (k += 1) {
                kbuf[k] = self.pool.kid(lf, k);
                vbuf[k] = self.pool.kid(lf, e.n + k);
            }
            kbuf[e.n] = key;
            vbuf[e.n] = v;
            const n = e.n + 1;
            assert(n <= kbuf.len);
            return self.pool.mk_lazy_fcn_dom(e.b, @intCast(e.i), kbuf[0..n], vbuf[0..n]);
        }
        var keys: std.ArrayList(ValueId) = .empty;
        defer keys.deinit(self.gpa);
        var vals: std.ArrayList(ValueId) = .empty;
        defer vals.deinit(self.gpa);
        var k: u32 = 0;
        while (k < e.n) : (k += 1) {
            try keys.append(self.gpa, self.pool.kid(lf, k));
            try vals.append(self.gpa, self.pool.kid(lf, e.n + k));
        }
        try keys.append(self.gpa, key);
        try vals.append(self.gpa, v);
        assert(keys.items.len == e.n + 1);
        return self.pool.mk_lazy_fcn_dom(e.b, @intCast(e.i), keys.items, vals.items);
    }

    // ---------------------------------------------------------------- lazy functions

    const LazyParts = struct {
        lfn: LazyFn,
        bounds: RangeSlice,
        body: NodeId,
        rec: StrId,
    };

    fn lazy_parts(self: *const ModelEnv, lf: ValueId) LazyParts {
        assert(lf != none);
        const h = self.pool.get(lf).b;
        assert(h < self.lazy_fns.items.len);
        const lfn = self.lazy_fns.items[h];
        const fd = self.node(lfn.node).fcn_def;
        return .{ .lfn = lfn, .bounds = fd.bounds, .body = fd.body, .rec = fd.rec_name };
    }

    /// Evaluates the domain sets of a lazy function one per step (on the value stack after the
    /// frame's own entries); true once all are there.
    fn lazy_sets(
        self: *ModelEnv,
        f: Frame,
        lfn: LazyFn,
        bounds: RangeSlice,
        first: u32,
    ) Error!bool {
        assert(f.vbase <= self.vstack.items.len);
        const have: u32 = @as(u32, @intCast(self.vstack.items.len)) - f.vbase - first;
        assert(have <= bounds.len);
        if (have == bounds.len) return true;
        const b = self.bound_at(bounds.start + have);
        if (b.set_node == invalid) return self.fail(
            "TLC cannot handle a function over an unbounded domain.",
            .{},
        );
        var env = lfn.env;
        const rec = self.node(lfn.node).fcn_def.rec_name;
        if (rec != invalid) env = try self.bind_val(env, rec, f.a);
        try self.push_eval(b.set_node, env, false);
        return false;
    }

    /// The sets each argument position ranges over (one per bound variable or tuple pattern).
    fn lazy_positions(
        self: *ModelEnv,
        bounds: RangeSlice,
        sets: []const ValueId,
        out: *std.ArrayList(ValueId),
    ) Error!void {
        assert(sets.len == bounds.len);
        for (AstStore.get_slice(ast.Bound, &self.store.bounds, bounds), 0..) |b, k| {
            if (b.is_tuple) {
                try out.append(self.gpa, sets[k]);
                continue;
            }
            var j: u32 = 0;
            while (j < b.names.len) : (j += 1) try out.append(self.gpa, sets[k]);
        }
        assert(out.items.len >= sets.len);
    }

    /// Forces a lazy function (`b` = 1: only its DOMAIN is wanted). Stays lazy when the domain
    /// cannot be enumerated.
    fn mk_int_lit(self: *ModelEnv, x: i64) Error!ValueId {
        assert(self.pool.consistent());
        if (x < value.tlc_int_min or x > value.tlc_int_max) {
            return self.pool.fail("TLC can't handle a number this big.", .{});
        }
        assert(x >= value.tlc_int_min and x <= value.tlc_int_max);
        return self.pool.mk_int(x);
    }

    fn is_domain_apply(self: *const ModelEnv, v: ValueId) bool {
        assert(v != none);
        if (self.pool.tag(v) != .lazy_fcn or self.frames.items.len < 2) return false;
        const cur = self.frames.items[self.frames.items.len - 1];
        if (cur.op != .eval) return false;
        const cn = self.node(cur.node);
        const cur_ok = cn == .field_access or cn == .fcn_apply or
            ((cn == .ident or cn == .apply) and (cur.step == 100 or cur.step == 101));
        if (!cur_ok) return false;
        var idx = self.frames.items.len - 1;
        while (idx > 0) {
            idx -= 1;
            const par = self.frames.items[idx];
            if (par.op != .eval) return false;
            const pn = self.node(par.node);
            if (pn == .op and pn.op.kind == .domain) return true;
            if ((pn == .ident or pn == .apply) and (par.step == 100 or par.step == 101)) continue;
            if ((pn == .let_in or pn == .label or pn == .subexpr) and par.step == 1) continue;
            return false;
        }
        return false;
    }

    fn step_force_compound(self: *ModelEnv, f: Frame) Error!void {
        const e = self.pool.get(f.a);
        assert(e.tag == .tuple or e.tag == .record or e.tag == .fcn or e.tag == .set_enum);
        assert(f.vbase <= self.vstack.items.len);
        const base: u32 = if (e.tag == .record or e.tag == .fcn) e.n else 0;
        const t = self.top();
        while (t.d < e.n) {
            const child = self.pool.kid(f.a, base + t.d);
            t.d += 1;
            if (self.pool.has_lazy(child)) {
                return self.push_op(.force, false, child, 0);
            }
            try self.vstack.append(self.gpa, child);
        }
        const vals = try self.copy_vals(self.args_slice(f));
        assert(vals.len == e.n);
        if (e.tag == .tuple) return self.finish(try self.pool.mk_tuple(vals));
        if (e.tag == .set_enum) return self.finish(try self.pool.mk_set_raw(vals));
        var keys: std.ArrayList(ValueId) = .empty;
        defer keys.deinit(self.gpa);
        for (0..e.n) |k| try keys.append(self.gpa, self.pool.kid(f.a, @intCast(k)));
        if (e.tag == .fcn) {
            return self.finish(try self.pool.mk_fcn_sorted(.scratch, keys.items, vals));
        }
        return self.finish(try self.pool.mk_record_sorted(.scratch, keys.items, vals));
    }

    fn step_force_filter(self: *ModelEnv, f: Frame) Error!void {
        assert(f.op == .force);
        assert(self.pool.tag(f.a) == .filter_set);
        if (!self.pool.is_enumerable_filter_set(f.a)) return self.finish(f.a);
        const e = self.pool.get(f.a);
        const lf = self.lazy_fns.items[e.b];
        if (f.step == 0) {
            if (self.pool.tag(e.a) == .filter_set) {
                self.top().step = 1;
                return self.push_op(.force, false, e.a, 0);
            }
            try self.vstack.append(self.gpa, e.a);
        }
        const base_s = self.take();
        const t = self.top();
        t.* = .{
            .op = .eval,
            .node = lf.node,
            .env = lf.env,
            .lazy = false,
            .step = 1,
            .vbase = f.vbase,
            .abase = f.abase,
        };
        try self.vstack.append(self.gpa, base_s);
    }

    fn step_force(self: *ModelEnv, f: Frame) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        const tag = self.pool.tag(f.a);
        if (tag == .filter_set) return self.step_force_filter(f);
        if (tag != .lazy_fcn) return self.step_force_compound(f);
        const parts = self.lazy_parts(f.a);
        if (f.step == 0) {
            if (!try self.lazy_sets(f, parts.lfn, parts.bounds, 0)) return;
            var pos: std.ArrayList(ValueId) = .empty;
            defer pos.deinit(self.gpa);
            try self.lazy_positions(parts.bounds, self.args_slice(f), &pos);
            const dom = if (pos.items.len == 1) pos.items[0] else try self.pool.mk_cross(pos.items);
            if (f.b == 1) return self.finish(dom);
            if (!self.pool.enumerable(dom)) return self.finish(f.a);
            self.vstack.shrinkRetainingCapacity(f.vbase);
            const t = self.top();
            t.c = try self.pool.elems(dom);
            t.d = 0;
            t.step = 1;
        }
        const t = self.top();
        const n = self.pool.elem_count(t.c);
        if (t.d < n) {
            const x = self.pool.elem_at(t.c, t.d);
            t.d += 1;
            return self.push_apply_lazy(f.a, x, false);
        }
        var dom: std.ArrayList(ValueId) = .empty;
        defer dom.deinit(self.gpa);
        var k: u32 = 0;
        while (k < n) : (k += 1) try dom.append(self.gpa, self.pool.elem_at(t.c, k));
        const vals = try self.copy_vals(self.args_slice(f));
        assert(vals.len == n);
        try self.finish(try self.pool.mk_fcn_sorted(.scratch, dom.items, vals));
    }

    /// f[arg] for a lazy function: overrides, the memo of recursive functions, then the body.
    /// When `f.d == 1`, skips memo lookup and returns the bound body environment on `vstack`
    /// without evaluating the body (used by action/init drivers for `f[arg]` goals).
    /// When `f.d == 2` (EXCEPT descent), out-of-domain sets `except_miss = true` instead of fail.
    fn step_apply_lazy(self: *ModelEnv, f: Frame) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.abase <= self.aux.items.len);
        const parts = self.lazy_parts(f.a);
        if (f.step == 5) return self.lazy_not_in_domain_fmt(self.take(), f.b);
        if (f.step == 6) {
            self.cur = @truncate(f.x);
            self.nxt = @truncate(f.x >> 32);
            self.init_mode = (f.y & 1) != 0;
            self.prime_depth = @truncate(f.y >> 32);
            self.ctx.prime_depth = self.prime_depth;
            if (f.d != invalid) value.truncate_list(&self.state_mem, f.d);
            return self.finish(self.take());
        }
        if (f.step == 2) {
            const v = self.take();
            const tag = self.pool.tag(v);
            const pure = self.reads_cur == f.y and self.reads_nxt == f.x and
                tag != .lazy_fcn and tag != .filter_set;
            if (parts.rec != invalid and pure) try self.memo_put(f, v);
            return self.finish(v);
        }
        if (f.step == 0) {
            if (f.d != 1) {
                if (try self.lazy_lookup(f.a, f.b)) |v| return self.finish(v);
            }
            self.top().step = 1;
        }
        if (f.step <= 1) {
            if (!try self.lazy_sets(f, parts.lfn, parts.bounds, 0)) return;
            switch (try self.lazy_prepare_dom(parts.bounds, self.args_slice(f), f.b, f.d == 2)) {
                .ok => {},
                .miss => {
                    self.except_miss = true;
                    return self.finish(self.pool.mk_bool(false));
                },
                .oob => return self.begin_lazy_not_in_domain(f, parts.rec != invalid),
                .wait => unreachable,
            }
            self.vstack.shrinkRetainingCapacity(f.vbase);
            const t = self.top();
            t.c = 0;
            t.step = 3;
        } else if (f.step == 4) {
            if (!self.pool.bool_of(self.take())) {
                if (f.d == 2) {
                    self.except_miss = true;
                    return self.finish(self.pool.mk_bool(false));
                }
                return self.begin_lazy_not_in_domain(f, parts.rec != invalid);
            }
            const t = self.top();
            t.c += 1;
            t.step = 3;
        }
        const dom_ok = try self.lazy_check_dom(f.abase, f.b, f.d == 2);
        if (dom_ok == .wait) return;
        if (dom_ok == .miss) {
            self.except_miss = true;
            return self.finish(self.pool.mk_bool(false));
        }
        if (dom_ok == .oob) return self.begin_lazy_not_in_domain(f, parts.rec != invalid);
        return self.lazy_apply_enter(f, parts);
    }

    fn lazy_apply_enter(
        self: *ModelEnv,
        f: Frame,
        parts: LazyParts,
    ) Error!void {
        assert(f.abase < self.aux.items.len);
        assert(f.op == .apply_lazy);
        var env = parts.lfn.env;
        if (parts.rec != invalid) env = try self.bind_val(env, parts.rec, f.a);
        env = try self.lazy_bind(env, parts.bounds, @intCast(self.aux.items.len - f.abase), f.b);
        self.aux.shrinkRetainingCapacity(f.abase);
        if (f.d == 1) {
            const cur_f = self.top();
            self.vstack.shrinkRetainingCapacity(cur_f.vbase);
            _ = self.frames.pop();
            try self.vstack.append(self.gpa, env);
            return;
        }
        if (parts.lfn.cur != invalid) {
            const t = self.top();
            t.step = 6;
            t.d = invalid;
            t.x = @as(u64, self.cur) | (@as(u64, self.nxt) << 32);
            t.y = @as(u64, @intFromBool(self.init_mode)) | (@as(u64, self.prime_depth) << 32);
            self.cur = parts.lfn.cur;
            self.nxt = invalid;
            self.init_mode = false;
            self.prime_depth += 1;
            self.ctx.prime_depth = self.prime_depth;
        } else if (parts.lfn.snap_off != invalid) {
            const old_len: u32 = @intCast(self.state_mem.items.len);
            const nv: usize = parts.lfn.snap_len;
            try self.state_mem.ensureUnusedCapacity(self.gpa, nv);
            const snap = self.lazy_state_vals.items[parts.lfn.snap_off..][0..nv];
            const live_cur = self.cur != invalid and !is_enabled_state(self.cur);
            for (0..nv) |vi| {
                const sv = if (snap[vi] != none)
                    snap[vi]
                else if (live_cur)
                    self.state_mem.items[self.cur + vi]
                else
                    none;
                self.state_mem.appendAssumeCapacity(sv);
            }
            const t = self.top();
            t.step = 6;
            t.d = old_len;
            t.x = @as(u64, self.cur) | (@as(u64, self.nxt) << 32);
            t.y = @as(u64, @intFromBool(self.init_mode)) | (@as(u64, self.prime_depth) << 32);
            self.cur = old_len;
            self.nxt = invalid;
            self.init_mode = false;
            self.prime_depth = 0;
            self.ctx.prime_depth = 0;
        } else {
            const t = self.top();
            t.step = 2;
            t.x = self.reads_nxt;
            t.y = self.reads_cur;
        }
        try self.push_eval(parts.body, env, f.lazy);
    }

    fn lazy_prepare_dom(
        self: *ModelEnv,
        bounds: RangeSlice,
        sets: []const ValueId,
        arg: ValueId,
        soft: bool,
    ) Error!DomCheck {
        assert(arg != none);
        const base = self.aux.items.len;
        try self.lazy_positions(bounds, sets, &self.aux);
        const n = self.aux.items.len - base;
        assert(n > 0);
        if (n > 1 and (self.pool.tag(arg) != .tuple or self.pool.fcn_len(arg) != n)) {
            return if (soft) .miss else .oob;
        }
        return .ok;
    }

    const DomCheck = enum { ok, wait, miss, oob };

    /// Checks each domain position of a lazy function call, yielding to `.mem` for `filter_set`.
    fn lazy_check_dom(self: *ModelEnv, abase: u32, arg: ValueId, soft: bool) Error!DomCheck {
        assert(abase <= self.aux.items.len);
        assert(arg != none);
        const p = &self.pool;
        const n: u32 = @intCast(self.aux.items.len - abase);
        const t = self.top();
        while (t.c < n) : (t.c += 1) {
            const x = if (n == 1) arg else p.kid(arg, t.c);
            const dom_s = self.aux.items[abase + t.c];
            if (try p.try_fast_contains(dom_s, x)) |yes| {
                if (!yes) return if (soft) .miss else .oob;
                continue;
            }
            const base = try p.mem_begin(dom_s, x);
            switch (try p.mem_step(base, null)) {
                .done => |yes| if (!yes) return if (soft) .miss else .oob,
                .filter => |flt| {
                    t.step = 4;
                    try self.push_mem_resumed(base, flt.handle, flt.val, flt.dom);
                    return .wait;
                },
            }
        }
        return .ok;
    }

    fn lazy_override_lookup(self: *ModelEnv, lf: ValueId, arg: ValueId) Error!?ValueId {
        assert(lf != none);
        const e = self.pool.get(lf);
        assert(e.tag == .lazy_fcn);
        var k: u32 = e.n;
        while (k > 0) {
            k -= 1;
            if (try self.pool.value_eq(
                self.pool.kid(lf, k),
                arg,
            )) return self.pool.kid(lf, e.n + k);
        }
        return null;
    }

    fn lazy_lookup(self: *ModelEnv, lf: ValueId, arg: ValueId) Error!?ValueId {
        assert(lf != none);
        if (try self.lazy_override_lookup(lf, arg)) |v| return v;
        const e = self.pool.get(lf);
        assert(e.tag == .lazy_fcn);
        if (self.lazy_parts(lf).rec == invalid) return null;
        const fp = (self.pool.value_fp(arg) catch return null).fold64();
        const hit = self.memo.get(.{ .handle = e.b, .fp = fp }) orelse return null;
        if (!try self.pool.value_eq(hit.arg, arg)) return null;
        return hit.result;
    }

    fn memo_put(self: *ModelEnv, f: Frame, v: ValueId) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        assert(f.op == .apply_lazy);
        const fp = (self.pool.value_fp(f.b) catch return).fold64();
        const h = self.pool.get(f.a).b;
        try self.memo.put(self.gpa, .{ .handle = h, .fp = fp }, .{ .arg = f.b, .result = v });
    }

    fn lazy_bind(
        self: *ModelEnv,
        env0: u32,
        bounds: RangeSlice,
        pos_len: u32,
        arg: ValueId,
    ) Error!u32 {
        assert(env0 < self.cells.items.len);
        assert(pos_len > 0);
        if (pos_len == 1) return self.bind_bound(env0, self.bound_at(bounds.start), arg);
        var env = env0;
        var i: u32 = 0;
        for (AstStore.get_slice(ast.Bound, &self.store.bounds, bounds)) |b| {
            const cnt: u32 = if (b.is_tuple) 1 else b.names.len;
            var j: u32 = 0;
            while (j < cnt) : (j += 1) {
                const x = self.pool.kid(arg, i);
                env = if (b.is_tuple) try self.bind_tuple(env, b.names, x) else try self.bind_val(
                    env,
                    self.str_ids(b.names)[j],
                    x,
                );
                i += 1;
            }
        }
        assert(i == pos_len);
        return env;
    }

    fn begin_lazy_not_in_domain(self: *ModelEnv, f: Frame, is_rec: bool) Error!void {
        assert(f.op == .apply_lazy);
        assert(f.abase <= self.aux.items.len);
        if (!is_rec and f.abase < self.aux.items.len) {
            var prod: u64 = 1;
            var ok = true;
            for (self.aux.items[f.abase..]) |ds| {
                if (!self.pool.enumerable(ds)) {
                    ok = false;
                    break;
                }
                var sz = self.pool.known_size(ds);
                if (sz < 0) {
                    sz = self.pool.set_size(ds) catch |err| switch (err) {
                        error.EvalFailed => -1,
                        else => |e| return e,
                    };
                }
                if (sz < 0 or sz > 1024) {
                    ok = false;
                    break;
                }
                prod = prod *| @as(u64, @intCast(sz));
                if (prod > 1024) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                self.aux.shrinkRetainingCapacity(f.abase);
                self.vstack.shrinkRetainingCapacity(f.vbase);
                self.top().step = 5;
                return self.push_op(.force, false, f.a, 0);
            }
        }
        return self.not_in_domain(f.b);
    }

    fn lazy_not_in_domain_fmt(self: *ModelEnv, fv: ValueId, arg: ValueId) Error {
        assert(fv != none);
        assert(arg != none);
        const p = &self.pool;
        var single: std.ArrayList(u8) = .empty;
        defer single.deinit(self.gpa);
        try p.format_value(fv, &single);
        p.msg_reset();
        try p.msg_text("In applying the function\n");
        if (p.tag(fv) == .fcn and single.items.len > 80 and p.fcn_len(fv) > 0) {
            const n = p.fcn_len(fv);
            var i: u32 = 0;
            while (i < n) : (i += 1) {
                try p.msg_text(if (i == 0) "( " else "  ");
                try p.msg_val(try p.fcn_dom_at(fv, i));
                try p.msg_text(" :> ");
                try p.msg_val(p.fcn_val_at(fv, i));
                try p.msg_text(if (i + 1 < n) " @@\n" else " )");
            }
        } else {
            try p.msg_text(single.items);
        }
        try p.msg_text(",\nthe first argument is:\n");
        try p.msg_val(arg);
        try p.msg_text("\nwhich is not in its domain.\n");
        return error.EvalFailed;
    }

    fn not_in_domain(self: *ModelEnv, arg: ValueId) Error {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(arg != none);
        return self.pool.fail_value(
            "Attempted to apply function to argument ",
            arg,
            ", which is not in the domain of the function.",
        );
    }

    // ================================================================ enumeration drivers

    const goals_max: u32 = 1 << 20;

    fn cons_goal(self: *ModelEnv, kind: GoalKind, n: NodeId, env: u32, next: u32) Error!u32 {
        assert(n != invalid);
        assert(env < self.cells.items.len);
        if (self.goals.items.len >= goals_max) {
            return self.fail(
                "Stack overflow while evaluating the specification (recursion too deep).",
                .{},
            );
        }
        const id: u32 = @intCast(self.goals.items.len);
        try self.goals.append(self.gpa, .{ .kind = kind, .node = n, .env = env, .next = next });
        return id;
    }

    fn trail_len(self: *const ModelEnv, mode: Mode) u32 {
        assert(self.frozen);
        assert(self.drivers.items.len < (1 << 20));
        const n = if (mode == .enabled) self.enabled_binds.items.len else self.trail.items.len;
        return @intCast(n);
    }

    /// Starts enumerating the satisfying assignments of the goal list `goals`: initial states
    /// (init), successor states (next), or just whether one exists (enabled).
    fn start_driver_goals(
        self: *ModelEnv,
        mode: Mode,
        goals: u32,
        goals_base: u32,
        action: u32,
    ) Error!void {
        assert(self.frozen);
        assert(goals_base <= self.goals.items.len);
        assert(mode != .cdot_lhs);
        const di: u32 = @intCast(self.drivers.items.len);
        assert(di < (1 << 20));
        var target: u32 = undefined;
        var en_scope: u32 = invalid;
        switch (mode) {
            .init => target = self.cur,
            .next => target = self.nxt,
            .enabled => {
                assert(goals != invalid and goals < self.goals.items.len);
                target = enabled_state_base + di;
                en_scope = self.scope_of(self.goals.items[goals].env);
            },
            .cdot_lhs => unreachable,
        }
        assert(target != invalid);
        try self.drivers.append(self.gpa, .{
            .mode = mode,
            .goals = goals,
            .goals_base = goals_base,
            .cp_base = @intCast(self.cps.items.len),
            .trail_base = self.trail_len(mode),
            .state_mem_base = @intCast(self.state_mem.items.len),
            .cdot_buf_base = @intCast(self.cdot_bufs.items.len),
            .target = target,
            .saved_cur = self.cur,
            .saved_nxt = self.nxt,
            .saved_init = self.init_mode,
            .saved_prime = self.prime_depth,
            .en_scope = en_scope,
            .action = action,
        });
        if (mode == .enabled) {
            self.nxt = target;
            self.init_mode = false;
            self.prime_depth = 0;
        }
        try self.push_op(.driver, false, di, 0);
    }

    fn start_cdot_lhs(self: *ModelEnv, lhs: NodeId, env: u32, out_buf: u32) Error!void {
        assert(self.frozen);
        assert(lhs < self.store.nodes.items.len);
        assert(out_buf < self.cdot_bufs.items.len);
        const di: u32 = @intCast(self.drivers.items.len);
        assert(di < (1 << 20));
        const goals_base: u32 = @intCast(self.goals.items.len);
        const state_mem_base: u32 = @intCast(self.state_mem.items.len);
        const n = self.var_count();
        try self.state_mem.resize(self.gpa, state_mem_base + n);
        @memset(self.state_mem.items[state_mem_base..], none);
        const g = try self.cons_goal(.expr, lhs, env, invalid);
        try self.drivers.append(self.gpa, .{
            .mode = .cdot_lhs,
            .goals = g,
            .goals_base = goals_base,
            .cp_base = @intCast(self.cps.items.len),
            .trail_base = self.trail_len(.cdot_lhs),
            .state_mem_base = state_mem_base,
            .cdot_buf_base = @intCast(self.cdot_bufs.items.len),
            .cdot_out = out_buf,
            .target = state_mem_base,
            .saved_cur = self.cur,
            .saved_nxt = self.nxt,
            .saved_init = self.init_mode,
            .saved_prime = self.prime_depth,
            .action = invalid,
        });
        self.nxt = state_mem_base;
        self.init_mode = false;
        self.prime_depth = 0;
        try self.push_op(.driver, false, di, 0);
    }

    fn start_driver(self: *ModelEnv, mode: Mode, n: NodeId, env: u32, action: u32) Error!void {
        assert(n < self.store.nodes.items.len);
        const goals_base: u32 = @intCast(self.goals.items.len);
        const g = try self.cons_goal(.expr, n, env, invalid);
        assert(g < self.goals.items.len);
        try self.start_driver_goals(mode, g, goals_base, action);
    }

    fn drv(self: *ModelEnv, di: u32) *Driver {
        assert(di < self.drivers.items.len);
        assert(di == self.drivers.items.len - 1);
        return &self.drivers.items[di];
    }

    fn step_driver(self: *ModelEnv, f: Frame) Error!void {
        assert(f.vbase <= self.vstack.items.len);
        const d = self.drv(f.a).*;
        assert(f.op == .driver);
        if (d.pending != .none) return self.drv_pending(f.a, d);
        if (d.backtrack) return self.drv_backtrack(f.a);
        if (d.goals == invalid) return self.drv_solution(f.a);
        const g = self.goals.items[d.goals];
        self.drv(f.a).goals = g.next;
        switch (g.kind) {
            .expr => try self.drv_goal(f.a, g),
            .unchanged => try self.drv_unchanged(f.a, g),
            .not_unchanged => {
                self.drv_wait(f.a, .test_true);
                try self.push_unch(g.node, g.env, true);
            },
            .cdot_restore => {
                assert(g.node < self.state_mem.items.len);
                self.cur = g.node;
                self.bump_epoch();
            },
        }
    }

    fn drv_wait(self: *ModelEnv, di: u32, p: Pending) void {
        assert(p != .none);
        const d = self.drv(di);
        assert(d.pending == .none);
        d.pending = p;
    }

    fn drv_test(self: *ModelEnv, di: u32, g: Goal) Error!void {
        assert(di < self.drivers.items.len);
        assert(g.kind == .expr);
        self.drv_wait(di, .test_true);
        try self.push_eval(g.node, g.env, false);
    }

    fn drv_prepend(self: *ModelEnv, di: u32, kind: GoalKind, n: NodeId, env: u32) Error!void {
        assert(di < self.drivers.items.len);
        const d = self.drv(di);
        const rest = d.goals;
        const g = try self.cons_goal(kind, n, env, rest);
        self.drv(di).goals = g;
        assert(self.goals.items[g].next == rest);
    }

    fn drv_prepend_all(self: *ModelEnv, di: u32, nodes: []const NodeId, env: u32) Error!void {
        assert(di < self.drivers.items.len);
        var k = nodes.len;
        while (k > 0) {
            k -= 1;
            try self.drv_prepend(di, .expr, nodes[k], env);
        }
        assert(self.drv(di).goals != invalid or nodes.len == 0);
    }

    fn new_cp(self: *ModelEnv, di: u32, cp: Cp) Error!void {
        const d = self.drv(di);
        assert(cp.trail == self.trail_len(d.mode));
        assert(cp.n_assigned == d.n_assigned);
        var pushed = cp;
        if (d.mode == .init and self.can_rewind_eval()) {
            try self.push_eval_mark(@intCast(self.frames.items.len - 1));
            pushed.has_eval_mark = true;
        }
        errdefer if (pushed.has_eval_mark) self.pop_eval_mark();
        try self.cps.append(self.gpa, pushed);
    }

    fn pop_cp(self: *ModelEnv) void {
        assert(self.cps.items.len > 0);
        const cp = self.cps.pop().?;
        assert(!cp.has_eval_mark or self.eval_marks.items.len > 0);
        if (cp.has_eval_mark) self.pop_eval_mark();
    }

    fn maybe_rewind_cp_mark(self: *ModelEnv, cp: Cp) void {
        if (!cp.has_eval_mark) return;
        assert(self.eval_marks.items.len > 0);
        const m = self.eval_marks.items[self.eval_marks.items.len - 1];
        assert(self.pool.scratch_rewind_depth > 0);
        if (m.pool.entries < self.init_row_scr_floor) return;
        const scr_delta = self.pool.arenas[1].entries.items.len -| m.pool.entries;
        const cell_delta = self.cells.items.len -| m.cells;
        const scope_delta = self.scopes.items.len -| m.scopes;
        if (scr_delta >= 16384 or cell_delta >= 16384 or scope_delta >= 32) {
            if (m.pinned) return self.advance_pinned_mark();
            self.rewind_to_state(m.pool, m.cells, m.scopes, m.lazy);
        }
    }

    fn cp_here(self: *ModelEnv, di: u32, kind: CpKind) Cp {
        assert(di < self.drivers.items.len);
        const d = self.drv(di);
        const tlen = self.trail_len(d.mode);
        assert(d.trail_base <= tlen);
        return .{
            .kind = kind,
            .goals = d.goals,
            .goals_len = @intCast(self.goals.items.len),
            .trail = tlen,
            .n_assigned = d.n_assigned,
            .cur = self.cur,
            .aux_base = @intCast(self.aux.items.len),
        };
    }

    fn drv_goal(self: *ModelEnv, di: u32, g: Goal) Error!void {
        assert(di < self.drivers.items.len);
        assert(g.node != invalid);
        const d = self.drv(di).*;
        const all = d.mode != .enabled and d.n_assigned == self.var_count();
        if (all) return self.drv_test(di, g);
        switch (self.node(g.node)) {
            .op => |o| try self.drv_op(di, g, o.kind, self.node_ids(o.args)),
            .if_expr => |i| {
                self.drv_wait(di, .if_cond);
                self.drv_pend(di, g, i.then_br, i.else_br);
                try self.push_eval(i.cond, g.env, false);
            },
            .case_expr => |c| try self.drv_case(di, g, c.arms, 0),
            .let_in => |l| try self.drv_prepend(
                di,
                .expr,
                l.body,
                try self.bind_let(l.defs, l.insts, g.env),
            ),
            .quant => |q| {
                self.drv_wait(di, .bound_set);
                self.drv_pend(di, g, 0, @intCast(self.aux.items.len));
                self.drv(di).pg_c = @intFromBool(q.is_forall);
                try self.drv_next_bound(di, q.bounds, g.env, 0);
            },
            .ident, .apply => {
                if (try self.expand_goal(g.node, g.env)) |exp| return self.drv_prepend(
                    di,
                    .expr,
                    exp.node,
                    exp.env,
                );
                try self.drv_test(di, g);
            },
            .label => |lb| try self.drv_prepend(di, .expr, lb.body, g.env),
            .subexpr => {
                const sr = try self.resolve_subexpr(g.node, g.env);
                try self.drv_prepend(di, .expr, sr.node, sr.env);
            },
            .apply_expr => |ae| {
                if (self.node(ae.callee) == .subexpr) {
                    const sr = try self.resolve_subexpr_apply(g.node, g.env, &.{}, &.{}, g.env);
                    return self.drv_prepend(di, .expr, sr.node, sr.env);
                }
                try self.drv_test(di, g);
            },
            .fcn_apply => |fa| {
                self.drv_wait(di, .fcn_apply);
                self.drv_pend(di, g, 0, @intCast(self.aux.items.len));
                try self.push_eval(fa.fcn, g.env, d.mode != .init);
            },
            else => try self.drv_test(di, g),
        }
    }

    fn drv_pend(self: *ModelEnv, di: u32, g: Goal, a: u32, b: u32) void {
        assert(di < self.drivers.items.len);
        const d = self.drv(di);
        d.pg_node = g.node;
        d.pg_env = g.env;
        d.pg_a = a;
        d.pg_b = b;
        assert(d.pending != .none);
    }

    fn drv_op(
        self: *ModelEnv,
        di: u32,
        g: Goal,
        kind: ast.OpKind,
        args: []const NodeId,
    ) Error!void {
        assert(di < self.drivers.items.len);
        assert(g.node != invalid);
        const mode = self.drv(di).mode;
        switch (kind) {
            .and_op, .conj_list => return self.drv_prepend_all(di, args, g.env),
            .or_op, .disj_list => {
                if (args.len == 0) return self.drv_fail(di);
                if (args.len > 1) {
                    var cp = self.cp_here(di, .disj);
                    cp.node = g.node;
                    cp.env = g.env;
                    cp.idx = 1;
                    cp.count = @intCast(args.len);
                    try self.new_cp(di, cp);
                }
                return self.drv_prepend(di, .expr, args[0], g.env);
            },
            .imp => {
                self.drv_wait(di, .imp_ante);
                self.drv_pend(di, g, args[1], 0);
                return self.push_eval(args[0], g.env, false);
            },
            .eq, .in_set, .subseteq => if (kind != .subseteq or
                try self.find_shadowed_op(.subseteq, g.env) == null)
            {
                if (try self.target_var(di, args[0], g.env)) |v| {
                    const p: Pending = switch (kind) {
                        .eq => .assign,
                        .in_set => .in_assign,
                        else => .subset_assign,
                    };
                    self.drv_wait(di, p);
                    self.drv_pend(di, g, v, 0);
                    return self.push_eval(args[1], g.env, false);
                }
            },
            .unchanged => if (mode != .init) return self.drv_prepend(
                di,
                .unchanged,
                args[0],
                g.env,
            ),
            .box_act => if (mode != .init) {
                var cp = self.cp_here(di, .alt_goal);
                cp.node = args[1];
                cp.env = g.env;
                cp.alt_kind = .unchanged;
                try self.new_cp(di, cp);
                return self.drv_prepend(di, .expr, args[0], g.env);
            },
            .angle_act => if (mode != .init) {
                try self.drv_prepend(di, .not_unchanged, args[1], g.env);
                return self.drv_prepend(di, .expr, args[0], g.env);
            },
            .cdot => if (mode != .init) return self.drv_start_cdot(di, g, args),
            else => {},
        }
        try self.drv_test(di, g);
    }

    fn drv_fail(self: *ModelEnv, di: u32) Error!void {
        assert(di < self.drivers.items.len);
        const d = self.drv(di);
        assert(d.pending == .none);
        d.backtrack = true;
    }

    fn drv_case(self: *ModelEnv, di: u32, g: Goal, arms_r: RangeSlice, k: u32) Error!void {
        assert(di < self.drivers.items.len);
        const arms = AstStore.get_slice(ast.CaseArm, &self.store.case_arms, arms_r);
        if (k < arms.len) {
            self.drv_wait(di, .case_guard);
            self.drv_pend(di, g, k, 0);
            return self.push_eval(arms[k].guard, g.env, false);
        }
        const other = self.node(g.node).case_expr.other;
        if (other == invalid) return self.fail(
            "Attempted to evaluate a CASE expression in which none of the conditions were true.",
            .{},
        );
        assert(other != invalid);
        try self.drv_prepend(di, .expr, other, g.env);
    }

    fn drv_next_bound(self: *ModelEnv, di: u32, bounds: RangeSlice, env: u32, k: u32) Error!void {
        assert(k < bounds.len);
        assert(self.drv(di).pending == .bound_set);
        const b = self.bound_at(bounds.start + k);
        if (b.set_node == invalid) return self.fail(
            "TLC cannot handle unbounded quantification.",
            .{},
        );
        try self.push_eval(b.set_node, env, false);
    }

    /// A use of a definition, LET definition, operator argument or substitution, expanded to its
    /// body (TLC enumerates inside definitions), or null for builtins and plain values.
    pub fn expand_goal(self: *ModelEnv, n: NodeId, env: u32) Error!?Expansion {
        assert(n != invalid);
        const name, const alias, const args_r = switch (self.node(n)) {
            .ident => |i| .{ i.name, i.module_alias, RangeSlice{} },
            .apply => |a| .{ a.op_name, a.module_alias, a.args },
            else => return null,
        };
        const all = self.node_ids(args_r);
        const res = try self.resolve_ref(name, alias, env, all);
        assert(res.skip <= all.len);
        const args = all[res.skip..];
        switch (res.kind) {
            .sym => return self.expand_def(n, env),
            .expr => if (args.len == 0) {
                return .{ .node = res.node, .env = res.env, .name = name, .def = invalid };
            },
            .lambda => return self.expand_lambda(res.node, res.env, args, env, name),
            .local => return self.expand_local(res.cell, args, env, name),
            else => {},
        }
        return null;
    }

    fn expand_local(
        self: *ModelEnv,
        cell: u32,
        args: []const NodeId,
        env: u32,
        name: StrId,
    ) Error!?Expansion {
        assert(cell < self.cells.items.len);
        assert(env < self.cells.items.len);
        const c = self.cells.items[cell];
        switch (c.kind) {
            .thunk => if (args.len == 0) {
                return .{ .node = c.a, .env = c.b, .name = name, .def = invalid };
            },
            .let_val => if (args.len == 0) {
                return .{ .node = self.def_of(c.a).body, .env = c.b, .name = name, .def = invalid };
            },
            .op_let, .op_def => if (self.def_params(c.a).len == args.len) {
                const e2 = try self.bind_args(c.a, c.b, args, env);
                return .{ .node = self.def_of(c.a).body, .env = e2, .name = name, .def = c.a };
            },
            .op_lambda => return self.expand_lambda(c.a, c.b, args, env, name),
            .op_subexpr => {
                const sr = try self.resolve_subexpr_apply(c.a, c.b, args, &.{}, env);
                return .{ .node = sr.node, .env = sr.env, .name = name, .def = invalid };
            },
            else => {},
        }
        return null;
    }

    fn expand_lambda(
        self: *ModelEnv,
        lam: NodeId,
        lenv: u32,
        args: []const NodeId,
        env: u32,
        name: StrId,
    ) Error!?Expansion {
        assert(lenv < self.cells.items.len);
        assert(env < self.cells.items.len);
        const l = self.node(lam).lambda;
        const params = AstStore.get_slice(ast.Param, &self.store.params, l.params);
        if (params.len != args.len) return null;
        var e = lenv;
        for (params, args) |prm, a| e = try self.bind_arg(e, prm, a, env);
        return .{ .node = l.body, .env = e, .name = name, .def = invalid };
    }

    fn drv_pending(self: *ModelEnv, di: u32, d: Driver) Error!void {
        assert(di < self.drivers.items.len);
        assert(self.cells.items.len >= self.cells_frozen);
        const v = self.take();
        self.drv(di).pending = .none;
        switch (d.pending) {
            .test_true => if (!try self.want_bool(v, "action conjunct")) return self.drv_fail(di),
            .assign => try self.drv_assign(di, d.pg_a, v),
            .in_assign => try self.drv_choose_elem(di, d.pg_a, v),
            .subset_assign => {
                if (!self.pool.is_set(v)) return self.pool.fail_value(
                    "Attempted to compute SUBSET of the non-set value ",
                    v,
                    "",
                );
                try self.drv_choose_elem(di, d.pg_a, try self.pool.mk_subset(v));
            },
            .if_cond => {
                const b = try self.want_bool(v, "IF condition");
                try self.drv_prepend(di, .expr, if (b) d.pg_a else d.pg_b, d.pg_env);
            },
            .imp_ante => if (try self.want_bool(v, "=>")) try self.drv_prepend(
                di,
                .expr,
                d.pg_a,
                d.pg_env,
            ),
            .case_guard => {
                const ce = self.node(d.pg_node).case_expr;
                const arms = AstStore.get_slice(ast.CaseArm, &self.store.case_arms, ce.arms);
                if (try self.want_bool(v, "CASE guard")) return self.drv_prepend(
                    di,
                    .expr,
                    arms[d.pg_a].body,
                    d.pg_env,
                );
                try self.drv_case(
                    di,
                    .{ .kind = .expr, .node = d.pg_node, .env = d.pg_env, .next = invalid },
                    ce.arms,
                    d.pg_a + 1,
                );
            },
            .bound_set => try self.drv_bound_done(di, d, v),
            .unch_enabled => {
                if (self.lookup_enabled(di, d.pg_a)) |now| {
                    if (!try self.pool.value_eq(now, v)) return self.drv_fail(di);
                } else try self.drv_assign(di, d.pg_a, v);
            },
            .fcn_apply => try self.drv_fcn_apply_done(di, d, v),
            .fcn_body => try self.drv_prepend(di, .expr, d.pg_node, v),
            .cdot_lhs => try self.drv_cdot_start_rhs(di, d),
            .none => unreachable,
        }
    }

    fn drv_start_cdot(self: *ModelEnv, di: u32, g: Goal, args: []const NodeId) Error!void {
        assert(di < self.drivers.items.len);
        assert(args.len == 2);
        const buf_idx = try self.alloc_cdot_buf();
        self.drv_wait(di, .cdot_lhs);
        self.drv_pend(di, g, buf_idx, args[1]);
        try self.start_cdot_lhs(args[0], g.env, buf_idx);
    }

    fn drv_cdot_start_rhs(self: *ModelEnv, di: u32, d: Driver) Error!void {
        assert(di < self.drivers.items.len);
        const buf_idx = d.pg_a;
        const rhs = d.pg_b;
        assert(buf_idx < self.cdot_bufs.items.len and rhs != invalid);
        const n = self.var_count();
        const step_w = @max(n, 1);
        const count: u32 = @intCast(self.cdot_bufs.items[buf_idx].items.len / step_w);
        if (d.mode == .next) self.cdot_extra_generated += count;
        if (count == 0) {
            self.truncate_cdot_bufs(buf_idx);
            return self.drv_fail(di);
        }
        const saved_cur = self.cur;
        const u_slot: u32 = @intCast(self.state_mem.items.len);
        var cp = self.cp_here(di, .cdot_rhs);
        cp.node = rhs;
        cp.env = d.pg_env;
        cp.idx = 1;
        cp.count = count;
        cp.state_mem_len = u_slot;
        cp.cdot_buf = buf_idx;
        try self.new_cp(di, cp);
        try self.state_mem.resize(self.gpa, u_slot + n);
        if (n > 0) {
            @memcpy(
                self.state_mem.items[u_slot .. u_slot + n],
                self.cdot_bufs.items[buf_idx].items[0..n],
            );
        }
        self.cur = u_slot;
        self.bump_epoch();
        try self.drv_prepend(di, .cdot_restore, saved_cur, 0);
        try self.drv_prepend(di, .expr, rhs, d.pg_env);
    }

    /// Evaluates `f[arg]` in action/init/enabled position: if `f` is a lazy function without a
    /// matching EXCEPT override, binds its parameters and continues driving its body (matching
    /// TLC's `getNextStatesApplSwitch` / `enabledAppl` / `getInitStatesAppl`).
    fn drv_fcn_apply_done(self: *ModelEnv, di: u32, d: Driver, v: ValueId) Error!void {
        assert(di < self.drivers.items.len);
        assert(d.pending == .fcn_apply);
        const fa = self.node(d.pg_node).fcn_apply;
        const args = self.node_ids(fa.args);
        assert(args.len > 0);
        try self.aux.append(self.gpa, v);
        if (d.pg_a < args.len) {
            const dd = self.drv(di);
            dd.pending = .fcn_apply;
            dd.pg_a = d.pg_a + 1;
            return self.push_eval(args[d.pg_a], d.pg_env, false);
        }
        const vals = self.aux.items[d.pg_b..];
        assert(vals.len == args.len + 1);
        const fv = vals[0];
        const arg = if (args.len == 1) vals[1] else try self.pool.mk_tuple(
            try self.copy_vals(vals[1..]),
        );
        self.aux.shrinkRetainingCapacity(d.pg_b);
        if (self.pool.tag(fv) == .lazy_fcn) {
            const parts = self.lazy_parts(fv);
            const body_lvl = try self.node_level_in_env(parts.body, parts.lfn.env);
            if (body_lvl < 2) {
                self.drv_wait(di, .test_true);
                return self.push_apply_lazy(fv, arg, false);
            }
            if (try self.lazy_override_lookup(fv, arg)) |ov| {
                if (!try self.want_bool(ov, "action conjunct")) return self.drv_fail(di);
                return;
            }
            self.drv_wait(di, .fcn_body);
            self.drv_pend(
                di,
                .{ .kind = .expr, .node = parts.body, .env = d.pg_env, .next = invalid },
                0,
                0,
            );
            try self.push_op(.apply_lazy, false, fv, arg);
            self.top().d = 1;
            return;
        }
        if (!self.pool.is_fcn_like(fv)) {
            if (self.pool.is_set(fv) or self.pool.tag(fv) == .int_v) return self.pool.fail_value(
                "A non-function (",
                fv,
                ") was applied as a function.",
            );
        }
        const res = try self.pool.fcn_apply(fv, arg);
        if (!try self.want_bool(res, "action conjunct")) return self.drv_fail(di);
    }

    fn drv_assign(self: *ModelEnv, di: u32, var_idx: u32, v: ValueId) Error!void {
        const d = self.drv(di);
        if (d.mode == .enabled) {
            assert(var_idx != invalid);
            assert(self.lookup_enabled(di, var_idx) == null);
            try self.enabled_binds.append(self.gpa, .{ .name = var_idx, .val = v });
            d.n_assigned += 1;
            return;
        }
        assert(var_idx < self.var_count());
        assert(self.state_mem.items[d.target + var_idx] == none);
        self.state_mem.items[d.target + var_idx] = v;
        d.n_assigned += 1;
        try self.trail.append(self.gpa, var_idx);
    }

    /// x' \in S: one choice point over the elements of S.
    fn drv_choose_elem(self: *ModelEnv, di: u32, var_idx: u32, s: ValueId) Error!void {
        assert(di < self.drivers.items.len);
        assert(s != none);
        if (!self.pool.is_set(s)) return self.pool.fail_value(
            "Attempted to enumerate the non-set value ",
            s,
            "",
        );
        const c = try self.pool.elems(s);
        const n = self.pool.elem_count(c);
        if (n == 0) return self.drv_fail(di);
        if (n > 1) {
            var cp = self.cp_here(di, .elems);
            cp.set = c;
            cp.idx = 1;
            cp.count = n;
            cp.var_idx = var_idx;
            try self.new_cp(di, cp);
        }
        try self.drv_assign(di, var_idx, self.pool.elem_at(c, 0));
    }

    fn drv_bound_done(self: *ModelEnv, di: u32, d: Driver, s: ValueId) Error!void {
        const q = self.node(d.pg_node).quant;
        const bidx = d.pg_a;
        assert(bidx < q.bounds.len);
        assert(d.pending == .bound_set);
        try self.add_binders(q.bounds.start + bidx, s);
        if (bidx + 1 < q.bounds.len) {
            const dd = self.drv(di);
            dd.pending = .bound_set;
            dd.pg_a = bidx + 1;
            return self.drv_next_bound(di, q.bounds, d.pg_env, bidx + 1);
        }
        const base = d.pg_b;
        const count: u32 = (@as(u32, @intCast(self.aux.items.len)) - base) / binder_width;
        if (d.pg_c == 1) return self.drv_forall(di, base, count, q.body, d.pg_env);
        if (!self.binders_start(base, count)) {
            self.aux.shrinkRetainingCapacity(base);
            return self.drv_fail(di);
        }
        var cp = self.cp_here(di, .exists);
        cp.node = q.body;
        cp.env = d.pg_env;
        cp.aux_base = base;
        cp.binders = count;
        try self.new_cp(di, cp);
        try self.drv_prepend(di, .expr, q.body, try self.binders_env(base, count, d.pg_env));
    }

    /// \A in an action: a conjunction over all bindings, in TLC's order.
    fn drv_forall(
        self: *ModelEnv,
        di: u32,
        base: u32,
        count: u32,
        body: NodeId,
        env: u32,
    ) Error!void {
        assert(di < self.drivers.items.len);
        var envs: std.ArrayList(u32) = .empty;
        defer envs.deinit(self.gpa);
        if (self.binders_start(base, count)) {
            var guard: u64 = 0;
            while (true) : (guard += 1) {
                assert(guard < 1 << 40);
                try envs.append(self.gpa, try self.binders_env(base, count, env));
                if (!self.binders_next(base, count, true)) break;
            }
        }
        self.aux.shrinkRetainingCapacity(base);
        var k = envs.items.len;
        while (k > 0) {
            k -= 1;
            try self.drv_prepend(di, .expr, body, envs.items[k]);
        }
    }

    /// UNCHANGED e: a variable is assigned its current value (or compared with it), a tuple is
    /// split, a definition expanded; anything else is compared as a value.
    fn drv_unchanged(self: *ModelEnv, di: u32, g: Goal) Error!void {
        assert(di < self.drivers.items.len);
        assert(g.node != invalid);
        const e = self.node(g.node);
        if (e == .op and e.op.kind == .tuple) {
            const items = self.node_ids(e.op.args);
            var k = items.len;
            while (k > 0) {
                k -= 1;
                try self.drv_prepend(di, .unchanged, items[k], g.env);
            }
            return;
        }
        if (self.drv(di).mode == .enabled) {
            if (try self.as_var_name(g.node, g.env, di)) |name| {
                self.drv_wait(di, .unch_enabled);
                self.drv_pend(di, g, name, 0);
                return self.push_eval(g.node, g.env, false);
            }
        } else if (try self.as_var(g.node, g.env)) |idx| {
            const d = self.drv(di).*;
            const old = self.state_mem.items[self.cur + idx];
            if (old == none) return self.undefined_ident(self.vars.items[idx]);
            self.reads_cur += 1;
            const now = self.state_mem.items[d.target + idx];
            if (now == none) return self.drv_assign(di, idx, old);
            if (!try self.pool.value_eq(now, old)) return self.drv_fail(di);
            return;
        }
        if (try self.expand_goal(g.node, g.env)) |exp| return self.drv_prepend(
            di,
            .unchanged,
            exp.node,
            exp.env,
        );
        self.drv_wait(di, .test_true);
        try self.push_unch(g.node, g.env, false);
    }

    /// The variable `lhs` assigns: `x'` in an action, `x` in an initial predicate (also through
    /// definitions, LET and operator arguments). Returns a root variable index for `.init`/`.next`,
    /// or a variable `StrId` for `.enabled`; null when not an unassigned variable.
    fn target_var(self: *ModelEnv, di: u32, lhs: NodeId, env: u32) Error!?u32 {
        assert(di < self.drivers.items.len);
        const d = self.drv(di).*;
        if (d.mode == .enabled) {
            if (self.prime_depth != 0) return null;
            const name = (try self.primed_var_name(lhs, env, di)) orelse return null;
            if (self.lookup_enabled(di, name) != null) return null;
            return name;
        }
        var idx: ?u32 = null;
        if (d.mode == .init) {
            idx = try self.as_var(lhs, env);
        } else if (self.prime_depth == 0) {
            if (try self.primed_var_name(lhs, env, invalid)) |name| {
                idx = self.var_index.get(name);
            }
        }
        const i = idx orelse return null;
        assert(i < self.var_count());
        if (self.state_mem.items[d.target + i] != none) return null;
        return i;
    }

    fn primed_var_name(self: *ModelEnv, lhs: NodeId, env0: u32, cutoff_di: u32) Error!?StrId {
        assert(lhs != invalid);
        assert(env0 < self.cells.items.len);
        var n = lhs;
        var env = env0;
        var hops: u32 = 0;
        while (hops < hops_max) : (hops += 1) {
            switch (self.node(n)) {
                .op => |o| {
                    if (o.kind != .prime) return null;
                    return self.as_var_name(self.node_ids(o.args)[0], env, cutoff_di);
                },
                .let_in => |l| {
                    env = try self.bind_let(l.defs, l.insts, env);
                    n = l.body;
                },
                .label => |lb| n = lb.body,
                .subexpr => {
                    const sr = try self.resolve_subexpr(n, env);
                    n = sr.node;
                    env = sr.env;
                },
                .ident, .apply => {
                    const exp = try self.expand_goal(n, env) orelse return null;
                    n = exp.node;
                    env = exp.env;
                },
                else => return null,
            }
        }
        assert(hops == hops_max);
        return null;
    }

    fn as_var(self: *ModelEnv, n0: NodeId, env0: u32) Error!?u32 {
        assert(n0 != invalid);
        assert(env0 < self.cells.items.len);
        const name = (try self.as_var_name(n0, env0, invalid)) orelse return null;
        return self.var_index.get(name);
    }

    /// The variable name `n` denotes, looking through definitions, LET, operator arguments and
    /// instance substitutions (stopping at `cutoff_di`'s barrier when inside `ENABLED`); null for
    /// anything else.
    fn as_var_name(self: *ModelEnv, n0: NodeId, env0: u32, cutoff_di: u32) Error!?StrId {
        assert(n0 != invalid);
        assert(env0 < self.cells.items.len);
        var n = n0;
        var env = env0;
        var hops: u32 = 0;
        while (hops < hops_max) : (hops += 1) {
            const e = self.node(n);
            if (e == .let_in) {
                env = try self.bind_let(e.let_in.defs, e.let_in.insts, env);
                n = e.let_in.body;
                continue;
            }
            if (e == .label) {
                n = e.label.body;
                continue;
            }
            if (e == .subexpr) {
                const sr = try self.resolve_subexpr(n, env);
                n = sr.node;
                env = sr.env;
                continue;
            }
            const name, const alias, const args_r = switch (e) {
                .ident => |i| .{ i.name, i.module_alias, RangeSlice{} },
                .apply => |a| .{ a.op_name, a.module_alias, a.args },
                else => return null,
            };
            const args = self.node_ids(args_r);
            const res = try self.resolve_ref_cutoff(name, alias, env, args, cutoff_di);
            if (res.kind == .sym and res.sym.kind == .variable) {
                if (res.skip != args.len) return null;
                return res.name;
            }
            if (res.kind == .expr and res.skip == args.len) {
                n = res.node;
                env = res.env;
                continue;
            }
            const exp = try self.expand_goal(n, env) orelse return null;
            n = exp.node;
            env = exp.env;
        }
        assert(hops == hops_max);
        return null;
    }

    fn drv_solution(self: *ModelEnv, di: u32) Error!void {
        assert(di < self.drivers.items.len);
        const d = self.drv(di).*;
        if (d.mode == .enabled) {
            self.drv_cleanup(di);
            return self.finish(self.pool.mk_bool(true));
        }
        if (d.n_assigned != self.var_count()) return self.incomplete(d);
        if (d.mode == .cdot_lhs) {
            assert(d.cdot_out < self.cdot_bufs.items.len);
            const n = self.var_count();
            if (n > 0) {
                try self.cdot_bufs.items[d.cdot_out].appendSlice(
                    self.gpa,
                    self.state_mem.items[d.target .. d.target + n],
                );
            } else {
                try self.cdot_bufs.items[d.cdot_out].append(self.gpa, none);
            }
            self.drv(di).backtrack = true;
            return;
        }
        assert(d.mode == .init or d.mode == .next);
        self.drv(di).backtrack = true;
        self.yielded = true;
    }

    fn incomplete(self: *ModelEnv, d: Driver) Error {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(self.scopes.items.len >= self.scopes_frozen);
        var missing: std.ArrayList([]const u8) = .empty;
        defer missing.deinit(self.gpa);
        for (self.vars.items, 0..) |v, k| {
            if (self.state_mem.items[d.target + k] == none) try missing.append(
                self.gpa,
                self.name_text(v),
            );
        }
        std.mem.sort([]const u8, missing.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);
        const p = &self.pool;
        p.msg_reset();
        const many = missing.items.len > 1;
        if (d.mode == .init) {
            try p.msg_print(
                "current state is not a legal state\nWhile working on the initial sta" ++
                    "te:\nThe variable{s} ",
                .{if (many) "s" else ""},
            );
        } else if (self.actions.items.len == 1 or d.action == invalid) {
            try p.msg_text(
                "Successor state is not completely specified by the next-state action. ",
            );
        } else {
            const a = self.actions.items[d.action];
            try p.msg_print(
                "Successor state is not completely specified by action {s} of the nex" ++
                    "t-state relation. ",
                .{self.name_text(a.name)},
            );
        }
        if (d.mode != .init) try p.msg_print(
            "The following variable{s} not defined: ",
            .{if (many) "s are" else " is"},
        );
        for (missing.items, 0..) |m, k| {
            if (k > 0) try p.msg_text(", ");
            try p.msg_text(m);
        }
        if (d.mode != .init) {
            try p.msg_text(".");
        } else {
            try p.msg_text(if (many) " are" else " is");
            try p.msg_text(" not assigned a value by the initial predicate.");
        }
        return error.EvalFailed;
    }

    fn undo_trail(self: *ModelEnv, d: *Driver, to: u32) void {
        assert(self.cells.items.len >= self.cells_frozen);
        if (d.mode == .enabled) {
            assert(to <= self.enabled_binds.items.len);
            const dropped: u32 = @intCast(self.enabled_binds.items.len - to);
            assert(dropped <= d.n_assigned);
            self.enabled_binds.shrinkRetainingCapacity(to);
            d.n_assigned -= dropped;
            return;
        }
        assert(to <= self.trail.items.len);
        while (self.trail.items.len > to) {
            const v = self.trail.pop().?;
            self.state_mem.items[d.target + v] = none;
            d.n_assigned -= 1;
        }
    }

    fn drv_backtrack(self: *ModelEnv, di: u32) Error!void {
        assert(di < self.drivers.items.len);
        const max_steps = self.cps.items.len + 1;
        var guard: u32 = 0;
        while (true) : (guard += 1) {
            assert(guard <= max_steps);
            const d = self.drv(di);
            d.backtrack = false;
            if (self.cps.items.len == d.cp_base) return self.drv_done(di);
            const ci = self.cps.items.len - 1;
            const cp = self.cps.items[ci];
            self.undo_trail(d, cp.trail);
            if (self.cur != cp.cur) {
                self.cur = cp.cur;
                self.bump_epoch();
            }
            assert(d.n_assigned == cp.n_assigned);
            assert(cp.goals_len <= self.goals.items.len);
            value.truncate_list(&self.goals, cp.goals_len);
            d.goals = cp.goals;
            self.maybe_rewind_cp_mark(cp);
            if (try self.drv_resume_cp(di, ci, cp)) return;
        }
    }

    /// Takes the next alternative of choice point `ci`; false when it had none left.
    fn drv_resume_cp(self: *ModelEnv, di: u32, ci: usize, cp: Cp) Error!bool {
        assert(di < self.drivers.items.len);
        assert(cp.goals == invalid or cp.goals < self.goals.items.len);
        const last = cp.idx + 1 >= cp.count;
        switch (cp.kind) {
            .disj => {
                const alt = self.node_ids(self.node(cp.node).op.args)[cp.idx];
                if (last) self.pop_cp() else self.cps.items[ci].idx += 1;
                value.truncate_list(&self.aux, cp.aux_base);
                try self.drv_prepend(di, .expr, alt, cp.env);
            },
            .elems => {
                const x = self.pool.elem_at(cp.set, cp.idx);
                if (last) self.pop_cp() else self.cps.items[ci].idx += 1;
                value.truncate_list(&self.aux, cp.aux_base);
                try self.drv_assign(di, cp.var_idx, x);
            },
            .exists => {
                value.truncate_list(&self.aux, cp.aux_base + cp.binders * binder_width);
                if (!self.binders_next(cp.aux_base, cp.binders, true)) {
                    self.pop_cp();
                    value.truncate_list(&self.aux, cp.aux_base);
                    return false;
                }
                try self.drv_prepend(
                    di,
                    .expr,
                    cp.node,
                    try self.binders_env(cp.aux_base, cp.binders, cp.env),
                );
            },
            .alt_goal => {
                self.pop_cp();
                value.truncate_list(&self.aux, cp.aux_base);
                try self.drv_prepend(di, cp.alt_kind, cp.node, cp.env);
            },
            .cdot_rhs => {
                value.truncate_list(&self.aux, cp.aux_base);
                if (cp.idx >= cp.count) {
                    self.pop_cp();
                    assert(cp.state_mem_len <= self.state_mem.items.len);
                    value.truncate_list(&self.state_mem, cp.state_mem_len);
                    self.truncate_cdot_bufs(cp.cdot_buf);
                    return false;
                }
                const n = self.var_count();
                const u_slot = cp.state_mem_len;
                assert(u_slot + n <= self.state_mem.items.len);
                if (n > 0) {
                    const off = @as(usize, cp.idx) * n;
                    const src = self.cdot_bufs.items[cp.cdot_buf].items[off..][0..n];
                    @memcpy(self.state_mem.items[u_slot .. u_slot + n], src);
                }
                self.cps.items[ci].idx += 1;
                self.cur = u_slot;
                self.bump_epoch();
                try self.drv_prepend(di, .cdot_restore, cp.cur, 0);
                try self.drv_prepend(di, .expr, cp.node, cp.env);
            },
        }
        return true;
    }

    fn drv_done(self: *ModelEnv, di: u32) Error!void {
        self.drv_cleanup(di);
        assert(self.drivers.items.len == di);
        assert(self.top().op == .driver);
        try self.finish(self.pool.mk_bool(false));
    }

    fn drv_cleanup(self: *ModelEnv, di: u32) void {
        assert(di < self.drivers.items.len);
        const d = self.drv(di);
        self.undo_trail(d, d.trail_base);
        while (self.cps.items.len > d.cp_base) self.pop_cp();
        assert(d.goals_base <= self.goals.items.len);
        value.truncate_list(&self.goals, d.goals_base);
        assert(d.state_mem_base <= self.state_mem.items.len);
        value.truncate_list(&self.state_mem, d.state_mem_base);
        self.truncate_cdot_bufs(d.cdot_buf_base);
        const dd = d.*;
        if (dd.mode == .enabled or dd.mode == .cdot_lhs) {
            self.cur = dd.saved_cur;
            self.nxt = dd.saved_nxt;
            self.init_mode = dd.saved_init;
            self.prime_depth = dd.saved_prime;
            self.bump_epoch();
        }
        _ = self.drivers.pop();
        assert(self.drivers.items.len == di);
    }

    // ================================================================ public entry points

    fn load_state(self: *ModelEnv, offset: u32, vals: ?[]const ValueId) void {
        const n = self.var_count();
        assert(offset + n <= self.state_mem.items.len);
        const dst = self.state_mem.items[offset .. offset + n];
        if (vals) |v| {
            assert(v.len == n);
            @memcpy(dst, v);
        } else @memset(dst, none);
    }

    fn begin_eval(self: *ModelEnv, cur: ?[]const ValueId, nxt: ?[]const ValueId) void {
        assert(self.frames.items.len == 0);
        assert(self.drivers.items.len == 0);
        self.load_state(0, cur);
        self.cur = 0;
        self.has_cur_state = cur != null;
        self.init_row_scr_floor = 0;
        if (nxt) |n| {
            self.load_state(self.var_count(), n);
            self.nxt = self.var_count();
        } else self.nxt = invalid;
        self.init_mode = false;
        self.prime_depth = 0;
        self.ctx.assert_failed = false;
        self.err_node = invalid;
        self.epoch +%= 1;
        if (self.epoch == 0) self.epoch = 1;
    }

    /// Appends every initial state (in TLC's enumeration order, duplicates included) to `rows`,
    /// `var_count()` values per state.
    pub fn eval_init(self: *ModelEnv, rows: *std.ArrayList(ValueId)) Error!void {
        assert(self.frozen);
        assert(self.frames.items.len == 0);
        if (self.init_preds.items.len == 0) return;
        self.begin_eval(null, null);
        self.init_mode = true;
        errdefer self.abort();
        const goals_base: u32 = @intCast(self.goals.items.len);
        var goals: u32 = invalid;
        var k = self.init_preds.items.len;
        while (k > 0) {
            k -= 1;
            const p = self.init_preds.items[k];
            goals = try self.cons_goal(.expr, p.node, p.env, goals);
        }
        try self.start_driver_goals(.init, goals, goals_base, invalid);
        try self.collect_solutions(0, rows, null, invalid);
        self.init_mode = false;
        assert(self.frames.items.len == 0);
    }

    /// Appends every successor of `state` to `rows` and its action index to `acts`, in action
    /// order and TLC's enumeration order within an action.
    pub fn eval_next(
        self: *ModelEnv,
        state: []const ValueId,
        rows: *std.ArrayList(ValueId),
        acts: *std.ArrayList(u32),
    ) Error!void {
        assert(state.len == self.var_count());
        errdefer self.abort();
        for (self.actions.items, 0..) |_, ai| {
            try self.eval_next_one(@intCast(ai), state, rows, acts);
        }
        assert(self.frames.items.len == 0);
    }

    /// Evaluates one action `ai` on `state`, appending emitted rows and `ai` in TLC order.
    pub fn eval_next_one(
        self: *ModelEnv,
        ai: u32,
        state: []const ValueId,
        rows: *std.ArrayList(ValueId),
        acts: *std.ArrayList(u32),
    ) Error!void {
        assert(ai < self.actions.items.len);
        assert(state.len == self.var_count());
        errdefer self.abort();
        const a = self.actions.items[ai];
        self.begin_eval(state, null);
        self.nxt = self.var_count();
        self.load_state(self.nxt, null);
        try self.start_driver(.next, a.node, a.env, ai);
        try self.collect_solutions(self.nxt, rows, acts, ai);
        assert(self.frames.items.len == 0);
    }

    fn collect_solutions(
        self: *ModelEnv,
        target: u32,
        rows: *std.ArrayList(ValueId),
        acts: ?*std.ArrayList(u32),
        ai: u32,
    ) Error!void {
        const n = self.var_count();
        var guard: u64 = 0;
        while (true) : (guard += 1) {
            assert(guard < std.math.maxInt(u64));
            const r = try self.run(0);
            if (r == .done) break;
            const emitted = self.state_mem.items[target .. target + n];
            try rows.appendSlice(self.gpa, emitted);
            if (self.init_mode) {
                for (emitted) |v| {
                    if (value.ValuePool.is_scratch(v)) {
                        const end = self.pool.local_slot(v) + 1;
                        if (end > self.init_row_scr_floor) self.init_row_scr_floor = end;
                    }
                }
            }
            if (acts) |list| try list.append(self.gpa, ai);
        }
        _ = self.vstack.pop();
        assert(self.vstack.items.len == 0);
    }

    /// A state (or action) predicate on `cur` (and `nxt`).
    pub fn eval_pred(
        self: *ModelEnv,
        p: Pred,
        cur: ?[]const ValueId,
        nxt: ?[]const ValueId,
    ) Error!bool {
        assert(p.node != invalid);
        assert(self.cells.items.len >= self.cells_frozen);
        const v = try self.eval_value(p, cur, nxt);
        return self.want_bool(v, self.name_text(p.name));
    }

    pub fn eval_value(
        self: *ModelEnv,
        p: Pred,
        cur: ?[]const ValueId,
        nxt: ?[]const ValueId,
    ) Error!ValueId {
        self.begin_eval(cur, nxt);
        errdefer self.abort();
        const v = try self.eval(p.node, p.env);
        assert(self.frames.items.len == 0);
        assert(v != none);
        return v;
    }

    pub fn eval_const_bounded(
        self: *ModelEnv,
        n: NodeId,
        env: u32,
        lazy: bool,
        budget: u64,
    ) Error!ValueId {
        assert(n != invalid);
        assert(budget > 0);
        const prev_budget = self.step_budget;
        self.step_budget = budget;
        defer self.step_budget = prev_budget;
        self.begin_eval(null, null);
        errdefer self.abort();
        const depth = self.frames.items.len;
        const vlen = self.vstack.items.len;
        try self.push_eval(n, env, lazy);
        const r = try self.run(depth);
        assert(r == .done);
        assert(self.vstack.items.len == vlen + 1);
        return self.vstack.pop().?;
    }

    /// Evaluates the ASSUME declarations of the root module and the modules it extends (those of
    /// an extended module first, as SANY orders them). AXIOMs are not checked. `index` counts
    /// the checked assumptions in that order.
    pub fn check_assumptions(self: *ModelEnv) Error!?AssumeFailure {
        assert(self.cells.items.len >= self.cells_frozen);
        assert(self.frames.items.len == 0);
        if (self.assumptions_checked) return null;
        var order: std.ArrayList(ModuleId) = .empty;
        defer order.deinit(self.gpa);
        try self.assume_modules(&order);
        var index: u32 = 0;
        for (order.items) |m| {
            const env = self.scopes.items[try self.home_scope(m, self.root_scope)].root;
            const assumes = self.store.modules.items[m].assumes;
            for (AstStore.get_slice(ast.AssumeDecl, &self.store.assumes, assumes)) |a| {
                if (a.is_axiom) continue;
                if (try self.check_assumption(a, env, index)) |fa| return fa;
                if (self.frozen) self.reset_scratch();
                index += 1;
            }
        }
        self.assumptions_checked = true;
        assert(self.frames.items.len == 0);
        return null;
    }

    fn check_assumption(
        self: *ModelEnv,
        a: ast.AssumeDecl,
        env: u32,
        index: u32,
    ) Error!?AssumeFailure {
        assert(a.body != invalid);
        assert(!a.is_axiom);
        const fa: AssumeFailure = .{ .index = index, .node = a.body, .errored = true };
        if (try self.assumption_holds_vm(a, env)) return null;
        const pred: Pred = .{ .name = a.name, .node = a.body, .env = env };
        const v = self.eval_value(pred, null, null) catch |err| switch (err) {
            error.EvalFailed => return fa,
            else => |x| return x,
        };
        if (self.pool.tag(v) != .bool_v) {
            const e = self.fail("The assumption at index {d} was not a boolean.", .{index});
            if (e == error.OutOfMemory) return error.OutOfMemory;
            return fa;
        }
        if (self.pool.bool_of(v)) return null;
        return .{ .index = index, .node = a.body, .errored = false };
    }

    /// True when the bytecode VM evaluates the ASSUME to TRUE. Only TRUE is final: FALSE, a
    /// non-boolean, an evaluation error or a construct the VM declines all go to the
    /// interpreter, which owns TLC's failure reporting. `eval_const_node` only runs closed,
    /// parallel-safe constant expressions (no Print, TLCSet, RandomElement, ...), so the
    /// interpreter never repeats a side effect.
    ///
    /// The VM does not reclaim scratch inside a loop the way the interpreter's rewind marks do,
    /// so the attempt may allocate at most `assume_vm_scratch_max` values (the pool then fails
    /// it like a full arena): a longer constant loop is left to the interpreter, and the
    /// attempt's scratch is dropped before the interpreter starts.
    fn assumption_holds_vm(self: *ModelEnv, a: ast.AssumeDecl, env: u32) Error!bool {
        assert(a.body != invalid);
        assert(env < self.cells.items.len);
        if (!self.assume_vm or !self.frozen or self.is_worker) return false;
        if (self.step_budget != null or self.frames.items.len != 0) return false;
        const p = &self.pool;
        const before = p.scratch_count();
        const saved_max = p.scratch_entries_max;
        p.scratch_entries_max = @min(saved_max, before +| assume_vm_scratch_max);
        const res = general_ir.eval_const_node(self, a.body, env);
        p.scratch_entries_max = saved_max;
        const v = try res;
        const holds = if (v) |x| p.tag(x) == .bool_v and p.bool_of(x) else false;
        if (!holds and p.scratch_count() > before) self.reset_scratch();
        return holds;
    }

    /// The root module and the user modules it extends, each after the modules it extends
    /// (depth first, in EXTENDS order; an explicit stack of (module, next extend) pairs).
    fn assume_modules(self: *ModelEnv, out: *std.ArrayList(ModuleId)) Error!void {
        assert(out.items.len == 0);
        assert(self.root_module < self.store.modules.items.len);
        var stack: std.ArrayList([2]u32) = .empty;
        defer stack.deinit(self.gpa);
        try stack.append(self.gpa, .{ self.root_module, 0 });
        var visits: u32 = 0;
        while (stack.items.len > 0) : (visits += 1) {
            assert(visits < 1 << 24);
            const top_item = &stack.items[stack.items.len - 1];
            const exts = self.str_ids(self.store.modules.items[top_item[0]].extends);
            if (top_item[1] == exts.len) {
                try out.append(self.gpa, top_item[0]);
                _ = stack.pop();
                continue;
            }
            const ext = exts[top_item[1]];
            top_item[1] += 1;
            const em = self.mod_by_name.get(ext) orelse continue;
            if (std.mem.indexOfScalar(ModuleId, out.items, em) != null) continue;
            var on_stack = false;
            for (stack.items) |e| on_stack = on_stack or e[0] == em;
            if (!on_stack) try stack.append(self.gpa, .{ em, 0 });
        }
        assert(out.items[out.items.len - 1] == self.root_module);
    }

    // ---------------------------------------------------------------- persistent bindings
    //
    // Helpers for lowering temporal formulas outside the machine. Each takes persistent
    // environments only (made during setup or by these helpers), drops whatever scratch state is
    // left, and keeps the cells and scopes it makes across `reset_scratch`.

    /// A definition, the environment its body is evaluated in (before its parameters are
    /// bound), and its level there.
    pub const ResolvedDef = struct { def: DefId, env: u32, level: u8 };

    /// `parent` extended with `name` bound to the value `v` (promoted to the permanent arena).
    pub fn bind_const(self: *ModelEnv, parent: u32, name: StrId, v: ValueId) Error!u32 {
        assert(name != invalid);
        assert(v != none);
        const kept = try self.pool.promote_keep_lazy(v);
        self.begin_persistent(parent);
        const env = try self.bind_val(parent, name, kept);
        try self.end_persistent();
        assert(env < self.cells_frozen);
        return env;
    }

    /// `parent` extended with the LET definitions `defs` and instances `insts`.
    pub fn bind_let_defs(
        self: *ModelEnv,
        parent: u32,
        defs: RangeSlice,
        insts: RangeSlice,
    ) Error!u32 {
        assert(@as(u64, defs.start) + defs.len <= self.store.def_ids.items.len);
        assert(@as(u64, insts.start) + insts.len <= self.store.inst_ids.items.len);
        self.begin_persistent(parent);
        const env = try self.bind_let(defs, insts, parent);
        try self.end_persistent();
        assert(env < self.cells_frozen);
        return env;
    }

    /// The definition `alias!name` (chains `A!B!name`; `alias` invalid for a bare name) denotes
    /// in `env`, through LET, EXTENDS, unnamed and named instances, instance substitutions and
    /// configuration overrides; null when it is not a user definition (a variable, constant,
    /// builtin or value), or names a parameterized instance.
    pub fn resolve_def_in_env(
        self: *ModelEnv,
        env: u32,
        alias: StrId,
        name: StrId,
    ) Error!?ResolvedDef {
        assert(name != invalid);
        self.begin_persistent(env);
        const res = try self.resolve_ref(name, alias, env, &.{});
        var out: ?ResolvedDef = null;
        switch (res.kind) {
            .local => {
                const c = self.cells.items[res.cell];
                switch (c.kind) {
                    .let_val, .op_let, .op_def => out = .{ .def = c.a, .env = c.b, .level = 0 },
                    else => {},
                }
            },
            .sym => if (self.res_override_in(res, self.scope_of(env), alias != invalid)) |ov| {
                if (ov.def != invalid) {
                    out = .{ .def = ov.def, .env = self.over_env(ov), .level = 0 };
                }
            } else if (res.sym.kind == .def and self.def_of(res.sym.id).inst_id == invalid) {
                out = .{ .def = res.sym.id, .env = self.scopes.items[res.scope].root, .level = 0 };
            },
            else => {},
        }
        if (out) |*o| o.level = try self.def_level_in(o.def, o.env);
        try self.end_persistent();
        assert(out == null or out.?.env < self.cells_frozen);
        return out;
    }

    /// Resolves `root` in `root_env` to a flat left-to-right list of state variable indices when
    /// it is a variable or (nested) tuple of variables, or returns null for general expressions.
    pub fn resolve_unchanged_vars(
        self: *ModelEnv,
        root: NodeId,
        env0: u32,
        out: []u8,
    ) Error!?u8 {
        assert(root != invalid);
        assert(env0 < self.cells.items.len);
        const Item = struct { node: NodeId, env: u32 };
        var stack: [128]Item = undefined;
        var sp: usize = 1;
        stack[0] = .{ .node = root, .env = env0 };
        var len: u8 = 0;
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            if (steps >= 256) return null;
            sp -= 1;
            const cur = stack[sp];
            const e = self.node(cur.node);
            if (e == .op and e.op.kind == .tuple) {
                const items = self.node_ids(e.op.args);
                if (sp + items.len > stack.len) return null;
                var k = items.len;
                while (k > 0) {
                    k -= 1;
                    stack[sp] = .{ .node = items[k], .env = cur.env };
                    sp += 1;
                }
                continue;
            }
            if (e != .ident) return null;
            const res = self.resolve_ref_cutoff(
                e.ident.name,
                e.ident.module_alias,
                cur.env,
                &.{},
                invalid,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else null;
            if (res.skip != 0) return null;
            if (res.kind == .sym and res.sym.kind == .variable) {
                const vi = self.var_index.get(res.name) orelse return null;
                if (vi > std.math.maxInt(u8) or len >= out.len) return null;
                out[len] = @intCast(vi);
                len += 1;
                continue;
            }
            if (res.kind == .expr) {
                if (sp >= stack.len) return null;
                stack[sp] = .{ .node = res.node, .env = res.env };
                sp += 1;
                continue;
            }
            if (res.kind == .sym and res.sym.kind == .def) {
                const alias_set = e.ident.module_alias != invalid;
                if (self.res_override_in(res, self.scope_of(cur.env), alias_set) != null) {
                    return null;
                }
                const d = self.def_of(res.sym.id);
                if (d.inst_id != invalid or d.body == invalid or d.params.len != 0) return null;
                if (sp >= stack.len) return null;
                stack[sp] = .{ .node = d.body, .env = self.scopes.items[res.scope].root };
                sp += 1;
                continue;
            }
            return null;
        }
        return len;
    }

    /// `callee_env` with the parameters of `def` bound to `args` (evaluated lazily in
    /// `call_env`).
    pub fn bind_call_args(
        self: *ModelEnv,
        callee_env: u32,
        def: DefId,
        call_env: u32,
        args: []const NodeId,
    ) Error!u32 {
        assert(def < self.store.defs.items.len);
        assert(call_env < self.cells_frozen);
        if (self.def_params(def).len != args.len) return self.fail(
            "The operator {s} requires {d} arguments, but is applied to {d}.",
            .{ self.name_text(self.def_of(def).name), self.def_params(def).len, args.len },
        );
        self.begin_persistent(callee_env);
        const env = try self.bind_args(def, callee_env, args, call_env);
        try self.end_persistent();
        assert(env < self.cells_frozen);
        return env;
    }

    /// Appends the elements of the constant-level set `set_node` (evaluated in `env`), promoted
    /// to the permanent arena, to `out`; scratch state is reset afterwards.
    pub fn eval_set_elements(
        self: *ModelEnv,
        set_node: NodeId,
        env: u32,
        out: *std.ArrayList(ValueId),
    ) Error!void {
        assert(set_node != invalid);
        self.begin_persistent(env);
        defer self.reset_scratch();
        self.begin_eval(null, null);
        errdefer self.abort();
        const s = try self.eval(set_node, env);
        if (!self.pool.is_set(s)) return self.pool.fail_value(
            "Attempted to enumerate the non-set value ",
            s,
            "",
        );
        const c = try self.pool.elems(s);
        const n = self.pool.elem_count(c);
        try out.ensureUnusedCapacity(self.gpa, n);
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            out.appendAssumeCapacity(try self.pool.promote_keep_lazy(self.pool.elem_at(c, k)));
        }
        try self.end_persistent();
        assert(self.frames.items.len == 0);
    }

    /// Starts making persistent bindings on top of the persistent environment `env`.
    fn begin_persistent(self: *ModelEnv, env: u32) void {
        assert(self.frozen);
        assert(env < self.cells_frozen);
        if (self.cells.items.len > self.cells_frozen or
            self.scopes.items.len > self.scopes_frozen) self.reset_scratch();
        assert(self.frames.items.len == 0);
    }

    /// Keeps every cell, scope and lazy closure made since `begin_persistent`.
    pub fn end_persistent(self: *ModelEnv) Error!void {
        assert(self.frozen);
        assert(self.frames.items.len == 0);
        assert(self.cells.items.len >= self.cells_frozen);
        assert(self.scopes.items.len >= self.scopes_frozen);
        for (self.cells.items[self.cells_frozen..]) |*c| {
            if (c.kind == .val) c.a = try self.pool.promote_keep_lazy(c.a);
            c.cache = none;
        }
        try self.scope_cache.ensureUnusedCapacity(self.gpa, self.scope_tmp.count());
        var it = self.scope_tmp.iterator();
        while (it.next()) |e| self.scope_cache.putAssumeCapacity(e.key, e.val);
        self.scope_tmp.clear();
        for (self.lazy_fns.items[self.lazy_frozen..]) |*lf| lf.cur = invalid;
        for (self.lazy_state_vals.items[self.lazy_vals_frozen..]) |*v| {
            if (v.* != none) v.* = try self.pool.promote_keep_lazy(v.*);
        }
        self.cells_frozen = @intCast(self.cells.items.len);
        self.scopes_frozen = @intCast(self.scopes.items.len);
        self.lazy_frozen = @intCast(self.lazy_fns.items.len);
        self.lazy_vals_frozen = @intCast(self.lazy_state_vals.items.len);
        assert(self.scope_tmp.count() == 0);
    }

    /// "line L, col C to line L2, col C2 of module M" for a node.
    pub fn loc_text(self: *const ModelEnv, n: NodeId, out: *std.ArrayList(u8)) Error!void {
        assert(self.root_module < self.store.modules.items.len);
        if (n == invalid or n >= self.store.locs.items.len) return;
        const l = self.store.loc_of(n);
        const m = if (l.module_name != invalid)
            self.strings.get(l.module_name)
        else
            self.mod_name(self.root_module);
        try out.print(
            self.gpa,
            "line {d}, col {d} to line {d}, col {d} of module {s}",
            .{ l.line_start, l.col_start, l.line_end, l.col_end, m },
        );
        assert(out.items.len > 0);
    }
};

// ==================================================================== test support

/// Builds `AstStore` modules by hand (tests here and in general_bfs.zig).
pub const TestBuilder = struct {
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
    store: *AstStore,

    pub fn s(b: TestBuilder, text: []const u8) StrId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(text.len <= std.math.maxInt(u32));
        return b.strings.intern(b.gpa, text) catch unreachable;
    }

    pub fn n(b: TestBuilder, e: ast.Expr) NodeId {
        assert(b.store.nodes.items.len < invalid);
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        return b.store.add_node(b.gpa, e, .{}) catch unreachable;
    }

    pub fn int(b: TestBuilder, x: i64) NodeId {
        assert(b.store.nodes.items.len < invalid);
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        return b.n(.{ .int_lit = x });
    }

    pub fn str(b: TestBuilder, text: []const u8) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(text.len <= std.math.maxInt(u32));
        return b.n(.{ .str_lit = b.s(text) });
    }

    pub fn boolean(b: TestBuilder, v: bool) NodeId {
        assert(b.store.nodes.items.len < invalid);
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        return b.n(.{ .bool_lit = v });
    }

    pub fn id(b: TestBuilder, name: []const u8) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(name.len <= std.math.maxInt(u32));
        return b.n(.{ .ident = .{ .name = b.s(name), .module_alias = invalid } });
    }

    pub fn qid(b: TestBuilder, alias: []const u8, name: []const u8) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(alias.len <= std.math.maxInt(u32));
        return b.n(.{ .ident = .{ .name = b.s(name), .module_alias = b.s(alias) } });
    }

    pub fn nodes(b: TestBuilder, xs: []const NodeId) RangeSlice {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(xs.len <= std.math.maxInt(u32));
        return AstStore.add_slice(NodeId, &b.store.node_ids, b.gpa, xs) catch unreachable;
    }

    pub fn op(b: TestBuilder, kind: ast.OpKind, args: []const NodeId) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(args.len <= std.math.maxInt(u32));
        return b.n(.{ .op = .{ .kind = kind, .args = b.nodes(args) } });
    }

    pub fn app(b: TestBuilder, name: []const u8, args: []const NodeId) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(name.len <= std.math.maxInt(u32));
        return b.n(
            .{ .apply = .{ .op_name = b.s(name), .module_alias = invalid, .args = b.nodes(args) } },
        );
    }

    pub fn primed(b: TestBuilder, name: []const u8) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(name.len <= std.math.maxInt(u32));
        return b.op(.prime, &.{b.id(name)});
    }

    pub fn names(b: TestBuilder, xs: []const []const u8) RangeSlice {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(xs.len <= std.math.maxInt(u32));
        const start: u32 = @intCast(b.store.str_ids.items.len);
        for (xs) |x| b.store.str_ids.append(b.gpa, b.s(x)) catch unreachable;
        return .{ .start = start, .len = @intCast(xs.len) };
    }

    pub fn bound(b: TestBuilder, xs: []const []const u8, set: NodeId) ast.Bound {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(xs.len <= std.math.maxInt(u32));
        return .{ .names = b.names(xs), .is_tuple = false, .set_node = set };
    }

    pub fn bounds(b: TestBuilder, bs: []const ast.Bound) RangeSlice {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(bs.len <= std.math.maxInt(u32));
        return AstStore.add_slice(ast.Bound, &b.store.bounds, b.gpa, bs) catch unreachable;
    }

    pub fn quant(
        b: TestBuilder,
        forall: bool,
        var_name: []const u8,
        set: NodeId,
        body: NodeId,
    ) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(var_name.len <= std.math.maxInt(u32));
        const bs = b.bounds(&.{b.bound(&.{var_name}, set)});
        return b.n(.{ .quant = .{ .is_forall = forall, .bounds = bs, .body = body } });
    }

    pub fn fcn(b: TestBuilder, var_name: []const u8, set: NodeId, body: NodeId) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(var_name.len <= std.math.maxInt(u32));
        const bs = b.bounds(&.{b.bound(&.{var_name}, set)});
        return b.n(.{ .fcn_def = .{ .bounds = bs, .body = body, .rec_name = invalid } });
    }

    pub fn except1(b: TestBuilder, base: NodeId, keys: []const NodeId, val: NodeId) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(base != invalid);
        const start: u32 = @intCast(b.store.except_paths.items.len);
        for (keys) |k| b.store.except_paths.append(
            b.gpa,
            .{ .is_field = false, .key_node = k, .field_name = invalid },
        ) catch unreachable;
        const path: RangeSlice = .{ .start = start, .len = @intCast(keys.len) };
        const ups = AstStore.add_slice(
            ast.ExceptUpdate,
            &b.store.except_updates,
            b.gpa,
            &.{.{ .path = path, .value = val }},
        ) catch unreachable;
        return b.n(.{ .except = .{ .base = base, .updates = ups } });
    }

    pub fn params(b: TestBuilder, xs: []const []const u8) RangeSlice {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(xs.len <= std.math.maxInt(u32));
        const start: u32 = @intCast(b.store.params.items.len);
        for (xs) |x| b.store.params.append(
            b.gpa,
            .{ .name = b.s(x), .arity = 0 },
        ) catch unreachable;
        return .{ .start = start, .len = @intCast(xs.len) };
    }

    pub fn def(b: TestBuilder, name: []const u8, ps: []const []const u8, body: NodeId) DefId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(name.len <= std.math.maxInt(u32));
        return b.store.add_def(b.gpa, .{
            .name = b.s(name),
            .params = b.params(ps),
            .body = body,
            .is_local = false,
            .is_recursive = false,
            .inst_id = invalid,
            .loc = .{},
        }) catch unreachable;
    }

    pub fn defs(b: TestBuilder, ds: []const DefId) RangeSlice {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(ds.len <= std.math.maxInt(u32));
        return AstStore.add_slice(DefId, &b.store.def_ids, b.gpa, ds) catch unreachable;
    }

    pub fn let_in(b: TestBuilder, ds: []const DefId, body: NodeId) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(ds.len <= std.math.maxInt(u32));
        return b.n(.{ .let_in = .{ .defs = b.defs(ds), .insts = .{}, .body = body } });
    }

    pub fn module(
        b: TestBuilder,
        name: []const u8,
        extends: []const []const u8,
        vars: []const []const u8,
        consts: []const []const u8,
        ds: []const DefId,
    ) ModuleId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(name.len <= std.math.maxInt(u32));
        return b.module_with(
            name,
            .{ .extends = extends, .vars = vars, .consts = consts, .defs = ds },
        );
    }

    pub const Parts = struct {
        extends: []const []const u8 = &.{},
        vars: []const []const u8 = &.{},
        consts: []const []const u8 = &.{},
        /// arity of each constant (all zero when empty)
        arities: []const u8 = &.{},
        defs: []const DefId = &.{},
        insts: []const InstId = &.{},
        assumes: []const ast.AssumeDecl = &.{},
    };

    pub fn module_with(b: TestBuilder, name: []const u8, parts: Parts) ModuleId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(parts.arities.len == 0 or parts.arities.len == parts.consts.len);
        const consts = b.params(parts.consts);
        for (parts.arities, 0..) |a, k| b.store.params.items[consts.start + k].arity = a;
        const st = b.store;
        return st.add_module(b.gpa, .{
            .name = b.s(name),
            .extends = b.names(parts.extends),
            .variables = b.names(parts.vars),
            .constants = consts,
            .defs = b.defs(parts.defs),
            .insts = AstStore.add_slice(InstId, &st.inst_ids, b.gpa, parts.insts) catch unreachable,
            .assumes = AstStore.add_slice(
                ast.AssumeDecl,
                &st.assumes,
                b.gpa,
                parts.assumes,
            ) catch unreachable,
            .submodules = .{},
        }) catch unreachable;
    }

    /// `alias(ps) == INSTANCE module WITH substs` (`alias` empty: an unnamed instance).
    pub fn inst(
        b: TestBuilder,
        alias: []const u8,
        module_name: []const u8,
        ps: []const []const u8,
        substs: []const ast.Subst,
        is_local: bool,
    ) InstId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(module_name.len > 0);
        const sl = AstStore.add_slice(ast.Subst, &b.store.substs, b.gpa, substs) catch unreachable;
        return b.store.add_inst(b.gpa, .{
            .alias = if (alias.len == 0) invalid else b.s(alias),
            .module_name = b.s(module_name),
            .params = b.params(ps),
            .substs = sl,
            .is_local = is_local,
            .loc = .{},
        }) catch unreachable;
    }

    /// The definition node of a named instance (with the instance's parameters).
    pub fn inst_def(b: TestBuilder, i: InstId) DefId {
        assert(i < b.store.insts.items.len);
        const in = b.store.insts.items[i];
        assert(in.alias != invalid);
        return b.store.add_def(b.gpa, .{
            .name = in.alias,
            .params = in.params,
            .body = invalid,
            .is_local = in.is_local,
            .is_recursive = false,
            .inst_id = i,
            .loc = .{},
        }) catch unreachable;
    }

    pub fn local_def(b: TestBuilder, name: []const u8, ps: []const []const u8, body: NodeId) DefId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(body != invalid);
        const d = b.def(name, ps, body);
        b.store.defs.items[d].is_local = true;
        return d;
    }

    pub fn subst(b: TestBuilder, target: []const u8, expr: NodeId) ast.Subst {
        assert(expr < b.store.nodes.items.len);
        assert(target.len > 0);
        return .{ .target = b.s(target), .expr = expr };
    }

    /// `alias(args)!name(more)` as the parser builds it (all arguments in one list).
    pub fn qapp(b: TestBuilder, alias: []const u8, name: []const u8, args: []const NodeId) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(alias.len > 0);
        return b.n(.{ .apply = .{
            .op_name = b.s(name),
            .module_alias = b.s(alias),
            .args = b.nodes(args),
        } });
    }

    pub fn lambda(b: TestBuilder, ps: []const []const u8, body: NodeId) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(body != invalid);
        return b.n(.{ .lambda = .{ .params = b.params(ps), .body = body } });
    }
};

const testing = std.testing;

const TestModel = struct {
    strings: intern.StringPool,
    store: AstStore,
    cfg: ast.CfgSpec,
    env: ModelEnv,

    fn init(self: *TestModel) !TestBuilder {
        try self.strings.init_in_place(testing.allocator);
        AstStore.init_in_place(&self.store);
        ast.CfgSpec.init_in_place(&self.cfg);
        assert(!self.strings.read_only);
        assert(self.store.nodes.items.len == 0);
        return .{ .gpa = testing.allocator, .strings = &self.strings, .store = &self.store };
    }

    fn start(self: *TestModel, root: ModuleId) !void {
        assert(root < self.store.modules.items.len);
        assert(!self.strings.read_only);
        self.env.init_in_place(
            testing.allocator,
            &self.strings,
            &self.store,
            root,
            &self.cfg,
        ) catch |err| {
            std.debug.print("setup failed: {s}\n", .{self.env.pool.error_text()});
            self.cfg.deinit(testing.allocator);
            self.store.deinit(testing.allocator);
            self.strings.deinit(testing.allocator);
            return err;
        };
    }

    fn deinit(self: *TestModel, started: bool) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        if (started) {
            assert(self.env.frozen);
            self.env.deinit();
        }
        self.cfg.deinit(testing.allocator);
        self.store.deinit(testing.allocator);
        self.strings.deinit(testing.allocator);
    }

    fn eval_text(self: *TestModel, n: NodeId) ![]u8 {
        assert(self.env.frozen);
        assert(n != invalid);
        const v = try self.env.eval_value(
            .{ .name = invalid, .node = n, .env = self.env.root_env() },
            null,
            null,
        );
        var out: std.ArrayList(u8) = .empty;
        try self.env.pool.format_value(v, &out);
        return out.toOwnedSlice(testing.allocator);
    }

    fn expect(self: *TestModel, n: NodeId, want: []const u8) !void {
        assert(n != invalid);
        assert(want.len <= std.math.maxInt(u32));
        const got = self.eval_text(n) catch |err| {
            std.debug.print("eval failed: {s}\n", .{self.env.error_text()});
            return err;
        };
        defer testing.allocator.free(got);
        try testing.expectEqualStrings(want, got);
    }

    fn expect_error(self: *TestModel, n: NodeId, needle: []const u8) !void {
        assert(n != invalid);
        assert(needle.len <= std.math.maxInt(u32));
        try testing.expectError(error.EvalFailed, self.eval_text(n));
        if (std.mem.indexOf(u8, self.env.error_text(), needle) == null) {
            std.debug.print("unexpected error text: {s}\n", .{self.env.error_text()});
            return error.TestUnexpectedResult;
        }
    }

    fn eval_in(self: *TestModel, n: NodeId, env: u32) !ValueId {
        assert(self.env.frozen);
        assert(n != invalid);
        const pred: Pred = .{ .name = invalid, .node = n, .env = env };
        return self.env.eval_value(pred, null, null) catch |err| {
            std.debug.print("eval failed: {s}\n", .{self.env.error_text()});
            return err;
        };
    }

    fn expect_int_in(self: *TestModel, n: NodeId, env: u32, want: i64) !void {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        const v = try self.eval_in(n, env);
        try testing.expectEqual(want, self.env.pool.int_of(v));
    }

    fn cfg_override(self: *TestModel, b: TestBuilder, name: []const u8, target: []const u8) !void {
        assert(name.len > 0);
        assert(target.len > 0);
        try self.cfg.constants.append(testing.allocator, .{
            .name = b.s(name),
            .module_name = invalid,
            .kind = .override_op,
            .override_name = b.s(target),
        });
    }
};

test "expressions: arithmetic, sets, short-circuit, IF, CHOOSE, LET, quantifiers" {
    var t: TestModel = undefined;
    const b = try t.init();
    const m = b.module("M", &.{ "Naturals", "FiniteSets" }, &.{}, &.{}, &.{});
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.op(.add, &.{ b.int(2), b.op(.mul, &.{ b.int(3), b.int(4) }) }), "14");
    try t.expect(b.op(.div_floor, &.{ b.int(-7), b.int(2) }), "-4");
    try t.expect(b.op(.mod_op, &.{ b.int(-7), b.int(2) }), "1");
    const boom = b.op(.eq, &.{ b.op(.div_floor, &.{ b.int(1), b.int(0) }), b.int(1) });
    try t.expect(b.op(.and_op, &.{ b.boolean(false), boom }), "FALSE");
    try t.expect(b.op(.or_op, &.{ b.boolean(true), boom }), "TRUE");
    try t.expect(b.op(.imp, &.{ b.boolean(false), boom }), "TRUE");
    try t.expect(
        b.n(.{ .if_expr = .{ .cond = b.boolean(true), .then_br = b.int(1), .else_br = boom } }),
        "1",
    );
    try t.expect_error(boom, "The second argument of \\div is 0.");
    const s = b.op(.dot_dot, &.{ b.int(1), b.int(5) });
    const gt2 = b.op(.gt, &.{ b.id("x"), b.int(2) });
    const ch = b.n(.{ .choose = .{ .bound = b.bound(&.{"x"}, s), .body = gt2 } });
    try t.expect(ch, "3");
    try t.expect(b.quant(true, "x", s, b.op(.ge, &.{ b.id("x"), b.int(1) })), "TRUE");
    try t.expect(b.quant(false, "x", s, b.op(.gt, &.{ b.id("x"), b.int(9) })), "FALSE");
    const d = b.def("y", &.{}, b.op(.mul, &.{ b.int(6), b.int(7) }));
    try t.expect(b.let_in(&.{d}, b.op(.add, &.{ b.id("y"), b.int(0) })), "42");
    const sm = b.n(
        .{
            .set_map = .{
                .elem = b.op(.mod_op, &.{ b.id("x"), b.int(2) }),
                .bounds = b.bounds(&.{b.bound(&.{"x"}, s)}),
            },
        },
    );
    try t.expect(sm, "{0, 1}");
    const sf = b.n(.{ .set_filter = .{ .bound = b.bound(&.{"x"}, s), .pred = gt2 } });
    try t.expect(sf, "{3, 4, 5}");
    try t.expect(b.op(.in_set, &.{ b.int(7), b.id("Nat") }), "TRUE");
    try t.expect(b.app("Cardinality", &.{b.op(.powerset, &.{s})}), "32");
}

test "EXCEPT with nested paths and @, records, functions" {
    var t: TestModel = undefined;
    const b = try t.init();
    const m = b.module("M", &.{ "Naturals", "FiniteSets" }, &.{}, &.{}, &.{});
    try t.start(m);
    defer t.deinit(true);
    const inner = b.fcn("j", b.op(.dot_dot, &.{ b.int(1), b.int(2) }), b.int(0));
    const f = b.fcn("i", b.op(.set_enum, &.{ b.str("a"), b.str("b") }), inner);
    try t.expect(f, "[a |-> <<0, 0>>, b |-> <<0, 0>>]");
    const upd = b.except1(f, &.{ b.str("b"), b.int(2) }, b.op(.add, &.{ b.n(.at_val), b.int(5) }));
    try t.expect(upd, "[a |-> <<0, 0>>, b |-> <<0, 5>>]");
    const miss = b.except1(f, &.{b.str("zz")}, b.op(.div_floor, &.{ b.int(1), b.int(0) }));
    try t.expect(miss, "[a |-> <<0, 0>>, b |-> <<0, 0>>]");
    const fa = b.n(.{ .fcn_apply = .{ .fcn = upd, .args = b.nodes(&.{b.str("b")}) } });
    try t.expect(fa, "<<0, 5>>");
    try t.expect(b.op(.domain, &.{f}), "{\"a\", \"b\"}");
}

test "recursive operators, recursive functions, higher-order builtins" {
    var t: TestModel = undefined;
    const b = try t.init();
    const n_le_0 = b.op(.le, &.{ b.id("n"), b.int(0) });
    const fact_body = b.n(.{ .if_expr = .{
        .cond = n_le_0,
        .then_br = b.int(1),
        .else_br = b.op(
            .mul,
            &.{ b.id("n"), b.app("Fact", &.{b.op(.sub, &.{ b.id("n"), b.int(1) })}) },
        ),
    } });
    const fact = b.def("Fact", &.{"n"}, fact_body);
    const fib_rec = b.n(.{ .if_expr = .{
        .cond = b.op(.le, &.{ b.id("n"), b.int(1) }),
        .then_br = b.id("n"),
        .else_br = b.op(.add, &.{
            b.n(
                .{
                    .fcn_apply = .{
                        .fcn = b.id("fib"),
                        .args = b.nodes(&.{b.op(.sub, &.{ b.id("n"), b.int(1) })}),
                    },
                },
            ),
            b.n(
                .{
                    .fcn_apply = .{
                        .fcn = b.id("fib"),
                        .args = b.nodes(&.{b.op(.sub, &.{ b.id("n"), b.int(2) })}),
                    },
                },
            ),
        }),
    } });
    const fib_bounds = b.bounds(&.{b.bound(&.{"n"}, b.id("Nat"))});
    const fib = b.def(
        "fib",
        &.{},
        b.n(.{ .fcn_def = .{ .bounds = fib_bounds, .body = fib_rec, .rec_name = b.s("fib") } }),
    );
    const plus = b.def("Plus", &.{ "a", "c" }, b.op(.add, &.{ b.id("a"), b.id("c") }));
    _ = b.module(
        "FiniteSetsExt",
        &.{},
        &.{},
        &.{},
        &.{b.def("FoldSet", &.{ "op", "base", "set" }, b.int(0))},
    );
    const m = b.module("M", &.{ "Naturals", "FiniteSetsExt" }, &.{}, &.{}, &.{ fact, fib, plus });
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.app("Fact", &.{b.int(10)}), "3628800");
    try t.expect(
        b.n(.{ .fcn_apply = .{ .fcn = b.id("fib"), .args = b.nodes(&.{b.int(40)}) } }),
        "102334155",
    );
    const set = b.op(.dot_dot, &.{ b.int(1), b.int(4) });
    try t.expect(b.app("FoldSet", &.{ b.id("Plus"), b.int(0), set }), "10");
    const deep = b.app("Fact", &.{b.int(5000)});
    try t.expect_error(deep, "Overflow");
}

test "INSTANCE WITH substitution and named instances" {
    var t: TestModel = undefined;
    const b = try t.init();
    const inner_def = b.def("Twice", &.{}, b.op(.mul, &.{ b.id("K"), b.int(2) }));
    _ = b.module("Inner", &.{"Naturals"}, &.{}, &.{"K"}, &.{inner_def});
    const subst = AstStore.add_slice(
        ast.Subst,
        &t.store.substs,
        testing.allocator,
        &.{.{ .target = b.s("K"), .expr = b.int(21) }},
    ) catch unreachable;
    const inst = t.store.add_inst(
        testing.allocator,
        .{
            .alias = b.s("I"),
            .module_name = b.s("Inner"),
            .params = .{},
            .substs = subst,
            .is_local = false,
            .loc = .{},
        },
    ) catch unreachable;
    const idef = t.store.add_def(
        testing.allocator,
        .{
            .name = b.s("I"),
            .params = .{},
            .body = invalid,
            .is_local = false,
            .is_recursive = false,
            .inst_id = inst,
            .loc = .{},
        },
    ) catch unreachable;
    const m = b.module("M", &.{"Naturals"}, &.{}, &.{}, &.{idef});
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.qid("I", "Twice"), "42");
}

test "init and next enumeration, UNCHANGED, ENABLED, incomplete successors" {
    var t: TestModel = undefined;
    const b = try t.init();
    const init = b.def(
        "Init",
        &.{},
        b.op(.in_set, &.{ b.id("x"), b.op(.dot_dot, &.{ b.int(1), b.int(3) }) }),
    );
    const inc = b.op(
        .and_op,
        &.{
            b.op(.lt, &.{ b.id("x"), b.int(3) }),
            b.op(.eq, &.{ b.primed("x"), b.op(.add, &.{ b.id("x"), b.int(1) }) }),
        },
    );
    const next = b.def("Next", &.{}, b.op(.or_op, &.{ inc, b.op(.unchanged, &.{b.id("x")}) }));
    const en = b.def("CanInc", &.{}, b.op(.enabled, &.{inc}));
    const m = b.module("M", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next, en });
    t.cfg.init_name = b.s("Init");
    t.cfg.next_name = b.s("Next");
    try t.start(m);
    defer t.deinit(true);
    const env = &t.env;
    try testing.expectEqual(@as(usize, 2), env.actions.items.len);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(testing.allocator);
    try env.eval_init(&rows);
    try testing.expectEqual(@as(usize, 3), rows.items.len);
    var succ: std.ArrayList(ValueId) = .empty;
    defer succ.deinit(testing.allocator);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(testing.allocator);
    try env.eval_next(rows.items[0..1], &succ, &acts);
    try testing.expectEqual(@as(usize, 2), succ.items.len);
    try testing.expectEqual(@as(i64, 2), env.pool.int_of(succ.items[0]));
    try testing.expectEqual(@as(i64, 1), env.pool.int_of(succ.items[1]));
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, acts.items);
    const can_body = t.store.defs.items[en].body;
    const can = Pred{ .name = b.s("CanInc"), .node = can_body, .env = env.root_env() };
    try testing.expect(try env.eval_pred(can, rows.items[0..1], null));
    try testing.expect(!try env.eval_pred(can, rows.items[2..3], null));
}

test "nested choice points exhaust back-to-back during drv_backtrack" {
    var t: TestModel = undefined;
    const b = try t.init();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(0) }));
    const pair = b.op(.set_enum, &.{ b.int(1), b.int(2) });
    const bad = b.op(.eq, &.{ b.op(.add, &.{ b.id("a"), b.id("c") }), b.int(99) });
    const good = b.op(.conj_list, &.{
        b.op(.eq, &.{ b.id("a"), b.int(2) }),
        b.op(.eq, &.{ b.id("c"), b.int(2) }),
        b.op(.eq, &.{ b.primed("x"), b.int(1) }),
    });
    const inner = b.quant(false, "c", pair, b.op(.or_op, &.{ bad, good }));
    const next = b.def("Next", &.{}, b.quant(false, "a", pair, inner));
    const m = b.module("M", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next });
    t.cfg.init_name = b.s("Init");
    t.cfg.next_name = b.s("Next");
    try t.start(m);
    defer t.deinit(true);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(testing.allocator);
    try t.env.eval_init(&rows);
    var succ: std.ArrayList(ValueId) = .empty;
    defer succ.deinit(testing.allocator);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(testing.allocator);
    try t.env.eval_next(rows.items[0..1], &succ, &acts);
    try testing.expectEqual(@as(usize, 1), succ.items.len);
    try testing.expectEqual(@as(i64, 1), t.env.pool.int_of(succ.items[0]));
}

test "INSTANCE: LOCAL hiding, unnamed imports, named chains, no unqualified leaks" {
    var t: TestModel = undefined;
    const b = try t.init();
    const hidden = b.local_def("Hidden", &.{}, b.op(.mul, &.{ b.id("K"), b.int(10) }));
    const leaf_op = b.def("LeafOp", &.{}, b.op(.add, &.{ b.id("Hidden"), b.int(1) }));
    _ = b.module_with("Leaf", .{
        .extends = &.{"Naturals"},
        .consts = &.{"K"},
        .defs = &.{ hidden, leaf_op },
    });
    const mid_open = b.inst("", "Leaf", &.{}, &.{b.subst("K", b.id("C"))}, false);
    const mid_l = b.inst("L", "Leaf", &.{}, &.{
        b.subst("K", b.op(.add, &.{ b.id("C"), b.int(1) })),
    }, false);
    const mid_op = b.def("MidOp", &.{}, b.op(.add, &.{ b.id("LeafOp"), b.qid("L", "LeafOp") }));
    _ = b.module_with("Mid", .{
        .extends = &.{"Naturals"},
        .consts = &.{"C"},
        .defs = &.{ b.inst_def(mid_l), mid_op },
        .insts = &.{ mid_open, mid_l },
    });
    const secret = b.local_def("Secret", &.{}, b.int(7));
    const pub_def = b.def("Pub", &.{}, b.op(.mul, &.{ b.id("Secret"), b.int(2) }));
    const base_leaf = b.def("BaseLeaf", &.{}, b.id("LeafOp"));
    const base_open = b.inst("", "Leaf", &.{}, &.{b.subst("K", b.int(5))}, true);
    _ = b.module_with("Base", .{
        .extends = &.{"Naturals"},
        .defs = &.{ secret, pub_def, base_leaf },
        .insts = &.{base_open},
    });
    const a = b.inst("A", "Mid", &.{}, &.{b.subst("C", b.int(2))}, false);
    // B is only an InstNode (no definition node), as older parsers emit it.
    const bi = b.inst("B", "Mid", &.{}, &.{b.subst("C", b.int(3))}, false);
    const own_hidden = b.def("Hidden", &.{}, b.int(99));
    const m = b.module_with("M", .{
        .extends = &.{ "Base", "Naturals" },
        .defs = &.{ b.inst_def(a), own_hidden },
        .insts = &.{ a, bi },
    });
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.id("Pub"), "14");
    try t.expect(b.id("BaseLeaf"), "51");
    try t.expect(b.id("Hidden"), "99");
    try t.expect(b.qid("A", "MidOp"), "52");
    try t.expect(b.qid("B", "MidOp"), "72");
    try t.expect(b.qid("A!L", "LeafOp"), "31");
    try t.expect(b.qid("A", "LeafOp"), "21");
    try t.expect_error(b.id("Secret"), "Secret");
    try t.expect_error(b.id("LeafOp"), "LeafOp");
    try t.expect_error(b.id("MidOp"), "MidOp");
    try t.expect_error(b.qid("A", "Hidden"), "Hidden");
    try t.expect_error(b.id("A"), "instance A is not a value");
}

test "INSTANCE: parameterized instances, LET instances (named and unnamed)" {
    var t: TestModel = undefined;
    const b = try t.init();
    const scaled = b.def("Scaled", &.{"x"}, b.op(.mul, &.{ b.id("N"), b.id("x") }));
    const val = b.def("Val", &.{}, b.id("N"));
    const p_defs: []const DefId = &.{ scaled, val };
    _ = b.module_with("P", .{ .extends = &.{"Naturals"}, .consts = &.{"N"}, .defs = p_defs });
    const i = b.inst("I", "P", &.{"a"}, &.{
        b.subst("N", b.op(.add, &.{ b.id("a"), b.int(1) })),
    }, false);
    const m = b.module_with("M", .{
        .extends = &.{"Naturals"},
        .defs = &.{b.inst_def(i)},
        .insts = &.{i},
    });
    const j = b.inst("J", "P", &.{}, &.{b.subst("N", b.int(7))}, false);
    const jdef = b.inst_def(j);
    const let_named = b.n(.{ .let_in = .{
        .defs = b.defs(&.{jdef}),
        .insts = AstStore.add_slice(InstId, &t.store.inst_ids, testing.allocator, &.{j}) catch
            unreachable,
        .body = b.op(.add, &.{ b.qid("J", "Val"), b.int(0) }),
    } });
    const open = b.inst("", "P", &.{}, &.{b.subst("N", b.int(9))}, false);
    const let_open = b.n(.{ .let_in = .{
        .defs = .{},
        .insts = AstStore.add_slice(InstId, &t.store.inst_ids, testing.allocator, &.{open}) catch
            unreachable,
        .body = b.app("Scaled", &.{b.int(2)}),
    } });
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.qapp("I", "Val", &.{b.int(4)}), "5");
    try t.expect(b.qapp("I", "Scaled", &.{ b.int(4), b.int(3) }), "15");
    const two = b.op(.add, &.{ b.int(1), b.int(1) });
    try t.expect(b.qapp("I", "Scaled", &.{ two, b.int(10) }), "30");
    try t.expect_error(b.qid("I", "Val"), "requires 1 arguments");
    try t.expect(let_named, "7");
    try t.expect(let_open, "18");
}

test "operator CONSTANTS and INSTANCE substitutions applied to arguments" {
    var t: TestModel = undefined;
    const b = try t.init();
    const p_plus = b.op(.add, &.{ b.id("p"), b.int(1) });
    const use = b.def("Use", &.{"p"}, b.app("Send", &.{ b.id("p"), p_plus }));
    const imp = b.def("Imp", &.{}, b.app("Send", &.{ b.int(1), b.int(2) }));
    _ = b.module_with("Q", .{
        .extends = &.{"Naturals"},
        .consts = &.{"Send"},
        .arities = &.{2},
        .defs = &.{ use, imp },
    });
    const add = b.def("Add", &.{ "x", "y" }, b.op(.add, &.{ b.id("x"), b.id("y") }));
    const mul = b.def("Mul", &.{ "x", "y" }, b.op(.mul, &.{ b.id("x"), b.id("y") }));
    const apply2 = b.def("Apply2", &.{ "F", "z" }, b.app("F", &.{ b.id("z"), b.id("z") }));
    t.store.params.items[t.store.defs.items[apply2].params.start].arity = 2;
    const si = b.inst("S", "Q", &.{}, &.{b.subst("Send", b.id("Mul"))}, false);
    const ti = b.inst("T", "Q", &.{}, &.{}, false);
    const lam = b.lambda(&.{ "a", "c" }, b.op(.sub, &.{ b.id("a"), b.id("c") }));
    const ui = b.inst("U", "Q", &.{}, &.{b.subst("Send", lam)}, false);
    const m = b.module_with("M", .{
        .extends = &.{"Naturals"},
        .consts = &.{"Send"},
        .arities = &.{2},
        .defs = &.{ add, mul, apply2, b.inst_def(si), b.inst_def(ti), b.inst_def(ui) },
        .insts = &.{ si, ti, ui },
    });
    try t.cfg_override(b, "Send", "Add");
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.app("Send", &.{ b.int(2), b.int(5) }), "7");
    try t.expect(b.qapp("S", "Use", &.{b.int(3)}), "12");
    try t.expect(b.qapp("T", "Use", &.{b.int(3)}), "7");
    try t.expect(b.qid("T", "Imp"), "3");
    try t.expect(b.qapp("U", "Use", &.{b.int(5)}), "-1");
    try t.expect(b.app("Apply2", &.{ b.id("Send"), b.int(4) }), "8");
    try t.expect(b.app("Apply2", &.{ b.id("Mul"), b.int(4) }), "16");
}

test "INSTANCE substitutions drive action enumeration (variables and operator constants)" {
    var t: TestModel = undefined;
    const b = try t.init();
    const r_init = b.def("RInit", &.{}, b.op(.eq, &.{ b.id("v"), b.int(0) }));
    const step = b.def("Step", &.{}, b.op(.eq, &.{ b.primed("v"), b.app("Bump", &.{b.id("v")}) }));
    _ = b.module_with("R", .{
        .vars = &.{"v"},
        .consts = &.{"Bump"},
        .arities = &.{1},
        .defs = &.{ r_init, step },
    });
    const inc = b.def("Inc1", &.{"z"}, b.op(.add, &.{ b.id("z"), b.int(1) }));
    const ri_substs: []const ast.Subst = &.{
        b.subst("v", b.id("y")),
        b.subst("Bump", b.id("Inc1")),
    };
    const ri = b.inst("RI", "R", &.{}, ri_substs, false);
    const init = b.def("Init", &.{}, b.qid("RI", "RInit"));
    const next = b.def("Next", &.{}, b.qid("RI", "Step"));
    const m = b.module_with("M", .{
        .extends = &.{"Naturals"},
        .vars = &.{"y"},
        .defs = &.{ inc, b.inst_def(ri), init, next },
        .insts = &.{ri},
    });
    t.cfg.init_name = b.s("Init");
    t.cfg.next_name = b.s("Next");
    try t.start(m);
    defer t.deinit(true);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(testing.allocator);
    try t.env.eval_init(&rows);
    try testing.expectEqual(@as(usize, 1), rows.items.len);
    try testing.expectEqual(@as(i64, 0), t.env.pool.int_of(rows.items[0]));
    var succ: std.ArrayList(ValueId) = .empty;
    defer succ.deinit(testing.allocator);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(testing.allocator);
    try t.env.eval_next(rows.items[0..1], &succ, &acts);
    try testing.expectEqual(@as(usize, 1), succ.items.len);
    try testing.expectEqual(@as(i64, 1), t.env.pool.int_of(succ.items[0]));
    const lvl = try t.env.level_of(b.qid("RI", "Step"), t.env.root_env());
    try testing.expectEqual(@as(u8, 2), lvl);
}

test ".cfg overrides of builtin operators: Nat <- MCNat, Seq <- BoundedSeq" {
    var t: TestModel = undefined;
    const b = try t.init();
    const mc_nat = b.def("MCNat", &.{}, b.op(.dot_dot, &.{ b.int(0), b.int(3) }));
    const singles = b.n(.{ .set_map = .{
        .elem = b.op(.tuple, &.{b.id("e")}),
        .bounds = b.bounds(&.{b.bound(&.{"e"}, b.id("S"))}),
    } });
    const empty_seq = b.op(.set_enum, &.{b.op(.tuple, &.{})});
    const bseq = b.def("BoundedSeq", &.{"S"}, b.op(.cup, &.{ empty_seq, singles }));
    const m = b.module_with("M", .{
        .extends = &.{ "Naturals", "Sequences", "FiniteSets" },
        .defs = &.{ mc_nat, bseq },
    });
    try t.cfg_override(b, "Nat", "MCNat");
    try t.cfg_override(b, "Seq", "BoundedSeq");
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.app("Cardinality", &.{b.id("Nat")}), "4");
    try t.expect(b.op(.in_set, &.{ b.int(5), b.id("Nat") }), "FALSE");
    try t.expect(b.quant(true, "n", b.id("Nat"), b.op(.lt, &.{ b.id("n"), b.int(4) })), "TRUE");
    const pair = b.op(.set_enum, &.{ b.int(1), b.int(2) });
    try t.expect(b.app("Cardinality", &.{b.app("Seq", &.{pair})}), "3");
    try t.expect(b.app("Len", &.{b.op(.tuple, &.{ b.int(1), b.int(2) })}), "2");
}

test "a .cfg override of an unknown operator is a configuration error" {
    var t: TestModel = undefined;
    const b = try t.init();
    const m = b.module_with("M", .{ .extends = &.{"Naturals"} });
    try t.cfg_override(b, "NoSuchOp", "Nat");
    try testing.expectError(error.ConfigFailed, t.env.init_in_place(
        testing.allocator,
        &t.strings,
        &t.store,
        m,
        &t.cfg,
    ));
    t.deinit(false);
}

test "ModelEnv persistent helpers survive reset_scratch" {
    var t: TestModel = undefined;
    const b = try t.init();
    const val = b.def("Val", &.{}, b.id("N"));
    const scaled = b.def("Scaled", &.{"x"}, b.op(.mul, &.{ b.id("N"), b.id("x") }));
    const p_defs: []const DefId = &.{ val, scaled };
    _ = b.module_with("P", .{ .extends = &.{"Naturals"}, .consts = &.{"N"}, .defs = p_defs });
    const j = b.inst("J", "P", &.{}, &.{b.subst("N", b.int(4))}, false);
    _ = b.module_with("Mid", .{ .defs = &.{b.inst_def(j)}, .insts = &.{j} });
    const double = b.def("Double", &.{"n"}, b.op(.mul, &.{ b.id("n"), b.int(2) }));
    const set = b.def("S", &.{}, b.op(.set_enum, &.{ b.int(3), b.int(1), b.int(2) }));
    const live = b.def("Live", &.{}, b.op(.always, &.{b.op(.gt, &.{ b.id("x"), b.int(0) })}));
    const step = b.def("Inc", &.{}, b.op(.eq, &.{ b.primed("x"), b.int(1) }));
    const i = b.inst("I", "P", &.{}, &.{b.subst("N", b.int(3))}, false);
    const ix = b.inst("IX", "P", &.{}, &.{b.subst("N", b.id("x"))}, false);
    const a = b.inst("A", "Mid", &.{}, &.{}, false);
    const m = b.module_with("M", .{
        .extends = &.{"Naturals"},
        .vars = &.{"x"},
        .defs = &.{ double, set, live, step, b.inst_def(i), b.inst_def(ix), b.inst_def(a) },
        .insts = &.{ i, ix, a },
    });
    const k_plus = b.op(.add, &.{ b.id("k"), b.int(1) });
    const pair = b.op(.set_enum, &.{ b.id("k"), b.int(10) });
    const y_def = b.def("y", &.{}, b.int(6));
    const y_times = b.op(.mul, &.{ b.id("y"), b.int(7) });
    try t.start(m);
    defer t.deinit(true);
    const env = &t.env;
    const root = env.root_env();
    const rd = (try env.resolve_def_in_env(root, invalid, b.s("Double"))).?;
    try testing.expectEqual(double, rd.def);
    try testing.expectEqual(@as(u8, 0), rd.level);
    const call = try env.bind_call_args(rd.env, rd.def, root, &.{b.int(21)});
    env.reset_scratch();
    try t.expect_int_in(t.store.defs.items[double].body, call, 42);
    const rs = (try env.resolve_def_in_env(root, b.s("I"), b.s("Scaled"))).?;
    const call2 = try env.bind_call_args(rs.env, rs.def, root, &.{b.int(5)});
    env.reset_scratch();
    try t.expect_int_in(t.store.defs.items[scaled].body, call2, 15);
    const rv = (try env.resolve_def_in_env(root, b.s("A!J"), b.s("Val"))).?;
    env.reset_scratch();
    try t.expect_int_in(t.store.defs.items[val].body, rv.env, 4);
    const levels = [_]struct { alias: StrId, name: []const u8, level: u8 }{
        .{ .alias = invalid, .name = "Live", .level = 3 },
        .{ .alias = invalid, .name = "Inc", .level = 2 },
        .{ .alias = b.s("IX"), .name = "Val", .level = 1 },
        .{ .alias = b.s("I"), .name = "Val", .level = 0 },
    };
    for (levels) |l| {
        const r = (try env.resolve_def_in_env(root, l.alias, b.s(l.name))).?;
        try testing.expectEqual(l.level, r.level);
    }
    try testing.expect(try env.resolve_def_in_env(root, invalid, b.s("x")) == null);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(testing.allocator);
    try env.eval_set_elements(b.id("S"), root, &out);
    try testing.expectEqual(@as(usize, 3), out.items.len);
    try testing.expectEqual(@as(i64, 1), env.pool.int_of(out.items[0]));
    try testing.expectEqual(@as(i64, 3), env.pool.int_of(out.items[2]));
    const kenv = try env.bind_const(root, b.s("k"), out.items[1]);
    env.reset_scratch();
    try t.expect_int_in(k_plus, kenv, 3);
    out.clearRetainingCapacity();
    try env.eval_set_elements(pair, kenv, &out);
    try testing.expectEqual(@as(usize, 2), out.items.len);
    const lenv = try env.bind_let_defs(root, b.defs(&.{y_def}), .{});
    env.reset_scratch();
    try t.expect_int_in(y_times, lenv, 42);
    const ry = (try env.resolve_def_in_env(lenv, invalid, b.s("y"))).?;
    try testing.expectEqual(y_def, ry.def);
    try testing.expect(ry.env < env.cells_frozen);
}

test "check_assumptions covers extended modules and reports FALSE" {
    var t: TestModel = undefined;
    const b = try t.init();
    const helper = b.local_def("Two", &.{}, b.int(2));
    const base_ok: ast.AssumeDecl = .{
        .name = invalid,
        .body = b.op(.eq, &.{ b.op(.add, &.{ b.id("Two"), b.int(1) }), b.int(3) }),
        .is_axiom = false,
        .loc = .{},
    };
    const axiom: ast.AssumeDecl = .{
        .name = invalid,
        .body = b.boolean(false),
        .is_axiom = true,
        .loc = .{},
    };
    _ = b.module_with("Base", .{
        .extends = &.{"Naturals"},
        .defs = &.{helper},
        .assumes = &.{ base_ok, axiom },
    });
    const bad_body = b.op(.lt, &.{ b.id("C"), b.int(0) });
    const bad: ast.AssumeDecl = .{
        .name = invalid,
        .body = bad_body,
        .is_axiom = false,
        .loc = .{},
    };
    const good: ast.AssumeDecl = .{
        .name = invalid,
        .body = b.boolean(true),
        .is_axiom = false,
        .loc = .{},
    };
    const m = b.module_with("M", .{
        .extends = &.{"Base"},
        .consts = &.{"C"},
        .assumes = &.{ good, bad },
    });
    try t.cfg.constants.append(testing.allocator, .{
        .name = b.s("C"),
        .module_name = invalid,
        .kind = .int_val,
        .int_val = 5,
    });
    try t.start(m);
    defer t.deinit(true);
    const fa = (try t.env.check_assumptions()).?;
    try testing.expectEqual(bad_body, fa.node);
    try testing.expect(!fa.errored);
    try testing.expectEqual(@as(u32, 2), fa.index);
}

test "EXTENDS: a LOCAL member of one module does not shadow another module's export" {
    var t: TestModel = undefined;
    const b = try t.init();
    const w1_x = b.local_def("X", &.{}, b.int(1));
    const w1_use = b.def("UseX1", &.{}, b.op(.add, &.{ b.id("X"), b.int(100) }));
    _ = b.module_with("W1", .{ .extends = &.{"Naturals"}, .defs = &.{ w1_x, w1_use } });
    const w2_x = b.def("X", &.{}, b.int(2));
    _ = b.module_with("W2", .{ .defs = &.{w2_x} });
    const m = b.module_with("M", .{ .extends = &.{ "W1", "W2", "Naturals" } });
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.id("X"), "2");
    try t.expect(b.id("UseX1"), "101");
    const sym = t.env.mod_syms.items[m].get(b.s("X")).?;
    try testing.expect(!sym.hidden and sym.id == w2_x);
}

test "streaming ProductCursor and certified PrefixPruner on large function sets" {
    var t: TestModel = undefined;
    const b = try t.init();
    const nodes = b.def("Nodes", &.{}, b.op(.dot_dot, &.{ b.int(1), b.int(4) }));
    const fset = b.op(.fcn_set, &.{ b.id("Nodes"), b.op(.powerset, &.{b.id("Nodes")}) });
    const succ_n = b.n(.{ .fcn_apply = .{ .fcn = b.id("succ"), .args = b.nodes(&.{b.id("n")}) } });
    const card2 = b.op(.eq, &.{ b.app("Cardinality", &.{succ_n}), b.int(2) });
    const pick = b.def("Pick", &.{}, b.n(.{ .choose = .{
        .bound = b.bound(&.{"succ"}, fset),
        .body = b.quant(true, "n", b.id("Nodes"), card2),
    } }));
    const f_x = b.n(.{ .fcn_apply = .{ .fcn = b.id("f"), .args = b.nodes(&.{b.id("x")}) } });
    const ch_x = b.n(.{ .choose = .{
        .bound = b.bound(&.{"y"}, b.id("S")),
        .body = b.boolean(true),
    } });
    const sum_else = b.let_in(
        &.{b.def("x", &.{}, ch_x)},
        b.op(.add, &.{
            f_x,
            b.app("Sum", &.{
                b.id("f"),
                b.op(.set_diff, &.{ b.id("S"), b.op(.set_enum, &.{b.id("x")}) }),
            }),
        }),
    );
    const sum_body = b.n(.{ .if_expr = .{
        .cond = b.op(.eq, &.{ b.id("S"), b.op(.set_enum, &.{}) }),
        .then_br = b.int(0),
        .else_br = sum_else,
    } });
    const sum_def = b.store.add_def(b.gpa, .{
        .name = b.s("Sum"),
        .params = b.params(&.{ "f", "S" }),
        .body = sum_body,
        .is_local = false,
        .is_recursive = true,
        .inst_id = invalid,
        .loc = .{},
    }) catch unreachable;
    const d14 = b.op(.dot_dot, &.{ b.int(1), b.int(4) });
    const r140 = b.op(.dot_dot, &.{ b.int(1), b.int(40) });
    const j_dom = b.op(.dot_dot, &.{ b.op(.add, &.{ b.id("i"), b.int(1) }), b.int(4) });
    const b_i = b.n(.{ .fcn_apply = .{ .fcn = b.id("B"), .args = b.nodes(&.{b.id("i")}) } });
    const b_j = b.n(.{ .fcn_apply = .{ .fcn = b.id("B"), .args = b.nodes(&.{b.id("j")}) } });
    const mono = b.quant(true, "i", d14, b.quant(true, "j", j_dom, b.op(.le, &.{ b_i, b_j })));
    const brk = b.def("Break", &.{}, b.n(.{ .set_filter = .{
        .bound = b.bound(&.{"B"}, b.op(.fcn_set, &.{ d14, r140 })),
        .pred = b.op(.and_op, &.{
            b.op(.eq, &.{ b.app("Sum", &.{ b.id("B"), d14 }), b.int(40) }),
            mono,
        }),
    } }));
    const big_ex = b.def("BigEx", &.{}, b.quant(
        false,
        "k",
        b.op(.dot_dot, &.{ b.int(1), b.int(1_000_000) }),
        b.op(.eq, &.{ b.id("k"), b.int(7) }),
    ));
    const m = b.module_with("M", .{
        .extends = &.{ "Integers", "FiniteSets" },
        .defs = &.{ nodes, pick, sum_def, brk, big_ex },
    });
    try t.start(m);
    defer t.deinit(true);
    try t.expect(b.id("Pick"), "<<{1, 2}, {1, 2}, {1, 2}, {1, 2}>>");
    try t.expect(b.app("Cardinality", &.{b.id("Break")}), "478");
    try t.expect(b.id("BigEx"), "TRUE");
}

test "wave30: constant-op memoization and quantifier scratch rewind bound scratch growth" {
    const gpa = testing.allocator;
    const src =
        \\---- MODULE MemBound ----
        \\EXTENDS Naturals, FiniteSets
        \\Pow(S) == SUBSET S
        \\CountPow(n) == Cardinality(Pow(1..n))
        \\ASSUME \A i \in 1..500 : CountPow(4) = 16 /\ Cardinality({x \in 1..50 : x > i % 5}) > 0
        \\====
    ;
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    const mod = try parser.parse_module(gpa, &strings, &store, src);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, "", &cfg);
    defer cfg.deinit(gpa);
    var env: ModelEnv = undefined;
    try ModelEnv.init_in_place(&env, gpa, &strings, &store, mod, &cfg);
    defer env.deinit();
    env.assume_vm = false;
    try testing.expect((try env.check_assumptions()) == null);
    try testing.expect(env.perm_op_memo.count() >= 1);
    try testing.expect(env.pool.arenas[1].entries.items.len < 65536);
}

test "a recursive LET set referenced twice per level is evaluated once per level" {
    // TC4 of tlaplus/Examples TransitiveClosure: the filter over `S \X S` rewinds its scratch
    // after every element, and each rewind used to drop all LET caches, so `RR` (and with it
    // the whole recursion below) was evaluated again for every element of every level.
    const gpa = testing.allocator;
    const src =
        \\---- MODULE TcFour ----
        \\EXTENDS Naturals, FiniteSets
        \\Support(R) == {r[1] : r \in R} \cup {r[2] : r \in R}
        \\TC4(R) ==
        \\  LET S == Support(R)
        \\      RECURSIVE TCR(_)
        \\      TCR(T) == IF T = {} THEN R
        \\                ELSE LET r == CHOOSE s \in T : TRUE
        \\                         RR == TCR(T \ {r})
        \\                     IN  RR \cup {<<s, t>> \in S \X S :
        \\                                   <<s, r>> \in RR /\ <<r, t>> \in RR}
        \\  IN TCR(S)
        \\ASSUME TC4({<<1, 2>>, <<2, 3>>}) = {<<1, 2>>, <<2, 3>>, <<1, 3>>}
        \\ASSUME \A N \in 0..3 : \A R \in SUBSET ((1..N) \X (1..N)) : R \subseteq TC4(R)
        \\====
    ;
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    const mod = try parser.parse_module(gpa, &strings, &store, src);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, "", &cfg);
    defer cfg.deinit(gpa);
    var env: ModelEnv = undefined;
    try ModelEnv.init_in_place(&env, gpa, &strings, &store, mod, &cfg);
    defer env.deinit();
    const budget: u64 = 2_000_000;
    env.step_budget = budget;
    const failed = try env.check_assumptions();
    const used = budget - env.step_budget.?;
    if (failed != null or used >= budget) std.debug.print("TC4 steps: {d}\n", .{used});
    try testing.expect(failed == null);
    try testing.expect(used < budget);
}
