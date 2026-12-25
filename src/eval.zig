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
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const eval_levels = @import("eval_levels.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const m_init = @import("eval_init.zig");
const m_setup = @import("eval_setup.zig");
const m_setup_syms = @import("eval_setup_syms.zig");
const stdlib = @import("stdlib.zig");
const typecheck = @import("typecheck.zig");
const m_sany_a = @import("eval_sany_a.zig");
const value = @import("value.zig");
const m_sany_b = @import("eval_sany_b.zig");
const m_setup_consts = @import("eval_setup_consts.zig");
const m_setup_spec = @import("eval_setup_spec.zig");
const m_setup_props = @import("eval_setup_props.zig");
const m_resolve = @import("eval_resolve.zig");
const m_resolve_bind = @import("eval_resolve_bind.zig");
const m_subexpr_a = @import("eval_subexpr_a.zig");
const m_subexpr_b = @import("eval_subexpr_b.zig");
const m_machine = @import("eval_machine.zig");
const m_calls_a = @import("eval_calls_a.zig");
const m_calls_b = @import("eval_calls_b.zig");
const m_builtins = @import("eval_builtins.zig");
const m_operators = @import("eval_operators.zig");
const m_fcns = @import("eval_fcns.zig");
const m_binders = @import("eval_binders.zig");
const m_except_lazy = @import("eval_except_lazy.zig");
const m_lazy_drivers = @import("eval_lazy_drivers.zig");
const m_drivers = @import("eval_drivers.zig");
const m_entry = @import("eval_entry.zig");
const m_persist = @import("eval_persist.zig");

pub const ValueId = value.ValueId;
pub const ValuePool = value.ValuePool;
pub const Error = value.Error;

pub const SetupError = error{ ConfigFailed, EvalFailed, OutOfMemory, ParseFailed };

const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const InstId = ast.InstId;
const ModuleId = ast.ModuleId;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;

pub const frames_max: u32 = et.frames_max;
pub const at_name: StrId = et.at_name;
const hops_max: u32 = et.hops_max;

pub const SymKind = et.SymKind;
pub const Sym = et.Sym;
const SymTable = et.SymTable;
const Override = et.Override;
const OpTableEntry = et.OpTableEntry;
pub const Pred = et.Pred;
pub const Action = et.Action;
pub const AssumeFailure = et.AssumeFailure;
const Cell = et.Cell;
const Scope = et.Scope;
const LazyFn = et.LazyFn;
const MemoKey = et.MemoKey;
const MemoVal = et.MemoVal;
const OpMemoKey = et.OpMemoKey;
const OpMemoVal = et.OpMemoVal;
const MemoStat = et.MemoStat;
const EvalMark = et.EvalMark;
const NodeCache = et.NodeCache;
const Frame = et.Frame;
pub const Mode = et.Mode;
const Goal = et.Goal;
const Cp = et.Cp;
const EnabledBind = et.EnabledBind;
const Driver = et.Driver;
pub const RunResult = et.RunResult;

// ==================================================================== ModelEnv

const OpMemoSlot = et.OpMemoSlot;
const OpMemoPending = et.OpMemoPending;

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
    /// Optional Snowcat variable type hints (null when untyped or typecheck had errors).
    var_type_hints: ?typecheck.TypedHints = null,

    const LvlBind = eval_levels.LvlBind;
    const lvl_lookup = eval_levels.lvl_lookup;
    const builtin_index = eval_levels.builtin_index;

    /// Whether the module of instance `inst` exports a definition named `name`.
    pub fn inst_exports(self: *const ModelEnv, inst: InstId, name: StrId) bool {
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

    /// The declarations of module `m` in the table of `into` (`own`: `m` is `into`; otherwise
    /// `into` extends `m` and LOCAL members are hidden).
    /// Matches SANY `SymbolTable.java`: same-kind, same-arity duplicate `VARIABLE`/`CONSTANT`
    /// declarations are accepted; kind/arity mismatches and operator redefinitions fail.
    pub fn check_dup_sym(
        self: *ModelEnv,
        into: ModuleId,
        name: StrId,
        kind: et.SymKind,
        arity: u8,
    ) SetupError!void {
        assert(into < self.mod_syms.items.len);
        assert(name != invalid);
        if (self.mod_syms.items[into].get(name)) |prev| {
            if (prev.hidden) return;
            if ((kind == .variable or kind == .constant) and
                prev.kind == kind and prev.arity == arity) return;
            return self.parse_fail(
                "Multiply-defined symbol {s}.",
                .{self.name_text(name)},
            );
        }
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

    /// True if `name` is a declared VARIABLE already in scope at `use_pos` in module `m0`
    /// Respects TLA+ top-to-bottom order: variables declared later are not yet in scope.
    pub fn var_in_scope_at(self: *const ModelEnv, m0: ModuleId, name: StrId, use_pos: u64) bool {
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

    pub fn validate_inst(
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

    pub fn validate_alias_use(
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

    pub fn validate_inst_call_levels(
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
                if (try self.expr_uses_name(sub.expr, ip.name)) {
                    const al = (try self.eval_level(args[k], invalid, m, params)).level;
                    if (al >= 2) return self.parse_fail(
                        "Level error: variable {s} substituted by action/temporal argument.",
                        .{self.name_text(sub.target)},
                    );
                }
            }
        }
    }

    pub fn resolve_cfg_target(self: *ModelEnv, c: ast.CfgConst) SetupError!?Sym {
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

    /// Iterative inner `MODULE` visibility: walks `parent_module` links without recursion (K10).
    pub fn find_enclosing_sym(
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

    pub const init_in_place = m_init.init_in_place;
    pub const init_in_place_diag = m_init.init_in_place_diag;
    pub const init_in_place_io = m_init.init_in_place_io;
    pub const init_in_place_symbolic = m_init.init_in_place_symbolic;
    pub const init_in_place_seeded = m_init.init_in_place_seeded;
    pub const deinit = m_init.deinit;
    pub const init_worker = m_init.init_worker;
    pub const free_worker_lists = m_init.free_worker_lists;
    pub const deinit_worker = m_init.deinit_worker;
    pub const sync_worker = m_init.sync_worker;
    pub const sync_frozen_slice = m_init.sync_frozen_slice;
    pub const error_text = m_init.error_text;
    pub const ce_clear = m_init.ce_clear;
    pub const ce_push = m_init.ce_push;
    pub const loaded_trace_matches = m_init.loaded_trace_matches;
    pub const var_count = m_init.var_count;
    pub const name_text = m_init.name_text;
    pub const action_params = m_init.action_params;
    pub const node = m_init.node;
    pub const node_ids = m_init.node_ids;
    pub const str_ids = m_init.str_ids;
    pub const def_of = m_init.def_of;
    pub const def_params = m_init.def_params;
    pub const bound_at = m_init.bound_at;
    pub const fail = m_init.fail;
    pub const config_fail = m_init.config_fail;
    pub const undefined_ident = m_init.undefined_ident;
    pub const not_bool = m_init.not_bool;
    pub const want_bool = m_init.want_bool;
    pub const mod_name = m_init.mod_name;
    pub const new_cell = m_setup.new_cell;
    pub const bind = m_setup.bind;
    pub const bind_val = m_setup.bind_val;
    pub const new_scope = m_setup.new_scope;
    pub const scope_of = m_setup.scope_of;
    pub const root_env = m_setup.root_env;
    pub const lookup_local = m_setup.lookup_local;
    pub const lookup_unoverridden_def = m_setup.lookup_unoverridden_def;
    pub const setup = m_setup.setup;
    pub const check_int_literals = m_setup.check_int_literals;
    pub const setup_modules = m_setup.setup_modules;
    pub const setup_owners = m_setup.setup_owners;
    pub const setup_builtins = m_setup.setup_builtins;
    pub const module_by_name = m_setup.module_by_name;
    pub const note_shadowed = m_setup.note_shadowed;
    pub const mark_reachable_modules = m_setup.mark_reachable_modules;
    pub const enqueue_mod_deps = m_setup.enqueue_mod_deps;
    pub const scan_let_insts = m_setup.scan_let_insts;
    pub const enqueue_mod_name = m_setup.enqueue_mod_name;
    pub const build_all_syms = m_setup.build_all_syms;
    pub const ext_closure = m_setup.ext_closure;
    pub const inst_target = m_setup.inst_target;
    pub const module_instances_child = m_setup.module_instances_child;
    pub const imports_ready = m_setup.imports_ready;
    pub const build_syms = m_setup_syms.build_syms;
    pub const check_redefinitions = m_setup_syms.check_redefinitions;
    pub const exports_def = m_setup_syms.exports_def;
    pub const redefined = m_setup_syms.redefined;
    pub const note_std = m_setup_syms.note_std;
    pub const put_new = m_setup_syms.put_new;
    pub const add_own_syms = m_setup_syms.add_own_syms;
    pub const add_inst_imports = m_setup_syms.add_inst_imports;
    pub const scope_find = m_setup_syms.scope_find;
    pub const scope_keep = m_setup_syms.scope_keep;
    pub const setup_inst_scopes = m_setup_syms.setup_inst_scopes;
    pub const open_scope = m_setup_syms.open_scope;
    pub const sym_inst = m_setup_syms.sym_inst;
    pub const home_scope = m_setup_syms.home_scope;
    pub const inst_scope = m_setup_syms.inst_scope;
    pub const import_scope = m_setup_syms.import_scope;
    pub const node_children = m_setup_syms.node_children;
    pub const lvl_push_bind = m_setup_syms.lvl_push_bind;
    pub const eval_level = m_setup_syms.eval_level;
    pub const eval_level_opts = m_setup_syms.eval_level_opts;
    pub const alias_module = m_setup_syms.alias_module;
    pub const setup_levels = m_setup_syms.setup_levels;
    pub const node_level_in_env = m_setup_syms.node_level_in_env;
    pub const level_of = m_setup_syms.level_of;
    pub const def_level_in = m_setup_syms.def_level_in;
    pub const HostEnvBinding = m_setup_syms.HostEnvBinding;
    pub const canonicalize_host_env = m_setup_syms.canonicalize_host_env;
    pub const parse_fail = m_sany_a.parse_fail;
    pub const validate_static_semantics = m_sany_a.validate_static_semantics;
    pub const validate_def_params = m_sany_a.validate_def_params;
    pub const const_arity = m_sany_a.const_arity;
    pub const is_non_leibniz_expr = m_sany_a.is_non_leibniz_expr;
    pub const alias_non_leibniz = m_sany_a.alias_non_leibniz;
    pub const node_non_leibniz = m_sany_a.node_non_leibniz;
    pub const SemItem = m_sany_a.SemItem;
    pub const validate_expr = m_sany_a.validate_expr;
    pub const validate_expr_step = m_sany_a.validate_expr_step;
    pub const validate_except_node = m_sany_a.validate_except_node;
    pub const contains_label = m_sany_a.contains_label;
    pub const validate_let_node = m_sany_a.validate_let_node;
    pub const validate_quant_node = m_sany_a.validate_quant_node;
    pub const sem_push_binders = m_sany_a.sem_push_binders;
    pub const sem_push_tquant = m_sany_a.sem_push_tquant;
    pub const sem_push_lambda = m_sany_a.sem_push_lambda;
    pub const sem_push_bounds = m_sany_b.sem_push_bounds;
    pub const sem_push_bound1 = m_sany_b.sem_push_bound1;
    pub const sem_bind_names = m_sany_b.sem_bind_names;
    pub const is_module_builtin = m_sany_b.is_module_builtin;
    pub const is_module_community_op = m_sany_b.is_module_community_op;
    pub const validate_ident_use = m_sany_b.validate_ident_use;
    pub const expr_uses_name = m_sany_b.expr_uses_name;
    pub const validate_op_node = m_sany_b.validate_op_node;
    pub const check_box_diamond_arg = m_sany_b.check_box_diamond_arg;
    pub const setup_vars = m_sany_b.setup_vars;
    pub const declared_vars = m_sany_b.declared_vars;
    pub const setup_constants = m_setup_consts.setup_constants;
    pub const check_missing_constants = m_setup_consts.check_missing_constants;
    pub const apply_cfg_op_tables = m_setup_consts.apply_cfg_op_tables;
    pub const cfg_item_val = m_setup_consts.cfg_item_val;
    pub const eval_const_overrides = m_setup_consts.eval_const_overrides;
    pub const names_constant = m_setup_consts.names_constant;
    pub const apply_constant_aliases = m_setup_consts.apply_constant_aliases;
    pub const apply_cfg_constant = m_setup_consts.apply_cfg_constant;
    pub const apply_cfg_constant_as = m_setup_consts.apply_cfg_constant_as;
    pub const cfg_override_target = m_setup_consts.cfg_override_target;
    pub const cfg_value = m_setup_consts.cfg_value;
    pub const cfg_set = m_setup_consts.cfg_set;
    pub const root_def = m_setup_consts.root_def;
    pub const require_nullary_root_def = m_setup_consts.require_nullary_root_def;
    pub const setup_spec = m_setup_consts.setup_spec;
    pub const process_spec = m_setup_consts.process_spec;
    pub const spec_const_or_init = m_setup_consts.spec_const_or_init;
    pub const spec_conjunct = m_setup_spec.spec_conjunct;
    pub const check_box_subscript = m_setup_spec.check_box_subscript;
    pub const Expansion = m_setup_spec.Expansion;
    pub const expand_def_res = m_setup_spec.expand_def_res;
    pub const split_next = m_setup_spec.split_next;
    pub const split_one = m_setup_spec.split_one;
    pub const split_exists = m_setup_spec.split_exists;
    pub const symbolic_skip_exists_split = m_setup_spec.symbolic_skip_exists_split;
    pub const all_bindings = m_setup_spec.all_bindings;
    pub const add_action = m_setup_spec.add_action;
    pub const param_text = m_setup_spec.param_text;
    pub const check_const_pred = m_setup_spec.check_const_pred;
    pub const named_pred = m_setup_spec.named_pred;
    pub const setup_named_preds = m_setup_spec.setup_named_preds;
    pub const resolve_theorem_prop = m_setup_spec.resolve_theorem_prop;
    pub const theorem_lhs_matches_spec = m_setup_spec.theorem_lhs_matches_spec;
    pub const has_non_identity_substs = m_setup_spec.has_non_identity_substs;
    pub const is_spec_like_ident = m_setup_spec.is_spec_like_ident;
    pub const setup_properties = m_setup_spec.setup_properties;
    pub const setup_property_one = m_setup_props.setup_property_one;
    pub const property_part = m_setup_props.property_part;
    pub const property_part_expand = m_setup_props.property_part_expand;
    pub const property_leaf = m_setup_props.property_leaf;
    pub const property_part_op = m_setup_props.property_part_op;
    pub const unroll_prop_forall = m_setup_props.unroll_prop_forall;
    pub const freeze = m_setup_props.freeze;
    pub const bind_frozen_val = m_setup_props.bind_frozen_val;
    pub const sync_node_cache = m_setup_props.sync_node_cache;
    pub const install_auto_symmetry = m_setup_props.install_auto_symmetry;
    pub const reset_scratch = m_setup_props.reset_scratch;
    pub const ReuseSnapshot = m_setup_props.ReuseSnapshot;
    pub const capture_reuse_snapshot = m_setup_props.capture_reuse_snapshot;
    pub const restore_reuse_snapshot = m_setup_props.restore_reuse_snapshot;
    pub const ScratchMark = m_setup_props.ScratchMark;
    pub const mark_scratch = m_setup_props.mark_scratch;
    pub const restore_scratch_env = m_setup_props.restore_scratch_env;
    pub const can_rewind_eval = m_setup_props.can_rewind_eval;
    pub const push_eval_mark = m_setup_props.push_eval_mark;
    pub const pop_eval_mark = m_setup_props.pop_eval_mark;
    pub const unwind_eval_marks = m_setup_props.unwind_eval_marks;
    pub const rewind_to_state = m_setup_props.rewind_to_state;
    pub const pin_marks_for_cache = m_setup_props.pin_marks_for_cache;
    pub const advance_pinned_mark = m_setup_props.advance_pinned_mark;
    pub const rewind_mark_if_large = m_setup_props.rewind_mark_if_large;
    pub const maybe_rewind_quant_mark = m_setup_props.maybe_rewind_quant_mark;
    pub const abort = m_resolve.abort;
    pub const ResKind = m_resolve.ResKind;
    pub const Res = m_resolve.Res;
    pub const rm_run = m_resolve.rm_run;
    pub const rm_run_stack = m_resolve.rm_run_stack;
    pub const rm_step = m_resolve.rm_step;
    pub const rm_ref = m_resolve.rm_ref;
    pub const rm_binds = m_resolve.rm_binds;
    pub const src_next = m_resolve.src_next;
    pub const in_instance = m_resolve.in_instance;
    pub const env_std_mask = m_resolve.env_std_mask;
    pub const resolve = m_resolve.resolve;
    pub const scope_res = m_resolve.scope_res;
    pub const enclosing_scope_for = m_resolve.enclosing_scope_for;
    pub const builtin_res = m_resolve.builtin_res;
    pub const over_scope = m_resolve.over_scope;
    pub const over_env = m_resolve.over_env;
    pub const resolve_ref = m_resolve.resolve_ref;
    pub const resolve_ref_cutoff = m_resolve.resolve_ref_cutoff;
    pub const is_enabled_cutoff = m_resolve_bind.is_enabled_cutoff;
    pub const enabled_cutoff_driver = m_resolve_bind.enabled_cutoff_driver;
    pub const lookup_enabled = m_resolve_bind.lookup_enabled;
    pub const subst_res = m_resolve_bind.subst_res;
    pub const alias_target = m_resolve_bind.alias_target;
    pub const alias_frame = m_resolve_bind.alias_frame;
    pub const alias_open = m_resolve_bind.alias_open;
    pub const label_frame = m_resolve_bind.label_frame;
    pub const try_named_inst = m_resolve_bind.try_named_inst;
    pub const try_scope_inst = m_resolve_bind.try_scope_inst;
    pub const alias_label = m_resolve_bind.alias_label;
    pub const subst_of = m_resolve_bind.subst_of;
    pub const bind_args = m_resolve_bind.bind_args;
    pub const bind_arg = m_resolve_bind.bind_arg;
    pub const bind_value_arg = m_resolve_bind.bind_value_arg;
    pub const bind_op_arg = m_resolve_bind.bind_op_arg;
    pub const bind_op_pre = m_resolve_bind.bind_op_pre;
    pub const bind_op_res = m_resolve_bind.bind_op_res;
    pub const override_applies = m_resolve_bind.override_applies;
    pub const res_override_in = m_resolve_bind.res_override_in;
    pub const resolve_subexpr = m_subexpr_a.resolve_subexpr;
    pub const resolve_subexpr_apply = m_subexpr_a.resolve_subexpr_apply;
    pub const subexpr_chain = m_subexpr_a.subexpr_chain;
    pub const subexpr_apply_chain = m_subexpr_a.subexpr_apply_chain;
    pub const subexpr_start = m_subexpr_a.subexpr_start;
    pub const subexpr_start_exp = m_subexpr_a.subexpr_start_exp;
    pub const subexpr_start_alias = m_subexpr_a.subexpr_start_alias;
    pub const subexpr_start_label_chain = m_subexpr_a.subexpr_start_label_chain;
    pub const subexpr_start_def = m_subexpr_a.subexpr_start_def;
    pub const rm_start_def = m_subexpr_a.rm_start_def;
    pub const subexpr_bind_one = m_subexpr_a.subexpr_bind_one;
    pub const subexpr_step = m_subexpr_a.subexpr_step;
    pub const subexpr_struct_part = m_subexpr_a.subexpr_struct_part;
    pub const subexpr_case_arm = m_subexpr_a.subexpr_case_arm;
    pub const subexpr_case_part = m_subexpr_a.subexpr_case_part;
    pub const subexpr_child = m_subexpr_b.subexpr_child;
    pub const subexpr_right = m_subexpr_b.subexpr_right;
    pub const subexpr_bind_node = m_subexpr_b.subexpr_bind_node;
    pub const bound_var_names = m_subexpr_b.bound_var_names;
    pub const single_bound_names = m_subexpr_b.single_bound_names;
    pub const subexpr_find_name = m_subexpr_b.subexpr_find_name;
    pub const rm_find_name = m_subexpr_b.rm_find_name;
    pub const subexpr_push_children = m_subexpr_b.subexpr_push_children;
    pub const subexpr_search_label = m_subexpr_b.subexpr_search_label;
    pub const bind_let = m_subexpr_b.bind_let;
    pub const bind_let_insts = m_subexpr_b.bind_let_insts;
    pub const bind_let_impl = m_subexpr_b.bind_let_impl;
    pub const let_def_inst = m_subexpr_b.let_def_inst;
    pub const add_binders = m_subexpr_b.add_binders;
    pub const binders_start = m_subexpr_b.binders_start;
    pub const binders_next = m_subexpr_b.binders_next;
    pub const binder_value = m_subexpr_b.binder_value;
    pub const binders_env = m_subexpr_b.binders_env;
    pub const bind_tuple = m_subexpr_b.bind_tuple;
    pub const push_overflow = m_machine.push_overflow;
    pub const push = m_machine.push;
    pub const push_eval_mode = m_machine.push_eval_mode;
    pub const push_eval = m_machine.push_eval;
    pub const push_op = m_machine.push_op;
    pub const top = m_machine.top;
    pub const take = m_machine.take;
    pub const finish = m_machine.finish;
    pub const run = m_machine.run;
    pub const catch_assert_error = m_machine.catch_assert_error;
    pub const step = m_machine.step;
    pub const eval = m_machine.eval;
    pub const step_eval = m_machine.step_eval;
    pub const temporal_error = m_machine.temporal_error;
    pub const collect = m_machine.collect;
    pub const collect_lazy_force = m_machine.collect_lazy_force;
    pub const collect_lazy = m_machine.collect_lazy;
    pub const args_slice = m_machine.args_slice;
    pub const ev_name = m_machine.ev_name;
    pub const alias_head_id = m_machine.alias_head_id;
    pub const ev_cached_node = m_machine.ev_cached_node;
    pub const cache_node_res = m_machine.cache_node_res;
    pub const fill_def_cache = m_machine.fill_def_cache;
    pub const fill_override_cache = m_calls_a.fill_override_cache;
    pub const ev_res = m_calls_a.ev_res;
    pub const not_operator = m_calls_a.not_operator;
    pub const ev_name_done = m_calls_a.ev_name_done;
    pub const cache_valid = m_calls_a.cache_valid;
    pub const store_cell_cache = m_calls_a.store_cell_cache;
    pub const store_frozen_cell_cache = m_calls_a.store_frozen_cell_cache;
    pub const store_def_cache = m_calls_a.store_def_cache;
    pub const push_body = m_calls_a.push_body;
    pub const ev_local = m_calls_a.ev_local;
    pub const strict_step_apply = m_calls_a.strict_step_apply;
    pub const is_let_fcn_node = m_calls_a.is_let_fcn_node;
    pub const strict_step_node = m_calls_a.strict_step_node;
    pub const get_def_strict_mask = m_calls_a.get_def_strict_mask;
    pub const arg_is_eager_safe = m_calls_a.arg_is_eager_safe;
    pub const can_memo_def_entry = m_calls_a.can_memo_def_entry;
    pub const probe_op_memo = m_calls_a.probe_op_memo;
    pub const step_memo_user_def = m_calls_a.step_memo_user_def;
    pub const store_op_memo = m_calls_b.store_op_memo;
    pub const call_user_def = m_calls_b.call_user_def;
    pub const can_memo_const_call = m_calls_b.can_memo_const_call;
    pub const start_memo_call = m_calls_b.start_memo_call;
    pub const memo_val_small = m_calls_b.memo_val_small;
    pub const note_memo_probe = m_calls_b.note_memo_probe;
    pub const memo_args_hash = m_calls_b.memo_args_hash;
    pub const memo_lookup = m_calls_b.memo_lookup;
    pub const memo_store = m_calls_b.memo_store;
    pub const step_memo_call = m_calls_b.step_memo_call;
    pub const call_lambda = m_calls_b.call_lambda;
    pub const cache_usable = m_calls_b.cache_usable;
    pub const is_small_const_interval_fcn = m_calls_b.is_small_const_interval_fcn;
    pub const ev_def_call = m_calls_b.ev_def_call;
    pub const ev_def_call_const_ir = m_calls_b.ev_def_call_const_ir;
    pub const ev_def_call_no_over = m_calls_b.ev_def_call_no_over;
    pub const ev_override = m_calls_b.ev_override;
    pub const ev_op_table = m_calls_b.ev_op_table;
    pub const read_var = m_calls_b.read_var;
    pub const ev_variable = m_calls_b.ev_variable;
    pub const ev_constant = m_calls_b.ev_constant;
    pub const ev_builtin = m_builtins.ev_builtin;
    pub const ev_tlc_cache = m_builtins.ev_tlc_cache;
    pub const ev_assert_error = m_builtins.ev_assert_error;
    pub const call_builtin = m_builtins.call_builtin;
    pub const start_ho = m_builtins.start_ho;
    pub const step_ho = m_builtins.step_ho;
    pub const step_call_op = m_builtins.step_call_op;
    pub const bind_and_eval_params = m_builtins.bind_and_eval_params;
    pub const ev_apply_expr = m_builtins.ev_apply_expr;
    pub const find_shadowed_op = m_builtins.find_shadowed_op;
    pub const ev_op = m_builtins.ev_op;
    pub const ev_big_union = m_builtins.ev_big_union;
    pub const maybe_set_filter_bin = m_builtins.maybe_set_filter_bin;
    pub const scan_set_membership = m_builtins.scan_set_membership;
    pub const step_set_filter_bin = m_builtins.step_set_filter_bin;
    pub const op_values = m_builtins.op_values;
    pub const copy_vals = m_builtins.copy_vals;
    pub const set_op1 = m_operators.set_op1;
    pub const cross = m_operators.cross;
    pub const fcn_set = m_operators.fcn_set;
    pub const ev_junction = m_operators.ev_junction;
    pub const ev_implies = m_operators.ev_implies;
    pub const ev_membership = m_operators.ev_membership;
    pub const push_filter_pred = m_operators.push_filter_pred;
    pub const push_mem_resumed = m_operators.push_mem_resumed;
    pub const step_mem = m_operators.step_mem;
    pub const ev_subseteq = m_operators.ev_subseteq;
    pub const bind_bound = m_operators.bind_bound;
    pub const save_ctx = m_operators.save_ctx;
    pub const restore_ctx = m_operators.restore_ctx;
    pub const enter_primed = m_operators.enter_primed;
    pub const ev_prime = m_operators.ev_prime;
    pub const push_unch = m_operators.push_unch;
    pub const step_unch = m_operators.step_unch;
    pub const ev_act = m_operators.ev_act;
    pub const ev_enabled = m_operators.ev_enabled;
    pub const bump_epoch = m_operators.bump_epoch;
    pub const alloc_cdot_buf = m_operators.alloc_cdot_buf;
    pub const truncate_cdot_bufs = m_operators.truncate_cdot_bufs;
    pub const ev_cdot = m_operators.ev_cdot;
    pub const step_cdot_eval = m_operators.step_cdot_eval;
    pub const ev_domain = m_operators.ev_domain;
    pub const ev_fcn_apply = m_fcns.ev_fcn_apply;
    pub const push_apply_lazy = m_fcns.push_apply_lazy;
    pub const ev_field = m_fcns.ev_field;
    pub const ev_if = m_fcns.ev_if;
    pub const ev_case = m_fcns.ev_case;
    pub const ev_record = m_fcns.ev_record;
    pub const ev_record_set = m_fcns.ev_record_set;
    pub const eval_bound_sets = m_fcns.eval_bound_sets;
    pub const push_cursor = m_fcns.push_cursor;
    pub const pop_cursor = m_fcns.pop_cursor;
    pub const eval_const_simple = m_fcns.eval_const_simple;
    pub const const_ident_val = m_fcns.const_ident_val;
    pub const step_const_op = m_fcns.step_const_op;
    pub const is_ident = m_fcns.is_ident;
    pub const is_fcn_at = m_fcns.is_fcn_at;
    pub const flatten_conjs = m_fcns.flatten_conjs;
    pub const extract_prefix_prune = m_fcns.extract_prefix_prune;
    pub const int_product_shape = m_fcns.int_product_shape;
    pub const filter_prefers_stream = m_fcns.filter_prefers_stream;
    pub const ev_quant = m_binders.ev_quant;
    pub const eval_bound_set_step0 = m_binders.eval_bound_set_step0;
    pub const init_quant_or_choose_stream = m_binders.init_quant_or_choose_stream;
    pub const ev_quant_single = m_binders.ev_quant_single;
    pub const ev_choose = m_binders.ev_choose;
    pub const choose_empty_fail = m_binders.choose_empty_fail;
    pub const can_stream_union = m_binders.can_stream_union;
    pub const set_filter_open_part = m_binders.set_filter_open_part;
    pub const set_filter_next = m_binders.set_filter_next;
    pub const ev_set_filter = m_binders.ev_set_filter;
    pub const ev_set_filter_init = m_binders.ev_set_filter_init;
    pub const filter_skip_arity = m_binders.filter_skip_arity;
    pub const is_tuple_of_other_len = m_binders.is_tuple_of_other_len;
    pub const set_filter_note_keep = m_binders.set_filter_note_keep;
    pub const set_filter_rewind = m_binders.set_filter_rewind;
    pub const ev_set_map = m_binders.ev_set_map;
    pub const trim_lazy_vals = m_binders.trim_lazy_vals;
    pub const snapshot_lazy_state = m_binders.snapshot_lazy_state;
    pub const lazy_handle = m_binders.lazy_handle;
    pub const ev_lazy_fcn_def = m_binders.ev_lazy_fcn_def;
    pub const ev_fcn_def = m_except_lazy.ev_fcn_def;
    pub const binders_key = m_except_lazy.binders_key;
    pub const ev_except = m_except_lazy.ev_except;
    pub const except_descend = m_except_lazy.except_descend;
    pub const except_skip = m_except_lazy.except_skip;
    pub const except_value = m_except_lazy.except_value;
    pub const except_rebuild = m_except_lazy.except_rebuild;
    pub const lazy_override = m_except_lazy.lazy_override;
    pub const lazy_parts = m_except_lazy.lazy_parts;
    pub const lazy_sets = m_except_lazy.lazy_sets;
    pub const lazy_positions = m_except_lazy.lazy_positions;
    pub const mk_int_lit = m_except_lazy.mk_int_lit;
    pub const is_domain_apply = m_except_lazy.is_domain_apply;
    pub const step_force_compound = m_except_lazy.step_force_compound;
    pub const step_force_filter = m_except_lazy.step_force_filter;
    pub const step_force = m_except_lazy.step_force;
    pub const step_apply_lazy = m_except_lazy.step_apply_lazy;
    pub const lazy_apply_enter = m_except_lazy.lazy_apply_enter;
    pub const lazy_prepare_dom = m_lazy_drivers.lazy_prepare_dom;
    pub const lazy_check_dom = m_lazy_drivers.lazy_check_dom;
    pub const lazy_override_lookup = m_lazy_drivers.lazy_override_lookup;
    pub const lazy_lookup = m_lazy_drivers.lazy_lookup;
    pub const memo_put = m_lazy_drivers.memo_put;
    pub const lazy_bind = m_lazy_drivers.lazy_bind;
    pub const begin_lazy_not_in_domain = m_lazy_drivers.begin_lazy_not_in_domain;
    pub const lazy_not_in_domain_fmt = m_lazy_drivers.lazy_not_in_domain_fmt;
    pub const not_in_domain = m_lazy_drivers.not_in_domain;
    pub const cons_goal = m_lazy_drivers.cons_goal;
    pub const trail_len = m_lazy_drivers.trail_len;
    pub const start_driver_goals = m_lazy_drivers.start_driver_goals;
    pub const start_cdot_lhs = m_lazy_drivers.start_cdot_lhs;
    pub const start_driver = m_lazy_drivers.start_driver;
    pub const drv = m_lazy_drivers.drv;
    pub const step_driver = m_lazy_drivers.step_driver;
    pub const drv_wait = m_lazy_drivers.drv_wait;
    pub const drv_test = m_lazy_drivers.drv_test;
    pub const drv_prepend = m_lazy_drivers.drv_prepend;
    pub const drv_prepend_all = m_lazy_drivers.drv_prepend_all;
    pub const new_cp = m_lazy_drivers.new_cp;
    pub const pop_cp = m_lazy_drivers.pop_cp;
    pub const maybe_rewind_cp_mark = m_lazy_drivers.maybe_rewind_cp_mark;
    pub const cp_here = m_lazy_drivers.cp_here;
    pub const drv_goal = m_lazy_drivers.drv_goal;
    pub const drv_pend = m_lazy_drivers.drv_pend;
    pub const drv_op = m_lazy_drivers.drv_op;
    pub const drv_fail = m_lazy_drivers.drv_fail;
    pub const drv_case = m_drivers.drv_case;
    pub const drv_next_bound = m_drivers.drv_next_bound;
    pub const expand_goal = m_drivers.expand_goal;
    pub const expand_step = m_drivers.expand_step;
    pub const expand_local = m_drivers.expand_local;
    pub const expand_lambda = m_drivers.expand_lambda;
    pub const drv_pending = m_drivers.drv_pending;
    pub const drv_start_cdot = m_drivers.drv_start_cdot;
    pub const drv_cdot_start_rhs = m_drivers.drv_cdot_start_rhs;
    pub const drv_fcn_apply_done = m_drivers.drv_fcn_apply_done;
    pub const drv_assign = m_drivers.drv_assign;
    pub const drv_choose_elem = m_drivers.drv_choose_elem;
    pub const drv_bound_done = m_drivers.drv_bound_done;
    pub const drv_forall = m_drivers.drv_forall;
    pub const drv_unchanged = m_drivers.drv_unchanged;
    pub const target_var = m_drivers.target_var;
    pub const primed_var_name = m_drivers.primed_var_name;
    pub const as_var = m_drivers.as_var;
    pub const as_var_name = m_drivers.as_var_name;
    pub const drv_solution = m_entry.drv_solution;
    pub const incomplete = m_entry.incomplete;
    pub const undo_trail = m_entry.undo_trail;
    pub const drv_backtrack = m_entry.drv_backtrack;
    pub const drv_resume_cp = m_entry.drv_resume_cp;
    pub const drv_done = m_entry.drv_done;
    pub const drv_cleanup = m_entry.drv_cleanup;
    pub const load_state = m_entry.load_state;
    pub const begin_eval = m_entry.begin_eval;
    pub const eval_init = m_entry.eval_init;
    pub const eval_init_limit = m_entry.eval_init_limit;
    pub const eval_next = m_entry.eval_next;
    pub const eval_next_one = m_entry.eval_next_one;
    pub const collect_solutions = m_entry.collect_solutions;
    pub const eval_pred = m_entry.eval_pred;
    pub const eval_value = m_entry.eval_value;
    pub const eval_const_bounded = m_entry.eval_const_bounded;
    pub const check_assumptions = m_entry.check_assumptions;
    pub const check_assumption = m_entry.check_assumption;
    pub const assumption_holds_vm = m_entry.assumption_holds_vm;
    pub const assume_modules = m_entry.assume_modules;
    pub const ResolvedDef = m_persist.ResolvedDef;
    pub const bind_const = m_persist.bind_const;
    pub const bind_let_defs = m_persist.bind_let_defs;
    pub const resolve_def_in_env = m_persist.resolve_def_in_env;
    pub const resolve_unchanged_vars = m_persist.resolve_unchanged_vars;
    pub const bind_call_args = m_persist.bind_call_args;
    pub const eval_set_elements = m_persist.eval_set_elements;
    pub const begin_persistent = m_persist.begin_persistent;
    pub const end_persistent = m_persist.end_persistent;
    pub const loc_text = m_persist.loc_text;
};

// ==================================================================== test support
// ==================================================================== test support

/// Builds `AstStore` modules by hand (tests here and in general_bfs.zig).
pub const TestBuilder = @import("eval_test_builder.zig").TestBuilder;

test {
    _ = @import("eval_tests_a.zig");
    _ = @import("eval_tests_b.zig");
}
