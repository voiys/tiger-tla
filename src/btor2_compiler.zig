//! `ModelCompiler` core: Init/Next compilation state (methods in `btor2_compile_*`).
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const btor2_builder = @import("btor2_builder.zig");
const btor2_compile_branch = @import("btor2_compile_branch.zig");
const btor2_compile_state = @import("btor2_compile_state.zig");
const btor2_schema = @import("btor2_schema.zig");
const btor2_types = @import("btor2_types.zig");
const eval = @import("eval.zig");
const eval_persist = @import("eval_persist.zig");
const intern = @import("intern.zig");

const Allocator = std.mem.Allocator;
const BtorBuilder = btor2_builder.BtorBuilder;
const BtorError = btor2_types.BtorError;
const ExportOptions = btor2_types.ExportOptions;
const ExportedModel = btor2_types.ExportedModel;
const LocalBind = btor2_types.LocalBind;
const ModelEnv = eval.ModelEnv;
const ModelSchema = btor2_schema.ModelSchema;
const NodeId = ast.NodeId;
const SymVal = btor2_types.SymVal;
const build_schema = btor2_schema.build_schema;
const invalid = intern.invalid_id;

// ==================================================================== Model compiler (Init/Next)

const ActionBranch = struct {
    /// Enabledness of the branch itself (CONSTRAINT never folds in here; see `expand_nid`).
    guard: u32,
    assigned: u64,
    next_vals: []SymVal,
    /// Conjunction of the ACTION_CONSTRAINTs over (current, this branch's successor).
    ac_ok: u32 = 0,
};

pub const BranchWork = struct {
    goals: []const GoalItem,
    guard: u32,
    assigned: u64,
    next_vals: []SymVal,
    deferred_primed: []const GoalItem = &.{},
    locals: []const LocalBind = &.{},
    call_depth: u8 = 0,
};

pub const GoalItem = struct {
    node: NodeId,
    env: u32,
};

pub const ModelCompiler = struct {
    gpa: Allocator,
    arena: Allocator,
    env: *ModelEnv,
    opts: ExportOptions,
    schema: ModelSchema,
    b: BtorBuilder,
    use_init_done: bool = false,
    init_done_idx: u32 = invalid,
    init_done_nid: u32 = 0,
    cur_vars: []SymVal = &.{},
    init_vars: []SymVal = &.{},
    branches: std.ArrayList(ActionBranch) = .empty,
    has_nondet_input: bool = false,
    nondet_counter: u32 = 0,
    /// TLC semantics: a state is expanded only when it is "in the model", i.e. it satisfies
    /// every CONSTRAINT and was reached by a step satisfying every ACTION_CONSTRAINT. States
    /// outside the model are still reachable (generated) and checked against invariants.
    expand_nid: u32 = 0,
    ac_ok_idx: u32 = invalid,
    ac_ok_nid: u32 = 0,

    pub const SymPair = struct { cur: SymVal, init: SymVal };

    // ---- Next action branch compilation (zero recursion) ----

    pub const GuardedSym = struct { val: SymVal, guard: u32 };

    // ---- emit transitions & bad properties ----

    const compile = btor2_compile_state.compile;
    pub const new_lowerer = btor2_compile_state.new_lowerer;
    pub const emit_expand_gate = btor2_compile_state.emit_expand_gate;
    pub const probe_singleton_init = btor2_compile_state.probe_singleton_init;
    pub const allocate_states = btor2_compile_state.allocate_states;
    pub const alloc_var_states = btor2_compile_state.alloc_var_states;
    pub const alloc_scalar_state = btor2_compile_state.alloc_scalar_state;
    pub const scalar_nid_to_sym = btor2_compile_state.scalar_nid_to_sym;
    pub const encode_const_scalar = btor2_compile_state.encode_const_scalar;
    pub const alloc_fcn_states = btor2_compile_state.alloc_fcn_states;
    pub const alloc_rec_states = btor2_compile_state.alloc_rec_states;
    pub const alloc_seq_states = btor2_compile_state.alloc_seq_states;
    pub const default_scalar_val = btor2_compile_state.default_scalar_val;
    pub const emit_symbolic_init = btor2_compile_state.emit_symbolic_init;
    pub const emit_domain_constraints = btor2_compile_state.emit_domain_constraints;
    pub const compile_actions = btor2_compile_branch.compile_actions;
    pub const finish_branch = btor2_compile_branch.finish_branch;
    pub const step_branch = btor2_compile_branch.step_branch;
    pub const step_branch_op = btor2_compile_branch.step_branch_op;
    pub const step_branch_ident = btor2_compile_branch.step_branch_ident;
    pub const step_branch_apply = btor2_compile_branch.step_branch_apply;
    pub const step_branch_if = btor2_compile_branch.step_branch_if;
    pub const step_branch_quant = btor2_compile_branch.step_branch_quant;
    pub const step_branch_unchanged = btor2_compile_branch.step_branch_unchanged;
    pub const try_primed_assign = btor2_compile_branch.try_primed_assign;
    pub const bind_primed = btor2_compile_branch.bind_primed;
    pub const try_primed_in_set = btor2_compile_branch.try_primed_in_set;
    pub const alloc_nondet_var_val = btor2_compile_branch.alloc_nondet_var_val;
    pub const coerce_to_var_domain = btor2_compile_branch.coerce_to_var_domain;
    pub const coerce_scalar = btor2_compile_branch.coerce_scalar;
    pub const step_branch_guard = btor2_compile_branch.step_branch_guard;
    pub const branch_lowerer = btor2_compile_branch.branch_lowerer;
    pub const push_prepend = btor2_compile_branch.push_prepend;
    pub const emit_transitions = btor2_compile_state.emit_transitions;
    pub const emit_ac_ok_next = btor2_compile_state.emit_ac_ok_next;
    pub const flatten_state_nids = btor2_compile_state.flatten_state_nids;
    pub const sym_to_raw_nid = btor2_compile_state.sym_to_raw_nid;
    pub const emit_bad_properties = btor2_compile_state.emit_bad_properties;
};

pub fn export_model(gpa: Allocator, env: *ModelEnv, opts: ExportOptions) BtorError!ExportedModel {
    assert(env.frozen);
    assert(opts.max_nodes >= 64);
    if (env.var_count() == 0 or env.var_count() > 64) return error.Unsupported;
    if (env.actions.items.len == 0) return error.Unsupported;
    const pmark = eval_persist.mark_persist(env);
    defer eval_persist.restore_persist(env, pmark);
    const arena = try gpa.create(std.heap.ArenaAllocator);
    errdefer gpa.destroy(arena);
    arena.* = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const alloc = arena.allocator();
    const schema = try build_schema(gpa, alloc, env);
    var compiler: ModelCompiler = .{
        .gpa = gpa,
        .arena = alloc,
        .env = env,
        .opts = opts,
        .schema = schema,
        .b = try BtorBuilder.init(alloc, opts.max_nodes),
    };
    try compiler.compile();
    const mod_name = env.name_text(env.store.modules.items[env.root_module].name);
    const act_cnt: u32 = @intCast(compiler.branches.items.len);
    const btor_text = try compiler.b.format_btor2(gpa, mod_name, act_cnt);
    errdefer gpa.free(btor_text);
    return .{
        .btor2_text = btor_text,
        .nodes = compiler.b.nodes.items,
        .states = compiler.b.states.items,
        .inputs = compiler.b.inputs.items,
        .bads = compiler.b.bads.items,
        .vars = compiler.schema.vars,
        .use_init_done = compiler.use_init_done,
        .init_done_state_idx = compiler.init_done_idx,
        .exact_domains = compiler.schema.exact_domains,
        .deadlock_encoded = opts.check_deadlock and env.check_deadlock and
            !compiler.has_nondet_input,
        .action_count = @intCast(compiler.branches.items.len),
        .constraint_count = compiler.b.constraint_count,
        .int_width = compiler.schema.int_width,
        .arena = arena,
    };
}
