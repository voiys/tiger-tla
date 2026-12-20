//! Extended program assembly entry points for the extended GPU lowerer.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const ast = @import("ast.zig");
const none = ast.invalid_id;
const ctx_mod = @import("gpu_lower_ctx.zig");
const ExtCtx = ctx_mod.ExtCtx;
const dom_infer = @import("gpu_dom_infer.zig");
const dompool_mod = @import("gpu_lower_dompool.zig");
const DomPool = dompool_mod.DomPool;
const map_eval_err = dompool_mod.map_eval_err;
const eval = @import("eval.zig");
const gpu_ir = @import("gpu_ir.zig");
const GpuProgram = gpu_ir.GpuProgram;
const LowerDiag = gpu_ir.LowerDiag;
const LowerError = gpu_ir.LowerError;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const host_lower = @import("gpu_host_lower.zig");
const ir = @import("bitpack_ir.zig");
const init_mod = @import("gpu_lower_init.zig");
const jitsym_mod = @import("gpu_lower_jitsym.zig");
const compile_jit_sym = jitsym_mod.compile_jit_sym;
const sym_group_reason = jitsym_mod.sym_group_reason;
const jrt = @import("gpu_jit_rt.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const LayoutTables = layout_mod.LayoutTables;
const pack_val_into_word_buf = layout_mod.pack_val_into_word_buf;
const scan_term_for_domains = layout_mod.scan_term_for_domains;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_flat_sym_perms = lower.max_flat_sym_perms;
const max_total_ops = lower.max_total_ops;
const view_sym_reason = lower.view_sym_reason;
const lower_types = @import("gpu_lower_types.zig");
const Err = lower_types.Err;
const VarLayoutInfo = lower_types.VarLayoutInfo;
const rules = @import("gpu_lower_rules.zig");
const CompileScope = rules.CompileScope;
const SymPerm = rules.SymPerm;
const static_mod = @import("gpu_lower_static.zig");
const has_missing_dom = static_mod.has_missing_dom;
const scan_unconfigured_type_ok = static_mod.scan_unconfigured_type_ok;
const static_ast_eligible = static_mod.static_ast_eligible;
const types = @import("types.zig");
const value = @import("value.zig");
const Id = value.ValueId;

fn check_eligible(env: *const eval.ModelEnv, diag: *LowerDiag) bool {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    if (!gpu_ir.check_base_eligible(env, diag)) return false;
    if (env.view != null and env.symmetry != null) {
        diag.reason = "SYMMETRY + VIEW need the default engine";
        return false;
    }
    return true;
}

/// Lowers `env` directly into an arena-owned `GpuProgram` using recursive composite-domain
/// bit-packing (supporting nested functions, records, wide bitsets up to 448 bits, and
/// bounded sequences). Returns `error.GpuUnsupported` with a diagnostic reason on bail.
pub fn try_lower_extended(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    diag: *LowerDiag,
) LowerError!GpuProgram {
    assert(env.frozen);
    assert(env.var_count() > 0);
    assert(env.root_module < env.store.modules.items.len);
    return try_lower_extended_inner(gpa, env, opts, diag, null);
}

/// Same as `try_lower_extended`, plus lowers small-group (`|G| <= 24`) `SYMMETRY` into a
/// `gpa`-owned `jrt.JitSym` canonicalization plan in `out_sym`.
pub fn try_lower_extended_with_sym(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    diag: *LowerDiag,
    out_sym: *?jrt.JitSym,
) LowerError!GpuProgram {
    assert(env.frozen);
    assert(env.var_count() > 0);
    assert(out_sym.* == null);
    return try_lower_extended_inner(gpa, env, opts, diag, out_sym);
}

fn try_lower_extended_inner(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    diag: *LowerDiag,
    out_sym: ?*?jrt.JitSym,
) LowerError!GpuProgram {
    assert(env.frozen);
    assert(env.var_count() > 0);
    if (!check_eligible(env, diag)) return error.GpuUnsupported;

    const arena = try gpa.create(std.heap.ArenaAllocator);
    arena.* = std.heap.ArenaAllocator.init(gpa);
    var keep = false;
    defer if (!keep) {
        if (out_sym) |sp| {
            if (sp.*) |*s| {
                s.deinit(gpa);
                sp.* = null;
            }
        }
        arena.deinit();
        gpa.destroy(arena);
    };
    const scratch = arena.allocator();
    const scope = try CompileScope.begin(scratch, env);
    defer scope.restore(env);

    const prog = compile_extended_body(gpa, scratch, env, opts, diag, out_sym) catch |err|
        switch (err) {
            error.Bail => {
                if (diag.reason.len == 0) {
                    diag.reason = "specification uses unbounded domains or non-GPU TLA+ constructs";
                }
                return error.GpuUnsupported;
            },
            error.OutOfMemory => return error.OutOfMemory,
        };
    keep = true;
    var out = prog;
    out.arena = arena;
    assert(out.total_bits < gpu_ir.kind_bits(out.word_kind));
    return out;
}

fn discover_var_domains(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    opts: types.CheckOptions,
    diag: *LowerDiag,
) Err!void {
    const env = ctx.env;
    assert(vars.len == env.var_count());
    for (env.invariants.items) |inv| {
        try scan_term_for_domains(ctx, pool, vars, .{ .node = inv.node, .env = inv.env }, true);
    }
    for (env.constraints.items) |c| {
        try scan_term_for_domains(ctx, pool, vars, .{ .node = c.node, .env = c.env }, false);
    }
    if (has_missing_dom(vars)) try scan_unconfigured_type_ok(ctx, pool, vars);
    dom_infer.infer_missing_domains(
        ctx,
        pool,
        vars,
        opts.check_deadlock and env.check_deadlock,
    ) catch |err| {
        if (err == error.Bail) {
            diag.reason = "extended domain inference could not bound every variable";
        }
        return err;
    };
    assert(vars.len > 0);
}

fn layout_var_bits(pool: *DomPool, vars: []VarLayoutInfo, diag: *LowerDiag) Err!u32 {
    assert(vars.len > 0);
    assert(vars.len <= 64);
    for (vars) |v| {
        if (v.dom == none) {
            diag.reason = "could not infer finite GPU bit-packed domain for every state variable";
            return error.Bail;
        }
        if (v.seq_cap > 0) try pool.apply_seq_cap(v.dom, v.seq_cap);
    }
    try pool.compute_bits();
    var total_bits: u32 = 0;
    for (vars) |*v| {
        const w = pool.nodes.items[v.dom].bits;
        if (total_bits + w >= 512) {
            diag.reason = "packed state bit width exceeds 511-bit GPU word limit";
            return error.Bail;
        }
        v.offset = @intCast(total_bits);
        v.width = w;
        total_bits += w;
    }
    assert(total_bits < 512);
    return total_bits;
}

/// Final-program attachments produced alongside the actions: `VIEW` mask and flat symmetry.
const ProgramExtras = struct {
    view: ?gpu_ir.GpuViewSpec = null,
    symmetry: ?gpu_ir.GpuSymmetrySpec = null,
};

fn load_body_sym_perms(ctx: ExtCtx, jit: bool, diag: *LowerDiag) Err![]const SymPerm {
    const sp = ctx.env.symmetry orelse return &.{};
    assert(ctx.env.frozen);
    assert(sp.node < ctx.store.nodes.items.len);
    if (jit) return rules.load_sym_perms(ctx, sp, diag, jrt.max_sym_perms, sym_group_reason);
    return rules.load_sym_perms(ctx, sp, diag, max_flat_sym_perms, view_sym_reason) catch |err| {
        if (err == error.Bail and diag.reason.len == 0) diag.reason = view_sym_reason;
        return err;
    };
}

fn compile_extended_body(
    gpa: Allocator,
    scratch: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    diag: *LowerDiag,
    out_sym: ?*?jrt.JitSym,
) Err!GpuProgram {
    const ctx: ExtCtx = .{ .gpa = scratch, .env = env, .store = env.store };
    const nvars = env.var_count();
    assert(env.frozen);
    assert(nvars > 0);
    assert(nvars <= 64);
    const sym_perms = try load_body_sym_perms(ctx, out_sym != null, diag);
    assert(sym_perms.len <= max_flat_sym_perms);
    if (!try static_ast_eligible(ctx, diag)) return error.Bail;
    var pool: DomPool = .{ .gpa = scratch };
    const vars = try scratch.alloc(VarLayoutInfo, nvars);
    @memset(vars, .{});

    try discover_var_domains(ctx, &pool, vars, opts, diag);
    const total_bits = try layout_var_bits(&pool, vars, diag);
    const word_kind = ir.WordKind.from_bits(total_bits) catch return error.Bail;
    const state_mask = gpu_ir.word_low_mask(word_kind, total_bits);
    var extras: ProgramExtras = .{ .view = try rules.compile_view(ctx, vars, word_kind, diag) };

    var tables: LayoutTables = .{};
    for (vars) |v| try tables.register_var(scratch, &pool, &env.pool, v.dom, v.offset);
    const sym_stage: SymStage = .{
        .gpa = gpa,
        .ctx = ctx,
        .pool = &pool,
        .tables = &tables,
        .vars = vars,
        .wk = word_kind,
        .state_mask = state_mask,
        .perms = sym_perms,
    };
    try sym_stage.run(out_sym, &extras, diag);
    return finish_extended_program(
        gpa,
        scratch,
        ctx,
        &pool,
        vars,
        &tables,
        word_kind,
        total_bits,
        state_mask,
        extras,
        opts,
        diag,
    );
}

/// Lowers the loaded permutation group into the small-group JIT plan or a flat spec.
const SymStage = struct {
    gpa: Allocator,
    ctx: ExtCtx,
    pool: *const DomPool,
    tables: *const LayoutTables,
    vars: []const VarLayoutInfo,
    wk: WordKind,
    state_mask: WordVal,
    perms: []const SymPerm,

    fn run(
        self: SymStage,
        out_sym: ?*?jrt.JitSym,
        extras: *ProgramExtras,
        diag: *LowerDiag,
    ) Err!void {
        assert(self.vars.len == self.ctx.env.var_count());
        assert(self.perms.len <= max_flat_sym_perms);
        if (self.perms.len == 0) return;
        if (out_sym) |sp| {
            sp.* = compile_jit_sym(
                self.gpa,
                self.ctx,
                self.pool,
                self.vars,
                self.wk,
                self.state_mask,
                self.perms,
            ) catch |err| {
                if (err == error.Bail) {
                    diag.reason = "SYMMETRY domain is not closed under permutation group";
                }
                return err;
            };
            return;
        }
        extras.symmetry = rules.compile_flat_sym(
            self.ctx,
            self.pool,
            self.tables,
            self.vars,
            self.wk,
            self.state_mask,
            self.perms,
        ) catch |err| {
            if (err == error.Bail) diag.reason = view_sym_reason;
            return err;
        };
    }
};

fn pack_all_inits(ic: init_mod.InitCtx, diag: *LowerDiag) Err![]const WordVal {
    assert(ic.vars.len == ic.ctx.env.var_count());
    const out = pack_all_inits_inner(ic) catch |err| {
        if (err == error.Bail) diag.reason = "initial states did not pack into inferred domain";
        return err;
    };
    assert(out.len > 0);
    return out;
}

fn pack_all_inits_inner(ic: init_mod.InitCtx) Err![]const WordVal {
    const scratch = ic.scratch;
    const ctx = ic.ctx;
    const pool = ic.pool;
    const vars = ic.vars;
    const word_kind = ic.word_kind;
    assert(vars.len == ctx.env.var_count());
    if (try init_mod.try_synthesize_inits(ic)) |synth| {
        assert(synth.len > 0);
        return synth;
    }
    var rows: std.ArrayList(Id) = .empty;
    defer rows.deinit(ctx.env.gpa);
    const prev_budget = ctx.env.step_budget;
    const prev_cap = ctx.env.pool.enum_cap;
    ctx.env.step_budget = null;
    ctx.env.pool.enum_cap = @intCast(gpu_ir.max_init_states);
    defer {
        ctx.env.step_budget = prev_budget;
        ctx.env.pool.enum_cap = prev_cap;
    }
    ctx.env.eval_init(&rows) catch |err| return map_eval_err(err);
    const nvars = vars.len;
    if (rows.items.len == 0 or rows.items.len % nvars != 0) return error.Bail;
    const n_init = rows.items.len / nvars;
    if (n_init > gpu_ir.max_init_states) return error.Bail;
    const out = try scratch.alloc(WordVal, n_init);
    var pack_work: std.ArrayList(layout_mod.PackTask) = .empty;
    defer pack_work.deinit(scratch);
    for (0..n_init) |ri| {
        var w = gpu_ir.word_zero;
        for (vars, 0..) |v, vi| {
            const val_id = rows.items[ri * nvars + vi];
            try pack_val_into_word_buf(
                ctx,
                pool,
                word_kind,
                v.dom,
                v.offset,
                val_id,
                &w,
                scratch,
                &pack_work,
            );
        }
        out[ri] = w;
    }
    assert(out.len == n_init);
    return out;
}

fn set_bail_diag(comp: *const ExtCompiler, diag: *LowerDiag, fallback: []const u8) void {
    assert(fallback.len > 0);
    assert(comp.vars.len > 0);
    diag.reason = comp.decline_reason orelse fallback;
}

fn compile_program_preds(
    comp: *ExtCompiler,
    invs: *std.ArrayList(gpu_ir.GpuInvariant),
    imp_inits: *std.ArrayList(ir.Range),
    imp_acts: *std.ArrayList(ir.Range),
    diag: *LowerDiag,
) Err!?ir.Range {
    assert(comp.vars.len > 0);
    assert(invs.items.len == 0);
    comp.compile_pred_list(comp.ctx.env.invariants.items, invs, null) catch |err| {
        if (err == error.Bail) set_bail_diag(comp, diag, "an invariant did not lower to GPU IR");
        return err;
    };
    comp.compile_pred_list(comp.ctx.env.implied_inits.items, null, imp_inits) catch |err| {
        if (err == error.Bail) set_bail_diag(comp, diag, "an implied init did not lower");
        return err;
    };
    comp.compile_pred_list(comp.ctx.env.implied_actions.items, null, imp_acts) catch |err| {
        if (err == error.Bail) set_bail_diag(comp, diag, "an implied action did not lower");
        return err;
    };
    const constraints = comp.compile_constraints() catch |err| {
        if (err == error.Bail) set_bail_diag(comp, diag, "a CONSTRAINT did not lower to GPU IR");
        return err;
    };
    return constraints;
}

fn finish_extended_program(
    gpa: Allocator,
    scratch: Allocator,
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []const VarLayoutInfo,
    tables: *LayoutTables,
    word_kind: WordKind,
    total_bits: u32,
    state_mask: WordVal,
    extras: ProgramExtras,
    opts: types.CheckOptions,
    diag: *LowerDiag,
) Err!GpuProgram {
    assert(total_bits < gpu_ir.kind_bits(word_kind));
    assert(vars.len > 0);
    var comp: ExtCompiler = .{
        .ctx = ctx,
        .pool = pool,
        .vars = vars,
        .tables = tables,
        .word_kind = word_kind,
        .total_bits = total_bits,
        .state_mask = state_mask,
    };
    comp.compile_all_actions() catch |err| {
        if (err == error.Bail) set_bail_diag(&comp, diag, "an action expression did not lower");
        return err;
    };
    var invs: std.ArrayList(gpu_ir.GpuInvariant) = .empty;
    var imp_inits: std.ArrayList(ir.Range) = .empty;
    var imp_acts: std.ArrayList(ir.Range) = .empty;
    const constraints = try compile_program_preds(&comp, &invs, &imp_inits, &imp_acts, diag);
    if (comp.ops.items.len > max_total_ops) {
        diag.reason = "JIT lowering budget exceeded (IR op count)";
        return error.Bail;
    }
    try comp.compute_action_inv_masks(invs.items);
    try rules.fold_bit_and_delta_rules(&comp, invs.items);
    const init_states = try pack_all_inits(.{
        .gpa = gpa,
        .scratch = scratch,
        .ctx = ctx,
        .pool = pool,
        .vars = vars,
        .tables = tables,
        .word_kind = word_kind,
        .total_bits = total_bits,
        .state_mask = state_mask,
    }, diag);
    return assemble_extended_program(
        scratch,
        ctx,
        &comp,
        tables,
        try build_var_infos(scratch, ctx, vars),
        init_states,
        invs.items,
        imp_inits.items,
        imp_acts.items,
        constraints,
        extras,
        opts,
    );
}

fn assemble_extended_program(
    scratch: Allocator,
    ctx: ExtCtx,
    comp: *const ExtCompiler,
    tables: *const LayoutTables,
    var_infos: []const gpu_ir.VarInfo,
    init_states: []const WordVal,
    invs: []const gpu_ir.GpuInvariant,
    imp_inits: []const ir.Range,
    imp_acts: []const ir.Range,
    constraints: ?ir.Range,
    extras: ProgramExtras,
    opts: types.CheckOptions,
) Err!GpuProgram {
    assert(var_infos.len > 0);
    assert(comp.actions.items.len + comp.bit_rules.items.len + comp.delta_rules.items.len > 0);
    const spec_name = ctx.env.strings.get(ctx.env.store.modules.items[ctx.env.root_module].name);
    const has_live = ctx.env.live_props.items.len != 0;
    const hdoms: host_lower.BuiltHostDoms = if (comp.host_regions.items.len > 0)
        try host_lower.build_host_doms(scratch, ctx, comp.pool, comp.vars)
    else
        .{};
    return .{
        .spec_name = try scratch.dupe(u8, spec_name),
        .word_kind = comp.word_kind,
        .total_bits = comp.total_bits,
        .state_mask = comp.state_mask,
        .required_assignments = 0,
        .check_deadlock = opts.check_deadlock and ctx.env.check_deadlock,
        .trusted_domains = rules.vars_trusted(comp.vars),
        .hash_layout = gpu_ir.HashLayout.for_word_kind(comp.word_kind),
        .vars = var_infos,
        .init_states = init_states,
        .bit_rules = comp.bit_rules.items,
        .delta_rules = comp.delta_rules.items,
        .actions = comp.actions.items,
        .ops = comp.ops.items,
        .compact_guards = comp.compact_guards.items,
        .rule_guards = &.{},
        .rule_updates = comp.rule_updates.items,
        .pred_ops = comp.pred_ops.items,
        .pattern_masks = comp.pattern_masks.items,
        .pattern_values = comp.pattern_values.items,
        .reject_bits = &.{},
        .pop_grid_cells = &.{},
        .sequences = tables.sequences.items,
        .functions = tables.functions.items,
        .values = tables.values.items,
        .invariants = invs,
        .except_invs = &.{},
        .action_inv_indices = comp.action_inv_indices,
        .inv_indices = comp.inv_indices,
        .constraints = constraints,
        .constraints_fast = comp.constraints_fast,
        .implied_inits = imp_inits,
        .implied_actions = imp_acts,
        .state_fields = &.{},
        .state_sequences = &.{},
        .state_domain = null,
        .view = extras.view,
        .symmetry = extras.symmetry,
        .has_liveness = has_live,
        .exact_generated = comp.exact_generated,
        .host_doms = hdoms.doms,
        .host_var_doms = hdoms.var_doms,
        .host_regions = comp.host_regions.items,
        .arena = undefined,
    };
}

fn build_var_infos(
    scratch: Allocator,
    ctx: ExtCtx,
    vars: []const VarLayoutInfo,
) Allocator.Error![]const gpu_ir.VarInfo {
    assert(vars.len > 0);
    assert(vars.len == ctx.env.vars.items.len);
    const var_infos = try scratch.alloc(gpu_ir.VarInfo, vars.len);
    for (vars, var_infos, 0..) |v, *dst, idx| {
        dst.* = .{
            .name = try scratch.dupe(u8, ctx.env.strings.get(ctx.env.vars.items[idx])),
            .offset = v.offset,
            .width = v.width,
        };
    }
    return var_infos;
}
