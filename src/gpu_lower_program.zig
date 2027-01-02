//! Extended program assembly entry points for the extended GPU lowerer.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const ana = @import("core_desugar_ana.zig");
const core_desugar = @import("core_desugar.zig");
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const none = intern.invalid_id;
const ctx_mod = @import("gpu_lower_ctx.zig");
const ExtCtx = ctx_mod.ExtCtx;
const dom_infer = @import("gpu_dom_infer.zig");
const obs_mod = @import("gpu_dom_infer_obs.zig");
const dompool_mod = @import("gpu_lower_dompool.zig");
const emit_mod = @import("gpu_lower_emit.zig");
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
const prog_asm = @import("gpu_lower_program_asm.zig");
const ProgramExtras = prog_asm.ProgramExtras;
const jitsym_mod = @import("gpu_lower_jitsym.zig");
const compile_jit_sym = jitsym_mod.compile_jit_sym;
const sym_group_reason = jitsym_mod.sym_group_reason;
const jrt = @import("gpu_jit_rt.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const LayoutTables = layout_mod.LayoutTables;
const scan_term_for_domains = layout_mod.scan_term_for_domains;
const pack_rows_into_words = init_mod.pack_rows_into_words;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_flat_sym_perms = lower.max_flat_sym_perms;
const max_total_ops = lower.max_total_ops;
const view_sym_reason = lower.view_sym_reason;
const lower_types = @import("gpu_lower_types.zig");
const rules = @import("gpu_lower_rules.zig");
const static_mod = @import("gpu_lower_static.zig");
const tailrec_mod = @import("gpu_lower_tailrec.zig");
const has_missing_dom = static_mod.has_missing_dom;
const scan_unconfigured_type_ok = static_mod.scan_unconfigured_type_ok;
const static_ast_eligible = static_mod.static_ast_eligible;
const plan_mod = @import("plan.zig");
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

/// Retained static Stage A + B domain plan for live observation (no prerun).
/// Every `ValueId` stored inside `pool` is promoted into the model's permanent arena.
pub const StaticDomPlan = struct {
    arena: *std.heap.ArenaAllocator,
    pool: *DomPool,
    vars: []lower_types.VarLayoutInfo,
    known_bits: u32,
    need_obs_mask: u64,
    need_seq_mask: u64,
    auto_mode: bool = false,

    pub fn deinit(self: *StaticDomPlan, gpa: Allocator) void {
        assert(self.vars.len > 0);
        assert(self.vars.len <= 64);
        self.arena.deinit();
        gpa.destroy(self.arena);
        self.* = undefined;
    }
};

pub const LowerOutcome = union(enum) {
    ok: GpuProgram,
    needs_obs: ?StaticDomPlan,
};

pub const ExtendedLowerOpts = struct {
    allow_prerun: bool = dom_infer.is_wasm_or_freestanding,
    allow_host_regions: bool = true,
    compact_inits: bool = false,
    obs_in: ?dom_infer.ObsInput = null,
    out_sym: ?*?jrt.JitSym = null,
    want_plan: bool = false,
    pack_rows: ?[]const Id = null,
    out_packed: ?*[]WordVal = null,
    diag_only: bool = false,
    skip_inits: bool = false,
};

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
    return switch (try try_lower_extended_mode(gpa, env, opts, diag, .{})) {
        .ok => |p| p,
        .needs_obs => error.GpuUnsupported,
    };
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
    return switch (try try_lower_extended_mode(gpa, env, opts, diag, .{ .out_sym = out_sym })) {
        .ok => |p| p,
        .needs_obs => error.GpuUnsupported,
    };
}

/// Static-first or live-observation-assisted extended lowering. Returns `.needs_obs` without
/// calling `eval_next` when `allow_prerun == false` and `obs_in == null` leaves vars unresolved.
pub fn try_lower_extended_mode(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    diag: *LowerDiag,
    ext_opts: ExtendedLowerOpts,
) LowerError!LowerOutcome {
    assert(env.frozen);
    assert(env.var_count() > 0);
    if (!check_eligible(env, diag)) return error.GpuUnsupported;

    const arena = try gpa.create(std.heap.ArenaAllocator);
    arena.* = std.heap.ArenaAllocator.init(gpa);
    var keep_arena = false;
    defer if (!keep_arena) {
        if (ext_opts.out_sym) |sp| if (sp.*) |*s| {
            s.deinit(gpa);
            sp.* = null;
        };
        arena.deinit();
        gpa.destroy(arena);
    };
    const scratch = arena.allocator();
    var origins: std.ArrayList(ana.AstOrigin) = .empty;
    defer origins.deinit(gpa);
    var model = core_desugar.desugar_model_opts(
        gpa,
        env,
        .{ .origins = &origins, .include_type_ok = true },
    ) catch |e|
        switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                diag.reason = "specification could not be lowered to CoreIR";
                return error.GpuUnsupported;
            },
        };
    defer model.deinit(gpa);
    const scope = try rules.CompileScope.begin(scratch, env);
    defer scope.restore(env);

    const out = compile_extended_body(
        gpa,
        arena,
        &model,
        origins.items,
        env,
        opts,
        diag,
        ext_opts,
    ) catch |err| switch (err) {
        error.Bail => {
            if (diag.reason.len == 0) {
                diag.reason = "specification uses unbounded domains or non-GPU TLA+ constructs";
            }
            return error.GpuUnsupported;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    keep_arena = (out == .ok or out.needs_obs != null);
    return switch (out) {
        .ok => |prog_in| blk: {
            var prog = prog_in;
            prog.arena = arena;
            assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
            break :blk .{ .ok = prog };
        },
        .needs_obs => |plan| .{ .needs_obs = plan },
    };
}

fn discover_var_domains(
    ctx: ExtCtx,
    env: *eval.ModelEnv,
    pool: *DomPool,
    vars: []lower_types.VarLayoutInfo,
    opts: types.CheckOptions,
    diag: *LowerDiag,
    ext_opts: ExtendedLowerOpts,
) lower_types.Err!dom_infer.InferOutcome {
    assert(vars.len == env.var_count());
    for (ctx.model.groups) |g| {
        if (g.kind == .invariant or g.kind == .constraint) {
            const is_inv = g.kind == .invariant;
            try scan_term_for_domains(ctx, pool, vars, .{ .node = g.root, .env = 0 }, is_inv);
        }
    }
    if (has_missing_dom(vars)) try scan_unconfigured_type_ok(ctx, pool, vars);
    if (ext_opts.obs_in) |oi| {
        if (obs_mod.has_partial_fcn(oi.obs)) {
            diag.reason =
                "observed partial/dynamic-domain function needs partial-function DomKind";
            return error.Bail;
        }
    }
    const out = dom_infer.infer_domains_mode(
        ctx,
        env,
        pool,
        vars,
        opts.check_deadlock and env.check_deadlock,
        ext_opts.allow_prerun,
        ext_opts.obs_in,
    ) catch |err| {
        if (err == error.Bail) {
            diag.reason = "extended domain inference could not bound every variable";
        }
        return err;
    };
    if (out == .needs_obs) diag.reason = "extended domain inference needs live observation";
    assert(vars.len > 0);
    return out;
}

fn export_dom_ids(ctx: ExtCtx, env_pool: *value.ValuePool, ids: []Id) lower_types.Err!void {
    for (ids) |*id| {
        const exp = try ctx.export_val(env_pool, id.*);
        id.* = if (value.ValuePool.is_scratch(exp))
            env_pool.promote(exp) catch |err| return map_eval_err(err)
        else
            exp;
    }
}

fn build_static_plan(
    arena: *std.heap.ArenaAllocator,
    ctx: ExtCtx,
    env: *eval.ModelEnv,
    pool: *DomPool,
    vars: []lower_types.VarLayoutInfo,
) lower_types.Err!StaticDomPlan {
    assert(vars.len > 0);
    assert(vars.len <= 64);
    for (pool.nodes.items) |*node| {
        switch (node.kind) {
            .enumeration => |xs| try export_dom_ids(ctx, &env.pool, @constCast(xs)),
            .subset => |xs| try export_dom_ids(ctx, &env.pool, @constCast(xs)),
            .function => |f| try export_dom_ids(ctx, &env.pool, @constCast(f.keys)),
            else => {},
        }
    }
    var need_obs_mask: u64 = 0;
    var need_seq_mask: u64 = 0;
    for (vars, 0..) |v, vi| {
        const bit = @as(u64, 1) << @intCast(vi);
        if (v.dom == none) {
            need_obs_mask |= bit;
        } else if (dom_infer.var_needs_seq_cap(pool, v)) {
            need_seq_mask |= bit;
        }
    }
    return .{
        .arena = arena,
        .pool = pool,
        .vars = vars,
        .known_bits = dom_infer.known_static_bits(pool, vars),
        .need_obs_mask = need_obs_mask,
        .need_seq_mask = need_seq_mask,
    };
}

fn layout_var_bits(
    pool: *DomPool,
    vars: []lower_types.VarLayoutInfo,
    has_sym: bool,
    diag: *LowerDiag,
) lower_types.Err!u32 {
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
    const max_bits = plan_mod.for_target(.cpu).max_state_bits;
    var total_bits: u32 = 0;
    for (vars) |*v| {
        const w = pool.nodes.items[v.dom].bits;
        if (total_bits + w > max_bits) {
            diag.reason = "packed state bit width exceeds 511-bit GPU word limit";
            return error.Bail;
        }
        v.offset = @intCast(total_bits);
        v.width = w;
        total_bits += w;
    }
    if (has_sym and total_bits > 64) layout_mod.assign_sym_aware_offsets(pool, vars, total_bits);
    assert(total_bits <= max_bits);
    return total_bits;
}

fn load_body_sym_perms(
    ctx: ExtCtx,
    jit: bool,
    diag: *LowerDiag,
) lower_types.Err![]const rules.SymPerm {
    var sp_opt: ?core_ir.PinsGroup = null;
    for (ctx.model.groups) |g| if (g.kind == .symmetry) {
        sp_opt = g;
        break;
    };
    const sp = sp_opt orelse return &.{};
    assert(sp.root < ctx.node_count());
    if (jit) return rules.load_sym_perms(ctx, sp, diag, jrt.max_sym_perms, sym_group_reason);
    return rules.load_sym_perms(ctx, sp, diag, max_flat_sym_perms, view_sym_reason) catch |err| {
        if (err == error.Bail and diag.reason.len == 0) diag.reason = view_sym_reason;
        return err;
    };
}

fn needs_obs_outcome(
    arena: *std.heap.ArenaAllocator,
    ctx: ExtCtx,
    env: *eval.ModelEnv,
    pool: *DomPool,
    vars: []lower_types.VarLayoutInfo,
    ext_opts: ExtendedLowerOpts,
    diag: *LowerDiag,
) lower_types.Err!LowerOutcome {
    assert(vars.len > 0);
    assert(env.frozen);
    const known = dom_infer.known_static_bits(pool, vars);
    const exec_plan = plan_mod.choose_plan(
        .{ .n_vars = @intCast(vars.len), .total_bits = known },
        plan_mod.default_mem_cap_bytes,
    );
    if (exec_plan.route_general_oversized) {
        diag.reason = exec_plan.degrade_reason orelse
            "packed state bit width exceeds 511-bit GPU word limit";
        return error.Bail;
    }
    const static_plan: ?StaticDomPlan = if (ext_opts.want_plan)
        try build_static_plan(arena, ctx, env, pool, vars)
    else
        null;
    return .{ .needs_obs = static_plan };
}

fn compile_extended_body(
    gpa: Allocator,
    arena: *std.heap.ArenaAllocator,
    model: *const core_ir.CoreModel,
    origins: []const ana.AstOrigin,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    diag: *LowerDiag,
    ext_opts: ExtendedLowerOpts,
) lower_types.Err!LowerOutcome {
    const scratch = arena.allocator();
    var ctx = try ExtCtx.init(gpa, scratch, model, env.strings, origins);
    defer ctx.deinit(gpa);
    const nvars = env.var_count();
    assert(env.frozen);
    assert(nvars > 0);
    assert(nvars <= 64);
    const sym_perms = try load_body_sym_perms(ctx, ext_opts.out_sym != null, diag);
    assert(sym_perms.len <= max_flat_sym_perms);
    if (!try static_ast_eligible(ctx, diag)) return error.Bail;
    const pool = try scratch.create(DomPool);
    pool.* = .{ .gpa = scratch };
    const vars = try scratch.alloc(lower_types.VarLayoutInfo, nvars);
    @memset(vars, .{});

    const inf = try discover_var_domains(ctx, env, pool, vars, opts, diag, ext_opts);
    if (inf == .needs_obs) {
        return needs_obs_outcome(arena, ctx, env, pool, vars, ext_opts, diag);
    }
    try tailrec_mod.rewrite_prepend_seq_cat(scratch, &ctx, pool, vars);
    const total_bits = try layout_var_bits(pool, vars, sym_perms.len > 0, diag);
    const word_kind = ir.WordKind.from_bits(total_bits) catch return error.Bail;
    const state_mask = gpu_ir.word_low_mask(word_kind, total_bits);
    var extras: ProgramExtras = .{ .view = try rules.compile_view(ctx, vars, word_kind, diag) };
    var tables: LayoutTables = .{};
    for (vars) |v| try tables.register_var(scratch, pool, ctx.pool, v.dom, v.offset);
    const ss: SymStage = .{
        .gpa = gpa,
        .ctx = ctx,
        .pool = pool,
        .tables = &tables,
        .vars = vars,
        .wk = word_kind,
        .state_mask = state_mask,
        .perms = sym_perms,
    };
    return .{ .ok = try ss.run_and_finish(
        scratch,
        env,
        total_bits,
        &extras,
        opts,
        ext_opts,
        diag,
    ) };
}

/// Lowers the loaded permutation group into the small-group JIT plan or a flat spec.
const SymStage = struct {
    gpa: Allocator,
    ctx: ExtCtx,
    pool: *const DomPool,
    tables: *const LayoutTables,
    vars: []const lower_types.VarLayoutInfo,
    wk: WordKind,
    state_mask: WordVal,
    perms: []const rules.SymPerm,

    fn run_and_finish(
        self: SymStage,
        scratch: Allocator,
        env: *eval.ModelEnv,
        total_bits: u32,
        extras: *ProgramExtras,
        opts: types.CheckOptions,
        ext_opts: ExtendedLowerOpts,
        diag: *LowerDiag,
    ) lower_types.Err!GpuProgram {
        try self.run(ext_opts.out_sym, extras, diag);
        return finish_extended_program(
            self,
            scratch,
            env,
            total_bits,
            extras.*,
            opts,
            ext_opts,
            diag,
        );
    }

    fn run(
        self: SymStage,
        out_sym: ?*?jrt.JitSym,
        extras: *ProgramExtras,
        diag: *LowerDiag,
    ) lower_types.Err!void {
        assert(self.vars.len == self.ctx.var_count());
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

fn pack_all_inits(
    ic: init_mod.InitCtx,
    env: *eval.ModelEnv,
    compact_inits: bool,
    diag: *LowerDiag,
) lower_types.Err!prog_asm.ProgramInits {
    assert(ic.vars.len == env.var_count());
    const out = pack_all_inits_inner(ic, env, compact_inits) catch |err| {
        if (err == error.Bail) diag.reason = "initial states did not pack into inferred domain";
        return err;
    };
    assert(out.words.len > 0 or out.packed_slice.count > 0);
    return out;
}

fn validate_dom_fps(pool: *value.ValuePool, doms: *const dompool_mod.DomPool) lower_types.Err!void {
    assert(pool.consistent());
    for (doms.nodes.items) |nd| {
        switch (nd.kind) {
            .enumeration => |xs| for (xs) |v| {
                _ = pool.value_fp(v) catch |err| return map_eval_err(err);
            },
            .subset => |xs| for (xs) |v| {
                _ = pool.value_fp(v) catch |err| return map_eval_err(err);
            },
            else => {},
        }
    }
}

fn pack_all_inits_inner(
    ic: init_mod.InitCtx,
    env: *eval.ModelEnv,
    compact_inits: bool,
) lower_types.Err!prog_asm.ProgramInits {
    assert(ic.vars.len == env.var_count());
    try validate_dom_fps(ic.ctx.pool, ic.pool);
    if (compact_inits) {
        if (try init_mod.try_synthesize_inits_packed(ic)) |synth| {
            assert(synth.count > 0);
            return .{ .packed_slice = synth };
        }
    } else if (try init_mod.try_synthesize_inits(ic)) |synth| {
        assert(synth.len > 0);
        return .{ .words = synth };
    }
    var rows: std.ArrayList(Id) = .empty;
    defer rows.deinit(env.gpa);
    const prev_budget = env.step_budget;
    const prev_cap = env.pool.enum_cap;
    env.step_budget = null;
    env.pool.enum_cap = @intCast(gpu_ir.max_init_states);
    defer {
        env.step_budget = prev_budget;
        env.pool.enum_cap = prev_cap;
    }
    if (!(env.init_probe_safe() catch |err| return map_eval_err(err))) return error.Bail;
    env.eval_init(&rows) catch |err| return map_eval_err(err);
    for (rows.items) |v| _ = env.pool.value_fp(v) catch |err| return map_eval_err(err);
    const nvars = ic.vars.len;
    if (rows.items.len == 0 or rows.items.len % nvars != 0) return error.Bail;
    const n_init = rows.items.len / nvars;
    if (n_init > gpu_ir.max_init_states) return error.Bail;
    if (compact_inits) {
        const pk = try init_mod.pack_rows_into_packed(
            ic.scratch,
            ic.ctx,
            &env.pool,
            ic.pool,
            ic.vars,
            ic.word_kind,
            rows.items,
        );
        assert(pk.count == n_init);
        return .{ .packed_slice = pk };
    }
    const out = try pack_rows_into_words(
        ic.scratch,
        ic.ctx,
        &env.pool,
        ic.pool,
        ic.vars,
        ic.word_kind,
        rows.items,
    );
    assert(out.len == n_init);
    return .{ .words = out };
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
) lower_types.Err!?ir.Range {
    assert(comp.vars.len > 0);
    assert(invs.items.len == 0);
    comp.compile_pred_list(.implied_action, null, imp_acts) catch |err| {
        if (err == error.Bail) set_bail_diag(comp, diag, "an implied action did not lower");
        return err;
    };
    comp.compile_pred_list(.implied_init, null, imp_inits) catch |err| {
        if (err == error.Bail) set_bail_diag(comp, diag, "an implied init did not lower");
        return err;
    };
    const constraints = comp.compile_constraints() catch |err| {
        if (err == error.Bail) set_bail_diag(comp, diag, "a CONSTRAINT did not lower to GPU IR");
        return err;
    };
    comp.compile_pred_list(.invariant, invs, null) catch |err| {
        if (err == error.Bail) set_bail_diag(comp, diag, "an invariant did not lower to GPU IR");
        return err;
    };
    return constraints;
}

fn resolve_program_inits(
    ss: SymStage,
    scratch: Allocator,
    env: *eval.ModelEnv,
    total_bits: u32,
    opts: types.CheckOptions,
    ext_opts: ExtendedLowerOpts,
    diag: *LowerDiag,
) lower_types.Err!prog_asm.ProgramInits {
    assert(total_bits < gpu_ir.kind_bits(ss.wk));
    assert(ss.vars.len > 0);
    if (ext_opts.skip_inits) return .{ .words = &.{} };
    if (ext_opts.pack_rows) |rows| {
        assert(ext_opts.out_packed != null);
        try validate_dom_fps(ss.ctx.pool, ss.pool);
        const words = try pack_rows_into_words(
            scratch,
            ss.ctx,
            &env.pool,
            ss.pool,
            ss.vars,
            ss.wk,
            rows,
        );
        if (words.len == 0) return error.Bail;
        ext_opts.out_packed.?.* = words;
        return .{ .words = words };
    }
    return pack_all_inits(.{
        .gpa = ss.gpa,
        .scratch = scratch,
        .ctx = ss.ctx,
        .pool = @constCast(ss.pool),
        .vars = ss.vars,
        .tables = @constCast(ss.tables),
        .word_kind = ss.wk,
        .total_bits = total_bits,
        .state_mask = ss.state_mask,
        .workers = opts.workers,
    }, env, ext_opts.compact_inits, diag);
}

fn finish_extended_program(
    ss: SymStage,
    scratch: Allocator,
    env: *eval.ModelEnv,
    total_bits: u32,
    extras: ProgramExtras,
    opts: types.CheckOptions,
    ext_opts: ExtendedLowerOpts,
    diag: *LowerDiag,
) lower_types.Err!GpuProgram {
    assert(total_bits < gpu_ir.kind_bits(ss.wk));
    assert(ss.vars.len > 0);
    var comp: ExtCompiler = .{
        .ctx = ss.ctx,
        .pool = @constCast(ss.pool),
        .vars = ss.vars,
        .tables = @constCast(ss.tables),
        .word_kind = ss.wk,
        .total_bits = total_bits,
        .state_mask = ss.state_mask,
        .allow_host_regions = ext_opts.allow_host_regions,
    };
    var invs: std.ArrayList(gpu_ir.GpuInvariant) = .empty;
    var imp_inits: std.ArrayList(ir.Range) = .empty;
    var imp_acts: std.ArrayList(ir.Range) = .empty;
    const constraints = try compile_program_preds(&comp, &invs, &imp_inits, &imp_acts, diag);
    comp.compile_all_actions() catch |err| {
        if (err == error.Bail) set_bail_diag(&comp, diag, "an action expression did not lower");
        return err;
    };
    if (comp.ops.items.len > max_total_ops) {
        diag.reason = "JIT lowering budget exceeded (IR op count)";
        return error.Bail;
    }
    if (ext_opts.diag_only) {
        diag.reason = if (comp.host_regions.items.len > 0)
            emit_mod.host_region_auto_skip_reason
        else
            "the spec does not lower to the bit-packed transition IR";
        return error.Bail;
    }
    try comp.compute_action_inv_masks(invs.items);
    try rules.fold_bit_and_delta_rules(&comp, invs.items);
    const inits = try resolve_program_inits(ss, scratch, env, total_bits, opts, ext_opts, diag);
    return assemble_extended_program(
        scratch,
        ss.ctx,
        env,
        &comp,
        ss.tables,
        try prog_asm.build_var_infos(scratch, env, ss.vars),
        inits,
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
    env: *eval.ModelEnv,
    comp: *const ExtCompiler,
    tables: *const LayoutTables,
    var_infos: []const gpu_ir.VarInfo,
    inits: prog_asm.ProgramInits,
    invs: []const gpu_ir.GpuInvariant,
    imp_inits: []const ir.Range,
    imp_acts: []const ir.Range,
    constraints: ?ir.Range,
    extras: ProgramExtras,
    opts: types.CheckOptions,
) lower_types.Err!GpuProgram {
    assert(var_infos.len > 0);
    assert(comp.actions.items.len + comp.bit_rules.items.len + comp.delta_rules.items.len > 0);
    const hdoms: host_lower.BuiltHostDoms = if (comp.host_regions.items.len > 0)
        try host_lower.build_host_doms(
            scratch,
            ctx,
            env,
            comp.pool,
            comp.vars,
            comp.host_regions.items,
        )
    else
        host_lower.build_host_doms(
            scratch,
            ctx,
            env,
            comp.pool,
            comp.vars,
            &.{},
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => .{},
        };
    return prog_asm.build_gpu_program(
        scratch,
        env,
        comp,
        tables,
        var_infos,
        inits,
        invs,
        imp_inits,
        imp_acts,
        constraints,
        extras,
        opts,
        hdoms,
    );
}
