//! Dynamic WebAssembly `gpu_ir` JIT compiler targeting `wasm32-freestanding`.
//! Exports `"f0"` (`expand_fn`), `inv_fns`, optional `cons_fn`/`dom_fn`, `impl_fns`,
//! and `impl_init_fns`, sharing linear memory (`env.memory`) with `ExecCtx`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const aot = @import("aot.zig");
const gpu_ir = @import("gpu_ir.zig");
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const ir = @import("bitpack_ir.zig");

const common = @import("gpu_jit_common.zig");
pub const CompileErr = common.Error;
const LeadingGuard = common.LeadingGuard;
const ValCase = common.ValCase;

const rt_mask = @import("gpu_jit_rt_mask.zig");
const rt_types = @import("gpu_jit_rt_types.zig");

const wasm = @import("wasm_asm.zig");
const FuncBuilder = wasm.FuncBuilder;
const ModuleBuilder = wasm.ModuleBuilder;
const wops = @import("gpu_jit_wasm_ops.zig");
pub const wemit = @import("gpu_jit_wasm_emit.zig");
const wrules = @import("gpu_jit_wasm_rules.zig");
const wsym = @import("gpu_jit_wasm_sym.zig");
const wwrites = @import("gpu_jit_wasm_writes.zig");
pub const wseqops = @import("gpu_jit_wasm_seq_ops.zig");

pub const import_module = "env";
pub const import_mem_name = "memory";

/// Ordered `"env"` function imports (indices `0..19`); `"env"."memory"` is min 1 page, no max.
pub const import_names = [_][]const u8{
    "jit_emit_cand_1",       "jit_emit_cand_2",      "jit_emit_cand_4",      "jit_emit_cand_8",
    "jit_emit_cand_fast_1",  "jit_emit_cand_fast_2", "jit_emit_cand_fast_4", "jit_emit_cand_fast_8",
    "jit_int_in_slice",      "jit_lut_lookup",       "jit_int_div_floor",    "jit_int_mod",
    "jit_patch_bit_set_dyn", "jit_seq_index",        "jit_fcn_index",        "jit_seq_tail",
    "jit_seq_copy",          "jit_seq_append",       "jit_except_update",    "jit_host_eval",
};

pub const Imp = enum(u32) {
    emit_cand_1 = 0,
    emit_cand_2 = 1,
    emit_cand_4 = 2,
    emit_cand_8 = 3,
    emit_cand_fast_1 = 4,
    emit_cand_fast_2 = 5,
    emit_cand_fast_4 = 6,
    emit_cand_fast_8 = 7,
    int_in_slice = 8,
    lut_lookup = 9,
    int_div_floor = 10,
    int_mod = 11,
    patch_bit_set_dyn = 12,
    seq_index = 13,
    fcn_index = 14,
    seq_tail = 15,
    seq_copy = 16,
    seq_append = 17,
    except_update = 18,
    host_eval = 19,
};
comptime {
    assert(import_names.len == 20);
}

pub const off_cur: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "cur"));
pub const off_os: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "os"));
pub const off_oa: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "oa"));
pub const off_lg: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "lg"));
pub const off_lm: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "lm"));
pub const off_ath: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "ath"));
pub const off_emit_cnt: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "emit_count"));
pub const off_scratch_out: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "scratch_out"));

pub const param_ctx: u32 = 0;
pub const param_cur: u32 = 1;
pub const param_nx: u32 = 2;
pub const param_out_ok: u32 = 3;

pub fn cand_imp(lanes: u8, fast: bool) u32 {
    const base: u32 = @backingInt(if (fast) Imp.emit_cand_fast_1 else Imp.emit_cand_1);
    const off: u32 = switch (lanes) {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        else => unreachable,
    };
    return base + off;
}
pub fn mem_addr(ptr: anytype) u32 {
    return if (@sizeOf(usize) == 4) @intFromPtr(ptr) else @truncate(@intFromPtr(ptr));
}

pub const WasmArtifact = struct {
    bytes: []u8,
    n_exports: u32,
    n_inv: u32,
    has_cons: bool,
    has_dom: bool,
    n_impl: u32,
    n_impl_init: u32,
    has_batch: bool = false,
    pub fn deinit(self: *WasmArtifact, gpa: Allocator) void {
        if (self.bytes.len > 0) gpa.free(self.bytes);
        self.* = undefined;
    }
};

pub const LoopFrameLocals = struct {
    cur: u32 = 0,
    last: u32 = 0,
    saved_slot: u32 = 0,
    saved_lm: u32 = 0,
    saved_atv: u32 = 0,
    saved_ath: u32 = 0,
    saved_lg: u32 = 0,
    saved_os: [8]u32 = @splat(0),
    saved_oa: [8]u32 = @splat(0),
    saved_locs: [16]u32 = @splat(0),
    has_emit: bool = false,
    has_stored: bool = false,
};

pub const TapeState = struct {
    ops: []const GpuOp,
    in_h: []i32,
    ctx: []i32,
    bail_at: []bool,
    loops: std.ArrayList(common.LoopInfo) = .empty,
    max_h: i32 = 0,
    is_action: bool,
    entry: u32 = 0,
    first_write_pc: u32 = 0,
    aid: u32 = 0,
    im: u64 = gpu_ir.all_invariants,
    skip_cons: bool = false,
    cur_ptr: u32 = 0,
    cur_locals: [8]u32 = @splat(0),
    os_locals: [8]u32 = @splat(0),
    oa_locals: [8]u32 = @splat(0),
    seq_tmp_os: [8]u32 = @splat(0),
    seq_tmp_oa: [8]u32 = @splat(0),
    lg_local: u32 = 0,
    emit_cnt_local: u32 = 0,
    has_inline_seq: bool = false,
    slot_locals: [common.max_stack]u32 = @splat(0),
    local_vars: [16]u32 = @splat(0),
    lm_local: u32 = 0,
    atv_local: u32 = 0,
    ath_local: u32 = 0,
    tmp: [5]u32 = @splat(0),
    tmp_i32: u32 = 0,
    pred_uses_locals: bool = false,
    pred_uses_at: bool = false,
    loop_frames: [common.max_loops]LoopFrameLocals = @splat(.{}),
    loop_frame_inited: [common.max_loops]bool = @splat(false),
    cur_targets: []const u32 = &.{},
    closed_targets: u32 = 0,
    extra_depth: u32 = 0,
    cont_pc: ?u32 = null,
    cont_depth: u32 = 0,
    total_depth: u32 = 0,

    pub fn can_emit(self: *const TapeState, pc: u32) bool {
        assert(pc <= self.ops.len);
        assert(self.ctx.len == self.ops.len + 1);
        if (!self.is_action) return false;
        const k = self.ctx[pc];
        return k < 0 or self.loops.items[@intCast(k)].mode == .emit;
    }
    pub fn reject(self: *const TapeState, reason: []const u8) error{Unsupported} {
        assert(reason.len > 0);
        assert(self.ops.len > 0);
        return error.Unsupported;
    }
};

pub const WasmCtx = struct {
    gpa: Allocator,
    prog: *const GpuProgram,
    lanes: u8,
    is_w32: bool,
    cons_mask: ?WordVal,
    mb: ModuleBuilder,
    ty_expand: u32 = 0,
    ty_pred: u32 = 0,
    ty_cand: u32 = 0,
    ty_emit_inline: u32 = 0,
    inline_emit_fn: ?u32 = null,
    inline_emit_cons_fn: ?u32 = null,

    pub fn emit_cand_is_inline(self: *const WasmCtx, fast: bool) bool {
        return (if (fast) self.inline_emit_fn else self.inline_emit_cons_fn) != null;
    }

    pub fn emit_cand_fn(self: *const WasmCtx, fast: bool) u32 {
        if (fast) {
            if (self.inline_emit_fn) |fi| return fi;
        } else {
            if (self.inline_emit_cons_fn) |fi| return fi;
        }
        return cand_imp(self.lanes, fast);
    }

    pub fn init(gpa: Allocator, prog: *const GpuProgram) CompileErr!WasmCtx {
        const lanes = gpu_ir.kind_lanes(prog.word_kind);
        assert(lanes == 1 or lanes == 2 or lanes == 4 or lanes == 8);
        var mb = ModuleBuilder.init(gpa);
        errdefer mb.deinit();
        const i32_t = wasm.val_i32;
        const i64_t = wasm.val_i64;
        const ty_expand = try mb.add_type(&.{i32_t}, &.{i32_t});
        const ty_pred = try mb.add_type(&.{ i32_t, i32_t, i32_t, i32_t }, &.{i32_t});
        const ty_cand = try setup_imports(&mb);
        var ep: [12]u8 = undefined;
        ep[0..4].* = .{ i32_t, i32_t, i64_t, i64_t };
        @memset(ep[4 .. 4 + lanes], i64_t);
        const ty_emit_inline = try mb.add_type(ep[0 .. 4 + lanes], &.{i32_t});
        return .{
            .gpa = gpa,
            .prog = prog,
            .lanes = lanes,
            .is_w32 = prog.word_kind == .w32,
            .cons_mask = rt_mask.cons_read_mask(prog),
            .mb = mb,
            .ty_expand = ty_expand,
            .ty_pred = ty_pred,
            .ty_cand = ty_cand,
            .ty_emit_inline = ty_emit_inline,
        };
    }
    pub fn deinit(self: *WasmCtx) void {
        self.mb.deinit();
        self.* = undefined;
    }
};

fn setup_imports(mb: *ModuleBuilder) error{OutOfMemory}!u32 {
    const i32_t = wasm.val_i32;
    const i64_t = wasm.val_i64;
    const ty_cand = try mb.add_type(&.{ i32_t, i32_t, i64_t, i64_t }, &.{i32_t});
    const ty_slice = try mb.add_type(&.{ i32_t, i32_t, i32_t, i64_t, i32_t }, &.{i32_t});
    const ty_div = try mb.add_type(&.{ i64_t, i64_t, i32_t }, &.{i32_t});
    const ty_pbsd = try mb.add_type(&.{ i32_t, i64_t }, &.{i32_t});
    const ty_idx = try mb.add_type(&.{ i32_t, i32_t, i32_t, i32_t, i64_t, i32_t }, &.{i32_t});
    const ty_mv = try mb.add_type(&.{ i32_t, i32_t, i32_t, i32_t, i32_t, i32_t }, &.{i32_t});
    const ty_host = try mb.add_type(&.{ i32_t, i32_t, i32_t, i32_t, i32_t }, &.{i32_t});
    const tys = [import_names.len]u32{
        ty_cand,  ty_cand,  ty_cand, ty_cand, ty_cand, ty_cand, ty_cand, ty_cand,
        ty_slice, ty_slice, ty_div,  ty_div,  ty_pbsd, ty_idx,  ty_idx,  ty_mv,
        ty_mv,    ty_idx,   ty_cand, ty_host,
    };
    try mb.add_import_mem(import_module, import_mem_name, 1);
    for (import_names, tys, 0..) |name, ty, i| {
        assert(try mb.add_import_func(import_module, name, ty) == i);
    }
    return ty_cand;
}

/// Compiles `prog` to a standalone WebAssembly binary module.
/// Returns `null` on unsupported IR constructs; never swallows `error.OutOfMemory`.
pub fn compile_to_wasm(
    gpa: Allocator,
    prog: *const GpuProgram,
    sym: ?*const rt_types.JitSym,
) error{OutOfMemory}!?WasmArtifact {
    assert(prog.vars.len > 0);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    if (decline_reason(prog) != null) return null;
    return compile_inner(gpa, prog, sym) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported => return null,
    };
}

fn compile_inner(
    gpa: Allocator,
    prog: *const GpuProgram,
    sym: ?*const rt_types.JitSym,
) CompileErr!WasmArtifact {
    var wc = try WasmCtx.init(gpa, prog);
    defer wc.deinit();
    const inv_fns = try wemit.compile_inv_fns(&wc);
    defer gpa.free(inv_fns);
    const cons_fn = try wemit.compile_cons_fn(&wc);
    const impl_fns = try wemit.compile_impl_fns(&wc);
    defer gpa.free(impl_fns);
    const sym_fn: ?u32 = if (sym) |s| try wsym.compile_sym_canon(&wc, s) else null;
    const use_inline = wemit.can_inline_emit(prog, sym, sym_fn != null);
    if (use_inline) {
        const fast_fn = try wemit.compile_inline_emit(&wc, inv_fns, impl_fns, sym_fn);
        wc.inline_emit_fn = fast_fn;
        if (cons_fn) |cf| {
            wc.inline_emit_cons_fn = try wemit.compile_inline_emit_cons(
                &wc,
                cf,
                fast_fn,
                impl_fns.len > 0,
            );
        } else {
            wc.inline_emit_cons_fn = fast_fn;
        }
    }
    const bit_fn = try wrules.compile_bit_rules(&wc);
    const delta_fns = try gpa.alloc(u32, prog.delta_rules.len);
    defer gpa.free(delta_fns);
    for (prog.delta_rules, delta_fns) |dr, *dst| dst.* = try wrules.compile_delta_rule(&wc, dr);
    const act_fns = try gpa.alloc(u32, prog.actions.len);
    defer gpa.free(act_fns);
    const act_gs = try gpa.alloc(LeadingGuard, prog.actions.len);
    defer gpa.free(act_gs);
    for (prog.actions, act_fns, act_gs) |act, *dst, *lg| {
        lg.* = common.classify_action_guard(prog, act);
        dst.* = try wops.compile_action(&wc, act, lg.*);
    }
    var exports: std.ArrayList(u32) = .empty;
    defer exports.deinit(gpa);
    const expand_fn = try compile_expand_fn(&wc, bit_fn, delta_fns, act_fns, act_gs);
    try exports.append(gpa, expand_fn);
    const c = try compile_pred_exports(&wc, inv_fns, cons_fn, impl_fns, &exports);
    if (use_inline) try exports.append(gpa, try wemit.compile_expand_batch(&wc, expand_fn));
    for (exports.items, 0..) |fidx, i| {
        var name_buf: [16]u8 = undefined;
        const name = std.fmt.bufPrint(&name_buf, "f{d}", .{i}) catch unreachable;
        try wc.mb.add_export_func(name, fidx);
    }
    return .{
        .bytes = try wc.mb.finish(),
        .n_exports = @intCast(exports.items.len),
        .n_inv = c.n_inv,
        .has_cons = c.has_cons,
        .has_dom = c.has_dom,
        .n_impl = c.n_impl,
        .n_impl_init = c.n_impl_init,
        .has_batch = use_inline,
    };
}

const ExportCounts = struct {
    n_inv: u32,
    has_cons: bool,
    has_dom: bool,
    n_impl: u32,
    n_impl_init: u32,
};

fn compile_pred_exports(
    wc: *WasmCtx,
    inv_fns: []const u32,
    cons_fn: ?u32,
    impl_fns: []const u32,
    exports: *std.ArrayList(u32),
) CompileErr!ExportCounts {
    const p = wc.prog;
    for (inv_fns) |fi| try exports.append(wc.gpa, fi);
    if (cons_fn) |cf| try exports.append(wc.gpa, cf);
    const has_cons = cons_fn != null;
    var has_dom = false;
    if (!p.trusted_domains) if (p.state_domain) |r| {
        try exports.append(wc.gpa, try wops.compile_pred(wc, r));
        has_dom = true;
    };
    for (impl_fns) |fi| try exports.append(wc.gpa, fi);
    for (p.implied_inits) |r| try exports.append(wc.gpa, try wops.compile_pred(wc, r));
    return .{
        .n_inv = @intCast(p.invariants.len),
        .has_cons = has_cons,
        .has_dom = has_dom,
        .n_impl = @intCast(p.implied_actions.len),
        .n_impl_init = @intCast(p.implied_inits.len),
    };
}

fn decline_reason(prog: *const GpuProgram) ?[]const u8 {
    if (common.base_program_decline_reason("wasm JIT: ", prog)) |why| return why;
    for (prog.bit_rules) |br| if (br.action_id >= (1 << 24)) return "wasm JIT: bad bit aid";
    for (prog.delta_rules) |dr| {
        if (dr.rule.action_id >= (1 << 24)) return "wasm JIT: bad delta aid";
        if (dr.update_start > prog.rule_updates.len or
            dr.update_len > prog.rule_updates.len - dr.update_start) return "wasm JIT: bad upd";
    }
    for (prog.actions) |a| if (a.action_id >= (1 << 24) or a.ops.len == 0 or
        bad_range(prog, a.ops)) return "wasm JIT: unsupported action";
    for (prog.invariants) |inv| if (inv.fast == null and (inv.ops.len == 0 or
        bad_range(prog, inv.ops))) return "wasm JIT: unsupported inv";
    if (prog.constraints_fast == null) if (prog.constraints) |r| {
        if (bad_range(prog, r)) return "wasm JIT: unsupported constraint";
    };
    if (!prog.trusted_domains) if (prog.state_domain) |r| {
        if (bad_range(prog, r)) return "wasm JIT: unsupported domain";
    };
    for (prog.implied_actions) |r| if (bad_range(prog, r)) return "wasm JIT: unsupported impl";
    for (prog.implied_inits) |r| if (bad_range(prog, r)) return "wasm JIT: unsupported init";
    return null;
}

fn bad_range(prog: *const GpuProgram, r: ir.Range) bool {
    if (r.len == 0) return false;
    if (r.start > prog.ops.len or r.len > prog.ops.len - r.start) return true;
    for (prog.ops[r.start..][0..r.len]) |op| {
        if (op == .pop_rule or op == .bool_pop_grid) return true;
    }
    return false;
}

fn call_act(fb: *FuncBuilder, fidx: u32, rc_l: u32) !void {
    try fb.local_get(param_ctx);
    try fb.call_check_ret(fidx, rc_l);
}

fn compile_expand_fn(
    wc: *WasmCtx,
    bit_fn: ?u32,
    delta_fns: []const u32,
    act_fns: []const u32,
    gs: []const LeadingGuard,
) CompileErr!u32 {
    var fb = FuncBuilder.init(wc.gpa, 1);
    defer fb.deinit();
    const cur_ptr = try fb.add_local(wasm.val_i32);
    var cur: [8]u32 = @splat(0);
    for (0..wc.lanes) |ln| cur[ln] = try fb.add_local(wasm.val_i64);
    const val_l = try fb.add_local(wasm.val_i64);
    const rc_l = try fb.add_local(wasm.val_i32);
    try fb.ld_set(cur_ptr, param_ctx, off_cur, false);
    try wwrites.emit_load_cur_lanes(&fb, cur_ptr, wc.lanes, wc.is_w32, &cur);
    if (bit_fn) |bf| try call_act(&fb, bf, rc_l);
    for (wc.prog.delta_rules, delta_fns) |dr, df| {
        try wrules.emit_mask_match(&fb, wc.lanes, &cur, dr.rule.guard_mask, dr.rule.guard_val);
        try fb.if_void();
        try call_act(&fb, df, rc_l);
        try fb.end();
    }
    var i: usize = 0;
    while (i < act_fns.len) switch (gs[i]) {
        .none => {
            try call_act(&fb, act_fns[i], rc_l);
            i += 1;
        },
        .guard_mask => |gm| i = try emit_mask_run(
            wc,
            &fb,
            &cur,
            val_l,
            rc_l,
            act_fns,
            gs,
            i,
            gm.mask,
        ),
        .bit_test => |bt| {
            try emit_bt_act(wc, &fb, &cur, val_l, rc_l, act_fns[i], bt);
            i += 1;
        },
        .field_eq => |fe| i = try emit_fe_run(wc, &fb, &cur, val_l, rc_l, act_fns, gs, i, fe),
    };
    try fb.i32_const(0);
    return wc.mb.add_func(wc.ty_expand, &fb);
}

fn emit_bt_act(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    val_l: u32,
    rc_l: u32,
    act_fn: u32,
    bt: common.BitTest,
) !void {
    if ((bt.bit >> 6) >= wc.lanes) return error.Unsupported;
    try fb.local_get(cur[bt.bit >> 6]);
    try fb.i64_sh_op(@truncate(bt.bit), wasm.op_i64_shr_u);
    try fb.const_op(1, wasm.op_i64_and);
    try fb.const_op(bt.want, wasm.op_i64_eq);
    try fb.if_void();
    if (bt.then_fe) |fe| {
        try wwrites.emit_extract_cur_field(fb, cur, fe.off, fe.width);
        try fb.local_tee(val_l);
        if (fe.max_code < ir.mask64(fe.width)) {
            try fb.const_op(fe.max_code, wasm.op_i64_gt_u);
            try fb.if_ret(aot.status_bail);
            try fb.local_get(val_l);
        }
        try fb.const_op(fe.imm, wasm.op_i64_eq);
        try fb.if_void();
        try call_act(fb, act_fn, rc_l);
        try fb.end();
    } else try call_act(fb, act_fn, rc_l);
    try fb.end();
}

fn emit_fe_run(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    val_l: u32,
    rc_l: u32,
    fns: []const u32,
    gs: []const LeadingGuard,
    start_i: usize,
    first: common.FieldEqGuard,
) CompileErr!usize {
    var cases: std.ArrayList(ValCase) = .empty;
    defer cases.deinit(wc.gpa);
    var i = start_i;
    while (i < fns.len and gs[i] == .field_eq) {
        const g = gs[i].field_eq;
        if (g.off != first.off or g.width != first.width or g.max_code != first.max_code) break;
        if (common.cases_has_val(cases.items, g.imm)) break;
        const lo = i;
        while (i < fns.len and gs[i] == .field_eq) : (i += 1) {
            const g2 = gs[i].field_eq;
            if (g2.off != first.off or g2.width != first.width or
                g2.max_code != first.max_code or g2.imm != g.imm) break;
        }
        try cases.append(wc.gpa, .{ .val = g.imm, .lo = lo, .hi = i });
    }
    try wwrites.emit_extract_cur_field(fb, cur, first.off, first.width);
    try fb.local_set(val_l);
    if (first.max_code < ir.mask64(first.width)) {
        try fb.get_const_op(val_l, first.max_code, wasm.op_i64_gt_u);
        try fb.if_ret(aot.status_bail);
    }
    try emit_val_dispatch(wc.gpa, fb, val_l, rc_l, fns, cases.items);
    return i;
}

fn emit_mask_run(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    val_l: u32,
    rc_l: u32,
    fns: []const u32,
    gs: []const LeadingGuard,
    start_i: usize,
    mask: WordVal,
) CompileErr!usize {
    if (common.single_active_lane(wc.lanes, mask)) |ln| {
        const m = mask[ln];
        const tz: u6 = @intCast(@ctz(m));
        const wd: u8 = @intCast(@popCount(m));
        const contig = (m >> tz) == ir.mask64(wd);
        var cases: std.ArrayList(ValCase) = .empty;
        defer cases.deinit(wc.gpa);
        const end_i = try common.collect_mask_cases(
            wc.gpa,
            wc.lanes,
            gs,
            start_i,
            mask,
            ln,
            contig,
            &cases,
        );
        if (cases.items.len >= 2) {
            if (contig)
                try wwrites.emit_extract_cur_field(fb, cur, @intCast(ln * 64 + tz), wd)
            else {
                try fb.local_get(cur[ln]);
                try fb.i64_and_m(m);
            }
            try fb.local_set(val_l);
            try emit_val_dispatch(wc.gpa, fb, val_l, rc_l, fns, cases.items);
            return end_i;
        }
    }
    const gm = gs[start_i].guard_mask;
    try wrules.emit_mask_match(fb, wc.lanes, cur, gm.mask, gm.val);
    try fb.if_void();
    try call_act(fb, fns[start_i], rc_l);
    try fb.end();
    return start_i + 1;
}

fn emit_val_dispatch(
    gpa: Allocator,
    fb: *FuncBuilder,
    val_l: u32,
    rc_l: u32,
    fns: []const u32,
    cases: []const ValCase,
) !void {
    if (cases.len <= 4) return emit_val_bsearch(fb, val_l, rc_l, fns, cases);
    const sorted = try gpa.dupe(ValCase, cases);
    defer gpa.free(sorted);
    std.mem.sort(ValCase, sorted, {}, common.val_case_less);
    try emit_val_bsearch(fb, val_l, rc_l, fns, sorted);
}

fn emit_val_bsearch(
    fb: *FuncBuilder,
    val_l: u32,
    rc_l: u32,
    fns: []const u32,
    cases: []const ValCase,
) !void {
    const Frame = union(enum) { node: []const ValCase, emit_else: void, emit_end: void };
    var stack: [96]Frame = undefined;
    var sp: usize = 1;
    stack[0] = .{ .node = cases };
    while (sp > 0) {
        sp -= 1;
        switch (stack[sp]) {
            .emit_else => try fb.else_op(),
            .emit_end => try fb.end(),
            .node => |cur_cases| if (cur_cases.len <= 4) {
                for (cur_cases, 0..) |cs, ci| {
                    try fb.get_const_op(val_l, cs.val, wasm.op_i64_eq);
                    try fb.if_void();
                    for (cs.lo..cs.hi) |ai| try call_act(fb, fns[ai], rc_l);
                    if (ci + 1 < cur_cases.len) try fb.else_op();
                }
                for (0..cur_cases.len) |_| try fb.end();
            } else {
                const mid = cur_cases.len / 2;
                try fb.get_const_op(val_l, cur_cases[mid].val, wasm.op_i64_lt_u);
                try fb.if_void();
                if (sp + 4 > stack.len) return error.Unsupported;
                stack[sp] = .emit_end;
                stack[sp + 1] = .{ .node = cur_cases[mid..] };
                stack[sp + 2] = .emit_else;
                stack[sp + 3] = .{ .node = cur_cases[0..mid] };
                sp += 4;
            },
        }
    }
}

pub fn emit_pop_count(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    m: WordVal,
    h: u32,
) !void {
    var seen: u32 = 0;
    for (0..wc.lanes) |ln| {
        const lm = if (wc.is_w32) m[ln] & std.math.maxInt(u32) else m[ln];
        if (lm == 0) continue;
        try fb.local_get(t.cur_locals[ln]);
        try fb.i64_and_m(lm);
        try fb.emit_op(wasm.op_i64_popcnt);
        if (seen > 0) try fb.emit_op(wasm.op_i64_add);
        seen += 1;
    }
    if (seen == 0) try fb.i64_const(0);
    try fb.local_set(t.slot_locals[h]);
}

pub fn emit_mask_test(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    op: GpuOp,
    h: u32,
) !void {
    const m: WordVal = switch (op) {
        .test_mask_any, .test_mask_all, .test_mask_none => |w| w,
        else => unreachable,
    };
    if (op == .test_mask_all) {
        try wrules.emit_mask_match(fb, wc.lanes, &t.cur_locals, m, m);
        try fb.emit_op(wasm.op_i64_extend_i32_u);
        return fb.local_set(t.slot_locals[h]);
    }
    var seen: u32 = 0;
    for (0..wc.lanes) |ln| {
        if (m[ln] == 0) continue;
        try fb.local_get(t.cur_locals[ln]);
        try fb.i64_and_m(m[ln]);
        if (seen > 0) try fb.emit_op(wasm.op_i64_or);
        seen += 1;
    }
    if (seen == 0) try fb.i64_const(@intFromBool(op == .test_mask_none)) else {
        if (op == .test_mask_any)
            try fb.const_op(0, wasm.op_i64_ne)
        else
            try fb.emit_op(wasm.op_i64_eqz);
        try fb.emit_op(wasm.op_i64_extend_i32_u);
    }
    try fb.local_set(t.slot_locals[h]);
}

pub fn collect_targets(
    gpa: std.mem.Allocator,
    t: *const TapeState,
    start_pc: u32,
    end_pc: u32,
    rk: i32,
    out: *std.ArrayList(u32),
) !void {
    var pc = start_pc;
    while (pc < end_pc) : (pc += 1) {
        if (t.ctx[pc] != rk or t.in_h[pc] < 0 or t.bail_at[pc]) continue;
        const tgt: u32 = switch (t.ops[pc]) {
            .jump, .jump_if_false, .jump_if_true => |x| x,
            else => continue,
        };
        if (t.cont_pc != null and tgt == t.cont_pc.?) continue;
        if (tgt > pc and tgt <= end_pc) try out.append(gpa, tgt);
    }
    std.mem.sort(u32, out.items, {}, std.sort.asc(u32));
    var w: usize = 0;
    for (out.items) |v| if (w == 0 or out.items[w - 1] != v) {
        out.items[w] = v;
        w += 1;
    };
    out.shrinkRetainingCapacity(w);
}
