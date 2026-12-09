//! BTOR2 hardware model-checking exporter, witness decoder, and external IC3/PDR solver bridge
//! (`--export-btor2 FILE`, `--symbolic=ic3`, `--ic3-solver PATH`).
//!
//! Lowers finite-domain TLA+ specifications (leveraging `bitpack_infer.infer_state_layout` with an
//! iterative AST domain-inference fallback) into standard BTOR2 (Niemetz et al., CAV 2018):
//! - `sort bitvec W`, `state` nodes with exact bit-widths and non-power-of-two domain `constraint`s
//! - deterministic constant `init` when `Init` is a singleton, or a 1-bit `__init_done` latch +
//!   primary `input`s so multi-state `Init` sets work uniformly across all BTOR2 solvers
//! - disjunctive `Next` transition logic via action-selector `input`s, guards, `ite` updates, and
//!   TLA+ stuttering (`[Next]_vars`) so deadlock states never mask invariant violations
//! - `bad` nodes for each negated safety `INVARIANT` (and optional deadlock) with TLA+ symbol names
//! - BTOR2 witness (`sat`/`unsat`) parser + topological DAG circuit simulator + independent
//!   `eval.ModelEnv` trace replay verifier (100% sound: zero false counterexamples).
//!
//! Zero runtime recursion. OS process/file I/O is guarded for `wasm32-freestanding`.

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const types = @import("types.zig");
const bitpack_infer = @import("bitpack_infer.zig");
const simulate = @import("simulate.zig");
const module_loader = @import("module_loader.zig");
const cfg_parser = @import("cfg_parser.zig");

const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;
const none_val = value.none;

const max_nodes_default: u32 = 250_000;
const max_actions_default: u32 = 512;
const max_quant_default: u32 = 256;
const max_lower_steps: u32 = 250_000;
const max_lower_frames: u32 = 2048;
const max_call_depth: u32 = 32;
const const_eval_budget: u64 = 100_000;
const max_bv_bits: u32 = 256;
const max_witness_frames: u32 = 16_384;
const max_solver_output: usize = 32 * 1024 * 1024;
const solver_timeout_s: i64 = 120;

comptime {
    assert(max_bv_bits == 256);
    assert(max_call_depth <= 64);
    assert(max_lower_frames >= 256);
}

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

// ==================================================================== BTOR2 DAG & serializer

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

    fn mnemonic(self: BtorOp) []const u8 {
        assert(@intFromEnum(self) <= @intFromEnum(BtorOp.ite));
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

const CacheKey = struct {
    op: BtorOp,
    sid: u32,
    a: u32,
    b: u32,
    c: u32,
    val: u64,
};

const BtorBuilder = struct {
    arena: Allocator,
    max_nodes: u32,
    nodes: std.ArrayList(BtorNode) = .empty,
    sorts: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    cache: std.AutoHashMapUnmanaged(CacheKey, u32) = .empty,
    states: std.ArrayList(StateFieldMeta) = .empty,
    inputs: std.ArrayList(InputMeta) = .empty,
    bads: std.ArrayList(BadProp) = .empty,
    constraint_count: u32 = 0,
    bv1: u32 = 0,
    zero1: u32 = 0,
    one1: u32 = 0,

    fn init(arena: Allocator, max_nodes: u32) BtorError!BtorBuilder {
        assert(max_nodes >= 64);
        var b: BtorBuilder = .{ .arena = arena, .max_nodes = max_nodes };
        b.bv1 = try b.sort(1);
        b.zero1 = try b.zero(1);
        b.one1 = try b.one(1);
        assert(b.bv1 == 1);
        return b;
    }

    fn emit_raw(self: *BtorBuilder, node: BtorNode) BtorError!u32 {
        assert(self.nodes.items.len <= self.max_nodes);
        if (self.nodes.items.len >= self.max_nodes) return error.Unsupported;
        const nid: u32 = @intCast(self.nodes.items.len + 1);
        var copy = node;
        copy.nid = nid;
        if (copy.sid != 0) assert(copy.sid < nid);
        if (copy.op != .slice and copy.op != .uext and copy.op != .sext) {
            if (copy.a != 0) assert(copy.a < nid);
            if (copy.b != 0) assert(copy.b < nid);
            if (copy.c != 0) assert(copy.c < nid);
        }
        try self.nodes.append(self.arena, copy);
        return nid;
    }

    fn emit_cached(self: *BtorBuilder, node: BtorNode) BtorError!u32 {
        assert(node.op != .state);
        assert(node.op != .input);
        assert(node.op != .init);
        assert(node.op != .next);
        const key: CacheKey = .{
            .op = node.op,
            .sid = node.sid,
            .a = node.a,
            .b = node.b,
            .c = node.c,
            .val = node.val,
        };
        if (self.cache.get(key)) |hit| return hit;
        const nid = try self.emit_raw(node);
        try self.cache.put(self.arena, key, nid);
        return nid;
    }

    fn width_of(self: *const BtorBuilder, nid: u32) u32 {
        assert(nid >= 1);
        assert(nid <= self.nodes.items.len);
        const w = self.nodes.items[nid - 1].width;
        assert(w >= 1);
        return w;
    }

    fn sort(self: *BtorBuilder, width: u32) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        if (self.sorts.get(width)) |sid| return sid;
        const sid = try self.emit_raw(.{
            .nid = 0,
            .op = .sort_bitvec,
            .width = width,
            .val = width,
        });
        try self.sorts.put(self.arena, width, sid);
        assert(sid >= 1);
        return sid;
    }

    fn zero(self: *BtorBuilder, width: u32) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        const sid = try self.sort(width);
        return self.emit_cached(.{ .nid = 0, .op = .zero, .sid = sid, .width = width });
    }

    fn one(self: *BtorBuilder, width: u32) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        const sid = try self.sort(width);
        return self.emit_cached(.{ .nid = 0, .op = .one, .sid = sid, .width = width });
    }

    fn ones(self: *BtorBuilder, width: u32) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        const sid = try self.sort(width);
        return self.emit_cached(.{ .nid = 0, .op = .ones, .sid = sid, .width = width });
    }

    fn const_u64(self: *BtorBuilder, width: u32, raw_val: u64) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        const masked = if (width >= 64) raw_val else raw_val & mask_bits64(width);
        if (masked == 0) return self.zero(width);
        if (masked == 1) return self.one(width);
        if (width <= 64 and masked == mask_bits64(width)) return self.ones(width);
        const sid = try self.sort(width);
        if (width <= 64) {
            return self.emit_cached(.{
                .nid = 0,
                .op = .constd,
                .sid = sid,
                .width = width,
                .val = masked,
            });
        }
        const buf = try self.arena.alloc(u8, width);
        for (0..width) |pos| {
            const bit_idx = width - 1 - pos;
            const on = bit_idx < 64 and ((masked >> @intCast(bit_idx)) & 1) != 0;
            buf[pos] = if (on) '1' else '0';
        }
        assert(buf.len == width);
        return self.emit_raw(.{
            .nid = 0,
            .op = .const_bin,
            .sid = sid,
            .width = width,
            .bits = buf,
        });
    }

    fn const_i64(self: *BtorBuilder, width: u32, v: i64) BtorError!u32 {
        assert(width >= 1);
        assert(width <= 64);
        const u: u64 = @bitCast(v);
        const masked = if (width == 64) u else u & mask_bits64(width);
        assert(width == 64 or masked <= mask_bits64(width));
        return self.const_u64(width, masked);
    }

    fn const_bv256(self: *BtorBuilder, width: u32, bv: Bv256) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        if (width <= 64) return self.const_u64(width, bv.words[0]);
        const masked = bv.mask(width);
        if (masked.is_zero()) return self.zero(width);
        const sid = try self.sort(width);
        const buf = try self.arena.alloc(u8, width);
        for (0..width) |pos| {
            const bit_idx: u32 = @intCast(width - 1 - pos);
            buf[pos] = if (masked.get_bit(bit_idx)) '1' else '0';
        }
        assert(buf.len == width);
        return self.emit_raw(.{
            .nid = 0,
            .op = .const_bin,
            .sid = sid,
            .width = width,
            .bits = buf,
        });
    }

    fn add_state(self: *BtorBuilder, width: u32, max_code: u64, sym: []const u8) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        assert(sym.len > 0);
        const sid = try self.sort(width);
        const clean = try sanitize_sym(self.arena, sym);
        const nid = try self.emit_raw(.{
            .nid = 0,
            .op = .state,
            .sid = sid,
            .width = width,
            .sym = clean,
        });
        const idx: u32 = @intCast(self.states.items.len);
        try self.states.append(self.arena, .{
            .state_idx = idx,
            .nid = nid,
            .width = width,
            .max_code = max_code,
            .sym = clean,
        });
        return idx;
    }

    fn add_input(self: *BtorBuilder, width: u32, sym: []const u8) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        assert(sym.len > 0);
        const sid = try self.sort(width);
        const clean = try sanitize_sym(self.arena, sym);
        const nid = try self.emit_raw(.{
            .nid = 0,
            .op = .input,
            .sid = sid,
            .width = width,
            .sym = clean,
        });
        const idx: u32 = @intCast(self.inputs.items.len);
        try self.inputs.append(self.arena, .{
            .input_idx = idx,
            .nid = nid,
            .width = width,
            .sym = clean,
        });
        return idx;
    }

    fn add_init(self: *BtorBuilder, state_nid: u32, expr_nid: u32) BtorError!void {
        const w = self.width_of(state_nid);
        assert(self.width_of(expr_nid) == w);
        assert(expr_nid < state_nid);
        const sid = try self.sort(w);
        _ = try self.emit_raw(.{
            .nid = 0,
            .op = .init,
            .sid = sid,
            .width = w,
            .a = state_nid,
            .b = expr_nid,
        });
    }

    fn add_next(self: *BtorBuilder, state_nid: u32, expr_nid: u32) BtorError!void {
        const w = self.width_of(state_nid);
        assert(self.width_of(expr_nid) == w);
        const sid = try self.sort(w);
        _ = try self.emit_raw(.{
            .nid = 0,
            .op = .next,
            .sid = sid,
            .width = w,
            .a = state_nid,
            .b = expr_nid,
        });
    }

    fn add_constraint(self: *BtorBuilder, pred_nid: u32) BtorError!void {
        assert(self.width_of(pred_nid) == 1);
        if (pred_nid == self.one1) return;
        _ = try self.emit_raw(.{ .nid = 0, .op = .constraint, .a = pred_nid });
        self.constraint_count += 1;
        assert(self.constraint_count > 0);
    }

    fn add_bad(
        self: *BtorBuilder,
        cond_nid: u32,
        kind: BadKind,
        inv_idx: u32,
        name: []const u8,
    ) BtorError!void {
        assert(self.width_of(cond_nid) == 1);
        assert(name.len > 0);
        const prefix = if (kind == .invariant) "inv_" else "deadlock_";
        const raw_sym = try std.mem.concat(self.arena, u8, &.{ prefix, name });
        const sym = try sanitize_sym(self.arena, raw_sym);
        const nid = try self.emit_raw(.{ .nid = 0, .op = .bad, .a = cond_nid, .sym = sym });
        const bidx: u32 = @intCast(self.bads.items.len);
        try self.bads.append(self.arena, .{
            .bad_idx = bidx,
            .nid = nid,
            .kind = kind,
            .inv_idx = inv_idx,
            .name = try self.arena.dupe(u8, name),
        });
    }

    fn un_op(self: *BtorBuilder, op: BtorOp, a: u32) BtorError!u32 {
        const w = self.width_of(a);
        assert(op == .not_op or op == .neg);
        if (op == .not_op and w == 1) {
            if (a == self.zero1) return self.one1;
            if (a == self.one1) return self.zero1;
        }
        const sid = try self.sort(w);
        return self.emit_cached(.{ .nid = 0, .op = op, .sid = sid, .width = w, .a = a });
    }

    fn bin_same(self: *BtorBuilder, op: BtorOp, a: u32, b: u32) BtorError!u32 {
        const w = self.width_of(a);
        assert(self.width_of(b) == w);
        if (w == 1) {
            if (op == .and_op) {
                if (a == self.zero1 or b == self.zero1) return self.zero1;
                if (a == self.one1) return b;
                if (b == self.one1) return a;
                if (a == b) return a;
            } else if (op == .or_op) {
                if (a == self.one1 or b == self.one1) return self.one1;
                if (a == self.zero1) return b;
                if (b == self.zero1) return a;
                if (a == b) return a;
            }
        }
        const sid = try self.sort(w);
        return self.emit_cached(.{
            .nid = 0,
            .op = op,
            .sid = sid,
            .width = w,
            .a = a,
            .b = b,
        });
    }

    fn cmp_op(self: *BtorBuilder, op: BtorOp, a: u32, b: u32) BtorError!u32 {
        const w = self.width_of(a);
        assert(self.width_of(b) == w);
        if (a == b) {
            return switch (op) {
                .eq, .ulte, .ugte, .slte, .sgte, .iff, .implies => self.one1,
                .neq, .ult, .ugt, .slt, .sgt => self.zero1,
                else => unreachable,
            };
        }
        return self.emit_cached(.{
            .nid = 0,
            .op = op,
            .sid = self.bv1,
            .width = 1,
            .a = a,
            .b = b,
        });
    }

    fn ite(self: *BtorBuilder, cond: u32, yes: u32, no: u32) BtorError!u32 {
        assert(self.width_of(cond) == 1);
        const w = self.width_of(yes);
        assert(self.width_of(no) == w);
        if (cond == self.one1) return yes;
        if (cond == self.zero1) return no;
        if (yes == no) return yes;
        const sid = try self.sort(w);
        return self.emit_cached(.{
            .nid = 0,
            .op = .ite,
            .sid = sid,
            .width = w,
            .a = cond,
            .b = yes,
            .c = no,
        });
    }

    fn slice(self: *BtorBuilder, a: u32, hi: u32, lo: u32) BtorError!u32 {
        const w = self.width_of(a);
        assert(lo <= hi);
        assert(hi < w);
        const out_w = hi - lo + 1;
        if (lo == 0 and out_w == w) return a;
        const sid = try self.sort(out_w);
        return self.emit_cached(.{
            .nid = 0,
            .op = .slice,
            .sid = sid,
            .width = out_w,
            .a = a,
            .b = hi,
            .c = lo,
        });
    }

    fn resize_u(self: *BtorBuilder, a: u32, target_w: u32) BtorError!u32 {
        const w = self.width_of(a);
        assert(target_w >= 1);
        assert(target_w <= max_bv_bits);
        if (w == target_w) return a;
        if (target_w < w) return self.slice(a, target_w - 1, 0);
        const sid = try self.sort(target_w);
        return self.emit_cached(.{
            .nid = 0,
            .op = .uext,
            .sid = sid,
            .width = target_w,
            .a = a,
            .b = target_w - w,
        });
    }

    fn resize_s(self: *BtorBuilder, a: u32, target_w: u32) BtorError!u32 {
        const w = self.width_of(a);
        assert(target_w >= 1);
        assert(target_w <= max_bv_bits);
        if (w == target_w) return a;
        if (target_w < w) return self.slice(a, target_w - 1, 0);
        const sid = try self.sort(target_w);
        return self.emit_cached(.{
            .nid = 0,
            .op = .sext,
            .sid = sid,
            .width = target_w,
            .a = a,
            .b = target_w - w,
        });
    }

    fn format_btor2(
        self: *const BtorBuilder,
        gpa: Allocator,
        mod_name: []const u8,
        action_count: u32,
    ) BtorError![]u8 {
        assert(self.nodes.items.len > 0);
        assert(mod_name.len > 0);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try out.print(gpa, "; Exported by ttla (tiger-tla) --export-btor2\n", .{});
        try out.print(
            gpa,
            "; Module: {s} | States: {d} | Inputs: {d} | Actions: {d} | Bad: {d}\n",
            .{
                mod_name,
                self.states.items.len,
                self.inputs.items.len,
                action_count,
                self.bads.items.len,
            },
        );
        for (self.nodes.items) |n| {
            try format_btor_line(gpa, &out, n);
        }
        return out.toOwnedSlice(gpa);
    }
};

fn format_btor_line(gpa: Allocator, out: *std.ArrayList(u8), n: BtorNode) BtorError!void {
    assert(n.nid >= 1);
    assert(n.op.mnemonic().len > 0);
    const m = n.op.mnemonic();
    switch (n.op) {
        .sort_bitvec => try out.print(gpa, "{d} {s} {d}", .{ n.nid, m, n.val }),
        .zero, .one, .ones => try out.print(gpa, "{d} {s} {d}", .{ n.nid, m, n.sid }),
        .constd => try out.print(gpa, "{d} {s} {d} {d}", .{ n.nid, m, n.sid, n.val }),
        .const_bin => try out.print(gpa, "{d} {s} {d} {s}", .{ n.nid, m, n.sid, n.bits }),
        .input, .state => try out.print(gpa, "{d} {s} {d}", .{ n.nid, m, n.sid }),
        .bad, .constraint => try out.print(gpa, "{d} {s} {d}", .{ n.nid, m, n.a }),
        .not_op, .neg => try out.print(gpa, "{d} {s} {d} {d}", .{ n.nid, m, n.sid, n.a }),
        .uext, .sext => try out.print(gpa, "{d} {s} {d} {d} {d}", .{
            n.nid, m, n.sid, n.a, n.b,
        }),
        .slice => try out.print(gpa, "{d} {s} {d} {d} {d} {d}", .{
            n.nid, m, n.sid, n.a, n.b, n.c,
        }),
        .ite => try out.print(gpa, "{d} {s} {d} {d} {d} {d}", .{
            n.nid, m, n.sid, n.a, n.b, n.c,
        }),
        else => try out.print(gpa, "{d} {s} {d} {d} {d}", .{ n.nid, m, n.sid, n.a, n.b }),
    }
    if (n.sym.len > 0) {
        try out.print(gpa, " {s}", .{n.sym});
    }
    try out.append(gpa, '\n');
}

fn sanitize_sym(arena: Allocator, raw: []const u8) BtorError![]u8 {
    assert(raw.len > 0);
    assert(raw.len < 4096);
    const out = try arena.alloc(u8, raw.len);
    for (raw, 0..) |ch, i| {
        const ok = (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or
            (ch >= '0' and ch <= '9') or ch == '_' or ch == '.' or ch == '[' or ch == ']';
        out[i] = if (ok) ch else '_';
    }
    return out;
}

fn mask_bits64(w: u32) u64 {
    assert(w >= 1);
    assert(w <= 64);
    const mask: u64 = if (w == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(w)) - 1;
    assert(mask != 0);
    return mask;
}

fn bit_width_u64(max_val: u64) u32 {
    if (max_val == 0) return 1;
    const w: u32 = @intCast(64 - @clz(max_val));
    assert(w >= 1);
    assert(w <= 64);
    assert(w == 64 or max_val <= mask_bits64(w));
    return w;
}

// ==================================================================== 256-bit value for DAG sim

pub const Bv256 = struct {
    words: [4]u64 = .{ 0, 0, 0, 0 },

    fn from_u64(v: u64) Bv256 {
        const out: Bv256 = .{ .words = .{ v, 0, 0, 0 } };
        assert(out.words[0] == v);
        assert(out.words[1] == 0);
        return out;
    }

    fn is_zero(self: Bv256) bool {
        const z = (self.words[0] | self.words[1] | self.words[2] | self.words[3]) == 0;
        assert(!z or self.words[0] == 0);
        assert(!z or self.words[3] == 0);
        return z;
    }

    fn get_bit(self: Bv256, idx: u32) bool {
        assert(idx < max_bv_bits);
        const w = idx / 64;
        const sh: u6 = @intCast(idx % 64);
        assert(w < 4);
        return ((self.words[w] >> sh) & 1) != 0;
    }

    fn set_bit(self: *Bv256, idx: u32) void {
        assert(idx < max_bv_bits);
        const w = idx / 64;
        const sh: u6 = @intCast(idx % 64);
        self.words[w] |= @as(u64, 1) << sh;
        assert(self.get_bit(idx));
    }

    fn mask(self: Bv256, width: u32) Bv256 {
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

    fn eql(a: Bv256, b: Bv256) bool {
        assert(a.words.len == 4);
        assert(b.words.len == 4);
        const same = std.mem.eql(u64, &a.words, &b.words);
        assert(!same or a.words[0] == b.words[0]);
        return same;
    }

    fn bit_not(self: Bv256, width: u32) Bv256 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        const out: Bv256 = .{ .words = .{
            ~self.words[0], ~self.words[1], ~self.words[2], ~self.words[3],
        } };
        assert(out.words[0] == ~self.words[0]);
        return out.mask(width);
    }

    fn bit_and(a: Bv256, b: Bv256) Bv256 {
        assert(a.words.len == 4);
        assert(b.words.len == 4);
        return .{ .words = .{
            a.words[0] & b.words[0], a.words[1] & b.words[1],
            a.words[2] & b.words[2], a.words[3] & b.words[3],
        } };
    }

    fn bit_or(a: Bv256, b: Bv256) Bv256 {
        assert(a.words.len == 4);
        assert(b.words.len == 4);
        return .{ .words = .{
            a.words[0] | b.words[0], a.words[1] | b.words[1],
            a.words[2] | b.words[2], a.words[3] | b.words[3],
        } };
    }

    fn bit_xor(a: Bv256, b: Bv256) Bv256 {
        assert(a.words.len == 4);
        assert(b.words.len == 4);
        return .{ .words = .{
            a.words[0] ^ b.words[0], a.words[1] ^ b.words[1],
            a.words[2] ^ b.words[2], a.words[3] ^ b.words[3],
        } };
    }

    fn parse_bin(bits: []const u8) BtorError!Bv256 {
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

    fn slice_bits(self: Bv256, hi: u32, lo: u32) Bv256 {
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

    fn shl(self: Bv256, shift: u32, width: u32) Bv256 {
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

    fn shr(self: Bv256, shift: u32, width: u32) Bv256 {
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

    fn as_signed(self: Bv256, width: u32) i64 {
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

// ==================================================================== Domain & schema inference

const ModelSchema = struct {
    vars: []VarMeta,
    int_width: u32,
    exact_domains: bool,
};

fn build_schema(gpa: Allocator, arena: Allocator, env: *ModelEnv) BtorError!ModelSchema {
    assert(env.frozen);
    assert(env.var_count() > 0);
    if (bitpack_infer.infer_state_layout(gpa, env)) |retained_val| {
        var retained = retained_val;
        defer retained.deinit(gpa);
        return schema_from_bitpack(arena, env, &retained);
    } else |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return fallback_infer_schema(arena, env),
    }
}

fn schema_from_bitpack(
    arena: Allocator,
    env: *ModelEnv,
    retained: *const bitpack_infer.RetainedLayout,
) BtorError!ModelSchema {
    const n = env.var_count();
    assert(retained.layout.variables.len == n);
    assert(n > 0);
    const vars = try arena.alloc(VarMeta, n);
    var max_mag: u64 = 16;
    for (retained.layout.variables, 0..) |rv, vi| {
        const vname = env.vars.items[vi];
        vars[vi] = try convert_bp_var(arena, env, retained.decode_pool, vname, rv.domain, &max_mag);
    }
    scan_ast_int_literals(env, &max_mag);
    const iw = pick_int_width(max_mag);
    return .{ .vars = vars, .int_width = iw, .exact_domains = true };
}

fn convert_bp_var(
    arena: Allocator,
    env: *ModelEnv,
    src: *const value.ValuePool,
    vname: StrId,
    dom: bitpack_infer.Domain,
    max_mag: *u64,
) BtorError!VarMeta {
    assert(vname != invalid);
    assert(src != &env.pool);
    return switch (dom) {
        .boolean, .integer, .enumeration, .subset => blk: {
            const sc = switch (dom) {
                .boolean => bitpack_infer.Scalar.boolean,
                .integer => |r| bitpack_infer.Scalar{ .integer = r },
                .enumeration => |xs| bitpack_infer.Scalar{ .enumeration = xs },
                .subset => |xs| bitpack_infer.Scalar{ .subset = xs },
                else => unreachable,
            };
            break :blk .{
                .kind = .scalar,
                .name = vname,
                .scalar = try convert_bp_scalar(arena, env, src, sc, max_mag),
            };
        },
        .function => |f| blk: {
            const keys = try import_value_slice(arena, src, &env.pool, f.keys);
            const elem = try convert_bp_scalar(arena, env, src, f.elem, max_mag);
            break :blk .{ .kind = .function, .name = vname, .scalar = elem, .fcn_keys = keys };
        },
        .record => |fields| blk: {
            const out = try arena.alloc(RecFieldMeta, fields.len);
            for (fields, 0..) |rf, i| {
                const name_txt = src.strings.get(rf.name);
                const sid = try env.strings.intern(env.gpa, name_txt);
                out[i] = .{
                    .name = sid,
                    .dom = try convert_bp_scalar(arena, env, src, rf.scalar, max_mag),
                    .state_idx = 0,
                };
            }
            break :blk .{ .kind = .record, .name = vname, .rec_fields = out };
        },
        .sequence => |s| .{
            .kind = .sequence,
            .name = vname,
            .scalar = try convert_bp_scalar(arena, env, src, s.elem, max_mag),
            .seq_cap = s.capacity,
        },
    };
}

fn convert_bp_scalar(
    arena: Allocator,
    env: *ModelEnv,
    src: *const value.ValuePool,
    sc: bitpack_infer.Scalar,
    max_mag: *u64,
) BtorError!ScalarDomain {
    assert(src != &env.pool);
    assert(max_mag.* >= 1);
    return switch (sc) {
        .boolean => .{ .kind = .boolean, .width = 1, .max_code = 1 },
        .integer => |r| blk: {
            assert(r.lo <= r.hi);
            const span: u64 = @intCast(@as(i64, r.hi) - @as(i64, r.lo));
            const mag = @max(@abs(@as(i64, r.lo)), @abs(@as(i64, r.hi)));
            max_mag.* = @max(max_mag.*, mag);
            break :blk .{
                .kind = .integer,
                .lo = r.lo,
                .hi = r.hi,
                .width = bit_width_u64(span),
                .max_code = span,
            };
        },
        .enumeration => |ids| blk: {
            if (ids.len == 0) return error.Unsupported;
            const vals = try import_value_slice(arena, src, &env.pool, ids);
            const mc: u64 = vals.len - 1;
            break :blk .{
                .kind = .enumeration,
                .vals = vals,
                .width = bit_width_u64(mc),
                .max_code = mc,
            };
        },
        .subset => |ids| blk: {
            if (ids.len > max_bv_bits) return error.Unsupported;
            const vals = try import_value_slice(arena, src, &env.pool, ids);
            const w: u32 = @max(@as(u32, 1), @as(u32, @intCast(vals.len)));
            const mc: u64 = if (vals.len == 0)
                0
            else if (vals.len <= 64)
                mask_bits64(@intCast(vals.len))
            else
                std.math.maxInt(u64);
            break :blk .{ .kind = .subset, .vals = vals, .width = w, .max_code = mc };
        },
    };
}

fn import_value_slice(
    arena: Allocator,
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    ids: []const ValueId,
) BtorError![]const ValueId {
    assert(src != dst);
    assert(ids.len <= 1024);
    const out = try arena.alloc(ValueId, ids.len);
    for (ids, 0..) |id, i| {
        const imported = try import_value(src, dst, id);
        out[i] = dst.promote(imported) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return error.EvalFailed,
        };
    }
    return out;
}

fn import_value(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    root: ValueId,
) BtorError!ValueId {
    assert(src != dst);
    assert(root != none_val);
    const CopyTask = struct { id: ValueId, build: bool = false };
    var work: std.ArrayList(CopyTask) = .empty;
    defer work.deinit(dst.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(dst.gpa);
    try work.append(dst.gpa, .{ .id = root });
    var steps: u32 = 0;
    while (work.pop()) |task| : (steps += 1) {
        if (steps >= 16_384) return error.Unsupported;
        const e = src.get(task.id);
        if (try import_leaf(src, dst, task.id, e)) |leaf| {
            try vals.append(dst.gpa, leaf);
            continue;
        }
        const child_count: usize = if (e.tag == .fcn) e.n * 2 else e.n;
        const start: usize = if (e.tag == .record) e.n else 0;
        if (!task.build) {
            try work.append(dst.gpa, .{ .id = task.id, .build = true });
            var k = child_count + start;
            while (k > start) {
                k -= 1;
                try work.append(dst.gpa, .{ .id = src.kid(task.id, @intCast(k)) });
            }
            continue;
        }
        assert(vals.items.len >= child_count);
        const base = vals.items.len - child_count;
        const built = try build_imported_compound(src, dst, task.id, e, vals.items[base..]);
        vals.shrinkRetainingCapacity(base);
        try vals.append(dst.gpa, built);
    }
    assert(vals.items.len == 1);
    return vals.items[0];
}

fn import_leaf(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    id: ValueId,
    e: value.Entry,
) BtorError!?ValueId {
    assert(src != dst);
    assert(id != none_val);
    return switch (e.tag) {
        .bool_v => dst.mk_bool(e.i != 0),
        .int_v => dst.mk_int(e.i) catch return error.EvalFailed,
        .str_v => blk: {
            const sid = try dst.strings.intern(dst.gpa, src.strings.get(e.a));
            break :blk dst.mk_str(sid) catch return error.OutOfMemory;
        },
        .model_v => blk: {
            const sid = try dst.strings.intern(dst.gpa, src.strings.get(e.a));
            break :blk dst.mk_model(sid) catch return error.OutOfMemory;
        },
        .interval => dst.mk_interval(e.i, src.interval_hi(id)) catch return error.EvalFailed,
        else => null,
    };
}

fn build_imported_compound(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    id: ValueId,
    e: value.Entry,
    kids: []const ValueId,
) BtorError!ValueId {
    assert(src != dst);
    assert(kids.len == e.n or kids.len == 2 * e.n);
    return switch (e.tag) {
        .tuple => dst.mk_tuple(kids) catch return error.EvalFailed,
        .set_enum => dst.mk_set(kids) catch return error.EvalFailed,
        .fcn => dst.mk_fcn_pairs(kids[0..e.n], kids[e.n..]) catch return error.EvalFailed,
        .record => blk: {
            if (e.n > 64) return error.Unsupported;
            var names: [64]StrId = undefined;
            for (0..e.n) |i| {
                const src_s = src.kid(id, @intCast(i));
                names[i] = try dst.strings.intern(dst.gpa, src.strings.get(src_s));
            }
            break :blk dst.mk_record(names[0..e.n], kids) catch return error.EvalFailed;
        },
        else => error.Unsupported,
    };
}

// ---- fallback iterative domain inference (handles specs >511 bits or missing TypeOK) ----

const FallbackHint = struct {
    exact: ?VarMeta = null,
    seen_bool: bool = false,
    lo: i64 = std.math.maxInt(i64),
    hi: i64 = std.math.minInt(i64),
    saw_arith: bool = false,
    enums: std.ArrayList(ValueId) = .empty,
};

fn fallback_infer_schema(arena: Allocator, env: *ModelEnv) BtorError!ModelSchema {
    const n = env.var_count();
    assert(env.frozen);
    assert(n > 0);
    if (n > 64) return error.Unsupported;
    const hints = try arena.alloc(FallbackHint, n);
    @memset(hints, .{});
    if (env.strings.lookup("TypeOK")) |tn| {
        const res = env.resolve_def_in_env(env.root_env(), invalid, tn) catch null;
        if (res) |rd| {
            const def = env.def_of(rd.def);
            if (def.params.len == 0 and def.body != invalid) {
                try scan_domain_hints(arena, env, hints, def.body, rd.env);
            }
        }
    }
    for (env.invariants.items) |p| try scan_domain_hints(arena, env, hints, p.node, p.env);
    for (env.constraints.items) |p| try scan_domain_hints(arena, env, hints, p.node, p.env);
    for (env.init_preds.items) |p| try scan_domain_hints(arena, env, hints, p.node, p.env);
    for (env.actions.items) |a| try scan_domain_hints(arena, env, hints, a.node, a.env);
    return finalize_fallback_hints(arena, env, hints);
}

fn scan_domain_hints(
    arena: Allocator,
    env: *ModelEnv,
    hints: []FallbackHint,
    root: NodeId,
    root_env: u32,
) BtorError!void {
    assert(root != invalid);
    assert(hints.len == env.var_count());
    const Item = struct { node: NodeId, env: u32, depth: u8 };
    var stack: std.ArrayList(Item) = .empty;
    try stack.append(arena, .{ .node = root, .env = root_env, .depth = 0 });
    var steps: u32 = 0;
    while (stack.pop()) |it| : (steps += 1) {
        if (steps >= 16_384) break;
        const e = env.node(it.node);
        switch (e) {
            .op => |op| try scan_domain_op(arena, env, hints, op, it.env, it.depth, &stack),
            .if_expr => |ie| {
                try stack.append(arena, .{ .node = ie.then_br, .env = it.env, .depth = it.depth });
                try stack.append(arena, .{ .node = ie.else_br, .env = it.env, .depth = it.depth });
            },
            .ident => |id| try scan_domain_ident(arena, env, id, it.env, it.depth, &stack),
            .apply => |ap| try scan_domain_apply(arena, env, ap, it.env, it.depth, &stack),
            .let_in => |lt| {
                const lenv = env.bind_let_defs(it.env, lt.defs, lt.insts) catch continue;
                try stack.append(arena, .{ .node = lt.body, .env = lenv, .depth = it.depth });
            },
            .quant => |q| {
                try stack.append(arena, .{ .node = q.body, .env = it.env, .depth = it.depth });
            },
            else => {},
        }
    }
}

fn scan_domain_ident(
    arena: Allocator,
    env: *ModelEnv,
    id: anytype,
    cur_env: u32,
    depth: u8,
    stack: anytype,
) BtorError!void {
    assert(id.name != invalid);
    assert(cur_env < env.cells.items.len);
    if (depth >= 8) return;
    const rd = (env.resolve_def_in_env(cur_env, id.module_alias, id.name) catch null) orelse return;
    const def = env.def_of(rd.def);
    if (def.params.len == 0 and def.body != invalid) {
        try stack.append(arena, .{ .node = def.body, .env = rd.env, .depth = depth + 1 });
    }
}

fn scan_domain_apply(
    arena: Allocator,
    env: *ModelEnv,
    ap: anytype,
    cur_env: u32,
    depth: u8,
    stack: anytype,
) BtorError!void {
    assert(ap.op_name != invalid);
    assert(cur_env < env.cells.items.len);
    if (depth >= 6) return;
    const rd = (env.resolve_def_in_env(cur_env, ap.module_alias, ap.op_name) catch null) orelse
        return;
    const def = env.def_of(rd.def);
    if (def.body != invalid and def.params.len == ap.args.len) {
        const call_env = env.bind_call_args(rd.env, rd.def, cur_env, env.node_ids(ap.args)) catch
            return;
        try stack.append(arena, .{ .node = def.body, .env = call_env, .depth = depth + 1 });
    }
}

fn scan_domain_op(
    arena: Allocator,
    env: *ModelEnv,
    hints: []FallbackHint,
    op: anytype,
    cur_env: u32,
    depth: u8,
    stack: anytype,
) BtorError!void {
    const args = env.node_ids(op.args);
    assert(args.len > 0 or op.kind == .set_enum or op.kind == .tuple);
    assert(cur_env < env.cells.items.len);
    switch (op.kind) {
        .and_op, .or_op, .conj_list, .disj_list, .imp => {
            for (args) |a| try stack.append(arena, .{ .node = a, .env = cur_env, .depth = depth });
        },
        .in_set => if (args.len == 2) {
            if (var_of_node(env, args[0], cur_env)) |vi| {
                try apply_set_hint(arena, env, &hints[vi], env.vars.items[vi], args[1], cur_env);
            }
        },
        .subseteq => if (args.len == 2) {
            if (var_of_node(env, args[0], cur_env)) |vi| {
                try apply_subset_hint(arena, env, &hints[vi], env.vars.items[vi], args[1], cur_env);
            }
        },
        .eq => if (args.len == 2) {
            try apply_eq_hint(arena, env, hints, args[0], args[1], cur_env);
            try apply_eq_hint(arena, env, hints, args[1], args[0], cur_env);
        },
        .lt, .le, .gt, .ge => if (args.len == 2) {
            if (var_of_node(env, args[0], cur_env)) |vi| {
                note_int_const(env, &hints[vi], args[1], cur_env);
            }
            if (var_of_node(env, args[1], cur_env)) |vi| {
                note_int_const(env, &hints[vi], args[0], cur_env);
            }
        },
        else => {},
    }
}

fn var_of_node(env: *ModelEnv, nid: NodeId, cur_env: u32) ?u32 {
    assert(nid != invalid);
    assert(cur_env < env.cells.items.len);
    var cur = nid;
    const e0 = env.node(cur);
    if (e0 == .op and e0.op.kind == .prime) {
        const args = env.node_ids(e0.op.args);
        if (args.len != 1) return null;
        cur = args[0];
    }
    const e = env.node(cur);
    if (e != .ident or e.ident.module_alias != invalid) return null;
    return env.var_index.get(e.ident.name);
}

fn note_int_const(env: *ModelEnv, h: *FallbackHint, nid: NodeId, cur_env: u32) void {
    assert(nid != invalid);
    assert(cur_env < env.cells.items.len);
    const v = env.eval_const_bounded(nid, cur_env, false, const_eval_budget) catch {
        env.reset_scratch();
        return;
    };
    defer env.reset_scratch();
    if (env.pool.tag(v) == .int_v) {
        const iv = env.pool.int_of(v);
        h.lo = @min(h.lo, iv);
        h.hi = @max(h.hi, iv);
    }
}

fn apply_eq_hint(
    arena: Allocator,
    env: *ModelEnv,
    hints: []FallbackHint,
    lhs: NodeId,
    rhs: NodeId,
    cur_env: u32,
) BtorError!void {
    assert(lhs != invalid);
    assert(rhs != invalid);
    assert(hints.len == env.var_count());
    const vi = var_of_node(env, lhs, cur_env) orelse return;
    const h = &hints[vi];
    const rhs_e = env.node(rhs);
    if (rhs_e == .op and (rhs_e.op.kind == .add or rhs_e.op.kind == .sub or
        rhs_e.op.kind == .mul or rhs_e.op.kind == .div_floor or rhs_e.op.kind == .mod_op))
    {
        h.saw_arith = true;
    }
    const v = env.eval_const_bounded(rhs, cur_env, false, const_eval_budget) catch {
        env.reset_scratch();
        return;
    };
    const perm = env.pool.promote(v) catch {
        env.reset_scratch();
        return;
    };
    env.reset_scratch();
    switch (env.pool.tag(perm)) {
        .bool_v => h.seen_bool = true,
        .int_v => {
            const iv = env.pool.int_of(perm);
            h.lo = @min(h.lo, iv);
            h.hi = @max(h.hi, iv);
        },
        .str_v, .model_v => try append_unique_val(arena, &env.pool, &h.enums, perm),
        else => {},
    }
}

fn apply_subset_hint(
    arena: Allocator,
    env: *ModelEnv,
    h: *FallbackHint,
    vname: StrId,
    set_node: NodeId,
    cur_env: u32,
) BtorError!void {
    assert(vname != invalid);
    assert(set_node != invalid);
    if (h.exact != null) return;
    var elems: std.ArrayList(ValueId) = .empty;
    defer elems.deinit(env.gpa);
    env.eval_set_elements(set_node, cur_env, &elems) catch {
        env.reset_scratch();
        return;
    };
    if (elems.items.len > max_bv_bits) return;
    const vals = try arena.dupe(ValueId, elems.items);
    const w: u32 = @max(@as(u32, 1), @as(u32, @intCast(vals.len)));
    const mc: u64 = if (vals.len == 0)
        0
    else if (vals.len <= 64)
        mask_bits64(@intCast(vals.len))
    else
        std.math.maxInt(u64);
    h.exact = .{
        .kind = .scalar,
        .name = vname,
        .scalar = .{ .kind = .subset, .vals = vals, .width = w, .max_code = mc },
    };
}

fn apply_set_hint(
    arena: Allocator,
    env: *ModelEnv,
    h: *FallbackHint,
    vname: StrId,
    set_node: NodeId,
    cur_env: u32,
) BtorError!void {
    assert(vname != invalid);
    assert(set_node != invalid);
    if (h.exact != null) return;
    const se = env.node(set_node);
    if (se == .op and se.op.kind == .powerset) {
        const args = env.node_ids(se.op.args);
        if (args.len == 1) return apply_subset_hint(arena, env, h, vname, args[0], cur_env);
    }
    if (se == .op and se.op.kind == .fcn_set) {
        const args = env.node_ids(se.op.args);
        if (args.len == 2) {
            if (try try_fcn_domain(arena, env, vname, args[0], args[1], cur_env)) |vm| {
                h.exact = vm;
                return;
            }
        }
    }
    if (se == .record_set) {
        if (try try_rec_domain(arena, env, vname, se.record_set, cur_env)) |vm| {
            h.exact = vm;
            return;
        }
    }
    if (try try_scalar_set_domain(arena, env, set_node, cur_env)) |sc| {
        h.exact = .{ .kind = .scalar, .name = vname, .scalar = sc };
    }
}

fn try_fcn_domain(
    arena: Allocator,
    env: *ModelEnv,
    vname: StrId,
    dom_node: NodeId,
    rng_node: NodeId,
    cur_env: u32,
) BtorError!?VarMeta {
    assert(vname != invalid);
    assert(dom_node != invalid);
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(env.gpa);
    env.eval_set_elements(dom_node, cur_env, &keys) catch {
        env.reset_scratch();
        return null;
    };
    if (keys.items.len == 0 or keys.items.len > 64) return null;
    const sc = (try try_scalar_set_domain(arena, env, rng_node, cur_env)) orelse return null;
    return .{
        .kind = .function,
        .name = vname,
        .scalar = sc,
        .fcn_keys = try arena.dupe(ValueId, keys.items),
    };
}

fn try_rec_domain(
    arena: Allocator,
    env: *ModelEnv,
    vname: StrId,
    fields_range: ast.RangeSlice,
    cur_env: u32,
) BtorError!?VarMeta {
    assert(vname != invalid);
    const fns = ast.AstStore.get_slice(ast.FieldNode, &env.store.field_nodes, fields_range);
    if (fns.len == 0 or fns.len > 64) return null;
    const out = try arena.alloc(RecFieldMeta, fns.len);
    for (fns, 0..) |fn_node, i| {
        const sc = (try try_scalar_set_domain(arena, env, fn_node.node, cur_env)) orelse
            return null;
        out[i] = .{ .name = fn_node.name, .dom = sc, .state_idx = 0 };
    }
    return .{ .kind = .record, .name = vname, .rec_fields = out };
}

fn try_scalar_set_domain(
    arena: Allocator,
    env: *ModelEnv,
    set_node: NodeId,
    cur_env: u32,
) BtorError!?ScalarDomain {
    assert(set_node != invalid);
    assert(cur_env < env.cells.items.len);
    const v = env.eval_const_bounded(set_node, cur_env, false, const_eval_budget) catch {
        env.reset_scratch();
        return null;
    };
    if (env.pool.tag(v) == .interval) {
        const lo = env.pool.get(v).i;
        const hi = env.pool.interval_hi(v);
        env.reset_scratch();
        if (lo > hi) return null;
        const lo32 = std.math.cast(i32, lo) orelse return null;
        const hi32 = std.math.cast(i32, hi) orelse return null;
        const span: u64 = @intCast(hi - lo);
        return .{
            .kind = .integer,
            .lo = lo32,
            .hi = hi32,
            .width = bit_width_u64(span),
            .max_code = span,
        };
    }
    env.reset_scratch();
    var elems: std.ArrayList(ValueId) = .empty;
    defer elems.deinit(env.gpa);
    env.eval_set_elements(set_node, cur_env, &elems) catch {
        env.reset_scratch();
        return null;
    };
    if (elems.items.len == 0 or elems.items.len > 512) return null;
    return classify_set_elements(arena, &env.pool, elems.items);
}

fn classify_set_elements(
    arena: Allocator,
    pool: *const value.ValuePool,
    items: []const ValueId,
) BtorError!?ScalarDomain {
    assert(items.len > 0);
    assert(pool.consistent());
    var all_bool = true;
    var all_int = true;
    var lo: i64 = std.math.maxInt(i64);
    var hi: i64 = std.math.minInt(i64);
    for (items) |it| {
        const t = pool.tag(it);
        if (t != .bool_v) all_bool = false;
        if (t != .int_v) {
            all_int = false;
        } else {
            const iv = pool.int_of(it);
            lo = @min(lo, iv);
            hi = @max(hi, iv);
        }
    }
    if (all_bool) return .{ .kind = .boolean, .width = 1, .max_code = 1 };
    if (all_int and lo <= hi and hi - lo < 1 << 20) {
        const lo32 = std.math.cast(i32, lo) orelse return null;
        const hi32 = std.math.cast(i32, hi) orelse return null;
        const span: u64 = @intCast(hi - lo);
        return .{
            .kind = .integer,
            .lo = lo32,
            .hi = hi32,
            .width = bit_width_u64(span),
            .max_code = span,
        };
    }
    const vals = try arena.dupe(ValueId, items);
    const mc: u64 = vals.len - 1;
    return .{ .kind = .enumeration, .vals = vals, .width = bit_width_u64(mc), .max_code = mc };
}

fn finalize_fallback_hints(
    arena: Allocator,
    env: *ModelEnv,
    hints: []const FallbackHint,
) BtorError!ModelSchema {
    const n = hints.len;
    assert(n == env.var_count() and n > 0);
    const vars = try arena.alloc(VarMeta, n);
    var exact_all = true;
    var max_mag: u64 = 16;
    for (hints, 0..) |h, i| {
        const vname = env.vars.items[i];
        if (h.exact) |vm| {
            vars[i] = vm;
            note_var_mag(vm, &max_mag);
            continue;
        }
        if (h.seen_bool and h.lo > h.hi and h.enums.items.len == 0) {
            vars[i] = .{
                .kind = .scalar,
                .name = vname,
                .scalar = .{ .kind = .boolean, .width = 1, .max_code = 1 },
            };
        } else if (h.lo <= h.hi and !h.seen_bool and h.enums.items.len == 0) {
            const lo_i: i32 = if (h.saw_arith)
                @intCast(@max(@as(i64, -128), @min(h.lo, 0)))
            else
                @intCast(std.math.clamp(h.lo, std.math.minInt(i32), std.math.maxInt(i32)));
            const hi_i: i32 = if (h.saw_arith)
                @intCast(@min(@as(i64, 32767), @max(h.hi * 4 + 16, 127)))
            else
                @intCast(std.math.clamp(h.hi, std.math.minInt(i32), std.math.maxInt(i32)));
            if (h.saw_arith) exact_all = false;
            const span: u64 = @intCast(@as(i64, hi_i) - @as(i64, lo_i));
            vars[i] = .{
                .kind = .scalar,
                .name = vname,
                .scalar = .{
                    .kind = .integer,
                    .lo = lo_i,
                    .hi = hi_i,
                    .width = bit_width_u64(span),
                    .max_code = span,
                },
            };
            note_var_mag(vars[i], &max_mag);
        } else if (h.enums.items.len > 0 and !h.seen_bool and h.lo > h.hi) {
            const mc: u64 = h.enums.items.len - 1;
            vars[i] = .{
                .kind = .scalar,
                .name = vname,
                .scalar = .{
                    .kind = .enumeration,
                    .vals = h.enums.items,
                    .width = bit_width_u64(mc),
                    .max_code = mc,
                },
            };
        } else {
            return error.Unsupported;
        }
    }
    scan_ast_int_literals(env, &max_mag);
    return .{ .vars = vars, .int_width = pick_int_width(max_mag), .exact_domains = exact_all };
}

fn note_var_mag(vm: VarMeta, max_mag: *u64) void {
    assert(max_mag.* >= 1);
    assert(vm.name != invalid);
    if (vm.kind == .record) {
        for (vm.rec_fields) |rf| {
            if (rf.dom.kind == .integer) {
                const lo_a = @abs(@as(i64, rf.dom.lo));
                const hi_a = @abs(@as(i64, rf.dom.hi));
                max_mag.* = @max(max_mag.*, @max(lo_a, hi_a));
            }
        }
        return;
    }
    if (vm.scalar.kind == .integer) {
        max_mag.* = @max(
            max_mag.*,
            @max(@abs(@as(i64, vm.scalar.lo)), @abs(@as(i64, vm.scalar.hi))),
        );
    }
}

fn scan_ast_int_literals(env: *const ModelEnv, max_mag: *u64) void {
    assert(env.frozen);
    assert(max_mag.* >= 1);
    for (env.store.nodes.items) |n| {
        if (n == .int_lit) {
            const mag = @abs(n.int_lit);
            if (mag < (@as(u64, 1) << 62)) max_mag.* = @max(max_mag.*, mag);
        }
    }
}

fn pick_int_width(max_mag: u64) u32 {
    assert(max_mag >= 1);
    const w: u32 = if (max_mag <= 2048)
        16
    else if (max_mag <= 100_000_000)
        32
    else
        64;
    assert(w == 16 or w == 32 or w == 64);
    return w;
}

fn append_unique_val(
    arena: Allocator,
    pool: *value.ValuePool,
    list: *std.ArrayList(ValueId),
    v: ValueId,
) BtorError!void {
    assert(v != none_val);
    assert(list.items.len <= 512);
    for (list.items) |existing| {
        if (pool.value_eq(existing, v) catch false) return;
    }
    if (list.items.len >= 512) return error.Unsupported;
    try list.append(arena, v);
}

// ==================================================================== Symbolic values & lowerer

const RecFieldVal = struct {
    name: StrId,
    val: SymVal,
};

const SymVal = union(enum) {
    bv_bool: u32,
    bv_int: u32,
    bv_enum: struct { nid: u32, vals: []const ValueId },
    bv_set: struct { nid: u32, vals: []const ValueId },
    record: []const RecFieldVal,
    fcn: struct { keys: []const ValueId, vals: []const SymVal },
    seq: struct { len_nid: u32, vals: []const SymVal },
    const_val: ValueId,
};

const LocalBind = struct {
    name: StrId,
    val: SymVal,
    env: u32,
};

const LowerFrameKind = enum(u8) {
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
};

const LowerFrame = struct {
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
    saved_at: ?SymVal = null,
};

const ExprLowerer = struct {
    arena: Allocator,
    env: *ModelEnv,
    b: *BtorBuilder,
    int_width: u32,
    max_quant: u32,
    cur_vars: []const SymVal,
    nxt_vars: ?[]const SymVal = null,
    prime_active: bool = false,
    locals: std.ArrayList(LocalBind) = .empty,
    at_stack: std.ArrayList(SymVal) = .empty,
    frames: std.ArrayList(LowerFrame) = .empty,
    vstack: std.ArrayList(SymVal) = .empty,
    call_depth: u32 = 0,
    steps: u32 = 0,

    fn lower(self: *ExprLowerer, root: NodeId, root_env: u32) BtorError!SymVal {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        const fbase = self.frames.items.len;
        const vbase = self.vstack.items.len;
        const lbase = self.locals.items.len;
        const abase = self.at_stack.items.len;
        errdefer {
            self.frames.shrinkRetainingCapacity(fbase);
            self.vstack.shrinkRetainingCapacity(vbase);
            self.locals.shrinkRetainingCapacity(lbase);
            self.at_stack.shrinkRetainingCapacity(abase);
        }
        try self.frames.append(self.arena, .{ .kind = .expr, .node = root, .env = root_env });
        while (self.frames.items.len > fbase) {
            self.steps += 1;
            if (self.steps > max_lower_steps) return error.Unsupported;
            if (self.frames.items.len > max_lower_frames) return error.Unsupported;
            const fr = self.frames.pop().?;
            try self.step_frame(fr);
        }
        assert(self.vstack.items.len == vbase + 1);
        return self.vstack.pop().?;
    }

    fn lower_bool(self: *ExprLowerer, root: NodeId, root_env: u32) BtorError!u32 {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        const v = try self.lower(root, root_env);
        return self.as_bool(v);
    }

    fn step_frame(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(self.steps <= max_lower_steps);
        assert(fr.env < self.env.cells.items.len);
        switch (fr.kind) {
            .expr => try self.step_expr(fr.node, fr.env),
            .op_eval => try self.step_op_eval(fr),
            .if_cond => try self.step_if_cond(fr),
            .if_then => try self.step_if_then(fr),
            .if_else => try self.step_if_else(fr),
            .case_arm_guard => try self.step_case_guard(fr),
            .case_arm_body => try self.step_case_body(fr),
            .case_other => try self.step_case_other(fr),
            .rec_field => try self.step_rec_field(fr),
            .fcn_def_step => try self.step_fcn_def(fr),
            .fcn_apply_eval => try self.step_fcn_apply(fr),
            .field_access_eval => try self.step_field_access(fr),
            .quant_step => try self.step_quant(fr),
            .choose_step => try self.step_choose(fr),
            .except_base => try self.step_except_base(fr),
            .except_key => try self.step_except_key(fr),
            .except_val => try self.step_except_val(fr),
            .call_arg => try self.step_call_arg(fr),
            .call_pop => {
                assert(self.call_depth > 0);
                self.call_depth -= 1;
                self.locals.shrinkRetainingCapacity(fr.extra_a);
            },
            .let_pop => self.locals.shrinkRetainingCapacity(fr.extra_a),
            .prime_pop => self.prime_active = fr.flag,
            .set_filter_step => try self.step_set_filter(fr),
            .set_map_step => try self.step_set_map(fr),
        }
    }

    fn step_expr(self: *ExprLowerer, nid: NodeId, cur_env: u32) BtorError!void {
        assert(nid != invalid);
        assert(cur_env < self.env.cells.items.len);
        switch (self.env.node(nid)) {
            .bool_lit => |bv| try self.vstack.append(self.arena, .{
                .bv_bool = if (bv) self.b.one1 else self.b.zero1,
            }),
            .int_lit => |iv| try self.vstack.append(self.arena, .{
                .bv_int = try self.b.const_i64(self.int_width, iv),
            }),
            .str_lit => |sid| {
                const sv = self.env.pool.mk_str(sid) catch return error.OutOfMemory;
                const pv = self.env.pool.promote(sv) catch return error.EvalFailed;
                try self.vstack.append(self.arena, .{ .const_val = pv });
            },
            .at_val => {
                if (self.at_stack.items.len == 0) return error.Unsupported;
                const top = self.at_stack.items[self.at_stack.items.len - 1];
                try self.vstack.append(self.arena, top);
            },
            .ident => |id| try self.lower_ident(nid, id.name, id.module_alias, cur_env),
            .op => |op| try self.start_op(nid, op.kind, op.args, cur_env),
            .apply => |ap| try self.start_apply(nid, ap.op_name, ap.module_alias, ap.args, cur_env),
            else => try self.step_expr_compound(nid, cur_env),
        }
    }

    fn push_expr(
        self: *ExprLowerer,
        kind: LowerFrameKind,
        nid: NodeId,
        cur_env: u32,
    ) BtorError!void {
        assert(nid != invalid);
        assert(cur_env < self.env.cells.items.len);
        try self.frames.append(self.arena, .{ .kind = kind, .node = nid, .env = cur_env });
    }

    fn step_expr_compound(self: *ExprLowerer, nid: NodeId, cur_env: u32) BtorError!void {
        assert(nid != invalid);
        assert(cur_env < self.env.cells.items.len);
        switch (self.env.node(nid)) {
            .if_expr => |ie| {
                try self.push_expr(.if_cond, nid, cur_env);
                try self.push_expr(.expr, ie.cond, cur_env);
            },
            .case_expr => |ce| try self.start_case(nid, ce, cur_env),
            .let_in => |lt| {
                const lenv = self.env.bind_let_defs(cur_env, lt.defs, lt.insts) catch
                    return error.EvalFailed;
                try self.frames.append(self.arena, .{
                    .kind = .let_pop,
                    .node = nid,
                    .env = cur_env,
                    .extra_a = @intCast(self.locals.items.len),
                });
                try self.push_expr(.expr, lt.body, lenv);
            },
            .record => |fields| try self.start_record(nid, fields, cur_env),
            .field_access => |fa| {
                try self.frames.append(self.arena, .{
                    .kind = .field_access_eval,
                    .node = nid,
                    .env = cur_env,
                    .extra_a = fa.field,
                });
                try self.push_expr(.expr, fa.rec, cur_env);
            },
            .fcn_def => |fd| try self.start_fcn_def(nid, fd, cur_env),
            .fcn_apply => |fa| try self.start_fcn_apply(nid, fa, cur_env),
            .except => |ex| {
                try self.push_expr(.except_base, nid, cur_env);
                try self.push_expr(.expr, ex.base, cur_env);
            },
            .quant => |q| try self.start_quant(nid, q, cur_env),
            .choose => |ch| try self.start_choose(nid, ch, cur_env),
            .label => |lb| try self.push_expr(.expr, lb.body, cur_env),
            .set_filter => |sf| try self.start_set_filter(nid, sf, cur_env),
            .set_map => |sm| try self.start_set_map(nid, sm, cur_env),
            else => try self.lower_const_fallback(nid, cur_env),
        }
    }

    fn lower_const_fallback(self: *ExprLowerer, nid: NodeId, cur_env: u32) BtorError!void {
        assert(nid != invalid);
        assert(cur_env < self.env.cells.items.len);
        const v = self.env.eval_const_bounded(nid, cur_env, false, const_eval_budget) catch {
            self.env.reset_scratch();
            return error.Unsupported;
        };
        const pv = self.env.pool.promote(v) catch {
            self.env.reset_scratch();
            return error.EvalFailed;
        };
        self.env.reset_scratch();
        try self.vstack.append(self.arena, try self.sym_from_const(pv));
    }

    fn sym_from_const(self: *ExprLowerer, pv: ValueId) BtorError!SymVal {
        assert(pv != none_val);
        assert(self.env.pool.consistent());
        return switch (self.env.pool.tag(pv)) {
            .bool_v => .{
                .bv_bool = if (self.env.pool.bool_of(pv)) self.b.one1 else self.b.zero1,
            },
            .int_v => .{
                .bv_int = try self.b.const_i64(self.int_width, self.env.pool.int_of(pv)),
            },
            else => .{ .const_val = pv },
        };
    }

    fn lookup_local(self: *const ExprLowerer, name: StrId) ?SymVal {
        assert(name != invalid);
        assert(self.locals.items.len <= 4096);
        var i = self.locals.items.len;
        while (i > 0) {
            i -= 1;
            if (self.locals.items[i].name == name) return self.locals.items[i].val;
        }
        return null;
    }

    fn lower_ident(
        self: *ExprLowerer,
        nid: NodeId,
        name: StrId,
        alias: StrId,
        cur_env: u32,
    ) BtorError!void {
        assert(name != invalid);
        assert(cur_env < self.env.cells.items.len);
        if (alias == invalid) {
            if (self.lookup_local(name)) |lv| {
                try self.vstack.append(self.arena, lv);
                return;
            }
            if (self.env.var_index.get(name)) |vi| {
                const table = if (self.prime_active)
                    (self.nxt_vars orelse return error.Unsupported)
                else
                    self.cur_vars;
                try self.vstack.append(self.arena, table[vi]);
                return;
            }
            const txt = self.env.name_text(name);
            if (std.mem.eql(u8, txt, "TRUE")) {
                try self.vstack.append(self.arena, .{ .bv_bool = self.b.one1 });
                return;
            }
            if (std.mem.eql(u8, txt, "FALSE")) {
                try self.vstack.append(self.arena, .{ .bv_bool = self.b.zero1 });
                return;
            }
        }
        if (self.env.resolve_def_in_env(cur_env, alias, name) catch null) |rd| {
            const def = self.env.def_of(rd.def);
            if (def.params.len == 0 and def.body != invalid) {
                if (self.call_depth >= max_call_depth) return error.Unsupported;
                self.call_depth += 1;
                try self.frames.append(self.arena, .{
                    .kind = .call_pop,
                    .node = nid,
                    .env = cur_env,
                    .extra_a = @intCast(self.locals.items.len),
                });
                try self.frames.append(self.arena, .{
                    .kind = .expr,
                    .node = def.body,
                    .env = rd.env,
                });
                return;
            }
        }
        try self.lower_const_fallback(nid, cur_env);
    }

    fn start_op(
        self: *ExprLowerer,
        nid: NodeId,
        kind: ast.OpKind,
        args_range: ast.RangeSlice,
        cur_env: u32,
    ) BtorError!void {
        const args = self.env.node_ids(args_range);
        assert(cur_env < self.env.cells.items.len);
        assert(args.len <= 256);
        if (kind == .prime) {
            if (args.len != 1 or self.nxt_vars == null) return error.Unsupported;
            try self.frames.append(self.arena, .{
                .kind = .prime_pop,
                .node = nid,
                .env = cur_env,
                .flag = self.prime_active,
            });
            self.prime_active = true;
            try self.frames.append(self.arena, .{ .kind = .expr, .node = args[0], .env = cur_env });
            return;
        }
        if (kind == .unchanged) {
            return self.lower_unchanged_pred(args[0], cur_env);
        }
        try self.frames.append(self.arena, .{
            .kind = .op_eval,
            .node = nid,
            .env = cur_env,
            .total = @intCast(args.len),
            .extra_a = @intFromEnum(kind),
        });
        var i = args.len;
        while (i > 0) {
            i -= 1;
            try self.frames.append(self.arena, .{ .kind = .expr, .node = args[i], .env = cur_env });
        }
    }

    fn lower_unchanged_pred(self: *ExprLowerer, target: NodeId, cur_env: u32) BtorError!void {
        assert(target != invalid);
        if (self.nxt_vars == null) return error.Unsupported;
        var buf: [64]u8 = undefined;
        const cnt = (self.env.resolve_unchanged_vars(target, cur_env, &buf) catch
            return error.EvalFailed) orelse return error.Unsupported;
        var acc = self.b.one1;
        for (buf[0..cnt]) |vi| {
            const eq = try self.sym_eq(self.nxt_vars.?[vi], self.cur_vars[vi]);
            acc = try self.b.bin_same(.and_op, acc, eq);
        }
        try self.vstack.append(self.arena, .{ .bv_bool = acc });
    }

    fn step_op_eval(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        const kind: ast.OpKind = @enumFromInt(fr.extra_a);
        assert(self.vstack.items.len >= fr.total);
        const base = self.vstack.items.len - fr.total;
        const args = self.vstack.items[base..];
        const res = try self.eval_op(kind, args, fr.node, fr.env);
        self.vstack.shrinkRetainingCapacity(base);
        try self.vstack.append(self.arena, res);
    }

    fn eval_op(
        self: *ExprLowerer,
        kind: ast.OpKind,
        args: []const SymVal,
        nid: NodeId,
        cur_env: u32,
    ) BtorError!SymVal {
        assert(args.len <= 256);
        assert(cur_env < self.env.cells.items.len);
        return switch (kind) {
            .not_op => .{ .bv_bool = try self.b.un_op(.not_op, try self.as_bool(args[0])) },
            .and_op, .conj_list => try self.fold_bool(.and_op, args, self.b.one1),
            .or_op, .disj_list => try self.fold_bool(.or_op, args, self.b.zero1),
            .imp => .{ .bv_bool = try self.b.cmp_op(
                .implies,
                try self.as_bool(args[0]),
                try self.as_bool(args[1]),
            ) },
            .eqv => .{ .bv_bool = try self.b.cmp_op(
                .iff,
                try self.as_bool(args[0]),
                try self.as_bool(args[1]),
            ) },
            .eq => .{ .bv_bool = try self.sym_eq(args[0], args[1]) },
            .ne => .{ .bv_bool = try self.b.un_op(.not_op, try self.sym_eq(args[0], args[1])) },
            .lt, .le, .gt, .ge, .neg, .add, .sub, .mul, .div_floor, .mod_op => self.eval_op_int(
                kind,
                args,
            ),
            .in_set => .{ .bv_bool = try self.eval_in_set(args[0], args[1], cur_env) },
            .not_in_set => blk: {
                const mem = try self.eval_in_set(args[0], args[1], cur_env);
                break :blk .{ .bv_bool = try self.b.un_op(.not_op, mem) };
            },
            .subseteq => .{ .bv_bool = try self.eval_subseteq(args[0], args[1]) },
            .cup, .cap, .set_diff => try self.eval_set_bin(kind, args[0], args[1]),
            .set_enum => try self.eval_set_enum(args, nid, cur_env),
            .tuple => try self.eval_tuple(args),
            .domain => try self.eval_domain(args[0]),
            else => self.eval_op_const(nid, cur_env),
        };
    }

    fn eval_op_int(self: *ExprLowerer, kind: ast.OpKind, args: []const SymVal) BtorError!SymVal {
        assert(args.len >= 1);
        assert(args.len <= 2);
        assert(self.int_width >= 16);
        if (kind == .neg) return .{ .bv_int = try self.b.un_op(.neg, try self.as_int(args[0])) };
        if (kind == .div_floor) return self.eval_div_floor(args[0], args[1]);
        const a = try self.as_int(args[0]);
        const b = try self.as_int(args[1]);
        return switch (kind) {
            .lt => .{ .bv_bool = try self.b.cmp_op(.slt, a, b) },
            .le => .{ .bv_bool = try self.b.cmp_op(.slte, a, b) },
            .gt => .{ .bv_bool = try self.b.cmp_op(.sgt, a, b) },
            .ge => .{ .bv_bool = try self.b.cmp_op(.sgte, a, b) },
            .add => .{ .bv_int = try self.b.bin_same(.add, a, b) },
            .sub => .{ .bv_int = try self.b.bin_same(.sub, a, b) },
            .mul => .{ .bv_int = try self.b.bin_same(.mul, a, b) },
            .mod_op => .{ .bv_int = try self.b.bin_same(.smod, a, b) },
            else => unreachable,
        };
    }

    fn eval_op_const(self: *ExprLowerer, nid: NodeId, cur_env: u32) BtorError!SymVal {
        assert(nid != invalid);
        assert(cur_env < self.env.cells.items.len);
        const v = self.env.eval_const_bounded(nid, cur_env, false, const_eval_budget) catch {
            self.env.reset_scratch();
            return error.Unsupported;
        };
        const pv = self.env.pool.promote(v) catch {
            self.env.reset_scratch();
            return error.EvalFailed;
        };
        self.env.reset_scratch();
        return self.sym_from_const(pv);
    }

    fn eval_div_floor(self: *ExprLowerer, lhs: SymVal, rhs: SymVal) BtorError!SymVal {
        const a = try self.as_int(lhs);
        const b = try self.as_int(rhs);
        assert(self.b.width_of(a) == self.int_width);
        assert(self.b.width_of(b) == self.int_width);
        const rem = try self.b.bin_same(.smod, a, b);
        const adj = try self.b.bin_same(.sub, a, rem);
        return .{ .bv_int = try self.b.bin_same(.sdiv, adj, b) };
    }

    fn fold_bool(
        self: *ExprLowerer,
        op: BtorOp,
        args: []const SymVal,
        init_v: u32,
    ) BtorError!SymVal {
        assert(op == .and_op or op == .or_op);
        assert(self.b.width_of(init_v) == 1);
        var acc = init_v;
        for (args) |a| {
            acc = try self.b.bin_same(op, acc, try self.as_bool(a));
        }
        return .{ .bv_bool = acc };
    }

    fn as_bool(self: *ExprLowerer, sv: SymVal) BtorError!u32 {
        assert(self.b.bv1 == 1);
        return switch (sv) {
            .bv_bool => |n| blk: {
                assert(self.b.width_of(n) == 1);
                break :blk n;
            },
            .const_val => |v| if (self.env.pool.tag(v) == .bool_v)
                (if (self.env.pool.bool_of(v)) self.b.one1 else self.b.zero1)
            else
                error.Unsupported,
            else => error.Unsupported,
        };
    }

    fn as_int(self: *ExprLowerer, sv: SymVal) BtorError!u32 {
        assert(self.int_width >= 16);
        return switch (sv) {
            .bv_int => |n| blk: {
                assert(self.b.width_of(n) == self.int_width);
                break :blk n;
            },
            .const_val => |v| if (self.env.pool.tag(v) == .int_v)
                self.b.const_i64(self.int_width, self.env.pool.int_of(v))
            else
                error.Unsupported,
            else => error.Unsupported,
        };
    }

    fn const_of_sym(self: *ExprLowerer, sv: SymVal) ?ValueId {
        assert(self.env.pool.consistent());
        if (sv == .const_val) return sv.const_val;
        if (sv == .bv_bool) {
            if (sv.bv_bool == self.b.one1) return self.env.pool.mk_bool(true);
            if (sv.bv_bool == self.b.zero1) return self.env.pool.mk_bool(false);
        }
        if (sv == .bv_int) {
            const node = self.b.nodes.items[sv.bv_int - 1];
            const val_opt: ?i64 = switch (node.op) {
                .zero => 0,
                .one => 1,
                .constd => Bv256.from_u64(node.val).as_signed(self.int_width),
                else => null,
            };
            if (val_opt) |iv| {
                const id = self.env.pool.mk_int(iv) catch return null;
                return self.env.pool.promote(id) catch null;
            }
        }
        return null;
    }

    fn try_const_record(self: *ExprLowerer, fields: []const RecFieldVal) BtorError!?ValueId {
        assert(fields.len <= 64);
        assert(self.env.pool.consistent());
        var names: [64]StrId = undefined;
        var vals: [64]ValueId = undefined;
        for (fields, 0..) |f, i| {
            names[i] = f.name;
            vals[i] = self.const_of_sym(f.val) orelse return null;
        }
        const rec = self.env.pool.mk_record(names[0..fields.len], vals[0..fields.len]) catch
            return error.EvalFailed;
        return self.env.pool.promote(rec) catch return error.EvalFailed;
    }

    fn sym_eq(self: *ExprLowerer, a: SymVal, b: SymVal) BtorError!u32 {
        assert(self.b.bv1 == 1);
        assert(self.int_width >= 16);
        if (a == .bv_bool and b == .bv_bool) return self.b.cmp_op(.eq, a.bv_bool, b.bv_bool);
        if (a == .bv_int and b == .bv_int) return self.b.cmp_op(.eq, a.bv_int, b.bv_int);
        if (a == .bv_enum and b == .bv_enum) return self.enum_eq_enum(a, b);
        if (a == .bv_enum) return self.enum_eq_other(a, b);
        if (b == .bv_enum) return self.enum_eq_other(b, a);
        if (a == .bv_set and b == .bv_set) return self.set_eq_set(a, b);
        if (a == .bv_set) return self.set_eq_other(a, b);
        if (b == .bv_set) return self.set_eq_other(b, a);
        if (a == .record and b == .record) return self.rec_eq_rec(a.record, b.record);
        if (a == .record and b == .const_val) return self.rec_eq_const(a.record, b.const_val);
        if (b == .record and a == .const_val) return self.rec_eq_const(b.record, a.const_val);
        if (a == .fcn and b == .fcn) return self.fcn_eq_fcn(a, b);
        if (a == .seq and b == .seq) return self.seq_eq_seq(a, b);
        if (a == .const_val and b == .const_val) {
            const same = self.env.pool.value_eq(a.const_val, b.const_val) catch
                return error.EvalFailed;
            return if (same) self.b.one1 else self.b.zero1;
        }
        return error.Unsupported;
    }

    fn enum_eq_enum(self: *ExprLowerer, a: SymVal, b: SymVal) BtorError!u32 {
        assert(a == .bv_enum);
        assert(b == .bv_enum);
        if (a.bv_enum.vals.ptr == b.bv_enum.vals.ptr and a.bv_enum.vals.len == b.bv_enum.vals.len) {
            return self.b.cmp_op(.eq, a.bv_enum.nid, b.bv_enum.nid);
        }
        const wa = self.b.width_of(a.bv_enum.nid);
        const wb = self.b.width_of(b.bv_enum.nid);
        var acc = self.b.zero1;
        for (a.bv_enum.vals, 0..) |va, ia| {
            for (b.bv_enum.vals, 0..) |vb, ib| {
                if (self.env.pool.value_eq(va, vb) catch false) {
                    const ca = try self.b.cmp_op(.eq, a.bv_enum.nid, try self.b.const_u64(wa, ia));
                    const cb = try self.b.cmp_op(.eq, b.bv_enum.nid, try self.b.const_u64(wb, ib));
                    acc = try self.b.bin_same(.or_op, acc, try self.b.bin_same(.and_op, ca, cb));
                }
            }
        }
        return acc;
    }

    fn enum_eq_other(self: *ExprLowerer, e: SymVal, other: SymVal) BtorError!u32 {
        assert(e == .bv_enum);
        const w = self.b.width_of(e.bv_enum.nid);
        if (self.const_of_sym(other)) |cv| {
            for (e.bv_enum.vals, 0..) |v, i| {
                if (self.env.pool.value_eq(v, cv) catch false) {
                    return self.b.cmp_op(.eq, e.bv_enum.nid, try self.b.const_u64(w, i));
                }
            }
            return self.b.zero1;
        }
        var acc = self.b.zero1;
        for (e.bv_enum.vals, 0..) |v, i| {
            const is_i = try self.b.cmp_op(.eq, e.bv_enum.nid, try self.b.const_u64(w, i));
            const eq_o = try self.sym_eq(try self.sym_from_const(v), other);
            acc = try self.b.bin_same(.or_op, acc, try self.b.bin_same(.and_op, is_i, eq_o));
        }
        return acc;
    }

    fn set_eq_set(self: *ExprLowerer, a: SymVal, b: SymVal) BtorError!u32 {
        assert(a == .bv_set);
        assert(b == .bv_set);
        if (a.bv_set.vals.ptr == b.bv_set.vals.ptr and a.bv_set.vals.len == b.bv_set.vals.len) {
            return self.b.cmp_op(.eq, a.bv_set.nid, b.bv_set.nid);
        }
        const sub1 = try self.eval_subseteq(a, b);
        const sub2 = try self.eval_subseteq(b, a);
        return self.b.bin_same(.and_op, sub1, sub2);
    }

    fn set_eq_other(self: *ExprLowerer, s: SymVal, other: SymVal) BtorError!u32 {
        assert(s == .bv_set);
        const mask_nid = (try self.const_set_as_mask(other, s.bv_set.vals)) orelse
            return self.b.zero1;
        return self.b.cmp_op(.eq, s.bv_set.nid, mask_nid);
    }

    fn const_set_as_mask(
        self: *ExprLowerer,
        sv: SymVal,
        universe: []const ValueId,
    ) BtorError!?u32 {
        assert(universe.len <= max_bv_bits);
        const w: u32 = @max(@as(u32, 1), @as(u32, @intCast(universe.len)));
        if (sv == .bv_set) {
            if (sv.bv_set.vals.ptr == universe.ptr and sv.bv_set.vals.len == universe.len) {
                return sv.bv_set.nid;
            }
            var mask = try self.b.zero(w);
            for (sv.bv_set.vals, 0..) |ev, i| {
                const bit = try self.b.slice(sv.bv_set.nid, @intCast(i), @intCast(i));
                const idx = find_val_index(&self.env.pool, universe, ev) orelse return null;
                var bv_one: Bv256 = .{};
                bv_one.set_bit(idx);
                const bit_mask = try self.b.const_bv256(w, bv_one);
                mask = try self.b.ite(bit, try self.b.bin_same(.or_op, mask, bit_mask), mask);
            }
            return mask;
        }
        if (sv != .const_val or !self.env.pool.is_set(sv.const_val)) return null;
        const en = self.env.pool.elems(sv.const_val) catch return error.EvalFailed;
        const cnt = self.env.pool.elem_count(en);
        var bv: Bv256 = .{};
        var k: u32 = 0;
        while (k < cnt) : (k += 1) {
            const elem = self.env.pool.elem_at(en, k);
            const idx = find_val_index(&self.env.pool, universe, elem) orelse return null;
            bv.set_bit(idx);
        }
        return try self.b.const_bv256(w, bv);
    }

    fn rec_eq_rec(
        self: *ExprLowerer,
        a: []const RecFieldVal,
        b: []const RecFieldVal,
    ) BtorError!u32 {
        assert(a.len <= 64);
        assert(b.len <= 64);
        if (a.len != b.len) return self.b.zero1;
        var acc = self.b.one1;
        for (a) |fa| {
            var found: ?SymVal = null;
            for (b) |fb| {
                if (fb.name == fa.name) {
                    found = fb.val;
                    break;
                }
            }
            const bv = found orelse return self.b.zero1;
            const eq = try self.sym_eq(fa.val, bv);
            acc = try self.b.bin_same(.and_op, acc, eq);
        }
        return acc;
    }

    fn rec_eq_const(self: *ExprLowerer, a: []const RecFieldVal, c: ValueId) BtorError!u32 {
        assert(a.len <= 64);
        assert(c != none_val);
        if (self.env.pool.tag(c) != .record) return self.b.zero1;
        const e = self.env.pool.get(c);
        if (e.n != a.len) return self.b.zero1;
        var acc = self.b.one1;
        for (a) |fa| {
            const fv = self.env.pool.record_field_fast(c, fa.name) orelse return self.b.zero1;
            const eq = try self.sym_eq(fa.val, try self.sym_from_const(fv));
            acc = try self.b.bin_same(.and_op, acc, eq);
        }
        return acc;
    }

    fn fcn_eq_fcn(self: *ExprLowerer, a: SymVal, b: SymVal) BtorError!u32 {
        assert(a == .fcn);
        assert(b == .fcn);
        if (a.fcn.keys.len != b.fcn.keys.len) return self.b.zero1;
        var acc = self.b.one1;
        for (a.fcn.keys, 0..) |ka, i| {
            const j = find_val_index(&self.env.pool, b.fcn.keys, ka) orelse return self.b.zero1;
            const eq = try self.sym_eq(a.fcn.vals[i], b.fcn.vals[j]);
            acc = try self.b.bin_same(.and_op, acc, eq);
        }
        return acc;
    }

    fn seq_eq_seq(self: *ExprLowerer, a: SymVal, b: SymVal) BtorError!u32 {
        assert(a == .seq);
        assert(b == .seq);
        const la = try self.b.resize_u(a.seq.len_nid, self.int_width);
        const lb = try self.b.resize_u(b.seq.len_nid, self.int_width);
        var acc = try self.b.cmp_op(.eq, la, lb);
        const m = @min(a.seq.vals.len, b.seq.vals.len);
        for (0..m) |i| {
            const ic = try self.b.const_i64(self.int_width, @intCast(i));
            const active = try self.b.cmp_op(.ult, ic, la);
            const eq = try self.sym_eq(a.seq.vals[i], b.seq.vals[i]);
            acc = try self.b.bin_same(.and_op, acc, try self.b.cmp_op(.implies, active, eq));
        }
        return acc;
    }

    fn eval_in_set(self: *ExprLowerer, elem: SymVal, set_sv: SymVal, cur_env: u32) BtorError!u32 {
        _ = cur_env;
        assert(self.b.bv1 == 1);
        if (set_sv == .bv_set) {
            return self.eval_in_bv_set(elem, set_sv.bv_set.nid, set_sv.bv_set.vals);
        }
        if (set_sv == .const_val) {
            return self.eval_in_const_set(elem, set_sv.const_val);
        }
        return error.Unsupported;
    }

    fn eval_in_bv_set(
        self: *ExprLowerer,
        elem: SymVal,
        mask_nid: u32,
        universe: []const ValueId,
    ) BtorError!u32 {
        assert(universe.len <= max_bv_bits);
        assert(mask_nid >= 1);
        if (universe.len == 0) return self.b.zero1;
        if (self.const_of_sym(elem)) |cv| {
            const idx = find_val_index(&self.env.pool, universe, cv) orelse return self.b.zero1;
            return self.b.slice(mask_nid, idx, idx);
        }
        if (elem == .record) {
            if (try self.try_const_record(elem.record)) |rv| {
                const idx = find_val_index(&self.env.pool, universe, rv) orelse return self.b.zero1;
                return self.b.slice(mask_nid, idx, idx);
            }
        }
        var acc = self.b.zero1;
        for (universe, 0..) |uv, i| {
            const bit = try self.b.slice(mask_nid, @intCast(i), @intCast(i));
            const eq = try self.sym_eq(elem, try self.sym_from_const(uv));
            acc = try self.b.bin_same(.or_op, acc, try self.b.bin_same(.and_op, bit, eq));
        }
        return acc;
    }

    fn eval_in_const_set(self: *ExprLowerer, elem: SymVal, set_v: ValueId) BtorError!u32 {
        assert(set_v != none_val);
        assert(self.env.pool.consistent());
        const tag = self.env.pool.tag(set_v);
        if (tag == .interval and elem == .bv_int) {
            const lo = try self.b.const_i64(self.int_width, self.env.pool.get(set_v).i);
            const hi = try self.b.const_i64(self.int_width, self.env.pool.interval_hi(set_v));
            const ge = try self.b.cmp_op(.sgte, elem.bv_int, lo);
            const le = try self.b.cmp_op(.slte, elem.bv_int, hi);
            return self.b.bin_same(.and_op, ge, le);
        }
        if (tag == .subset and elem == .bv_set) {
            const base = self.env.pool.get(set_v).a;
            return self.eval_subseteq(elem, .{ .const_val = base });
        }
        if (tag == .fcn_set and elem == .fcn) {
            const rng = self.env.pool.get(set_v).b;
            var acc = self.b.one1;
            for (elem.fcn.vals) |fv| {
                const ok = try self.eval_in_const_set(fv, rng);
                acc = try self.b.bin_same(.and_op, acc, ok);
            }
            return acc;
        }
        if (!self.env.pool.is_set(set_v)) return error.Unsupported;
        const en = self.env.pool.elems(set_v) catch return error.EvalFailed;
        const cnt = self.env.pool.elem_count(en);
        if (cnt > self.max_quant) return error.Unsupported;
        var acc = self.b.zero1;
        var k: u32 = 0;
        while (k < cnt) : (k += 1) {
            const uv = self.env.pool.elem_at(en, k);
            const eq = try self.sym_eq(elem, try self.sym_from_const(uv));
            acc = try self.b.bin_same(.or_op, acc, eq);
        }
        return acc;
    }

    fn eval_subseteq(self: *ExprLowerer, lhs: SymVal, rhs: SymVal) BtorError!u32 {
        assert(self.b.bv1 == 1);
        assert(self.env.pool.consistent());
        if (lhs == .bv_set and rhs == .bv_set and lhs.bv_set.vals.ptr == rhs.bv_set.vals.ptr and
            lhs.bv_set.vals.len == rhs.bv_set.vals.len)
        {
            const w = self.b.width_of(lhs.bv_set.nid);
            const diff = try self.b.bin_same(
                .and_op,
                lhs.bv_set.nid,
                try self.b.un_op(.not_op, rhs.bv_set.nid),
            );
            return self.b.cmp_op(.eq, diff, try self.b.zero(w));
        }
        if (lhs == .bv_set) {
            var acc = self.b.one1;
            for (lhs.bv_set.vals, 0..) |uv, i| {
                const bit = try self.b.slice(lhs.bv_set.nid, @intCast(i), @intCast(i));
                const in_r = try self.eval_in_set(try self.sym_from_const(uv), rhs, 0);
                acc = try self.b.bin_same(.and_op, acc, try self.b.cmp_op(.implies, bit, in_r));
            }
            return acc;
        }
        if (lhs == .const_val and self.env.pool.is_set(lhs.const_val)) {
            const en = self.env.pool.elems(lhs.const_val) catch return error.EvalFailed;
            const cnt = self.env.pool.elem_count(en);
            var acc = self.b.one1;
            var k: u32 = 0;
            while (k < cnt) : (k += 1) {
                const uv = self.env.pool.elem_at(en, k);
                const in_r = try self.eval_in_set(try self.sym_from_const(uv), rhs, 0);
                acc = try self.b.bin_same(.and_op, acc, in_r);
            }
            return acc;
        }
        return error.Unsupported;
    }

    fn eval_set_bin(
        self: *ExprLowerer,
        kind: ast.OpKind,
        lhs: SymVal,
        rhs: SymVal,
    ) BtorError!SymVal {
        assert(kind == .cup or kind == .cap or kind == .set_diff);
        if (lhs == .bv_set) {
            const univ = lhs.bv_set.vals;
            const rmask = (try self.const_set_as_mask(rhs, univ)) orelse
                try self.sym_set_to_mask(rhs, univ);
            const res_nid = switch (kind) {
                .cup => try self.b.bin_same(.or_op, lhs.bv_set.nid, rmask),
                .cap => try self.b.bin_same(.and_op, lhs.bv_set.nid, rmask),
                .set_diff => try self.b.bin_same(
                    .and_op,
                    lhs.bv_set.nid,
                    try self.b.un_op(.not_op, rmask),
                ),
                else => unreachable,
            };
            return .{ .bv_set = .{ .nid = res_nid, .vals = univ } };
        }
        if (rhs == .bv_set and kind != .set_diff) {
            return self.eval_set_bin(kind, rhs, lhs);
        }
        if (lhs == .const_val and rhs == .const_val) {
            return self.eval_const_set_bin(kind, lhs.const_val, rhs.const_val);
        }
        return error.Unsupported;
    }

    fn eval_const_set_bin(
        self: *ExprLowerer,
        kind: ast.OpKind,
        a: ValueId,
        b: ValueId,
    ) BtorError!SymVal {
        assert(a != none_val);
        assert(b != none_val);
        const tag: value.Tag = switch (kind) {
            .cup => .cup,
            .cap => .cap,
            .set_diff => .diff,
            else => return error.Unsupported,
        };
        const raw = self.env.pool.mk_binary_set(tag, a, b) catch return error.EvalFailed;
        const en = self.env.pool.elems(raw) catch return error.EvalFailed;
        const pv = self.env.pool.promote(en) catch return error.EvalFailed;
        return .{ .const_val = pv };
    }

    fn sym_set_to_mask(
        self: *ExprLowerer,
        sv: SymVal,
        universe: []const ValueId,
    ) BtorError!u32 {
        assert(universe.len <= max_bv_bits);
        assert(self.b.bv1 == 1);
        const w: u32 = @max(@as(u32, 1), @as(u32, @intCast(universe.len)));
        if (sv == .bv_set) {
            var mask = try self.b.zero(w);
            for (sv.bv_set.vals, 0..) |ev, i| {
                const bit = try self.b.slice(sv.bv_set.nid, @intCast(i), @intCast(i));
                if (find_val_index(&self.env.pool, universe, ev)) |idx| {
                    var bv_one: Bv256 = .{};
                    bv_one.set_bit(idx);
                    const bm = try self.b.const_bv256(w, bv_one);
                    mask = try self.b.ite(bit, try self.b.bin_same(.or_op, mask, bm), mask);
                }
            }
            return mask;
        }
        if (sv == .seq) {
            var mask = try self.b.zero(w);
            for (sv.seq.vals) |item| {
                for (universe, 0..) |uv, idx| {
                    const eq = try self.sym_eq(item, try self.sym_from_const(uv));
                    var bv_one: Bv256 = .{};
                    bv_one.set_bit(@intCast(idx));
                    const bm = try self.b.const_bv256(w, bv_one);
                    mask = try self.b.ite(eq, try self.b.bin_same(.or_op, mask, bm), mask);
                }
            }
            return mask;
        }
        return error.Unsupported;
    }

    fn eval_set_enum(
        self: *ExprLowerer,
        args: []const SymVal,
        nid: NodeId,
        cur_env: u32,
    ) BtorError!SymVal {
        _ = nid;
        _ = cur_env;
        assert(args.len <= 256);
        var consts: std.ArrayList(ValueId) = .empty;
        defer consts.deinit(self.env.gpa);
        var all_const = true;
        for (args) |a| {
            const cv_opt: ?ValueId = if (a == .record)
                try self.try_const_record(a.record)
            else
                self.const_of_sym(a);
            if (cv_opt) |cv| {
                try consts.append(self.env.gpa, cv);
            } else {
                all_const = false;
                break;
            }
        }
        if (all_const) {
            const set_id = self.env.pool.mk_set(consts.items) catch return error.EvalFailed;
            const pv = self.env.pool.promote(set_id) catch return error.EvalFailed;
            return .{ .const_val = pv };
        }
        const duped = try self.arena.dupe(SymVal, args);
        const len_nid = try self.b.const_u64(self.int_width, duped.len);
        return .{ .seq = .{ .len_nid = len_nid, .vals = duped } };
    }

    fn eval_tuple(self: *ExprLowerer, args: []const SymVal) BtorError!SymVal {
        assert(args.len <= 256);
        const duped = try self.arena.dupe(SymVal, args);
        const len_nid = try self.b.const_u64(self.int_width, duped.len);
        return .{ .seq = .{ .len_nid = len_nid, .vals = duped } };
    }

    fn eval_domain(self: *ExprLowerer, sv: SymVal) BtorError!SymVal {
        assert(self.env.pool.consistent());
        return switch (sv) {
            .fcn => |f| blk: {
                const s = self.env.pool.mk_set(f.keys) catch return error.EvalFailed;
                break :blk .{ .const_val = self.env.pool.promote(s) catch return error.EvalFailed };
            },
            .const_val => |v| blk: {
                const d = self.env.pool.domain(v) catch return error.EvalFailed;
                break :blk .{ .const_val = self.env.pool.promote(d) catch return error.EvalFailed };
            },
            else => error.Unsupported,
        };
    }

    // ---- control flow & records ----

    fn step_if_cond(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        const cond = try self.as_bool(self.vstack.pop().?);
        const ie = self.env.node(fr.node).if_expr;
        assert(ie.then_br != invalid);
        assert(ie.else_br != invalid);
        if (cond == self.b.one1) {
            try self.frames.append(self.arena, .{
                .kind = .expr,
                .node = ie.then_br,
                .env = fr.env,
            });
            return;
        }
        if (cond == self.b.zero1) {
            try self.frames.append(self.arena, .{
                .kind = .expr,
                .node = ie.else_br,
                .env = fr.env,
            });
            return;
        }
        try self.frames.append(self.arena, .{
            .kind = .if_then,
            .node = fr.node,
            .env = fr.env,
            .extra_a = cond,
        });
        try self.frames.append(self.arena, .{ .kind = .expr, .node = ie.then_br, .env = fr.env });
    }

    fn step_if_then(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        const ie = self.env.node(fr.node).if_expr;
        assert(self.vstack.items.len >= 1);
        assert(self.b.width_of(fr.extra_a) == 1);
        const then_v = self.vstack.pop().?;
        try self.frames.append(self.arena, .{
            .kind = .if_else,
            .node = fr.node,
            .env = fr.env,
            .extra_a = fr.extra_a,
            .sym_acc = then_v,
        });
        try self.frames.append(self.arena, .{ .kind = .expr, .node = ie.else_br, .env = fr.env });
    }

    fn step_if_else(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(fr.sym_acc != null);
        assert(self.vstack.items.len >= 1);
        const else_v = self.vstack.pop().?;
        const merged = try self.sym_ite(fr.extra_a, fr.sym_acc.?, else_v);
        try self.vstack.append(self.arena, merged);
    }

    fn sym_ite(self: *ExprLowerer, cond: u32, yes: SymVal, no: SymVal) BtorError!SymVal {
        assert(self.b.width_of(cond) == 1);
        assert(self.b.bv1 == 1);
        if (cond == self.b.one1) return yes;
        if (cond == self.b.zero1) return no;
        if (yes == .bv_bool and no == .bv_bool) {
            return .{ .bv_bool = try self.b.ite(cond, yes.bv_bool, no.bv_bool) };
        }
        if (yes == .bv_int and no == .bv_int) {
            return .{ .bv_int = try self.b.ite(cond, yes.bv_int, no.bv_int) };
        }
        if (yes == .bv_enum and no == .bv_enum and yes.bv_enum.vals.ptr == no.bv_enum.vals.ptr and
            yes.bv_enum.vals.len == no.bv_enum.vals.len)
        {
            return .{ .bv_enum = .{
                .nid = try self.b.ite(cond, yes.bv_enum.nid, no.bv_enum.nid),
                .vals = yes.bv_enum.vals,
            } };
        }
        if (yes == .bv_enum and no == .const_val) {
            const idx = find_val_index(&self.env.pool, yes.bv_enum.vals, no.const_val) orelse
                return error.Unsupported;
            const cn = try self.b.const_u64(self.b.width_of(yes.bv_enum.nid), idx);
            return .{ .bv_enum = .{
                .nid = try self.b.ite(cond, yes.bv_enum.nid, cn),
                .vals = yes.bv_enum.vals,
            } };
        }
        if (no == .bv_enum and yes == .const_val) {
            return self.sym_ite(try self.b.un_op(.not_op, cond), no, yes);
        }
        if (yes == .const_val and no == .const_val) {
            if (self.env.pool.value_eq(yes.const_val, no.const_val) catch false) return yes;
            const vals = try self.arena.alloc(ValueId, 2);
            vals[0] = no.const_val;
            vals[1] = yes.const_val;
            return .{ .bv_enum = .{ .nid = cond, .vals = vals } };
        }
        if (yes == .bv_set and no == .bv_set and yes.bv_set.vals.ptr == no.bv_set.vals.ptr and
            yes.bv_set.vals.len == no.bv_set.vals.len)
        {
            return .{ .bv_set = .{
                .nid = try self.b.ite(cond, yes.bv_set.nid, no.bv_set.nid),
                .vals = yes.bv_set.vals,
            } };
        }
        if (yes == .bv_set) {
            const nm = (try self.const_set_as_mask(no, yes.bv_set.vals)) orelse
                return error.Unsupported;
            return .{ .bv_set = .{
                .nid = try self.b.ite(cond, yes.bv_set.nid, nm),
                .vals = yes.bv_set.vals,
            } };
        }
        if (no == .bv_set) {
            return self.sym_ite(try self.b.un_op(.not_op, cond), no, yes);
        }
        return self.sym_ite_compound(cond, yes, no);
    }

    fn sym_ite_compound(self: *ExprLowerer, cond: u32, yes: SymVal, no: SymVal) BtorError!SymVal {
        assert(self.b.width_of(cond) == 1);
        assert(self.env.pool.consistent());
        if (yes == .record and no == .record and yes.record.len == no.record.len) {
            const out = try self.arena.alloc(RecFieldVal, yes.record.len);
            for (yes.record, 0..) |fy, i| {
                const fn_v = find_rec_field(no.record, fy.name) orelse return error.Unsupported;
                out[i] = .{ .name = fy.name, .val = try self.sym_ite_scalar(cond, fy.val, fn_v) };
            }
            return .{ .record = out };
        }
        if (yes == .fcn and no == .fcn and yes.fcn.keys.len == no.fcn.keys.len) {
            const out = try self.arena.alloc(SymVal, yes.fcn.vals.len);
            for (yes.fcn.keys, 0..) |ky, i| {
                const j = find_val_index(&self.env.pool, no.fcn.keys, ky) orelse
                    return error.Unsupported;
                out[i] = try self.sym_ite_scalar(cond, yes.fcn.vals[i], no.fcn.vals[j]);
            }
            return .{ .fcn = .{ .keys = yes.fcn.keys, .vals = out } };
        }
        if (yes == .seq and no == .seq and yes.seq.vals.len == no.seq.vals.len) {
            const out = try self.arena.alloc(SymVal, yes.seq.vals.len);
            const len_nid = try self.b.ite(cond, yes.seq.len_nid, no.seq.len_nid);
            for (yes.seq.vals, 0..) |vy, i| {
                out[i] = try self.sym_ite_scalar(cond, vy, no.seq.vals[i]);
            }
            return .{ .seq = .{ .len_nid = len_nid, .vals = out } };
        }
        return error.Unsupported;
    }

    fn sym_ite_scalar(self: *ExprLowerer, cond: u32, yes: SymVal, no: SymVal) BtorError!SymVal {
        assert(self.b.width_of(cond) == 1);
        assert(self.b.bv1 == 1);
        if (yes == .bv_bool and no == .bv_bool) {
            return .{ .bv_bool = try self.b.ite(cond, yes.bv_bool, no.bv_bool) };
        }
        if (yes == .bv_int and no == .bv_int) {
            return .{ .bv_int = try self.b.ite(cond, yes.bv_int, no.bv_int) };
        }
        if (yes == .bv_enum and no == .bv_enum and yes.bv_enum.vals.ptr == no.bv_enum.vals.ptr) {
            return .{ .bv_enum = .{
                .nid = try self.b.ite(cond, yes.bv_enum.nid, no.bv_enum.nid),
                .vals = yes.bv_enum.vals,
            } };
        }
        if (yes == .bv_enum and no == .const_val) {
            const idx = find_val_index(&self.env.pool, yes.bv_enum.vals, no.const_val) orelse
                return error.Unsupported;
            const cn = try self.b.const_u64(self.b.width_of(yes.bv_enum.nid), idx);
            return .{ .bv_enum = .{
                .nid = try self.b.ite(cond, yes.bv_enum.nid, cn),
                .vals = yes.bv_enum.vals,
            } };
        }
        if (no == .bv_enum and yes == .const_val) {
            const idx = find_val_index(&self.env.pool, no.bv_enum.vals, yes.const_val) orelse
                return error.Unsupported;
            const cn = try self.b.const_u64(self.b.width_of(no.bv_enum.nid), idx);
            return .{ .bv_enum = .{
                .nid = try self.b.ite(cond, cn, no.bv_enum.nid),
                .vals = no.bv_enum.vals,
            } };
        }
        if (yes == .const_val and no == .const_val) {
            if (self.env.pool.value_eq(yes.const_val, no.const_val) catch false) return yes;
            const vals = try self.arena.alloc(ValueId, 2);
            vals[0] = no.const_val;
            vals[1] = yes.const_val;
            return .{ .bv_enum = .{ .nid = cond, .vals = vals } };
        }
        if (yes == .bv_set and no == .bv_set and yes.bv_set.vals.ptr == no.bv_set.vals.ptr) {
            return .{ .bv_set = .{
                .nid = try self.b.ite(cond, yes.bv_set.nid, no.bv_set.nid),
                .vals = yes.bv_set.vals,
            } };
        }
        return error.Unsupported;
    }

    fn start_case(self: *ExprLowerer, nid: NodeId, ce: anytype, cur_env: u32) BtorError!void {
        const arms = ast.AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, ce.arms);
        assert(arms.len > 0);
        assert(cur_env < self.env.cells.items.len);
        const last = arms.len - 1;
        if (ce.other != invalid) {
            try self.frames.append(self.arena, .{
                .kind = .case_other,
                .node = nid,
                .env = cur_env,
                .total = @intCast(arms.len),
            });
            try self.frames.append(self.arena, .{
                .kind = .expr,
                .node = ce.other,
                .env = cur_env,
            });
        } else {
            try self.frames.append(self.arena, .{
                .kind = .case_other,
                .node = nid,
                .env = cur_env,
                .total = @intCast(last),
            });
            try self.frames.append(self.arena, .{
                .kind = .expr,
                .node = arms[last].body,
                .env = cur_env,
            });
        }
    }

    fn step_case_other(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(self.vstack.items.len >= 1);
        assert(fr.node != invalid);
        const acc = self.vstack.pop().?;
        if (fr.total == 0) {
            try self.vstack.append(self.arena, acc);
            return;
        }
        const ce = self.env.node(fr.node).case_expr;
        const arms = ast.AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, ce.arms);
        const idx = fr.total - 1;
        try self.frames.append(self.arena, .{
            .kind = .case_arm_guard,
            .node = fr.node,
            .env = fr.env,
            .idx = idx,
            .sym_acc = acc,
        });
        try self.frames.append(self.arena, .{
            .kind = .expr,
            .node = arms[idx].guard,
            .env = fr.env,
        });
    }

    fn step_case_guard(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(self.vstack.items.len >= 1);
        const g = try self.as_bool(self.vstack.pop().?);
        const ce = self.env.node(fr.node).case_expr;
        const arms = ast.AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, ce.arms);
        assert(fr.idx < arms.len);
        try self.frames.append(self.arena, .{
            .kind = .case_arm_body,
            .node = fr.node,
            .env = fr.env,
            .idx = fr.idx,
            .extra_a = g,
            .sym_acc = fr.sym_acc,
        });
        try self.frames.append(self.arena, .{
            .kind = .expr,
            .node = arms[fr.idx].body,
            .env = fr.env,
        });
    }

    fn step_case_body(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(fr.sym_acc != null);
        assert(self.vstack.items.len >= 1);
        const body = self.vstack.pop().?;
        const acc = try self.sym_ite(fr.extra_a, body, fr.sym_acc.?);
        if (fr.idx == 0) {
            try self.vstack.append(self.arena, acc);
            return;
        }
        const ce = self.env.node(fr.node).case_expr;
        const arms = ast.AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, ce.arms);
        const next_idx = fr.idx - 1;
        try self.frames.append(self.arena, .{
            .kind = .case_arm_guard,
            .node = fr.node,
            .env = fr.env,
            .idx = next_idx,
            .sym_acc = acc,
        });
        try self.frames.append(self.arena, .{
            .kind = .expr,
            .node = arms[next_idx].guard,
            .env = fr.env,
        });
    }

    fn start_record(
        self: *ExprLowerer,
        nid: NodeId,
        fields_range: ast.RangeSlice,
        cur_env: u32,
    ) BtorError!void {
        const fns = ast.AstStore.get_slice(
            ast.FieldNode,
            &self.env.store.field_nodes,
            fields_range,
        );
        assert(fns.len <= 64);
        assert(cur_env < self.env.cells.items.len);
        try self.frames.append(self.arena, .{
            .kind = .rec_field,
            .node = nid,
            .env = cur_env,
            .total = @intCast(fns.len),
        });
        var i = fns.len;
        while (i > 0) {
            i -= 1;
            try self.frames.append(self.arena, .{
                .kind = .expr,
                .node = fns[i].node,
                .env = cur_env,
            });
        }
    }

    fn step_rec_field(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(fr.node != invalid);
        const fields_range = self.env.node(fr.node).record;
        const fns = ast.AstStore.get_slice(
            ast.FieldNode,
            &self.env.store.field_nodes,
            fields_range,
        );
        assert(self.vstack.items.len >= fns.len);
        const base = self.vstack.items.len - fns.len;
        const out = try self.arena.alloc(RecFieldVal, fns.len);
        for (fns, 0..) |fn_n, i| {
            out[i] = .{ .name = fn_n.name, .val = self.vstack.items[base + i] };
        }
        self.vstack.shrinkRetainingCapacity(base);
        try self.vstack.append(self.arena, .{ .record = out });
    }

    fn step_field_access(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(self.vstack.items.len >= 1);
        assert(fr.extra_a != invalid);
        const rec = self.vstack.pop().?;
        const field: StrId = fr.extra_a;
        if (rec == .record) {
            const v = find_rec_field(rec.record, field) orelse return error.Unsupported;
            try self.vstack.append(self.arena, v);
            return;
        }
        if (rec == .const_val and self.env.pool.tag(rec.const_val) == .record) {
            const v = self.env.pool.record_field_fast(rec.const_val, field) orelse
                return error.Unsupported;
            try self.vstack.append(self.arena, try self.sym_from_const(v));
            return;
        }
        return error.Unsupported;
    }

    // ---- functions, sequences, except ----

    fn start_fcn_def(self: *ExprLowerer, nid: NodeId, fd: anytype, cur_env: u32) BtorError!void {
        assert(nid != invalid);
        assert(fd.body != invalid);
        if (fd.bounds.len != 1 or fd.rec_name != invalid) return error.Unsupported;
        const bnd = self.env.bound_at(fd.bounds.start);
        const names = self.env.str_ids(bnd.names);
        if (names.len != 1 or bnd.is_tuple) return error.Unsupported;
        const elems = try self.eval_bound_set(bnd.set_node, cur_env);
        if (elems.len == 0 or elems.len > 64) return error.Unsupported;
        const lmark: u32 = @intCast(self.locals.items.len);
        try self.frames.append(self.arena, .{
            .kind = .fcn_def_step,
            .node = nid,
            .env = cur_env,
            .idx = 0,
            .total = @intCast(elems.len),
            .extra_a = lmark,
            .extra_b = names[0],
            .vals_ptr = elems,
        });
        try self.locals.append(self.arena, .{
            .name = names[0],
            .val = try self.sym_from_const(elems[0]),
            .env = cur_env,
        });
        try self.frames.append(self.arena, .{ .kind = .expr, .node = fd.body, .env = cur_env });
    }

    fn step_fcn_def(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(fr.idx < fr.total);
        assert(fr.vals_ptr.len == fr.total);
        self.locals.shrinkRetainingCapacity(fr.extra_a);
        const next_idx = fr.idx + 1;
        if (next_idx < fr.total) {
            const fd = self.env.node(fr.node).fcn_def;
            try self.frames.append(self.arena, .{
                .kind = .fcn_def_step,
                .node = fr.node,
                .env = fr.env,
                .idx = next_idx,
                .total = fr.total,
                .extra_a = fr.extra_a,
                .extra_b = fr.extra_b,
                .vals_ptr = fr.vals_ptr,
            });
            try self.locals.append(self.arena, .{
                .name = fr.extra_b,
                .val = try self.sym_from_const(fr.vals_ptr[next_idx]),
                .env = fr.env,
            });
            try self.frames.append(self.arena, .{
                .kind = .expr,
                .node = fd.body,
                .env = fr.env,
            });
            return;
        }
        assert(self.vstack.items.len >= fr.total);
        const base = self.vstack.items.len - fr.total;
        const vals = try self.arena.dupe(SymVal, self.vstack.items[base..]);
        self.vstack.shrinkRetainingCapacity(base);
        try self.vstack.append(self.arena, .{ .fcn = .{ .keys = fr.vals_ptr, .vals = vals } });
    }

    fn start_fcn_apply(self: *ExprLowerer, nid: NodeId, fa: anytype, cur_env: u32) BtorError!void {
        assert(nid != invalid);
        const args = self.env.node_ids(fa.args);
        assert(args.len >= 1);
        if (args.len != 1) return error.Unsupported;
        try self.frames.append(self.arena, .{
            .kind = .fcn_apply_eval,
            .node = nid,
            .env = cur_env,
        });
        try self.frames.append(self.arena, .{ .kind = .expr, .node = args[0], .env = cur_env });
        try self.frames.append(self.arena, .{ .kind = .expr, .node = fa.fcn, .env = cur_env });
    }

    fn step_fcn_apply(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(fr.node != invalid);
        assert(self.vstack.items.len >= 2);
        const key = self.vstack.pop().?;
        const fcn = self.vstack.pop().?;
        const out = try self.apply_fcn_val(fcn, key);
        try self.vstack.append(self.arena, out);
    }

    fn apply_fcn_val(self: *ExprLowerer, fcn: SymVal, key: SymVal) BtorError!SymVal {
        assert(self.b.bv1 == 1);
        assert(self.int_width >= 16);
        if (fcn == .fcn) {
            if (fcn.fcn.keys.len == 0) return error.Unsupported;
            if (self.const_of_sym(key)) |ck| {
                const idx = find_val_index(&self.env.pool, fcn.fcn.keys, ck) orelse
                    return error.Unsupported;
                return fcn.fcn.vals[idx];
            }
            var acc = fcn.fcn.vals[fcn.fcn.vals.len - 1];
            var i = fcn.fcn.keys.len - 1;
            while (i > 0) {
                i -= 1;
                const eq = try self.sym_eq(key, try self.sym_from_const(fcn.fcn.keys[i]));
                acc = try self.sym_ite(eq, fcn.fcn.vals[i], acc);
            }
            return acc;
        }
        if (fcn == .seq) {
            if (fcn.seq.vals.len == 0) return error.Unsupported;
            const k_int = try self.as_int(key);
            var acc = fcn.seq.vals[0];
            for (fcn.seq.vals, 0..) |sv, i| {
                const ic = try self.b.const_i64(self.int_width, @intCast(i + 1));
                const eq = try self.b.cmp_op(.eq, k_int, ic);
                acc = try self.sym_ite(eq, sv, acc);
            }
            return acc;
        }
        if (fcn == .const_val) {
            if (self.const_of_sym(key)) |ck| {
                const v = self.env.pool.fcn_apply(fcn.const_val, ck) catch return error.EvalFailed;
                return self.sym_from_const(self.env.pool.promote(v) catch return error.EvalFailed);
            }
        }
        return error.Unsupported;
    }

    fn step_except_base(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(fr.node != invalid);
        const ex = self.env.node(fr.node).except;
        const ups = ast.AstStore.get_slice(
            ast.ExceptUpdate,
            &self.env.store.except_updates,
            ex.updates,
        );
        assert(self.vstack.items.len >= 1);
        const base_v = self.vstack.pop().?;
        if (ups.len == 0) {
            try self.vstack.append(self.arena, base_v);
            return;
        }
        try self.start_except_update(fr.node, fr.env, base_v, 0, ups);
    }

    fn start_except_update(
        self: *ExprLowerer,
        nid: NodeId,
        cur_env: u32,
        cur_val: SymVal,
        up_idx: u32,
        ups: []const ast.ExceptUpdate,
    ) BtorError!void {
        assert(nid != invalid);
        assert(up_idx < ups.len);
        const path = ast.AstStore.get_slice(
            ast.ExceptPathElem,
            &self.env.store.except_paths,
            ups[up_idx].path,
        );
        if (path.len != 1) return error.Unsupported;
        const elem = path[0];
        if (elem.is_field) {
            if (cur_val != .record) return error.Unsupported;
            const old = find_rec_field(cur_val.record, elem.field_name) orelse
                return error.Unsupported;
            try self.at_stack.append(self.arena, old);
            try self.frames.append(self.arena, .{
                .kind = .except_val,
                .node = nid,
                .env = cur_env,
                .idx = up_idx,
                .total = @intCast(ups.len),
                .extra_a = elem.field_name,
                .flag = true,
                .sym_acc = cur_val,
            });
            try self.frames.append(self.arena, .{
                .kind = .expr,
                .node = ups[up_idx].value,
                .env = cur_env,
            });
            return;
        }
        try self.frames.append(self.arena, .{
            .kind = .except_key,
            .node = nid,
            .env = cur_env,
            .idx = up_idx,
            .total = @intCast(ups.len),
            .sym_acc = cur_val,
        });
        try self.frames.append(self.arena, .{
            .kind = .expr,
            .node = elem.key_node,
            .env = cur_env,
        });
    }

    fn step_except_key(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(self.vstack.items.len >= 1);
        assert(fr.sym_acc != null);
        const key = self.vstack.pop().?;
        const base_v = fr.sym_acc.?;
        const ex = self.env.node(fr.node).except;
        const ups = ast.AstStore.get_slice(
            ast.ExceptUpdate,
            &self.env.store.except_updates,
            ex.updates,
        );
        assert(fr.idx < ups.len);
        const old = try self.apply_fcn_val(base_v, key);
        try self.at_stack.append(self.arena, old);
        try self.vstack.append(self.arena, key);
        try self.frames.append(self.arena, .{
            .kind = .except_val,
            .node = fr.node,
            .env = fr.env,
            .idx = fr.idx,
            .total = fr.total,
            .flag = false,
            .sym_acc = base_v,
        });
        try self.frames.append(self.arena, .{
            .kind = .expr,
            .node = ups[fr.idx].value,
            .env = fr.env,
        });
    }

    fn step_except_val(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(self.at_stack.items.len > 0);
        assert(self.vstack.items.len >= 1);
        _ = self.at_stack.pop();
        const new_v = self.vstack.pop().?;
        const base_v = fr.sym_acc.?;
        const updated: SymVal = if (fr.flag) blk: {
            const out = try self.arena.dupe(RecFieldVal, base_v.record);
            for (out) |*f| {
                if (f.name == fr.extra_a) f.val = new_v;
            }
            break :blk .{ .record = out };
        } else blk: {
            const key = self.vstack.pop().?;
            break :blk try self.apply_except_fcn(base_v, key, new_v);
        };
        const next_idx = fr.idx + 1;
        if (next_idx < fr.total) {
            const ex = self.env.node(fr.node).except;
            const ups = ast.AstStore.get_slice(
                ast.ExceptUpdate,
                &self.env.store.except_updates,
                ex.updates,
            );
            try self.start_except_update(fr.node, fr.env, updated, next_idx, ups);
            return;
        }
        try self.vstack.append(self.arena, updated);
    }

    fn apply_except_fcn(
        self: *ExprLowerer,
        base: SymVal,
        key: SymVal,
        val: SymVal,
    ) BtorError!SymVal {
        assert(self.b.bv1 == 1);
        assert(self.int_width >= 16);
        if (base == .fcn) {
            const out = try self.arena.dupe(SymVal, base.fcn.vals);
            if (self.const_of_sym(key)) |ck| {
                if (find_val_index(&self.env.pool, base.fcn.keys, ck)) |idx| {
                    out[idx] = val;
                }
                return .{ .fcn = .{ .keys = base.fcn.keys, .vals = out } };
            }
            for (base.fcn.keys, 0..) |k, i| {
                const eq = try self.sym_eq(key, try self.sym_from_const(k));
                out[i] = try self.sym_ite(eq, val, out[i]);
            }
            return .{ .fcn = .{ .keys = base.fcn.keys, .vals = out } };
        }
        if (base == .seq) {
            const out = try self.arena.dupe(SymVal, base.seq.vals);
            const k_int = try self.as_int(key);
            for (out, 0..) |*slot, i| {
                const ic = try self.b.const_i64(self.int_width, @intCast(i + 1));
                const eq = try self.b.cmp_op(.eq, k_int, ic);
                slot.* = try self.sym_ite(eq, val, slot.*);
            }
            return .{ .seq = .{ .len_nid = base.seq.len_nid, .vals = out } };
        }
        return error.Unsupported;
    }

    // ---- quantifiers, choose, set_filter, set_map ----

    fn eval_bound_set(
        self: *ExprLowerer,
        set_node: NodeId,
        cur_env: u32,
    ) BtorError![]const ValueId {
        assert(set_node != invalid);
        assert(cur_env < self.env.cells.items.len);
        const sv = self.lower(set_node, cur_env) catch null;
        if (sv) |s| {
            if (s == .const_val and self.env.pool.is_set(s.const_val)) {
                const en = self.env.pool.elems(s.const_val) catch return error.EvalFailed;
                const cnt = self.env.pool.elem_count(en);
                if (cnt > self.max_quant) return error.Unsupported;
                const out = try self.arena.alloc(ValueId, cnt);
                for (0..cnt) |k| {
                    out[k] = self.env.pool.promote(self.env.pool.elem_at(en, @intCast(k))) catch
                        return error.EvalFailed;
                }
                return out;
            }
        }
        var elems: std.ArrayList(ValueId) = .empty;
        defer elems.deinit(self.env.gpa);
        self.env.eval_set_elements(set_node, cur_env, &elems) catch {
            self.env.reset_scratch();
            return error.Unsupported;
        };
        if (elems.items.len > self.max_quant) return error.Unsupported;
        return self.arena.dupe(ValueId, elems.items);
    }

    fn expand_quant_tuples(
        self: *ExprLowerer,
        bounds: ast.RangeSlice,
        cur_env: u32,
        out_names: *std.ArrayList(StrId),
    ) BtorError![]const ValueId {
        assert(bounds.len > 0);
        assert(cur_env < self.env.cells.items.len);
        var flat_sets: std.ArrayList([]const ValueId) = .empty;
        var b_i: u32 = 0;
        while (b_i < bounds.len) : (b_i += 1) {
            const bnd = self.env.bound_at(bounds.start + b_i);
            const names = self.env.str_ids(bnd.names);
            const set_vals = try self.eval_bound_set(bnd.set_node, cur_env);
            if (bnd.is_tuple) return error.Unsupported;
            for (names) |nm| {
                try out_names.append(self.arena, nm);
                try flat_sets.append(self.arena, set_vals);
            }
        }
        var total: usize = 1;
        for (flat_sets.items) |fs| {
            total = std.math.mul(usize, total, fs.len) catch return error.Unsupported;
            if (total > self.max_quant) return error.Unsupported;
        }
        const arity = flat_sets.items.len;
        const rows = try self.arena.alloc(ValueId, total * arity);
        for (0..total) |row_idx| {
            var rem = row_idx;
            var col = arity;
            while (col > 0) {
                col -= 1;
                const fs = flat_sets.items[col];
                rows[row_idx * arity + col] = fs[rem % fs.len];
                rem /= fs.len;
            }
        }
        return rows;
    }

    fn start_quant(self: *ExprLowerer, nid: NodeId, q: anytype, cur_env: u32) BtorError!void {
        assert(q.bounds.len > 0);
        var names: std.ArrayList(StrId) = .empty;
        const rows = try self.expand_quant_tuples(q.bounds, cur_env, &names);
        const arity: u32 = @intCast(names.items.len);
        assert(arity > 0);
        const count: u32 = @intCast(rows.len / arity);
        const init_nid = if (q.is_forall) self.b.one1 else self.b.zero1;
        if (count == 0) {
            try self.vstack.append(self.arena, .{ .bv_bool = init_nid });
            return;
        }
        const lmark: u32 = @intCast(self.locals.items.len);
        try self.frames.append(self.arena, .{
            .kind = .quant_step,
            .node = nid,
            .env = cur_env,
            .idx = 0,
            .total = count,
            .extra_a = lmark,
            .extra_b = arity,
            .flag = q.is_forall,
            .vals_ptr = rows,
            .sym_acc = .{ .bv_bool = init_nid },
            .saved_at = .{ .const_val = @intCast(names.items.len) },
        });
        try self.bind_quant_row(names.items, rows[0..arity], cur_env);
        try self.frames.append(self.arena, .{ .kind = .expr, .node = q.body, .env = cur_env });
    }

    fn bind_quant_row(
        self: *ExprLowerer,
        names: []const StrId,
        row: []const ValueId,
        cur_env: u32,
    ) BtorError!void {
        assert(names.len == row.len);
        assert(names.len > 0);
        for (names, row) |nm, v| {
            try self.locals.append(self.arena, .{
                .name = nm,
                .val = try self.sym_from_const(v),
                .env = cur_env,
            });
        }
    }

    fn quant_names(
        self: *ExprLowerer,
        bounds: ast.RangeSlice,
        out: *[16]StrId,
    ) BtorError![]const StrId {
        assert(bounds.len > 0);
        var len: usize = 0;
        var b_i: u32 = 0;
        while (b_i < bounds.len) : (b_i += 1) {
            const bnd = self.env.bound_at(bounds.start + b_i);
            for (self.env.str_ids(bnd.names)) |nm| {
                if (len >= out.len) return error.Unsupported;
                out[len] = nm;
                len += 1;
            }
        }
        assert(len > 0);
        return out[0..len];
    }

    fn step_quant(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(fr.idx < fr.total);
        assert(fr.sym_acc != null);
        const body_b = try self.as_bool(self.vstack.pop().?);
        self.locals.shrinkRetainingCapacity(fr.extra_a);
        const op: BtorOp = if (fr.flag) .and_op else .or_op;
        const acc = try self.b.bin_same(op, fr.sym_acc.?.bv_bool, body_b);
        const next_idx = fr.idx + 1;
        if (next_idx >= fr.total or (fr.flag and acc == self.b.zero1) or
            (!fr.flag and acc == self.b.one1))
        {
            try self.vstack.append(self.arena, .{ .bv_bool = acc });
            return;
        }
        const q = self.env.node(fr.node).quant;
        var nbuf: [16]StrId = undefined;
        const names = try self.quant_names(q.bounds, &nbuf);
        assert(names.len == fr.extra_b);
        try self.frames.append(self.arena, .{
            .kind = .quant_step,
            .node = fr.node,
            .env = fr.env,
            .idx = next_idx,
            .total = fr.total,
            .extra_a = fr.extra_a,
            .extra_b = fr.extra_b,
            .flag = fr.flag,
            .vals_ptr = fr.vals_ptr,
            .sym_acc = .{ .bv_bool = acc },
        });
        const start = @as(usize, next_idx) * fr.extra_b;
        try self.bind_quant_row(names, fr.vals_ptr[start .. start + fr.extra_b], fr.env);
        try self.frames.append(self.arena, .{ .kind = .expr, .node = q.body, .env = fr.env });
    }

    fn start_choose(self: *ExprLowerer, nid: NodeId, ch: anytype, cur_env: u32) BtorError!void {
        assert(nid != invalid);
        assert(cur_env < self.env.cells.items.len);
        const names = self.env.str_ids(ch.bound.names);
        if (names.len != 1 or ch.bound.is_tuple) return error.Unsupported;
        const elems = try self.eval_bound_set(ch.bound.set_node, cur_env);
        if (elems.len == 0) return error.Unsupported;
        assert(elems.len <= self.max_quant);
        const last = elems.len - 1;
        const lmark: u32 = @intCast(self.locals.items.len);
        const acc = try self.sym_from_const(elems[last]);
        if (last == 0) {
            try self.vstack.append(self.arena, acc);
            return;
        }
        try self.frames.append(self.arena, .{
            .kind = .choose_step,
            .node = nid,
            .env = cur_env,
            .idx = @intCast(last - 1),
            .extra_a = lmark,
            .extra_b = names[0],
            .vals_ptr = elems,
            .sym_acc = acc,
        });
        try self.locals.append(self.arena, .{
            .name = names[0],
            .val = try self.sym_from_const(elems[last - 1]),
            .env = cur_env,
        });
        try self.frames.append(self.arena, .{ .kind = .expr, .node = ch.body, .env = cur_env });
    }

    fn step_choose(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(fr.idx < fr.vals_ptr.len);
        assert(fr.sym_acc != null);
        const cond = try self.as_bool(self.vstack.pop().?);
        self.locals.shrinkRetainingCapacity(fr.extra_a);
        const cand = try self.sym_from_const(fr.vals_ptr[fr.idx]);
        const acc = try self.sym_ite(cond, cand, fr.sym_acc.?);
        if (fr.idx == 0) {
            try self.vstack.append(self.arena, acc);
            return;
        }
        const ch = self.env.node(fr.node).choose;
        const next_idx = fr.idx - 1;
        try self.frames.append(self.arena, .{
            .kind = .choose_step,
            .node = fr.node,
            .env = fr.env,
            .idx = next_idx,
            .extra_a = fr.extra_a,
            .extra_b = fr.extra_b,
            .vals_ptr = fr.vals_ptr,
            .sym_acc = acc,
        });
        try self.locals.append(self.arena, .{
            .name = fr.extra_b,
            .val = try self.sym_from_const(fr.vals_ptr[next_idx]),
            .env = fr.env,
        });
        try self.frames.append(self.arena, .{ .kind = .expr, .node = ch.body, .env = fr.env });
    }

    fn start_set_filter(
        self: *ExprLowerer,
        nid: NodeId,
        sf: anytype,
        cur_env: u32,
    ) BtorError!void {
        assert(nid != invalid);
        assert(cur_env < self.env.cells.items.len);
        const names = self.env.str_ids(sf.bound.names);
        if (names.len != 1 or sf.bound.is_tuple) return error.Unsupported;
        const elems = try self.eval_bound_set(sf.bound.set_node, cur_env);
        if (elems.len > max_bv_bits) return error.Unsupported;
        const w: u32 = @max(@as(u32, 1), @as(u32, @intCast(elems.len)));
        if (elems.len == 0) {
            try self.vstack.append(self.arena, .{
                .bv_set = .{ .nid = try self.b.zero(w), .vals = elems },
            });
            return;
        }
        const lmark: u32 = @intCast(self.locals.items.len);
        try self.frames.append(self.arena, .{
            .kind = .set_filter_step,
            .node = nid,
            .env = cur_env,
            .idx = 0,
            .total = @intCast(elems.len),
            .extra_a = lmark,
            .extra_b = names[0],
            .vals_ptr = elems,
            .sym_acc = .{ .bv_set = .{ .nid = try self.b.zero(w), .vals = elems } },
        });
        try self.locals.append(self.arena, .{
            .name = names[0],
            .val = try self.sym_from_const(elems[0]),
            .env = cur_env,
        });
        try self.frames.append(self.arena, .{ .kind = .expr, .node = sf.pred, .env = cur_env });
    }

    fn step_set_filter(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(fr.idx < fr.total);
        assert(fr.sym_acc != null);
        const keep = try self.as_bool(self.vstack.pop().?);
        self.locals.shrinkRetainingCapacity(fr.extra_a);
        const w: u32 = @max(@as(u32, 1), fr.total);
        var bv_one: Bv256 = .{};
        bv_one.set_bit(fr.idx);
        const bit_mask = try self.b.const_bv256(w, bv_one);
        const cur_mask = fr.sym_acc.?.bv_set.nid;
        const next_mask = try self.b.ite(
            keep,
            try self.b.bin_same(.or_op, cur_mask, bit_mask),
            cur_mask,
        );
        const next_idx = fr.idx + 1;
        if (next_idx >= fr.total) {
            try self.vstack.append(self.arena, .{
                .bv_set = .{ .nid = next_mask, .vals = fr.vals_ptr },
            });
            return;
        }
        const sf = self.env.node(fr.node).set_filter;
        try self.frames.append(self.arena, .{
            .kind = .set_filter_step,
            .node = fr.node,
            .env = fr.env,
            .idx = next_idx,
            .total = fr.total,
            .extra_a = fr.extra_a,
            .extra_b = fr.extra_b,
            .vals_ptr = fr.vals_ptr,
            .sym_acc = .{ .bv_set = .{ .nid = next_mask, .vals = fr.vals_ptr } },
        });
        try self.locals.append(self.arena, .{
            .name = fr.extra_b,
            .val = try self.sym_from_const(fr.vals_ptr[next_idx]),
            .env = fr.env,
        });
        try self.frames.append(self.arena, .{ .kind = .expr, .node = sf.pred, .env = fr.env });
    }

    fn start_set_map(
        self: *ExprLowerer,
        nid: NodeId,
        sm: anytype,
        cur_env: u32,
    ) BtorError!void {
        assert(nid != invalid);
        assert(sm.bounds.len > 0);
        if (sm.bounds.len != 1) return self.lower_const_fallback(nid, cur_env);
        const bnd = self.env.bound_at(sm.bounds.start);
        const names = self.env.str_ids(bnd.names);
        if (names.len != 1 or bnd.is_tuple) return self.lower_const_fallback(nid, cur_env);
        const elems = try self.eval_bound_set(bnd.set_node, cur_env);
        if (elems.len == 0 or elems.len > 64) return self.lower_const_fallback(nid, cur_env);
        const lmark: u32 = @intCast(self.locals.items.len);
        try self.frames.append(self.arena, .{
            .kind = .set_map_step,
            .node = nid,
            .env = cur_env,
            .idx = 0,
            .total = @intCast(elems.len),
            .extra_a = lmark,
            .extra_b = names[0],
            .vals_ptr = elems,
        });
        try self.locals.append(self.arena, .{
            .name = names[0],
            .val = try self.sym_from_const(elems[0]),
            .env = cur_env,
        });
        try self.frames.append(self.arena, .{ .kind = .expr, .node = sm.elem, .env = cur_env });
    }

    fn step_set_map(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(fr.idx < fr.total);
        assert(fr.vals_ptr.len == fr.total);
        self.locals.shrinkRetainingCapacity(fr.extra_a);
        const next_idx = fr.idx + 1;
        if (next_idx < fr.total) {
            const sm = self.env.node(fr.node).set_map;
            try self.frames.append(self.arena, .{
                .kind = .set_map_step,
                .node = fr.node,
                .env = fr.env,
                .idx = next_idx,
                .total = fr.total,
                .extra_a = fr.extra_a,
                .extra_b = fr.extra_b,
                .vals_ptr = fr.vals_ptr,
            });
            try self.locals.append(self.arena, .{
                .name = fr.extra_b,
                .val = try self.sym_from_const(fr.vals_ptr[next_idx]),
                .env = fr.env,
            });
            try self.frames.append(self.arena, .{ .kind = .expr, .node = sm.elem, .env = fr.env });
            return;
        }
        const base = self.vstack.items.len - fr.total;
        const res = try self.eval_set_enum(self.vstack.items[base..], fr.node, fr.env);
        self.vstack.shrinkRetainingCapacity(base);
        try self.vstack.append(self.arena, res);
    }

    // ---- operator calls & standard library ----

    fn start_apply(
        self: *ExprLowerer,
        nid: NodeId,
        op_name: StrId,
        alias: StrId,
        args_range: ast.RangeSlice,
        cur_env: u32,
    ) BtorError!void {
        const args = self.env.node_ids(args_range);
        assert(op_name != invalid);
        assert(args.len <= 32);
        try self.frames.append(self.arena, .{
            .kind = .call_arg,
            .node = nid,
            .env = cur_env,
            .total = @intCast(args.len),
            .extra_a = op_name,
            .extra_b = alias,
        });
        var i = args.len;
        while (i > 0) {
            i -= 1;
            try self.frames.append(self.arena, .{ .kind = .expr, .node = args[i], .env = cur_env });
        }
    }

    fn step_call_arg(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
        assert(self.vstack.items.len >= fr.total);
        assert(fr.extra_a != invalid);
        const base = self.vstack.items.len - fr.total;
        const args = self.vstack.items[base..];
        const op_name: StrId = fr.extra_a;
        const alias: StrId = fr.extra_b;
        if (alias == invalid) {
            if (try self.try_builtin_apply(op_name, args)) |res| {
                self.vstack.shrinkRetainingCapacity(base);
                try self.vstack.append(self.arena, res);
                return;
            }
        }
        const rd = (self.env.resolve_def_in_env(fr.env, alias, op_name) catch null) orelse {
            self.vstack.shrinkRetainingCapacity(base);
            return self.lower_const_fallback(fr.node, fr.env);
        };
        const def = self.env.def_of(rd.def);
        const params = self.env.def_params(rd.def);
        if (def.body == invalid or params.len != args.len) return error.Unsupported;
        if (self.call_depth >= max_call_depth) return error.Unsupported;
        self.call_depth += 1;
        const lmark: u32 = @intCast(self.locals.items.len);
        for (params, args) |p, arg_v| {
            try self.locals.append(self.arena, .{ .name = p.name, .val = arg_v, .env = rd.env });
        }
        self.vstack.shrinkRetainingCapacity(base);
        try self.frames.append(self.arena, .{
            .kind = .call_pop,
            .node = fr.node,
            .env = fr.env,
            .extra_a = lmark,
        });
        try self.frames.append(self.arena, .{ .kind = .expr, .node = def.body, .env = rd.env });
    }

    fn try_builtin_apply(
        self: *ExprLowerer,
        op_name: StrId,
        args: []const SymVal,
    ) BtorError!?SymVal {
        assert(op_name != invalid);
        const txt = self.env.name_text(op_name);
        if (std.mem.eql(u8, txt, "Cardinality") and args.len == 1) {
            return try self.eval_cardinality(args[0]);
        }
        if (std.mem.eql(u8, txt, "Len") and args.len == 1) {
            if (args[0] == .seq) {
                return .{ .bv_int = try self.b.resize_u(args[0].seq.len_nid, self.int_width) };
            }
            if (args[0] == .const_val and self.env.pool.tag(args[0].const_val) == .tuple) {
                const n = self.env.pool.get(args[0].const_val).n;
                return .{ .bv_int = try self.b.const_i64(self.int_width, n) };
            }
        }
        if (std.mem.eql(u8, txt, "Head") and args.len == 1 and args[0] == .seq) {
            if (args[0].seq.vals.len == 0) return error.Unsupported;
            return args[0].seq.vals[0];
        }
        if (std.mem.eql(u8, txt, "Tail") and args.len == 1 and args[0] == .seq) {
            return try self.eval_seq_tail(args[0]);
        }
        if (std.mem.eql(u8, txt, "Append") and args.len == 2 and args[0] == .seq) {
            return try self.eval_seq_append(args[0], args[1]);
        }
        return null;
    }

    fn eval_cardinality(self: *ExprLowerer, sv: SymVal) BtorError!SymVal {
        assert(self.int_width >= 16);
        assert(self.b.bv1 == 1);
        if (sv == .bv_set) {
            var sum = try self.b.zero(self.int_width);
            for (0..sv.bv_set.vals.len) |i| {
                const bit = try self.b.slice(sv.bv_set.nid, @intCast(i), @intCast(i));
                const ext = try self.b.resize_u(bit, self.int_width);
                sum = try self.b.bin_same(.add, sum, ext);
            }
            return .{ .bv_int = sum };
        }
        if (sv == .const_val and self.env.pool.is_set(sv.const_val)) {
            const en = self.env.pool.elems(sv.const_val) catch return error.EvalFailed;
            const n = self.env.pool.elem_count(en);
            return .{ .bv_int = try self.b.const_i64(self.int_width, n) };
        }
        return error.Unsupported;
    }

    fn eval_seq_tail(self: *ExprLowerer, sv: SymVal) BtorError!SymVal {
        assert(sv == .seq);
        assert(self.b.bv1 == 1);
        const cap = sv.seq.vals.len;
        if (cap == 0) return error.Unsupported;
        const lw = self.b.width_of(sv.seq.len_nid);
        const z = try self.b.zero(lw);
        const o = try self.b.one(lw);
        const gt0 = try self.b.cmp_op(.ugt, sv.seq.len_nid, z);
        const dec = try self.b.bin_same(.sub, sv.seq.len_nid, o);
        const new_len = try self.b.ite(gt0, dec, z);
        const out = try self.arena.alloc(SymVal, cap);
        for (0..cap) |i| {
            out[i] = if (i + 1 < cap) sv.seq.vals[i + 1] else sv.seq.vals[cap - 1];
        }
        return .{ .seq = .{ .len_nid = new_len, .vals = out } };
    }

    fn eval_seq_append(self: *ExprLowerer, sv: SymVal, elem: SymVal) BtorError!SymVal {
        assert(sv == .seq);
        assert(self.b.bv1 == 1);
        const cap = sv.seq.vals.len;
        if (cap == 0) return error.Unsupported;
        const lw = self.b.width_of(sv.seq.len_nid);
        const out = try self.arena.alloc(SymVal, cap);
        for (0..cap) |i| {
            const ic = try self.b.const_u64(lw, i);
            const eq = try self.b.cmp_op(.eq, sv.seq.len_nid, ic);
            out[i] = try self.sym_ite(eq, elem, sv.seq.vals[i]);
        }
        const new_len = try self.b.bin_same(.add, sv.seq.len_nid, try self.b.one(lw));
        return .{ .seq = .{ .len_nid = new_len, .vals = out } };
    }
};

fn find_val_index(pool: *value.ValuePool, slice: []const ValueId, target: ValueId) ?u32 {
    assert(target != none_val);
    assert(slice.len <= 1024);
    for (slice, 0..) |v, i| {
        if (pool.value_eq(v, target) catch false) return @intCast(i);
    }
    return null;
}

fn find_rec_field(fields: []const RecFieldVal, name: StrId) ?SymVal {
    assert(name != invalid);
    assert(fields.len <= 64);
    for (fields) |f| {
        if (f.name == name) return f.val;
    }
    return null;
}

// ==================================================================== Model compiler (Init/Next)

const ActionBranch = struct {
    /// Enabledness of the branch itself (CONSTRAINT never folds in here; see `expand_nid`).
    guard: u32,
    assigned: u64,
    next_vals: []SymVal,
    /// Conjunction of the ACTION_CONSTRAINTs over (current, this branch's successor).
    ac_ok: u32 = 0,
};

const BranchWork = struct {
    goals: []const GoalItem,
    guard: u32,
    assigned: u64,
    next_vals: []SymVal,
    deferred_primed: []const GoalItem = &.{},
    locals: []const LocalBind = &.{},
    call_depth: u8 = 0,
};

const GoalItem = struct {
    node: NodeId,
    env: u32,
};

const ModelCompiler = struct {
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

    fn compile(self: *ModelCompiler) BtorError!void {
        assert(self.schema.vars.len == self.env.var_count());
        assert(self.schema.vars.len > 0);
        const init_probe = try self.probe_singleton_init();
        self.use_init_done = (init_probe == null);
        if (self.use_init_done) {
            self.init_done_idx = try self.b.add_state(1, 1, "__init_done");
            self.init_done_nid = self.b.states.items[self.init_done_idx].nid;
            try self.b.add_init(self.init_done_nid, self.b.zero1);
            try self.b.add_next(self.init_done_nid, self.b.one1);
        }
        try self.allocate_states(init_probe);
        if (self.use_init_done) try self.emit_symbolic_init();
        try self.emit_domain_constraints();
        try self.compile_actions();
        try self.emit_expand_gate();
        try self.emit_transitions();
        try self.emit_bad_properties();
    }

    /// Builds `expand_nid` = CONSTRAINT(current) /\ `__ac_ok`. TLC checks invariants on every
    /// generated successor and only refuses to *explore* states outside CONSTRAINT or reached
    /// through a step violating ACTION_CONSTRAINT, so constraints gate the source of a step,
    /// never the successor itself (folding them into the successor guard hid violations).
    fn emit_expand_gate(self: *ModelCompiler) BtorError!void {
        assert(self.cur_vars.len == self.schema.vars.len);
        assert(self.branches.items.len > 0);
        var lowerer: ExprLowerer = .{
            .arena = self.arena,
            .env = self.env,
            .b = &self.b,
            .int_width = self.schema.int_width,
            .max_quant = self.opts.max_quant_expand,
            .cur_vars = self.cur_vars,
        };
        var gate = self.b.one1;
        for (self.env.constraints.items) |c| {
            const ok = try lowerer.lower_bool(c.node, c.env);
            gate = try self.b.bin_same(.and_op, gate, ok);
        }
        if (self.env.action_constraints.items.len > 0) {
            self.ac_ok_idx = try self.b.add_state(1, 1, "__ac_ok");
            self.ac_ok_nid = self.b.states.items[self.ac_ok_idx].nid;
            try self.b.add_init(self.ac_ok_nid, self.b.one1);
            gate = try self.b.bin_same(.and_op, gate, self.ac_ok_nid);
        }
        self.expand_nid = gate;
    }

    fn probe_singleton_init(self: *ModelCompiler) BtorError!?[]ValueId {
        assert(self.env.frozen);
        if (self.env.init_preds.items.len == 0) return error.Unsupported;
        var rows: std.ArrayList(ValueId) = .empty;
        defer rows.deinit(self.gpa);
        self.env.eval_init(&rows) catch {
            self.env.reset_scratch();
            return null;
        };
        const n = self.env.var_count();
        assert(rows.items.len % n == 0);
        const total = rows.items.len / n;
        var valid_idx: ?usize = null;
        var valid_count: usize = 0;
        // Every initial state counts, in or out of CONSTRAINT: TLC checks invariants on all of
        // them (only exploration is gated, by `expand_nid`).
        for (0..total) |k| {
            valid_count += 1;
            valid_idx = k;
            if (valid_count > 1) break;
        }
        if (valid_count != 1) {
            self.env.reset_scratch();
            return null;
        }
        const out = try self.arena.alloc(ValueId, n);
        const row = rows.items[valid_idx.? * n .. (valid_idx.? + 1) * n];
        for (row, 0..) |v, i| {
            out[i] = self.env.pool.promote(v) catch {
                self.env.reset_scratch();
                return null;
            };
        }
        self.env.reset_scratch();
        return out;
    }

    fn allocate_states(self: *ModelCompiler, init_row: ?[]const ValueId) BtorError!void {
        const n = self.schema.vars.len;
        assert(n == self.env.var_count());
        self.cur_vars = try self.arena.alloc(SymVal, n);
        self.init_vars = try self.arena.alloc(SymVal, n);
        for (self.schema.vars, 0..) |*vm, vi| {
            const init_v: ?ValueId = if (init_row) |r| r[vi] else null;
            vm.first_state = @intCast(self.b.states.items.len);
            try self.alloc_var_states(vm, vi, init_v);
            vm.state_count = @as(u32, @intCast(self.b.states.items.len)) - vm.first_state;
            assert(vm.state_count > 0);
        }
    }

    fn alloc_var_states(
        self: *ModelCompiler,
        vm: *VarMeta,
        vi: usize,
        init_v: ?ValueId,
    ) BtorError!void {
        assert(vm.name != invalid);
        assert(vi < self.schema.vars.len);
        const vtxt = self.env.name_text(vm.name);
        switch (vm.kind) {
            .scalar => {
                const pair = try self.alloc_scalar_state(vm.scalar, vtxt, init_v);
                self.cur_vars[vi] = pair.cur;
                self.init_vars[vi] = pair.init;
            },
            .function => try self.alloc_fcn_states(vm, vi, vtxt, init_v),
            .record => try self.alloc_rec_states(vm, vi, vtxt, init_v),
            .sequence => try self.alloc_seq_states(vm, vi, vtxt, init_v),
        }
    }

    const SymPair = struct { cur: SymVal, init: SymVal };

    fn alloc_scalar_state(
        self: *ModelCompiler,
        dom: ScalarDomain,
        sym: []const u8,
        init_v: ?ValueId,
    ) BtorError!SymPair {
        assert(dom.width >= 1);
        assert(dom.width <= max_bv_bits);
        const init_cnid = if (init_v) |iv|
            try self.encode_const_scalar(dom, iv)
        else
            try self.b.zero(dom.width);
        const sidx = try self.b.add_state(dom.width, dom.max_code, sym);
        const snid = self.b.states.items[sidx].nid;
        try self.b.add_init(snid, init_cnid);
        var inid = snid;
        if (init_v == null) {
            const isym = try std.fmt.allocPrint(self.arena, "__init_{s}", .{sym});
            const iidx = try self.b.add_input(dom.width, isym);
            inid = self.b.inputs.items[iidx].nid;
            self.b.states.items[sidx].init_input_idx = iidx;
            self.b.states.items[sidx].init_input_nid = inid;
        }
        return .{
            .cur = try self.scalar_nid_to_sym(dom, snid),
            .init = try self.scalar_nid_to_sym(dom, inid),
        };
    }

    fn scalar_nid_to_sym(self: *ModelCompiler, dom: ScalarDomain, nid: u32) BtorError!SymVal {
        assert(self.b.width_of(nid) == dom.width);
        assert(self.schema.int_width >= 16);
        return switch (dom.kind) {
            .boolean => .{ .bv_bool = nid },
            .integer => blk: {
                const ext = try self.b.resize_u(nid, self.schema.int_width);
                const val = if (dom.lo == 0)
                    ext
                else
                    try self.b.bin_same(
                        .add,
                        ext,
                        try self.b.const_i64(self.schema.int_width, dom.lo),
                    );
                break :blk .{ .bv_int = val };
            },
            .enumeration => .{ .bv_enum = .{ .nid = nid, .vals = dom.vals } },
            .subset => .{ .bv_set = .{ .nid = nid, .vals = dom.vals } },
        };
    }

    fn encode_const_scalar(self: *ModelCompiler, dom: ScalarDomain, v: ValueId) BtorError!u32 {
        assert(v != none_val);
        assert(dom.width >= 1);
        return switch (dom.kind) {
            .boolean => if (self.env.pool.tag(v) == .bool_v)
                (if (self.env.pool.bool_of(v)) self.b.one1 else self.b.zero1)
            else
                error.Unsupported,
            .integer => blk: {
                if (self.env.pool.tag(v) != .int_v) return error.Unsupported;
                const iv = self.env.pool.int_of(v);
                if (iv < dom.lo or iv > dom.hi) return error.Unsupported;
                break :blk self.b.const_u64(dom.width, @intCast(iv - dom.lo));
            },
            .enumeration => blk: {
                const idx = find_val_index(&self.env.pool, dom.vals, v) orelse
                    return error.Unsupported;
                break :blk self.b.const_u64(dom.width, idx);
            },
            .subset => blk: {
                if (!self.env.pool.is_set(v)) return error.Unsupported;
                const en = self.env.pool.elems(v) catch return error.EvalFailed;
                const cnt = self.env.pool.elem_count(en);
                var bv: Bv256 = .{};
                var k: u32 = 0;
                while (k < cnt) : (k += 1) {
                    const el = self.env.pool.elem_at(en, k);
                    const idx = find_val_index(&self.env.pool, dom.vals, el) orelse
                        return error.Unsupported;
                    bv.set_bit(idx);
                }
                break :blk self.b.const_bv256(dom.width, bv);
            },
        };
    }

    fn alloc_fcn_states(
        self: *ModelCompiler,
        vm: *VarMeta,
        vi: usize,
        vtxt: []const u8,
        init_v: ?ValueId,
    ) BtorError!void {
        assert(vm.fcn_keys.len > 0);
        assert(vi < self.cur_vars.len);
        const cvals = try self.arena.alloc(SymVal, vm.fcn_keys.len);
        const ivals = try self.arena.alloc(SymVal, vm.fcn_keys.len);
        for (vm.fcn_keys, 0..) |k, i| {
            var kbuf: std.ArrayList(u8) = .empty;
            defer kbuf.deinit(self.gpa);
            self.env.pool.format_value(k, &kbuf) catch return error.EvalFailed;
            const sym = try std.fmt.allocPrint(self.arena, "{s}[{s}]", .{ vtxt, kbuf.items });
            const kv: ?ValueId = if (init_v) |fv|
                (self.env.pool.fcn_apply(fv, k) catch return error.EvalFailed)
            else
                null;
            const pair = try self.alloc_scalar_state(vm.scalar, sym, kv);
            cvals[i] = pair.cur;
            ivals[i] = pair.init;
        }
        self.cur_vars[vi] = .{ .fcn = .{ .keys = vm.fcn_keys, .vals = cvals } };
        self.init_vars[vi] = .{ .fcn = .{ .keys = vm.fcn_keys, .vals = ivals } };
    }

    fn alloc_rec_states(
        self: *ModelCompiler,
        vm: *VarMeta,
        vi: usize,
        vtxt: []const u8,
        init_v: ?ValueId,
    ) BtorError!void {
        assert(vm.rec_fields.len > 0);
        assert(vi < self.cur_vars.len);
        const mut_fields = @constCast(vm.rec_fields);
        const cfields = try self.arena.alloc(RecFieldVal, mut_fields.len);
        const ifields = try self.arena.alloc(RecFieldVal, mut_fields.len);
        for (mut_fields, 0..) |*rf, i| {
            rf.state_idx = @intCast(self.b.states.items.len);
            const ftxt = self.env.name_text(rf.name);
            const sym = try std.fmt.allocPrint(self.arena, "{s}.{s}", .{ vtxt, ftxt });
            const fv: ?ValueId = if (init_v) |rv|
                (self.env.pool.record_field_fast(rv, rf.name) orelse return error.Unsupported)
            else
                null;
            const pair = try self.alloc_scalar_state(rf.dom, sym, fv);
            cfields[i] = .{ .name = rf.name, .val = pair.cur };
            ifields[i] = .{ .name = rf.name, .val = pair.init };
        }
        self.cur_vars[vi] = .{ .record = cfields };
        self.init_vars[vi] = .{ .record = ifields };
    }

    fn alloc_seq_states(
        self: *ModelCompiler,
        vm: *VarMeta,
        vi: usize,
        vtxt: []const u8,
        init_v: ?ValueId,
    ) BtorError!void {
        assert(vm.seq_cap > 0);
        assert(vi < self.cur_vars.len);
        const lw = bit_width_u64(vm.seq_cap);
        const len_dom: ScalarDomain = .{
            .kind = .integer,
            .lo = 0,
            .hi = vm.seq_cap,
            .width = lw,
            .max_code = vm.seq_cap,
        };
        const init_len: ?ValueId = if (init_v) |sv| blk: {
            if (self.env.pool.tag(sv) != .tuple) return error.Unsupported;
            break :blk self.env.pool.mk_int(self.env.pool.get(sv).n) catch return error.EvalFailed;
        } else null;
        const init_lcnid = if (init_len) |il|
            try self.encode_const_scalar(len_dom, il)
        else
            try self.b.zero(lw);
        const lsym = try std.fmt.allocPrint(self.arena, "{s}_len", .{vtxt});
        const lidx = try self.b.add_state(lw, vm.seq_cap, lsym);
        const lnid = self.b.states.items[lidx].nid;
        try self.b.add_init(lnid, init_lcnid);
        var linid = lnid;
        if (init_len == null) {
            const isym = try std.fmt.allocPrint(self.arena, "__init_{s}", .{lsym});
            const iidx = try self.b.add_input(lw, isym);
            linid = self.b.inputs.items[iidx].nid;
            self.b.states.items[lidx].init_input_idx = iidx;
            self.b.states.items[lidx].init_input_nid = linid;
        }
        const cvals = try self.arena.alloc(SymVal, vm.seq_cap);
        const ivals = try self.arena.alloc(SymVal, vm.seq_cap);
        for (0..vm.seq_cap) |i| {
            const esym = try std.fmt.allocPrint(self.arena, "{s}[{d}]", .{ vtxt, i + 1 });
            const ev: ?ValueId = if (init_v) |sv| blk: {
                const n = self.env.pool.get(sv).n;
                break :blk if (i < n) self.env.pool.kid(sv, @intCast(i)) else null;
            } else null;
            const zero_fallback = ev orelse if (init_v != null)
                try self.default_scalar_val(vm.scalar)
            else
                null;
            const pair = try self.alloc_scalar_state(vm.scalar, esym, zero_fallback);
            cvals[i] = pair.cur;
            ivals[i] = pair.init;
        }
        self.cur_vars[vi] = .{ .seq = .{ .len_nid = lnid, .vals = cvals } };
        self.init_vars[vi] = .{ .seq = .{ .len_nid = linid, .vals = ivals } };
    }

    fn default_scalar_val(self: *ModelCompiler, dom: ScalarDomain) BtorError!ValueId {
        assert(dom.width >= 1);
        assert(self.env.pool.consistent());
        return switch (dom.kind) {
            .boolean => self.env.pool.mk_bool(false),
            .integer => self.env.pool.mk_int(dom.lo) catch return error.EvalFailed,
            .enumeration => dom.vals[0],
            .subset => self.env.pool.empty_set,
        };
    }

    fn emit_symbolic_init(self: *ModelCompiler) BtorError!void {
        assert(self.use_init_done);
        assert(self.init_done_nid != 0);
        var lowerer: ExprLowerer = .{
            .arena = self.arena,
            .env = self.env,
            .b = &self.b,
            .int_width = self.schema.int_width,
            .max_quant = self.opts.max_quant_expand,
            .cur_vars = self.init_vars,
        };
        var init_cond = self.b.one1;
        for (self.env.init_preds.items) |p| {
            const c = try lowerer.lower_bool(p.node, p.env);
            init_cond = try self.b.bin_same(.and_op, init_cond, c);
        }
        for (self.b.states.items) |st| {
            if (st.init_input_nid == 0) continue;
            if (st.width <= 64 and st.max_code < mask_bits64(st.width)) {
                const mc = try self.b.const_u64(st.width, st.max_code);
                const ok = try self.b.cmp_op(.ulte, st.init_input_nid, mc);
                init_cond = try self.b.bin_same(.and_op, init_cond, ok);
            }
        }
        const gated = try self.b.bin_same(.or_op, self.init_done_nid, init_cond);
        try self.b.add_constraint(gated);
    }

    fn emit_domain_constraints(self: *ModelCompiler) BtorError!void {
        assert(self.b.states.items.len > 0);
        assert(self.b.bv1 == 1);
        for (self.b.states.items) |st| {
            if (st.width <= 64 and st.max_code < mask_bits64(st.width)) {
                const mc = try self.b.const_u64(st.width, st.max_code);
                const ok = try self.b.cmp_op(.ulte, st.nid, mc);
                try self.b.add_constraint(ok);
            }
        }
    }

    // ---- Next action branch compilation (zero recursion) ----

    fn compile_actions(self: *ModelCompiler) BtorError!void {
        assert(self.env.actions.items.len > 0);
        assert(self.cur_vars.len == self.schema.vars.len);
        const n = self.schema.vars.len;
        var work: std.ArrayList(BranchWork) = .empty;
        for (self.env.actions.items) |a| {
            const goals = try self.arena.alloc(GoalItem, 1);
            goals[0] = .{ .node = a.node, .env = a.env };
            const nxt = try self.arena.dupe(SymVal, self.cur_vars);
            try work.append(self.arena, .{
                .goals = goals,
                .guard = self.b.one1,
                .assigned = 0,
                .next_vals = nxt,
            });
        }
        var steps: u32 = 0;
        while (work.pop()) |bw| : (steps += 1) {
            if (steps >= 32_768) return error.Unsupported;
            if (self.branches.items.len >= self.opts.max_actions) return error.Unsupported;
            if (bw.guard == self.b.zero1) continue;
            if (bw.goals.len == 0) {
                try self.finish_branch(bw, n);
                continue;
            }
            try self.step_branch(&work, bw);
        }
        if (self.branches.items.len == 0) {
            const nxt = try self.arena.dupe(SymVal, self.cur_vars);
            try self.branches.append(self.arena, .{
                .guard = self.b.zero1,
                .assigned = 0,
                .next_vals = nxt,
                .ac_ok = self.b.one1,
            });
        }
    }

    fn finish_branch(self: *ModelCompiler, bw: BranchWork, n: usize) BtorError!void {
        assert(n == self.schema.vars.len);
        assert(bw.next_vals.len == n);
        var guard = bw.guard;
        var lowerer: ExprLowerer = .{
            .arena = self.arena,
            .env = self.env,
            .b = &self.b,
            .int_width = self.schema.int_width,
            .max_quant = self.opts.max_quant_expand,
            .cur_vars = self.cur_vars,
            .nxt_vars = bw.next_vals,
        };
        try lowerer.locals.appendSlice(self.arena, bw.locals);
        for (bw.deferred_primed) |g| {
            const c = try lowerer.lower_bool(g.node, g.env);
            guard = try self.b.bin_same(.and_op, guard, c);
        }
        var ac_ok = self.b.one1;
        for (self.env.action_constraints.items) |ac| {
            const ok = try lowerer.lower_bool(ac.node, ac.env);
            ac_ok = try self.b.bin_same(.and_op, ac_ok, ok);
        }
        if (guard == self.b.zero1) return;
        try self.branches.append(self.arena, .{
            .guard = guard,
            .assigned = bw.assigned,
            .next_vals = bw.next_vals,
            .ac_ok = ac_ok,
        });
    }

    fn step_branch(
        self: *ModelCompiler,
        work: *std.ArrayList(BranchWork),
        bw: BranchWork,
    ) BtorError!void {
        assert(bw.goals.len > 0);
        const head = bw.goals[0];
        const rest = bw.goals[1..];
        const e = self.env.node(head.node);
        switch (e) {
            .op => |op| try self.step_branch_op(work, bw, head, rest, op.kind, op.args),
            .ident => |id| try self.step_branch_ident(work, bw, head, rest, id),
            .apply => |ap| try self.step_branch_apply(work, bw, head, rest, ap),
            .let_in => |lt| {
                const lenv = self.env.bind_let_defs(head.env, lt.defs, lt.insts) catch
                    return error.EvalFailed;
                try self.push_prepend(work, bw, rest, &.{.{ .node = lt.body, .env = lenv }});
            },
            .label => |lb| try self.push_prepend(
                work,
                bw,
                rest,
                &.{.{ .node = lb.body, .env = head.env }},
            ),
            .if_expr => |ie| try self.step_branch_if(work, bw, head, rest, ie),
            .quant => |q| try self.step_branch_quant(work, bw, head, rest, q),
            else => try self.step_branch_guard(work, bw, head, rest),
        }
    }

    fn step_branch_op(
        self: *ModelCompiler,
        work: *std.ArrayList(BranchWork),
        bw: BranchWork,
        head: GoalItem,
        rest: []const GoalItem,
        kind: ast.OpKind,
        args_range: ast.RangeSlice,
    ) BtorError!void {
        assert(head.node != invalid);
        const args = self.env.node_ids(args_range);
        assert(head.env < self.env.cells.items.len);
        switch (kind) {
            .and_op, .conj_list => {
                const items = try self.arena.alloc(GoalItem, args.len);
                for (args, 0..) |a, i| items[i] = .{ .node = a, .env = head.env };
                try self.push_prepend(work, bw, rest, items);
            },
            .or_op, .disj_list => {
                var i = args.len;
                while (i > 0) {
                    i -= 1;
                    var copy = bw;
                    copy.next_vals = try self.arena.dupe(SymVal, bw.next_vals);
                    const item: GoalItem = .{ .node = args[i], .env = head.env };
                    try self.push_prepend(work, copy, rest, &.{item});
                }
            },
            .unchanged => try self.step_branch_unchanged(work, bw, args[0], head.env, rest),
            .eq => if (args.len == 2) {
                if (try self.try_primed_assign(work, bw, head.env, args[0], args[1], rest)) return;
                if (try self.try_primed_assign(work, bw, head.env, args[1], args[0], rest)) return;
                try self.step_branch_guard(work, bw, head, rest);
            } else try self.step_branch_guard(work, bw, head, rest),
            .in_set => if (args.len == 2) {
                if (try self.try_primed_in_set(work, bw, head.env, args[0], args[1], rest)) return;
                try self.step_branch_guard(work, bw, head, rest);
            } else try self.step_branch_guard(work, bw, head, rest),
            else => try self.step_branch_guard(work, bw, head, rest),
        }
    }

    fn step_branch_ident(
        self: *ModelCompiler,
        work: *std.ArrayList(BranchWork),
        bw: BranchWork,
        head: GoalItem,
        rest: []const GoalItem,
        id: anytype,
    ) BtorError!void {
        assert(id.name != invalid);
        assert(head.env < self.env.cells.items.len);
        if (bw.call_depth < max_call_depth) {
            if (self.env.resolve_def_in_env(head.env, id.module_alias, id.name) catch null) |rd| {
                const def = self.env.def_of(rd.def);
                if (def.params.len == 0 and def.body != invalid) {
                    var next_bw = bw;
                    next_bw.call_depth += 1;
                    const item: GoalItem = .{ .node = def.body, .env = rd.env };
                    try self.push_prepend(work, next_bw, rest, &.{item});
                    return;
                }
            }
        }
        try self.step_branch_guard(work, bw, head, rest);
    }

    fn step_branch_apply(
        self: *ModelCompiler,
        work: *std.ArrayList(BranchWork),
        bw: BranchWork,
        head: GoalItem,
        rest: []const GoalItem,
        ap: anytype,
    ) BtorError!void {
        assert(ap.op_name != invalid);
        assert(head.env < self.env.cells.items.len);
        if (bw.call_depth >= max_call_depth) return self.step_branch_guard(work, bw, head, rest);
        const rd = (self.env.resolve_def_in_env(
            head.env,
            ap.module_alias,
            ap.op_name,
        ) catch null) orelse
            return self.step_branch_guard(work, bw, head, rest);
        const def = self.env.def_of(rd.def);
        const params = self.env.def_params(rd.def);
        const args = self.env.node_ids(ap.args);
        if (def.body == invalid or params.len != args.len) {
            return self.step_branch_guard(work, bw, head, rest);
        }
        var lowerer = try self.branch_lowerer(bw);
        var new_locals: std.ArrayList(LocalBind) = .empty;
        try new_locals.appendSlice(self.arena, bw.locals);
        for (params, args) |p, a| {
            const v = try lowerer.lower(a, head.env);
            try new_locals.append(self.arena, .{ .name = p.name, .val = v, .env = rd.env });
        }
        var next_bw = bw;
        next_bw.locals = new_locals.items;
        next_bw.call_depth += 1;
        try self.push_prepend(work, next_bw, rest, &.{.{ .node = def.body, .env = rd.env }});
    }

    fn step_branch_if(
        self: *ModelCompiler,
        work: *std.ArrayList(BranchWork),
        bw: BranchWork,
        head: GoalItem,
        rest: []const GoalItem,
        ie: anytype,
    ) BtorError!void {
        assert(ie.cond != invalid);
        assert(ie.then_br != invalid);
        var lowerer = try self.branch_lowerer(bw);
        const cond = try lowerer.lower_bool(ie.cond, head.env);
        const not_cond = try self.b.un_op(.not_op, cond);
        var b_else = bw;
        b_else.next_vals = try self.arena.dupe(SymVal, bw.next_vals);
        b_else.guard = try self.b.bin_same(.and_op, bw.guard, not_cond);
        try self.push_prepend(work, b_else, rest, &.{.{ .node = ie.else_br, .env = head.env }});
        var b_then = bw;
        b_then.guard = try self.b.bin_same(.and_op, bw.guard, cond);
        try self.push_prepend(work, b_then, rest, &.{.{ .node = ie.then_br, .env = head.env }});
    }

    fn step_branch_quant(
        self: *ModelCompiler,
        work: *std.ArrayList(BranchWork),
        bw: BranchWork,
        head: GoalItem,
        rest: []const GoalItem,
        q: anytype,
    ) BtorError!void {
        assert(q.bounds.len > 0);
        assert(q.body != invalid);
        if (q.is_forall) return self.step_branch_guard(work, bw, head, rest);
        var lowerer = try self.branch_lowerer(bw);
        var names: std.ArrayList(StrId) = .empty;
        const rows = lowerer.expand_quant_tuples(q.bounds, head.env, &names) catch {
            return self.step_branch_guard(work, bw, head, rest);
        };
        const arity = names.items.len;
        const count = rows.len / arity;
        if (count == 0) return;
        if (count > 64) return self.step_branch_guard(work, bw, head, rest);
        var i = count;
        while (i > 0) {
            i -= 1;
            var new_locals: std.ArrayList(LocalBind) = .empty;
            try new_locals.appendSlice(self.arena, bw.locals);
            for (names.items, 0..) |nm, col| {
                const sv = try lowerer.sym_from_const(rows[i * arity + col]);
                try new_locals.append(self.arena, .{ .name = nm, .val = sv, .env = head.env });
            }
            var copy = bw;
            copy.next_vals = try self.arena.dupe(SymVal, bw.next_vals);
            copy.locals = new_locals.items;
            try self.push_prepend(work, copy, rest, &.{.{ .node = q.body, .env = head.env }});
        }
    }

    fn step_branch_unchanged(
        self: *ModelCompiler,
        work: *std.ArrayList(BranchWork),
        bw: BranchWork,
        target: NodeId,
        cur_env: u32,
        rest: []const GoalItem,
    ) BtorError!void {
        assert(target != invalid);
        assert(cur_env < self.env.cells.items.len);
        var buf: [64]u8 = undefined;
        const cnt = (self.env.resolve_unchanged_vars(target, cur_env, &buf) catch
            return error.EvalFailed) orelse return error.Unsupported;
        var next_bw = bw;
        var lowerer = try self.branch_lowerer(bw);
        for (buf[0..cnt]) |vi| {
            const bit = @as(u64, 1) << @intCast(vi);
            if ((next_bw.assigned & bit) != 0) {
                const eq = try lowerer.sym_eq(next_bw.next_vals[vi], self.cur_vars[vi]);
                next_bw.guard = try self.b.bin_same(.and_op, next_bw.guard, eq);
            } else {
                next_bw.assigned |= bit;
                next_bw.next_vals[vi] = self.cur_vars[vi];
            }
        }
        next_bw.goals = rest;
        try work.append(self.arena, next_bw);
    }

    fn try_primed_assign(
        self: *ModelCompiler,
        work: *std.ArrayList(BranchWork),
        bw: BranchWork,
        cur_env: u32,
        lhs: NodeId,
        rhs: NodeId,
        rest: []const GoalItem,
    ) BtorError!bool {
        assert(lhs != invalid);
        assert(rhs != invalid);
        const vi = primed_var_of(self.env, lhs) orelse return false;
        var lowerer = try self.branch_lowerer(bw);
        lowerer.nxt_vars = bw.next_vals;
        const rv = try lowerer.lower(rhs, cur_env);
        const coerced = try self.coerce_to_var_domain(&lowerer, self.schema.vars[vi], rv);
        var next_bw = bw;
        next_bw.guard = try self.b.bin_same(.and_op, next_bw.guard, coerced.guard);
        const bit = @as(u64, 1) << @intCast(vi);
        if ((next_bw.assigned & bit) != 0) {
            const eq = try lowerer.sym_eq(next_bw.next_vals[vi], coerced.val);
            next_bw.guard = try self.b.bin_same(.and_op, next_bw.guard, eq);
        } else {
            next_bw.assigned |= bit;
            next_bw.next_vals[vi] = coerced.val;
        }
        next_bw.goals = rest;
        try work.append(self.arena, next_bw);
        return true;
    }

    fn try_primed_in_set(
        self: *ModelCompiler,
        work: *std.ArrayList(BranchWork),
        bw: BranchWork,
        cur_env: u32,
        lhs: NodeId,
        set_node: NodeId,
        rest: []const GoalItem,
    ) BtorError!bool {
        assert(lhs != invalid);
        assert(set_node != invalid);
        const vi = primed_var_of(self.env, lhs) orelse return false;
        const vm = self.schema.vars[vi];
        const fresh = try self.alloc_nondet_var_val(vm);
        self.has_nondet_input = true;
        var lowerer = try self.branch_lowerer(bw);
        const set_sv = try lowerer.lower(set_node, cur_env);
        const mem_ok = try lowerer.eval_in_set(fresh.val, set_sv, cur_env);
        var next_bw = bw;
        next_bw.guard = try self.b.bin_same(.and_op, next_bw.guard, fresh.guard);
        next_bw.guard = try self.b.bin_same(.and_op, next_bw.guard, mem_ok);
        const bit = @as(u64, 1) << @intCast(vi);
        if ((next_bw.assigned & bit) != 0) {
            const eq = try lowerer.sym_eq(next_bw.next_vals[vi], fresh.val);
            next_bw.guard = try self.b.bin_same(.and_op, next_bw.guard, eq);
        } else {
            next_bw.assigned |= bit;
            next_bw.next_vals[vi] = fresh.val;
        }
        next_bw.goals = rest;
        try work.append(self.arena, next_bw);
        return true;
    }

    const GuardedSym = struct { val: SymVal, guard: u32 };

    fn alloc_nondet_var_val(self: *ModelCompiler, vm: VarMeta) BtorError!GuardedSym {
        assert(vm.name != invalid);
        assert(self.b.bv1 == 1);
        if (vm.kind != .scalar) return error.Unsupported;
        self.nondet_counter += 1;
        const sym = try std.fmt.allocPrint(
            self.arena,
            "__nd_{s}_{d}",
            .{ self.env.name_text(vm.name), self.nondet_counter },
        );
        const iidx = try self.b.add_input(vm.scalar.width, sym);
        const inid = self.b.inputs.items[iidx].nid;
        var g = self.b.one1;
        if (vm.scalar.width <= 64 and vm.scalar.max_code < mask_bits64(vm.scalar.width)) {
            const mc = try self.b.const_u64(vm.scalar.width, vm.scalar.max_code);
            g = try self.b.cmp_op(.ulte, inid, mc);
        }
        return .{ .val = try self.scalar_nid_to_sym(vm.scalar, inid), .guard = g };
    }

    fn coerce_to_var_domain(
        self: *ModelCompiler,
        lowerer: *ExprLowerer,
        vm: VarMeta,
        sv: SymVal,
    ) BtorError!GuardedSym {
        assert(vm.name != invalid);
        assert(lowerer.env == self.env);
        switch (vm.kind) {
            .scalar => return self.coerce_scalar(lowerer, vm.scalar, sv),
            .function => {
                if (sv != .fcn or sv.fcn.keys.len != vm.fcn_keys.len) return error.Unsupported;
                const vals = try self.arena.alloc(SymVal, vm.fcn_keys.len);
                var g = self.b.one1;
                for (vm.fcn_keys, 0..) |k, i| {
                    const j = find_val_index(&self.env.pool, sv.fcn.keys, k) orelse
                        return error.Unsupported;
                    const c = try self.coerce_scalar(lowerer, vm.scalar, sv.fcn.vals[j]);
                    vals[i] = c.val;
                    g = try self.b.bin_same(.and_op, g, c.guard);
                }
                return .{ .val = .{ .fcn = .{ .keys = vm.fcn_keys, .vals = vals } }, .guard = g };
            },
            .record => {
                if (sv != .record) return error.Unsupported;
                const out = try self.arena.alloc(RecFieldVal, vm.rec_fields.len);
                var g = self.b.one1;
                for (vm.rec_fields, 0..) |rf, i| {
                    const fv = find_rec_field(sv.record, rf.name) orelse return error.Unsupported;
                    const c = try self.coerce_scalar(lowerer, rf.dom, fv);
                    out[i] = .{ .name = rf.name, .val = c.val };
                    g = try self.b.bin_same(.and_op, g, c.guard);
                }
                return .{ .val = .{ .record = out }, .guard = g };
            },
            .sequence => {
                if (sv != .seq) return error.Unsupported;
                const lw = bit_width_u64(vm.seq_cap);
                const len_i = try self.b.resize_u(sv.seq.len_nid, self.schema.int_width);
                const cap_c = try self.b.const_i64(self.schema.int_width, vm.seq_cap);
                var g = try self.b.cmp_op(.slte, len_i, cap_c);
                const out = try self.arena.alloc(SymVal, vm.seq_cap);
                for (0..vm.seq_cap) |i| {
                    if (i < sv.seq.vals.len) {
                        const c = try self.coerce_scalar(lowerer, vm.scalar, sv.seq.vals[i]);
                        out[i] = c.val;
                        g = try self.b.bin_same(.and_op, g, c.guard);
                    } else {
                        const z = try self.b.zero(vm.scalar.width);
                        out[i] = try self.scalar_nid_to_sym(vm.scalar, z);
                    }
                }
                return .{
                    .val = .{ .seq = .{
                        .len_nid = try self.b.resize_u(sv.seq.len_nid, lw),
                        .vals = out,
                    } },
                    .guard = g,
                };
            },
        }
    }

    fn coerce_scalar(
        self: *ModelCompiler,
        lowerer: *ExprLowerer,
        dom: ScalarDomain,
        sv: SymVal,
    ) BtorError!GuardedSym {
        assert(dom.width >= 1);
        assert(lowerer.env == self.env);
        return switch (dom.kind) {
            .boolean => .{ .val = .{ .bv_bool = try lowerer.as_bool(sv) }, .guard = self.b.one1 },
            .integer => blk: {
                const iv = try lowerer.as_int(sv);
                const lo_c = try self.b.const_i64(self.schema.int_width, dom.lo);
                const hi_c = try self.b.const_i64(self.schema.int_width, dom.hi);
                const ge = try self.b.cmp_op(.sgte, iv, lo_c);
                const le = try self.b.cmp_op(.slte, iv, hi_c);
                const g = try self.b.bin_same(.and_op, ge, le);
                break :blk .{ .val = .{ .bv_int = iv }, .guard = g };
            },
            .enumeration => blk: {
                if (sv == .bv_enum and sv.bv_enum.vals.ptr == dom.vals.ptr and
                    sv.bv_enum.vals.len == dom.vals.len)
                {
                    break :blk .{ .val = sv, .guard = self.b.one1 };
                }
                if (lowerer.const_of_sym(sv)) |cv| {
                    const idx = find_val_index(&self.env.pool, dom.vals, cv) orelse
                        return .{ .val = .{ .bv_enum = .{
                            .nid = try self.b.zero(dom.width),
                            .vals = dom.vals,
                        } }, .guard = self.b.zero1 };
                    break :blk .{
                        .val = .{ .bv_enum = .{
                            .nid = try self.b.const_u64(dom.width, idx),
                            .vals = dom.vals,
                        } },
                        .guard = self.b.one1,
                    };
                }
                var out_nid = try self.b.zero(dom.width);
                var matched = self.b.zero1;
                for (dom.vals, 0..) |dv, idx| {
                    const eq = try lowerer.sym_eq(sv, try lowerer.sym_from_const(dv));
                    const cn = try self.b.const_u64(dom.width, idx);
                    out_nid = try self.b.ite(eq, cn, out_nid);
                    matched = try self.b.bin_same(.or_op, matched, eq);
                }
                break :blk .{
                    .val = .{ .bv_enum = .{ .nid = out_nid, .vals = dom.vals } },
                    .guard = matched,
                };
            },
            .subset => blk: {
                const m = (try lowerer.const_set_as_mask(sv, dom.vals)) orelse
                    try lowerer.sym_set_to_mask(sv, dom.vals);
                const sv_out: SymVal = .{ .bv_set = .{ .nid = m, .vals = dom.vals } };
                break :blk .{ .val = sv_out, .guard = self.b.one1 };
            },
        };
    }

    fn step_branch_guard(
        self: *ModelCompiler,
        work: *std.ArrayList(BranchWork),
        bw: BranchWork,
        head: GoalItem,
        rest: []const GoalItem,
    ) BtorError!void {
        assert(head.node != invalid);
        assert(head.env < self.env.cells.items.len);
        if (expr_has_prime(self.env, head.node)) {
            var next_bw = bw;
            const dlen = bw.deferred_primed.len;
            const darr = try self.arena.alloc(GoalItem, dlen + 1);
            @memcpy(darr[0..dlen], bw.deferred_primed);
            darr[dlen] = head;
            next_bw.deferred_primed = darr;
            next_bw.goals = rest;
            try work.append(self.arena, next_bw);
            return;
        }
        var lowerer = try self.branch_lowerer(bw);
        const cond = try lowerer.lower_bool(head.node, head.env);
        var next_bw = bw;
        next_bw.guard = try self.b.bin_same(.and_op, bw.guard, cond);
        next_bw.goals = rest;
        try work.append(self.arena, next_bw);
    }

    fn branch_lowerer(self: *ModelCompiler, bw: BranchWork) BtorError!ExprLowerer {
        assert(self.cur_vars.len == self.schema.vars.len);
        assert(bw.next_vals.len == self.schema.vars.len);
        var low: ExprLowerer = .{
            .arena = self.arena,
            .env = self.env,
            .b = &self.b,
            .int_width = self.schema.int_width,
            .max_quant = self.opts.max_quant_expand,
            .cur_vars = self.cur_vars,
        };
        try low.locals.appendSlice(self.arena, bw.locals);
        return low;
    }

    fn push_prepend(
        self: *ModelCompiler,
        work: *std.ArrayList(BranchWork),
        bw: BranchWork,
        rest: []const GoalItem,
        prefix: []const GoalItem,
    ) BtorError!void {
        assert(prefix.len > 0);
        assert(bw.next_vals.len == self.schema.vars.len);
        const total = prefix.len + rest.len;
        const arr = try self.arena.alloc(GoalItem, total);
        @memcpy(arr[0..prefix.len], prefix);
        @memcpy(arr[prefix.len..total], rest);
        var next_bw = bw;
        next_bw.goals = arr;
        try work.append(self.arena, next_bw);
    }

    // ---- emit transitions & bad properties ----

    fn emit_transitions(self: *ModelCompiler) BtorError!void {
        const m = self.branches.items.len;
        assert(m > 0);
        assert(self.b.states.items.len > 0);
        const sel_nids = try self.arena.alloc(u32, m);
        if (m == 1) {
            sel_nids[0] = self.b.one1;
        } else {
            const sel_w = bit_width_u64(m - 1);
            const iidx = try self.b.add_input(sel_w, "__act_sel");
            const sel_in = self.b.inputs.items[iidx].nid;
            for (0..m) |i| {
                sel_nids[i] = try self.b.cmp_op(.eq, sel_in, try self.b.const_u64(sel_w, i));
            }
        }
        var chosen_enabled = self.b.zero1;
        for (self.branches.items, 0..) |br, i| {
            const fire = try self.b.bin_same(.and_op, sel_nids[i], br.guard);
            chosen_enabled = try self.b.bin_same(.or_op, chosen_enabled, fire);
        }
        chosen_enabled = try self.b.bin_same(.and_op, chosen_enabled, self.expand_nid);
        try self.emit_ac_ok_next(sel_nids, chosen_enabled);
        const total_states = self.b.states.items.len;
        const branch_raw = try self.arena.alloc([]u32, m);
        for (self.branches.items, 0..) |br, bi| {
            branch_raw[bi] = try self.flatten_state_nids(br.next_vals, total_states);
        }
        for (self.b.states.items, 0..) |st, sidx| {
            if (self.use_init_done and sidx == self.init_done_idx) continue;
            if (sidx == self.ac_ok_idx) continue;
            var mux = st.nid;
            var bi = m;
            while (bi > 0) {
                bi -= 1;
                const val_nid = branch_raw[bi][sidx];
                if (val_nid == st.nid) continue;
                mux = try self.b.ite(sel_nids[bi], val_nid, mux);
            }
            var step_next = try self.b.ite(chosen_enabled, mux, st.nid);
            if (self.use_init_done) {
                step_next = try self.b.ite(self.init_done_nid, step_next, st.init_input_nid);
            }
            try self.b.add_next(st.nid, step_next);
        }
    }

    /// `__ac_ok` remembers whether the step into the current state satisfied every
    /// ACTION_CONSTRAINT; a stutter (no enabled step) keeps it, initial states start at 1.
    fn emit_ac_ok_next(self: *ModelCompiler, sel_nids: []const u32, fired: u32) BtorError!void {
        assert(sel_nids.len == self.branches.items.len);
        assert(self.b.width_of(fired) == 1);
        if (self.ac_ok_idx == invalid) return;
        var ac_sel = self.b.zero1;
        for (self.branches.items, 0..) |br, i| {
            const pick = try self.b.bin_same(.and_op, sel_nids[i], br.ac_ok);
            ac_sel = try self.b.bin_same(.or_op, ac_sel, pick);
        }
        var nxt = try self.b.ite(fired, ac_sel, self.ac_ok_nid);
        if (self.use_init_done) nxt = try self.b.ite(self.init_done_nid, nxt, self.b.one1);
        try self.b.add_next(self.ac_ok_nid, nxt);
    }

    fn flatten_state_nids(
        self: *ModelCompiler,
        vars: []const SymVal,
        total_states: usize,
    ) BtorError![]u32 {
        assert(vars.len == self.schema.vars.len);
        assert(total_states == self.b.states.items.len);
        const out = try self.arena.alloc(u32, total_states);
        for (self.b.states.items, 0..) |st, i| out[i] = st.nid;
        for (self.schema.vars, 0..) |vm, vi| {
            const sv = vars[vi];
            switch (vm.kind) {
                .scalar => {
                    out[vm.first_state] = try self.sym_to_raw_nid(vm.scalar, sv);
                },
                .function => {
                    for (sv.fcn.vals, 0..) |fv, j| {
                        out[vm.first_state + j] = try self.sym_to_raw_nid(vm.scalar, fv);
                    }
                },
                .record => {
                    for (vm.rec_fields) |rf| {
                        const fv = find_rec_field(sv.record, rf.name) orelse
                            return error.Unsupported;
                        out[rf.state_idx] = try self.sym_to_raw_nid(rf.dom, fv);
                    }
                },
                .sequence => {
                    out[vm.first_state] = sv.seq.len_nid;
                    for (sv.seq.vals, 0..) |ev, j| {
                        out[vm.first_state + 1 + j] = try self.sym_to_raw_nid(vm.scalar, ev);
                    }
                },
            }
        }
        return out;
    }

    fn sym_to_raw_nid(self: *ModelCompiler, dom: ScalarDomain, sv: SymVal) BtorError!u32 {
        assert(dom.width >= 1);
        assert(self.b.bv1 == 1);
        return switch (dom.kind) {
            .boolean => sv.bv_bool,
            .integer => blk: {
                const shifted = if (dom.lo == 0)
                    sv.bv_int
                else
                    try self.b.bin_same(
                        .sub,
                        sv.bv_int,
                        try self.b.const_i64(self.schema.int_width, dom.lo),
                    );
                break :blk self.b.resize_u(shifted, dom.width);
            },
            .enumeration => sv.bv_enum.nid,
            .subset => sv.bv_set.nid,
        };
    }

    fn emit_bad_properties(self: *ModelCompiler) BtorError!void {
        assert(self.cur_vars.len == self.schema.vars.len);
        assert(self.branches.items.len > 0);
        var lowerer: ExprLowerer = .{
            .arena = self.arena,
            .env = self.env,
            .b = &self.b,
            .int_width = self.schema.int_width,
            .max_quant = self.opts.max_quant_expand,
            .cur_vars = self.cur_vars,
        };
        for (self.env.invariants.items, 0..) |inv, i| {
            const ok = try lowerer.lower_bool(inv.node, inv.env);
            var bad_c = try self.b.un_op(.not_op, ok);
            if (self.use_init_done) {
                bad_c = try self.b.bin_same(.and_op, self.init_done_nid, bad_c);
            }
            const name = self.env.name_text(inv.name);
            try self.b.add_bad(bad_c, .invariant, @intCast(i), name);
        }
        if (self.opts.check_deadlock and self.env.check_deadlock and !self.has_nondet_input) {
            var any_en = self.b.zero1;
            for (self.branches.items) |br| {
                any_en = try self.b.bin_same(.or_op, any_en, br.guard);
            }
            // TLC: only in-model states are expanded, so only they can deadlock; successors
            // outside CONSTRAINT still count as successors.
            const no_succ = try self.b.un_op(.not_op, any_en);
            var dl = try self.b.bin_same(.and_op, self.expand_nid, no_succ);
            if (self.use_init_done) {
                dl = try self.b.bin_same(.and_op, self.init_done_nid, dl);
            }
            try self.b.add_bad(dl, .deadlock, invalid, "deadlock");
        }
    }
};

fn primed_var_of(env: *const ModelEnv, nid: NodeId) ?u32 {
    assert(nid != invalid);
    assert(env.frozen);
    const e = env.node(nid);
    if (e != .op or e.op.kind != .prime) return null;
    const args = env.node_ids(e.op.args);
    if (args.len != 1) return null;
    const inner = env.node(args[0]);
    if (inner != .ident or inner.ident.module_alias != invalid) return null;
    return env.var_index.get(inner.ident.name);
}

fn expr_has_prime(env: *const ModelEnv, root: NodeId) bool {
    assert(root != invalid);
    assert(env.frozen);
    var stack: [128]NodeId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 512) : (steps += 1) {
        sp -= 1;
        const e = env.node(stack[sp]);
        switch (e) {
            .op => |op| {
                if (op.kind == .prime or op.kind == .unchanged) return true;
                for (env.node_ids(op.args)) |a| {
                    if (sp < stack.len) {
                        stack[sp] = a;
                        sp += 1;
                    }
                }
            },
            .if_expr => |ie| {
                inline for (.{ ie.cond, ie.then_br, ie.else_br }) |c| {
                    if (sp < stack.len) {
                        stack[sp] = c;
                        sp += 1;
                    }
                }
            },
            .quant => |q| if (sp < stack.len) {
                stack[sp] = q.body;
                sp += 1;
            },
            .label => |lb| if (sp < stack.len) {
                stack[sp] = lb.body;
                sp += 1;
            },
            else => {},
        }
    }
    return false;
}

pub fn export_model(gpa: Allocator, env: *ModelEnv, opts: ExportOptions) BtorError!ExportedModel {
    assert(env.frozen);
    assert(opts.max_nodes >= 64);
    if (env.var_count() == 0 or env.var_count() > 64) return error.Unsupported;
    if (env.actions.items.len == 0) return error.Unsupported;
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

// ==================================================================== BTOR2 witness parser

pub const WitnessVerdict = enum(u8) { sat, unsat, unknown };

pub const BitAssign = struct {
    idx: u32,
    val: Bv256,
    width: u32,
};

pub const WitnessFrame = struct {
    frame: u32,
    states: []BitAssign = &.{},
    inputs: []BitAssign = &.{},
};

pub const ParsedWitness = struct {
    verdict: WitnessVerdict = .unknown,
    bad_idx: u32 = 0,
    unsat_mask: u64 = 0,
    whole_unsat: bool = false,
    frames: []WitnessFrame = &.{},
    arena: *std.heap.ArenaAllocator,

    pub fn deinit(self: *ParsedWitness, gpa: Allocator) void {
        assert(self.arena.child_allocator.vtable == gpa.vtable);
        assert(self.frames.len <= max_witness_frames);
        self.arena.deinit();
        gpa.destroy(self.arena);
        self.* = undefined;
    }
};

const FrameBuilder = struct {
    states: std.ArrayList(BitAssign) = .empty,
    inputs: std.ArrayList(BitAssign) = .empty,
};

pub fn parse_witness(gpa: Allocator, text: []const u8, bad_count: u32) BtorError!ParsedWitness {
    assert(text.len <= max_solver_output);
    assert(bad_count <= 64);
    const arena = try gpa.create(std.heap.ArenaAllocator);
    errdefer gpa.destroy(arena);
    arena.* = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const alloc = arena.allocator();
    var out: ParsedWitness = .{ .arena = arena };
    var fbuilders: std.ArrayList(FrameBuilder) = .empty;
    var lines = std.mem.splitScalar(u8, text, '\n');
    var in_sat = false;
    var expecting_prop: enum(u8) { none, sat_prop, unsat_prop } = .none;
    var cur_section: enum(u8) { none, state, input } = .none;
    var cur_frame: u32 = 0;
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == ';' or line[0] == '[') continue;
        if (in_sat) {
            if (std.mem.eql(u8, line, ".")) break;
            if (expecting_prop == .sat_prop) {
                if (parse_bad_token(line)) |bidx| {
                    out.bad_idx = bidx;
                    expecting_prop = .none;
                    continue;
                }
            }
            if (line[0] == '#' or line[0] == '@') {
                expecting_prop = .none;
                cur_section = if (line[0] == '#') .state else .input;
                cur_frame = std.fmt.parseUnsigned(u32, line[1..], 10) catch
                    return error.WitnessInvalid;
                try ensure_frame_count(alloc, &fbuilders, cur_frame + 1);
                continue;
            }
            if (cur_section != .none) {
                if (try parse_assign_line(line)) |asg| {
                    if (cur_section == .state) {
                        try fbuilders.items[cur_frame].states.append(alloc, asg);
                    } else {
                        try fbuilders.items[cur_frame].inputs.append(alloc, asg);
                    }
                }
            }
            continue;
        }
        if (expecting_prop == .unsat_prop) {
            if (parse_bad_token(line)) |bidx| {
                if (bidx < 64) out.unsat_mask |= @as(u64, 1) << @intCast(bidx);
                expecting_prop = .none;
                continue;
            }
            out.whole_unsat = true;
            expecting_prop = .none;
        }
        if (is_verdict_token(line, "sat")) {
            out.verdict = .sat;
            in_sat = true;
            expecting_prop = .sat_prop;
        } else if (is_verdict_token(line, "unsat")) {
            expecting_prop = .unsat_prop;
        }
    }
    if (!in_sat and expecting_prop == .unsat_prop) out.whole_unsat = true;
    try finalize_parsed_witness(alloc, &out, fbuilders.items, bad_count);
    return out;
}

fn finalize_parsed_witness(
    alloc: Allocator,
    out: *ParsedWitness,
    fbuilders: []const FrameBuilder,
    bad_count: u32,
) BtorError!void {
    assert(fbuilders.len <= max_witness_frames);
    assert(bad_count <= 64);
    if (out.verdict == .sat) {
        const frames = try alloc.alloc(WitnessFrame, fbuilders.len);
        for (fbuilders, 0..) |fb, i| {
            frames[i] = .{
                .frame = @intCast(i),
                .states = fb.states.items,
                .inputs = fb.inputs.items,
            };
        }
        out.frames = frames;
        return;
    }
    const need_mask: u64 = if (bad_count == 0)
        0
    else if (bad_count == 64)
        std.math.maxInt(u64)
    else
        (@as(u64, 1) << @intCast(bad_count)) - 1;
    if (out.whole_unsat or (bad_count > 0 and (out.unsat_mask & need_mask) == need_mask)) {
        out.verdict = .unsat;
    }
}

fn ensure_frame_count(
    alloc: Allocator,
    list: *std.ArrayList(FrameBuilder),
    needed: u32,
) BtorError!void {
    assert(needed >= 1);
    if (needed > max_witness_frames) return error.WitnessInvalid;
    while (list.items.len < needed) {
        try list.append(alloc, .{});
    }
    assert(list.items.len >= needed);
}

fn is_verdict_token(line: []const u8, target: []const u8) bool {
    assert(target.len >= 3);
    assert(line.len < max_solver_output);
    if (std.ascii.eqlIgnoreCase(line, target)) return true;
    if (std.mem.startsWith(u8, line, "result:")) {
        const rest = std.mem.trim(u8, line["result:".len..], " \t");
        return std.ascii.eqlIgnoreCase(rest, target);
    }
    if (std.ascii.eqlIgnoreCase(target, "unsat") and line.len > 6 and
        std.ascii.startsWithIgnoreCase(line, "unsat("))
    {
        return true;
    }
    return false;
}

fn parse_bad_token(line: []const u8) ?u32 {
    assert(line.len > 0);
    var it = std.mem.tokenizeAny(u8, line, " \t");
    const tok = it.next() orelse return null;
    if (tok.len < 2 or tok[0] != 'b') return null;
    const idx = std.fmt.parseUnsigned(u32, tok[1..], 10) catch return null;
    assert(idx < std.math.maxInt(u32));
    return idx;
}

fn parse_assign_line(line: []const u8) BtorError!?BitAssign {
    assert(line.len > 0);
    var it = std.mem.tokenizeAny(u8, line, " \t");
    const idx_tok = it.next() orelse return null;
    const bits_tok = it.next() orelse return null;
    const idx = std.fmt.parseUnsigned(u32, idx_tok, 10) catch return null;
    const val = try Bv256.parse_bin(bits_tok);
    assert(bits_tok.len <= max_bv_bits);
    return .{ .idx = idx, .val = val, .width = @intCast(bits_tok.len) };
}

// ==================================================================== Topological DAG simulator

pub const FrameStates = struct {
    values: []Bv256,
};

pub fn simulate_witness(
    gpa: Allocator,
    model: *const ExportedModel,
    witness: *const ParsedWitness,
) BtorError![]FrameStates {
    assert(model.nodes.len > 0);
    assert(witness.verdict == .sat);
    const frame_count = @max(@as(usize, 1), witness.frames.len);
    const out = try gpa.alloc(FrameStates, frame_count);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |fs| gpa.free(fs.values);
        gpa.free(out);
    }
    const vals = try gpa.alloc(Bv256, model.nodes.len + 1);
    defer gpa.free(vals);
    @memset(vals, .{});
    const state_vals = try gpa.alloc(Bv256, model.states.len);
    defer gpa.free(state_vals);
    @memset(state_vals, .{});
    const next_vals = try gpa.alloc(Bv256, model.states.len);
    defer gpa.free(next_vals);
    const nid_to_state = try build_nid_index(gpa, model.nodes.len + 1, model.states);
    defer gpa.free(nid_to_state);
    const nid_to_input = try build_input_nid_index(gpa, model.nodes.len + 1, model.inputs);
    defer gpa.free(nid_to_input);
    const input_vals = try gpa.alloc(Bv256, model.inputs.len);
    defer gpa.free(input_vals);

    for (0..frame_count) |f| {
        @memset(input_vals, .{});
        if (f < witness.frames.len) {
            for (witness.frames[f].inputs) |ia| {
                if (ia.idx < input_vals.len) input_vals[ia.idx] = ia.val;
            }
        }
        if (f == 0) {
            eval_dag_init(model.nodes, vals, nid_to_state, state_vals);
        }
        if (f < witness.frames.len) {
            for (witness.frames[f].states) |sa| {
                if (sa.idx < state_vals.len) {
                    state_vals[sa.idx] = sa.val.mask(model.states[sa.idx].width);
                }
            }
        }
        out[f] = .{ .values = try gpa.dupe(Bv256, state_vals) };
        built += 1;
        @memcpy(next_vals, state_vals);
        eval_dag_step(
            model.nodes,
            vals,
            nid_to_state,
            nid_to_input,
            state_vals,
            input_vals,
            next_vals,
        );
        @memcpy(state_vals, next_vals);
    }
    return out;
}

pub fn free_frame_states(gpa: Allocator, frames: []FrameStates) void {
    assert(frames.len <= max_witness_frames);
    var freed: usize = 0;
    for (frames) |fs| {
        gpa.free(fs.values);
        freed += 1;
    }
    assert(freed == frames.len);
    gpa.free(frames);
}

fn build_nid_index(gpa: Allocator, cap: usize, states: []const StateFieldMeta) BtorError![]u32 {
    assert(cap > 1);
    const idx = try gpa.alloc(u32, cap);
    @memset(idx, invalid);
    for (states) |s| {
        assert(s.nid < cap);
        idx[s.nid] = s.state_idx;
    }
    return idx;
}

fn build_input_nid_index(gpa: Allocator, cap: usize, inputs: []const InputMeta) BtorError![]u32 {
    assert(cap > 1);
    const idx = try gpa.alloc(u32, cap);
    @memset(idx, invalid);
    for (inputs) |inp| {
        assert(inp.nid < cap);
        idx[inp.nid] = inp.input_idx;
    }
    return idx;
}

fn eval_dag_init(
    nodes: []const BtorNode,
    vals: []Bv256,
    nid_to_state: []const u32,
    state_vals: []Bv256,
) void {
    assert(vals.len == nodes.len + 1);
    assert(nid_to_state.len == vals.len);
    for (nodes) |n| {
        switch (n.op) {
            .sort_bitvec, .input, .state, .next, .bad, .constraint => {},
            .init => {
                const sidx = nid_to_state[n.a];
                if (sidx != invalid) state_vals[sidx] = vals[n.b].mask(n.width);
            },
            else => vals[n.nid] = eval_comb_node(nodes, n, vals),
        }
    }
}

fn eval_dag_step(
    nodes: []const BtorNode,
    vals: []Bv256,
    nid_to_state: []const u32,
    nid_to_input: []const u32,
    state_vals: []const Bv256,
    input_vals: []const Bv256,
    next_vals: []Bv256,
) void {
    assert(vals.len == nodes.len + 1);
    assert(next_vals.len == state_vals.len);
    for (nodes) |n| {
        switch (n.op) {
            .sort_bitvec, .init, .bad, .constraint => {},
            .state => {
                const sidx = nid_to_state[n.nid];
                if (sidx != invalid) vals[n.nid] = state_vals[sidx].mask(n.width);
            },
            .input => {
                const iidx = nid_to_input[n.nid];
                if (iidx != invalid) vals[n.nid] = input_vals[iidx].mask(n.width);
            },
            .next => {
                const sidx = nid_to_state[n.a];
                if (sidx != invalid) next_vals[sidx] = vals[n.b].mask(n.width);
            },
            else => vals[n.nid] = eval_comb_node(nodes, n, vals),
        }
    }
}

fn eval_comb_node(nodes: []const BtorNode, n: BtorNode, vals: []const Bv256) Bv256 {
    assert(n.nid >= 1);
    assert(n.nid < vals.len);
    assert(n.width >= 1);
    assert(n.width <= max_bv_bits);
    return switch (n.op) {
        .zero => .{},
        .one => Bv256.from_u64(1),
        .ones => (Bv256{}).bit_not(n.width),
        .constd => Bv256.from_u64(n.val).mask(n.width),
        .const_bin => Bv256.parse_bin(n.bits) catch .{},
        .not_op => vals[n.a].bit_not(n.width),
        .neg => Bv256.from_u64(0 -% vals[n.a].words[0]).mask(n.width),
        .slice => vals[n.a].slice_bits(n.b, n.c),
        .uext => vals[n.a].mask(n.width),
        .sext => eval_sext(vals[n.a], n.width - n.b, n.width),
        .eq => Bv256.from_u64(@intFromBool(Bv256.eql(vals[n.a], vals[n.b]))),
        .neq => Bv256.from_u64(@intFromBool(!Bv256.eql(vals[n.a], vals[n.b]))),
        .and_op => Bv256.bit_and(vals[n.a], vals[n.b]).mask(n.width),
        .or_op => Bv256.bit_or(vals[n.a], vals[n.b]).mask(n.width),
        .xor_op => Bv256.bit_xor(vals[n.a], vals[n.b]).mask(n.width),
        .implies => Bv256.from_u64(@intFromBool(vals[n.a].is_zero() or !vals[n.b].is_zero())),
        .iff => Bv256.from_u64(@intFromBool(vals[n.a].is_zero() == vals[n.b].is_zero())),
        .ite => if (!vals[n.a].is_zero()) vals[n.b] else vals[n.c],
        .sll => vals[n.a].shl(@intCast(@min(vals[n.b].words[0], max_bv_bits)), n.width),
        .srl => vals[n.a].shr(@intCast(@min(vals[n.b].words[0], max_bv_bits)), n.width),
        else => eval_arith_cmp_node(nodes, n, vals),
    };
}

fn eval_sext(v: Bv256, src_w: u32, dst_w: u32) Bv256 {
    assert(src_w >= 1 and src_w <= dst_w);
    assert(dst_w <= max_bv_bits);
    var out = v.mask(src_w);
    if (out.get_bit(src_w - 1)) {
        var i: u32 = src_w;
        while (i < dst_w) : (i += 1) out.set_bit(i);
    }
    return out;
}

fn eval_arith_cmp_node(nodes: []const BtorNode, n: BtorNode, vals: []const Bv256) Bv256 {
    assert(n.a >= 1);
    assert(n.a < vals.len);
    assert(n.b >= 1);
    assert(n.b < vals.len);
    const aw = vals[n.a].words[0];
    const bw = vals[n.b].words[0];
    const op_w = nodes[n.a - 1].width;
    const sa = if (op_w <= 64) vals[n.a].as_signed(op_w) else 0;
    const sb = if (op_w <= 64) vals[n.b].as_signed(op_w) else 0;
    return switch (n.op) {
        .ult => Bv256.from_u64(@intFromBool(bv_ult(vals[n.a], vals[n.b]))),
        .ulte => Bv256.from_u64(@intFromBool(!bv_ult(vals[n.b], vals[n.a]))),
        .ugt => Bv256.from_u64(@intFromBool(bv_ult(vals[n.b], vals[n.a]))),
        .ugte => Bv256.from_u64(@intFromBool(!bv_ult(vals[n.a], vals[n.b]))),
        .slt => Bv256.from_u64(@intFromBool(sa < sb)),
        .slte => Bv256.from_u64(@intFromBool(sa <= sb)),
        .sgt => Bv256.from_u64(@intFromBool(sa > sb)),
        .sgte => Bv256.from_u64(@intFromBool(sa >= sb)),
        .add => Bv256.from_u64(aw +% bw).mask(n.width),
        .sub => Bv256.from_u64(aw -% bw).mask(n.width),
        .mul => Bv256.from_u64(aw *% bw).mask(n.width),
        .sdiv => eval_sdiv(vals[n.a], vals[n.b], n.width),
        .smod => eval_smod(vals[n.a], vals[n.b], n.width),
        else => .{},
    };
}

fn bv_ult(a: Bv256, b: Bv256) bool {
    assert(a.words.len == 4);
    assert(b.words.len == 4);
    var i: usize = 4;
    while (i > 0) {
        i -= 1;
        if (a.words[i] != b.words[i]) return a.words[i] < b.words[i];
    }
    return false;
}

fn eval_sdiv(a: Bv256, b: Bv256, w: u32) Bv256 {
    assert(w >= 1);
    assert(w <= 64);
    const sa = a.as_signed(w);
    const sb = b.as_signed(w);
    if (sb == 0) return (Bv256{}).bit_not(w);
    if (sa == std.math.minInt(i64) and sb == -1) return a.mask(w);
    return Bv256.from_u64(@bitCast(@divTrunc(sa, sb))).mask(w);
}

fn eval_smod(a: Bv256, b: Bv256, w: u32) Bv256 {
    assert(w >= 1);
    assert(w <= 64);
    const sa = a.as_signed(w);
    const sb = b.as_signed(w);
    if (sb == 0) return a.mask(w);
    if (sb > 0) return Bv256.from_u64(@bitCast(@mod(sa, sb))).mask(w);
    const r = @rem(sa, sb);
    const adj = if (r > 0) r + sb else r;
    return Bv256.from_u64(@bitCast(adj)).mask(w);
}

// ==================================================================== Decode & replay verify

pub fn decode_and_verify_witness(
    gpa: Allocator,
    env: *ModelEnv,
    model: *const ExportedModel,
    witness: *const ParsedWitness,
    diff_trace: bool,
) BtorError!types.CheckResult {
    assert(env.frozen);
    assert(witness.verdict == .sat);
    const frames = try simulate_witness(gpa, model, witness);
    defer free_frame_states(gpa, frames);
    const start_f: usize = if (model.use_init_done) 1 else 0;
    if (start_f >= frames.len) return error.WitnessInvalid;

    const n = env.var_count();
    var raw_rows: std.ArrayList(ValueId) = .empty;
    defer raw_rows.deinit(gpa);
    for (start_f..frames.len) |f| {
        const row_start = raw_rows.items.len;
        try raw_rows.resize(gpa, row_start + n);
        try decode_frame_row(env, model, frames[f].values, raw_rows.items[row_start..]);
    }
    return replay_and_format_trace(gpa, env, model, raw_rows.items, witness.bad_idx, diff_trace);
}

fn decode_frame_row(
    env: *ModelEnv,
    model: *const ExportedModel,
    state_vals: []const Bv256,
    out_row: []ValueId,
) BtorError!void {
    assert(out_row.len == model.vars.len);
    assert(state_vals.len == model.states.len);
    for (model.vars, 0..) |vm, vi| {
        const decoded = try decode_var_val(env, vm, state_vals);
        out_row[vi] = env.pool.promote(decoded) catch return error.EvalFailed;
    }
}

fn decode_var_val(
    env: *ModelEnv,
    vm: VarMeta,
    state_vals: []const Bv256,
) BtorError!ValueId {
    assert(vm.first_state < state_vals.len);
    assert(env.pool.consistent());
    return switch (vm.kind) {
        .scalar => decode_scalar_val(env, vm.scalar, state_vals[vm.first_state]),
        .function => blk: {
            const vals = try env.gpa.alloc(ValueId, vm.fcn_keys.len);
            defer env.gpa.free(vals);
            for (0..vm.fcn_keys.len) |i| {
                vals[i] = try decode_scalar_val(env, vm.scalar, state_vals[vm.first_state + i]);
            }
            break :blk env.pool.mk_fcn_pairs(vm.fcn_keys, vals) catch return error.EvalFailed;
        },
        .record => blk: {
            const names = try env.gpa.alloc(StrId, vm.rec_fields.len);
            defer env.gpa.free(names);
            const vals = try env.gpa.alloc(ValueId, vm.rec_fields.len);
            defer env.gpa.free(vals);
            for (vm.rec_fields, 0..) |rf, i| {
                names[i] = rf.name;
                vals[i] = try decode_scalar_val(env, rf.dom, state_vals[rf.state_idx]);
            }
            break :blk env.pool.mk_record(names, vals) catch return error.EvalFailed;
        },
        .sequence => blk: {
            const len: usize = @intCast(@min(state_vals[vm.first_state].words[0], vm.seq_cap));
            const items = try env.gpa.alloc(ValueId, len);
            defer env.gpa.free(items);
            for (0..len) |i| {
                const raw_el = state_vals[vm.first_state + 1 + i];
                items[i] = try decode_scalar_val(env, vm.scalar, raw_el);
            }
            break :blk env.pool.mk_tuple(items) catch return error.EvalFailed;
        },
    };
}

fn decode_scalar_val(env: *ModelEnv, dom: ScalarDomain, raw: Bv256) BtorError!ValueId {
    assert(dom.width >= 1);
    assert(env.pool.consistent());
    return switch (dom.kind) {
        .boolean => env.pool.mk_bool(!raw.is_zero()),
        .integer => blk: {
            const code = raw.words[0];
            if (code > dom.max_code) return error.WitnessInvalid;
            const iv: i64 = @as(i64, dom.lo) + @as(i64, @intCast(code));
            break :blk env.pool.mk_int(iv) catch return error.EvalFailed;
        },
        .enumeration => blk: {
            const idx = raw.words[0];
            if (idx >= dom.vals.len) return error.WitnessInvalid;
            break :blk dom.vals[@intCast(idx)];
        },
        .subset => blk: {
            var elems: std.ArrayList(ValueId) = .empty;
            defer elems.deinit(env.gpa);
            for (dom.vals, 0..) |v, i| {
                if (raw.get_bit(@intCast(i))) try elems.append(env.gpa, v);
            }
            break :blk env.pool.mk_set(elems.items) catch return error.EvalFailed;
        },
    };
}

fn replay_and_format_trace(
    gpa: Allocator,
    env: *ModelEnv,
    model: *const ExportedModel,
    raw_rows: []const ValueId,
    bad_idx: u32,
    diff_trace: bool,
) BtorError!types.CheckResult {
    const n = env.var_count();
    assert(raw_rows.len >= n);
    assert(raw_rows.len % n == 0);
    const total = raw_rows.len / n;
    var trace_rows: std.ArrayList(ValueId) = .empty;
    defer trace_rows.deinit(gpa);
    var trace_acts: std.ArrayList(i32) = .empty;
    defer trace_acts.deinit(gpa);

    const s0 = raw_rows[0..n];
    if (!verify_init_row(gpa, env, s0)) return error.TraceReplayFailed;
    try trace_rows.appendSlice(gpa, s0);
    try trace_acts.append(gpa, -1);

    var prev = s0;
    for (1..total) |k| {
        const cur = raw_rows[k * n .. (k + 1) * n];
        if (rows_equal(env, prev, cur)) continue;
        const act_id = (try find_step_action(gpa, env, prev, cur)) orelse
            return error.TraceReplayFailed;
        try trace_rows.appendSlice(gpa, cur);
        try trace_acts.append(gpa, act_id);
        prev = cur;
        if (try check_row_violation(
            gpa,
            env,
            cur,
            trace_rows.items,
            trace_acts.items,
            diff_trace,
        )) |res| {
            return res;
        }
    }
    if (try check_row_violation(
        gpa,
        env,
        prev,
        trace_rows.items,
        trace_acts.items,
        diff_trace,
    )) |res| {
        return res;
    }
    if (bad_idx < model.bads.len and model.bads[bad_idx].kind == .deadlock) {
        if (try is_deadlock_row(gpa, env, prev)) {
            return build_violation_result(
                gpa,
                env,
                .deadlock,
                null,
                "Deadlock reached.",
                trace_rows.items,
                trace_acts.items,
                diff_trace,
            );
        }
    }
    return error.TraceReplayFailed;
}

fn verify_init_row(gpa: Allocator, env: *ModelEnv, row: []const ValueId) bool {
    assert(row.len == env.var_count());
    assert(env.frozen);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    env.eval_init(&rows) catch {
        env.reset_scratch();
        return false;
    };
    defer env.reset_scratch();
    const n = row.len;
    const total = rows.items.len / n;
    for (0..total) |k| {
        if (rows_equal(env, rows.items[k * n .. (k + 1) * n], row)) return true;
    }
    return false;
}

fn find_step_action(
    gpa: Allocator,
    env: *ModelEnv,
    prev: []const ValueId,
    cur: []const ValueId,
) BtorError!?i32 {
    assert(prev.len == env.var_count() and cur.len == prev.len);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    env.eval_next(prev, &rows, &acts) catch {
        env.reset_scratch();
        return null;
    };
    defer env.reset_scratch();
    const n = prev.len;
    for (acts.items, 0..) |ai, k| {
        const cand = rows.items[k * n .. (k + 1) * n];
        if (rows_equal(env, cand, cur)) return @intCast(ai);
    }
    return null;
}

fn is_deadlock_row(gpa: Allocator, env: *ModelEnv, row: []const ValueId) BtorError!bool {
    assert(row.len == env.var_count());
    assert(env.frozen);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    env.eval_next(row, &rows, &acts) catch {
        env.reset_scratch();
        return false;
    };
    defer env.reset_scratch();
    return acts.items.len == 0;
}

fn check_row_violation(
    gpa: Allocator,
    env: *ModelEnv,
    row: []const ValueId,
    trace_rows: []const ValueId,
    trace_acts: []const i32,
    diff_trace: bool,
) BtorError!?types.CheckResult {
    assert(row.len == env.var_count());
    assert(trace_acts.len >= 1);
    for (env.invariants.items) |inv| {
        const ok = env.eval_pred(inv, row, null) catch {
            env.reset_scratch();
            return error.EvalFailed;
        };
        env.reset_scratch();
        if (!ok) {
            const pname = env.name_text(inv.name);
            const msg = try std.fmt.allocPrint(gpa, "Invariant {s} is violated.", .{pname});
            defer gpa.free(msg);
            return try build_violation_result(
                gpa,
                env,
                .invariant,
                pname,
                msg,
                trace_rows,
                trace_acts,
                diff_trace,
            );
        }
    }
    return null;
}

fn build_violation_result(
    gpa: Allocator,
    env: *ModelEnv,
    status: types.CheckStatus,
    vname: ?[]const u8,
    msg: []const u8,
    trace_rows: []const ValueId,
    trace_acts: []const i32,
    diff_trace: bool,
) BtorError!types.CheckResult {
    const n = env.var_count();
    assert(trace_acts.len >= 1);
    assert(trace_rows.len == trace_acts.len * n);
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    for (0..trace_acts.len) |k| {
        const r = trace_rows[k * n .. (k + 1) * n];
        const nxt: ?[]const ValueId = if (k + 1 < trace_acts.len)
            trace_rows[(k + 1) * n .. (k + 2) * n]
        else
            null;
        const prev: ?[]const ValueId = if (diff_trace and k > 0)
            trace_rows[(k - 1) * n .. k * n]
        else
            null;
        try simulate.write_state_diff(gpa, env, &buf, k + 1, trace_acts[k], r, nxt, prev);
    }
    const trace_text = try buf.toOwnedSlice(gpa);
    errdefer gpa.free(trace_text);
    const owned_msg = try gpa.dupe(u8, msg);
    errdefer gpa.free(owned_msg);
    const owned_name = if (vname) |vn| try gpa.dupe(u8, vn) else null;
    return .{
        .status = status,
        .violated_name = owned_name,
        .message = owned_msg,
        .trace_text = trace_text,
        .depth = @intCast(trace_acts.len),
        .symbolic_active = true,
        .symbolic_proved = false,
        .symbolic_k = @intCast(trace_acts.len - 1),
    };
}

fn rows_equal(env: *ModelEnv, a: []const ValueId, b: []const ValueId) bool {
    assert(a.len == b.len);
    assert(env.pool.consistent());
    for (a, b) |va, vb| {
        if (va == vb) continue;
        const eq = env.pool.value_eq(va, vb) catch return false;
        if (!eq) return false;
    }
    return true;
}

// ==================================================================== External IC3/PDR runner

pub const SolverKind = enum(u8) { ric3, pono, btormc, avr, bitwuzla, generic };

pub const DetectedSolver = struct {
    path: []u8,
    kind: SolverKind,

    pub fn deinit(self: *DetectedSolver, gpa: Allocator) void {
        assert(self.path.len > 0);
        assert(@intFromEnum(self.kind) <= @intFromEnum(SolverKind.generic));
        gpa.free(self.path);
        self.* = undefined;
    }
};

pub fn classify_solver(path: []const u8) SolverKind {
    assert(path.len > 0);
    const base = std.fs.path.basename(path);
    assert(base.len > 0);
    if (std.ascii.eqlIgnoreCase(base, "ric3")) return .ric3;
    if (std.ascii.eqlIgnoreCase(base, "pono")) return .pono;
    if (std.ascii.eqlIgnoreCase(base, "btormc")) return .btormc;
    if (std.ascii.eqlIgnoreCase(base, "avr")) return .avr;
    if (std.ascii.eqlIgnoreCase(base, "bitwuzla")) return .bitwuzla;
    return .generic;
}

pub fn detect_solver(
    gpa: Allocator,
    io: std.Io,
    explicit_path: ?[]const u8,
    path_env: ?[]const u8,
) BtorError!?DetectedSolver {
    if (comptime builtin.os.tag == .freestanding) return null;
    if (explicit_path) |p| {
        assert(p.len > 0);
        return .{ .path = try gpa.dupe(u8, p), .kind = classify_solver(p) };
    }
    const candidates = [_][]const u8{ "rIC3", "ric3", "pono", "bitwuzla", "avr", "btormc" };
    const dirs = path_env orelse "/usr/local/bin:/usr/bin:/bin";
    const sep: u8 = if (comptime builtin.os.tag == .windows) ';' else ':';
    for (candidates) |name| {
        var it = std.mem.splitScalar(u8, dirs, sep);
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const full = try std.fs.path.join(gpa, &.{ dir, name });
            const ok = if (std.Io.Dir.cwd().access(io, full, .{})) true else |_| false;
            if (ok) return .{ .path = full, .kind = classify_solver(name) };
            gpa.free(full);
        }
    }
    return null;
}

pub fn run_ic3(
    gpa: Allocator,
    io: std.Io,
    env: *ModelEnv,
    opts: Ic3Options,
) BtorError!types.CheckResult {
    assert(env.frozen);
    assert(opts.max_depth >= 1);
    if (comptime builtin.os.tag == .freestanding) {
        return .{
            .status = .runtime_error,
            .message = try gpa.dupe(u8, "External IC3/BTOR2 solvers are unavailable on wasm32."),
        };
    }
    if (try ic3_assumption_failure(gpa, env)) |res| return res;
    const solver_opt = try detect_solver(gpa, io, opts.solver_path, opts.path_env);
    var solver = solver_opt orelse return .{
        .status = .runtime_error,
        .message = try gpa.dupe(
            u8,
            "No BTOR2/IC3 solver found on PATH (tried rIC3, pono, bitwuzla, avr, btormc). " ++
                "Pass --ic3-solver PATH.",
        ),
    };
    defer solver.deinit(gpa);
    const res = try run_ic3_with_solver(gpa, io, env, &solver, opts);
    return guard_ic3_proof(gpa, env, res);
}

fn run_ic3_with_solver(
    gpa: Allocator,
    io: std.Io,
    env: *ModelEnv,
    solver: *const DetectedSolver,
    opts: Ic3Options,
) BtorError!types.CheckResult {
    assert(env.frozen);
    assert(solver.path.len > 0);
    var exp_opts = opts.export_opts;
    exp_opts.check_deadlock = opts.check_deadlock and env.check_deadlock;
    var exported = export_model(gpa, env, exp_opts) catch |err| {
        return .{
            .status = .runtime_error,
            .message = try std.fmt.allocPrint(gpa, "BTOR2 export failed: {s}", .{@errorName(err)}),
        };
    };
    defer exported.deinit(gpa);

    if (exported.bads.len == 0) {
        if (exp_opts.check_deadlock and !exported.deadlock_encoded) {
            return ic3_incomplete(gpa, deadlock_unencoded_reason);
        }
        return .{ .status = .ok, .symbolic_active = true, .symbolic_proved = true };
    }
    return invoke_ic3_solver(gpa, io, env, &exported, solver, opts);
}

const deadlock_unencoded_reason =
    "deadlock checking is not encodable in BTOR2 (actions use nondeterministic inputs)";

/// The first configured obligation the BTOR2 encoding never checks, or null. BTOR2 bads cover
/// INVARIANTs and (when encodable) deadlock only; CONSTRAINT/ACTION_CONSTRAINT are encoded
/// as exploration gates and ASSUMEs are evaluated up front by `run_ic3`.
pub fn unencoded_obligation(env: *const ModelEnv) ?[]const u8 {
    assert(env.frozen);
    assert(env.possible.items.len == env.possible_is_action.items.len);
    if (env.live_props.items.len > 0) {
        return "temporal PROPERTY obligations are not encoded in BTOR2";
    }
    if (env.implied_actions.items.len > 0) {
        return "action PROPERTY obligations ([][A]_v) are not encoded in BTOR2";
    }
    if (env.implied_inits.items.len > 0) {
        return "initial-state PROPERTY obligations are not encoded in BTOR2";
    }
    if (env.postconditions.items.len > 0) return "POSTCONDITIONs are not encoded in BTOR2";
    if (env.possible.items.len > 0) return "POSSIBLE obligations are not encoded in BTOR2";
    return null;
}

/// Why `--symbolic=ic3` cannot discharge every configured obligation of `env`, or null. The
/// CLI then hands the spec to the explicit engine instead of claiming a proof it cannot back.
pub fn ic3_fallback_reason(
    gpa: Allocator,
    env: *ModelEnv,
    check_deadlock: bool,
) BtorError!?[]const u8 {
    assert(env.frozen);
    assert(env.var_count() < invalid);
    if (unencoded_obligation(env)) |why| return why;
    if (!check_deadlock or !env.check_deadlock) return null;
    var exported = export_model(gpa, env, .{ .check_deadlock = true }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        // `run_ic3` reports the export failure itself.
        else => return null,
    };
    defer exported.deinit(gpa);
    if (!exported.deadlock_encoded) return deadlock_unencoded_reason;
    return null;
}

/// File-based `ic3_fallback_reason` for the CLI. A spec that fails to load yields null so that
/// `run_ic3_file` reports the load error itself.
pub fn ic3_fallback_reason_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path: ?[]const u8,
    library_dirs: []const []const u8,
    check_deadlock: bool,
) !?[]const u8 {
    assert(spec_path.len > 0);
    assert(library_dirs.len < invalid);
    if (comptime builtin.os.tag == .freestanding) return null;
    const spec = try LoadedSpec.create(gpa);
    defer spec.destroy(gpa);
    if (try spec.load_file(gpa, io, spec_path, cfg_path, library_dirs)) |err_msg| {
        gpa.free(err_msg);
        return null;
    }
    return ic3_fallback_reason(gpa, &spec.env, check_deadlock);
}

/// Never report `symbolic_proved` (exit 0) while an obligation went unchecked: a passing
/// verdict is demoted to an explicit incomplete result. Real violations pass through.
fn guard_ic3_proof(
    gpa: Allocator,
    env: *const ModelEnv,
    res: types.CheckResult,
) BtorError!types.CheckResult {
    assert(env.frozen);
    assert(!res.symbolic_proved or res.status == .ok);
    if (res.status != .ok) return res;
    const why = unencoded_obligation(env) orelse return res;
    var dropped = res;
    dropped.deinit(gpa);
    return ic3_incomplete(gpa, why);
}

fn ic3_incomplete(gpa: Allocator, why: []const u8) BtorError!types.CheckResult {
    assert(why.len > 0);
    const msg = try std.fmt.allocPrint(
        gpa,
        "IC3 (--symbolic=ic3) is incomplete for this spec: {s}. No proof is claimed; " ++
            "run without --symbolic=ic3 to check every obligation.",
        .{why},
    );
    assert(msg.len > why.len);
    return .{ .status = .runtime_error, .message = msg, .symbolic_active = true };
}

/// TLC evaluates every ASSUME before exploring; a false one exits 10 (assumption).
fn ic3_assumption_failure(gpa: Allocator, env: *ModelEnv) BtorError!?types.CheckResult {
    assert(env.frozen);
    assert(env.frames.items.len == 0);
    const got = env.check_assumptions() catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(gpa, "Evaluating the assumptions failed.\n{s}", .{
            env.error_text(),
        });
        return .{ .status = .assumption, .message = msg };
    };
    const fa = got orelse return null;
    var at: std.ArrayList(u8) = .empty;
    defer at.deinit(gpa);
    env.loc_text(fa.node, &at) catch return error.OutOfMemory;
    if (!fa.errored) {
        const msg = try std.fmt.allocPrint(gpa, "Assumption {s} is false.", .{at.items});
        return .{ .status = .assumption, .message = msg };
    }
    const status: types.CheckStatus = if (env.ctx.assert_failed) .assertion else .assumption;
    const msg = try std.fmt.allocPrint(gpa, "Evaluating assumption {s} failed.\n{s}", .{
        at.items,
        env.error_text(),
    });
    return .{ .status = status, .message = msg };
}

fn invoke_ic3_solver(
    gpa: Allocator,
    io: std.Io,
    env: *ModelEnv,
    exported: *const ExportedModel,
    solver: *const DetectedSolver,
    opts: Ic3Options,
) BtorError!types.CheckResult {
    if (comptime builtin.os.tag == .freestanding) return error.SolverNotFound;
    assert(solver.path.len > 0);
    assert(exported.btor2_text.len > 0);
    const ts = std.Io.Timestamp.now(io, .awake).nanoseconds;
    const tag_u64: u64 = @truncate(@as(u96, @bitCast(ts)));
    const tmp_path = try std.fmt.allocPrint(gpa, "/tmp/ttla_btor2_{x}.btor2", .{tag_u64});
    defer gpa.free(tmp_path);
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp_path, .data = exported.btor2_text }) catch
        return error.SolverFailed;
    defer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};

    if (solver.kind == .ric3) {
        return invoke_ric3_all_props(gpa, env, exported, solver, tmp_path, opts);
    }
    var kbuf: [32]u8 = undefined;
    const kstr = std.fmt.bufPrint(&kbuf, "{d}", .{opts.max_depth}) catch "32";
    var argv_buf: [10][]const u8 = undefined;
    const argv = build_solver_argv(&argv_buf, solver, tmp_path, kstr, null);
    return run_and_interpret_argv(
        gpa,
        env,
        exported,
        solver.path,
        argv,
        @intCast(exported.bads.len),
        opts,
    );
}

fn invoke_ric3_all_props(
    gpa: Allocator,
    env: *ModelEnv,
    exported: *const ExportedModel,
    solver: *const DetectedSolver,
    btor_path: []const u8,
    opts: Ic3Options,
) BtorError!types.CheckResult {
    assert(solver.kind == .ric3);
    assert(exported.bads.len > 0);
    var pbuf: [16]u8 = undefined;
    var argv_buf: [10][]const u8 = undefined;
    for (0..exported.bads.len) |prop_idx| {
        const pstr = std.fmt.bufPrint(&pbuf, "{d}", .{prop_idx}) catch "0";
        const argv = build_solver_argv(&argv_buf, solver, btor_path, "0", pstr);
        var res = try run_and_interpret_argv(gpa, env, exported, solver.path, argv, 1, opts);
        if (res.status != .ok or !res.symbolic_proved) return res;
        if (prop_idx + 1 < exported.bads.len) res.deinit(gpa) else return res;
    }
    unreachable;
}

fn run_and_interpret_argv(
    gpa: Allocator,
    env: *ModelEnv,
    exported: *const ExportedModel,
    solver_path: []const u8,
    argv: []const []const u8,
    expect_bads: u32,
    opts: Ic3Options,
) BtorError!types.CheckResult {
    if (comptime builtin.os.tag == .freestanding) return error.SolverNotFound;
    assert(argv.len >= 2);
    assert(expect_bads >= 1);
    var proc_io = std.Io.Threaded.init(gpa, .{ .async_limit = .nothing });
    defer proc_io.deinit();
    const run = std.process.run(gpa, proc_io.io(), .{
        .argv = argv,
        .stdout_limit = .limited(max_solver_output),
        .stderr_limit = .limited(1024 * 1024),
        .timeout = .{ .duration = .{ .raw = .fromSeconds(solver_timeout_s), .clock = .awake } },
    }) catch return .{
        .status = .runtime_error,
        .message = try std.fmt.allocPrint(
            gpa,
            "Failed to invoke IC3 solver '{s}'.",
            .{solver_path},
        ),
    };
    defer gpa.free(run.stdout);
    defer gpa.free(run.stderr);

    var parsed = parse_witness(gpa, run.stdout, expect_bads) catch {
        return .{
            .status = .runtime_error,
            .message = try std.fmt.allocPrint(
                gpa,
                "Failed to parse BTOR2 output from '{s}'.",
                .{solver_path},
            ),
        };
    };
    defer parsed.deinit(gpa);
    return interpret_solver_verdict(gpa, env, exported, &parsed, solver_path, opts);
}

fn build_solver_argv(
    buf: *[10][]const u8,
    solver: *const DetectedSolver,
    btor_path: []const u8,
    kstr: []const u8,
    prop_str: ?[]const u8,
) []const []const u8 {
    assert(solver.path.len > 0);
    assert(btor_path.len > 0);
    switch (solver.kind) {
        .btormc => {
            buf[0] = solver.path;
            buf[1] = "--kind";
            buf[2] = "--simple-path";
            buf[3] = "--trace-gen-full";
            buf[4] = "-kmax";
            buf[5] = kstr;
            buf[6] = btor_path;
            return buf[0..7];
        },
        .pono => {
            buf[0] = solver.path;
            buf[1] = "-e";
            buf[2] = "ic3bits";
            buf[3] = "--witness";
            buf[4] = btor_path;
            return buf[0..5];
        },
        .ric3 => {
            buf[0] = solver.path;
            buf[1] = "check";
            buf[2] = "--cex";
            buf[3] = "--ui";
            buf[4] = "false";
            buf[5] = btor_path;
            buf[6] = "ic3";
            if (prop_str) |ps| {
                buf[7] = "--prop";
                buf[8] = ps;
                return buf[0..9];
            }
            return buf[0..7];
        },
        .avr, .bitwuzla, .generic => {
            buf[0] = solver.path;
            buf[1] = btor_path;
            return buf[0..2];
        },
    }
}

fn interpret_solver_verdict(
    gpa: Allocator,
    env: *ModelEnv,
    exported: *const ExportedModel,
    parsed: *const ParsedWitness,
    solver_path: []const u8,
    opts: Ic3Options,
) BtorError!types.CheckResult {
    assert(solver_path.len > 0);
    assert(exported.bads.len > 0);
    switch (parsed.verdict) {
        .sat => {
            return decode_and_verify_witness(
                gpa,
                env,
                exported,
                parsed,
                opts.diff_trace,
            ) catch |err| .{
                .status = .runtime_error,
                .message = try std.fmt.allocPrint(
                    gpa,
                    "BTOR2 witness from '{s}' failed replay verification: {s}",
                    .{ solver_path, @errorName(err) },
                ),
            };
        },
        .unsat => {
            if (!exported.exact_domains) {
                return .{
                    .status = .runtime_error,
                    .message = try gpa.dupe(
                        u8,
                        "BTOR2 solver reported UNSAT on heuristic bounds; add TypeOK for " ++
                            "sound unbounded proof.",
                    ),
                };
            }
            if (opts.check_deadlock and env.check_deadlock and !exported.deadlock_encoded) {
                return .{
                    .status = .runtime_error,
                    .message = try gpa.dupe(
                        u8,
                        "BTOR2 safety invariants proved UNSAT, but deadlock checking requires " ++
                            "-deadlock when actions use nondeterministic inputs.",
                    ),
                };
            }
            return .{
                .status = .ok,
                .symbolic_active = true,
                .symbolic_proved = true,
                .symbolic_k = opts.max_depth,
            };
        },
        .unknown => return .{
            .status = .runtime_error,
            .message = try std.fmt.allocPrint(
                gpa,
                "BTOR2 solver '{s}' returned unknown (bound {d} exhausted without proof).",
                .{ solver_path, opts.max_depth },
            ),
        },
    }
}

// ==================================================================== File entry points

const LoadedSpec = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: ModelEnv,
    env_ready: bool = false,

    fn create(gpa: Allocator) BtorError!*LoadedSpec {
        const s = try gpa.create(LoadedSpec);
        errdefer gpa.destroy(s);
        try s.strings.init_in_place(gpa);
        ast.AstStore.init_in_place(&s.store);
        ast.CfgSpec.init_in_place(&s.cfg);
        s.env_ready = false;
        assert(!s.env_ready);
        return s;
    }

    fn destroy(self: *LoadedSpec, gpa: Allocator) void {
        assert(@intFromPtr(self) != 0);
        assert(self.strings.count() < invalid);
        if (self.env_ready) self.env.deinit();
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
        gpa.destroy(self);
    }

    fn load_file(
        self: *LoadedSpec,
        gpa: Allocator,
        io: std.Io,
        spec_path: []const u8,
        cfg_path: ?[]const u8,
        library_dirs: []const []const u8,
    ) !?[]u8 {
        assert(spec_path.len > 0);
        assert(!self.env_ready);
        var loaded: module_loader.Loaded = undefined;
        var diag: module_loader.LoadDiagnostic = .{};
        defer diag.deinit(gpa);
        module_loader.load_diag_opts(
            gpa,
            io,
            &self.strings,
            &self.store,
            spec_path,
            &loaded,
            &diag,
            .{ .library_dirs = library_dirs },
        ) catch |err| {
            return try std.fmt.allocPrint(gpa, "Failed to load {s}: {s}", .{
                spec_path, @errorName(err),
            });
        };
        defer loaded.deinit(gpa);
        const derived = if (std.mem.endsWith(u8, spec_path, ".tla"))
            try std.mem.concat(gpa, u8, &.{ spec_path[0 .. spec_path.len - 4], ".cfg" })
        else
            try std.mem.concat(gpa, u8, &.{ spec_path, ".cfg" });
        defer gpa.free(derived);
        const cp = cfg_path orelse derived;
        const lim: std.Io.Limit = .limited(1 << 20);
        const cfg_text = std.Io.Dir.cwd().readFileAlloc(io, cp, gpa, lim) catch |err| {
            return try std.fmt.allocPrint(gpa, "Failed to read config {s}: {s}", .{
                cp, @errorName(err),
            });
        };
        defer gpa.free(cfg_text);
        cfg_parser.parse(gpa, &self.strings, cfg_text, &self.cfg) catch |err| {
            return try std.fmt.allocPrint(gpa, "Failed to parse config {s}: {s}", .{
                cp, @errorName(err),
            });
        };
        var err_buf: std.ArrayList(u8) = .empty;
        defer err_buf.deinit(gpa);
        ModelEnv.init_in_place_io(
            &self.env,
            gpa,
            &self.strings,
            &self.store,
            loaded.root,
            &self.cfg,
            &err_buf,
            io,
        ) catch |err| {
            const detail = if (err_buf.items.len > 0) err_buf.items else @errorName(err);
            return try std.fmt.allocPrint(gpa, "Model setup failed: {s}", .{detail});
        };
        self.env_ready = true;
        return null;
    }
};

pub fn export_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path: ?[]const u8,
    library_dirs: []const []const u8,
    out_path: []const u8,
    opts: ExportOptions,
) !ExportSummary {
    assert(spec_path.len > 0);
    assert(out_path.len > 0);
    if (comptime builtin.os.tag == .freestanding) {
        return .{ .ok = false, .message = try gpa.dupe(u8, "File export unavailable on wasm32.") };
    }
    const spec = try LoadedSpec.create(gpa);
    defer spec.destroy(gpa);
    if (try spec.load_file(gpa, io, spec_path, cfg_path, library_dirs)) |err_msg| {
        return .{ .ok = false, .message = err_msg };
    }
    var exported = export_model(gpa, &spec.env, opts) catch |err| {
        return .{
            .ok = false,
            .message = try std.fmt.allocPrint(gpa, "BTOR2 export failed: {s}", .{@errorName(err)}),
        };
    };
    defer exported.deinit(gpa);
    const wf: std.Io.Dir.WriteFileOptions = .{ .sub_path = out_path, .data = exported.btor2_text };
    std.Io.Dir.cwd().writeFile(io, wf) catch |err| {
        return .{
            .ok = false,
            .message = try std.fmt.allocPrint(gpa, "Failed to write {s}: {s}", .{
                out_path, @errorName(err),
            }),
        };
    };
    return .{
        .ok = true,
        .state_count = @intCast(exported.states.len),
        .input_count = @intCast(exported.inputs.len),
        .action_count = exported.action_count,
        .bad_count = @intCast(exported.bads.len),
        .constraint_count = exported.constraint_count,
        .node_count = @intCast(exported.nodes.len),
        .use_init_done = exported.use_init_done,
    };
}

pub fn run_ic3_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path: ?[]const u8,
    library_dirs: []const []const u8,
    opts: Ic3Options,
) !types.CheckResult {
    assert(spec_path.len > 0);
    assert(opts.max_depth >= 1);
    if (comptime builtin.os.tag == .freestanding) {
        return .{
            .status = .runtime_error,
            .message = try gpa.dupe(u8, "External IC3 solver unavailable on wasm32."),
        };
    }
    const spec = try LoadedSpec.create(gpa);
    defer spec.destroy(gpa);
    if (try spec.load_file(gpa, io, spec_path, cfg_path, library_dirs)) |err_msg| {
        return .{ .status = .runtime_error, .message = err_msg };
    }
    return run_ic3(gpa, io, &spec.env, opts);
}

// ==================================================================== Unit tests

test "BTOR2 export: DieHard lowers cleanly and simulates counterexample witness" {
    const gpa = std.testing.allocator;
    const tla =
        \\---- MODULE DieHard ----
        \\EXTENDS Integers
        \\VARIABLES small, big
        \\TypeOK == small \in 0..3 /\ big \in 0..5
        \\Init == small = 0 /\ big = 0
        \\FillSmall == small' = 3 /\ UNCHANGED big
        \\FillBig == big' = 5 /\ UNCHANGED small
        \\EmptySmall == small' = 0 /\ UNCHANGED big
        \\EmptyBig == big' = 0 /\ UNCHANGED small
        \\SmallToBig ==
        \\  IF big + small <= 5 THEN big' = big + small /\ small' = 0
        \\  ELSE big' = 5 /\ small' = small - (5 - big)
        \\BigToSmall ==
        \\  IF big + small <= 3 THEN small' = big + small /\ big' = 0
        \\  ELSE small' = 3 /\ big' = big - (3 - small)
        \\Next == FillSmall \/ FillBig \/ EmptySmall \/ EmptyBig \/ SmallToBig \/ BigToSmall
        \\NotFour == big # 4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NotFour\nCHECK_DEADLOCK FALSE\n";
    var tm = try simulate.TestModel.create(gpa, tla, cfg);
    defer tm.destroy(gpa);
    var exp = try export_model(gpa, &tm.env, .{});
    defer exp.deinit(gpa);
    try std.testing.expect(!exp.use_init_done);
    try std.testing.expect(exp.exact_domains);
    try std.testing.expectEqual(@as(usize, 2), exp.states.len);
    try std.testing.expectEqual(@as(usize, 2), exp.bads.len);
    try std.testing.expect(std.mem.indexOf(u8, exp.btor2_text, "sort bitvec 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, exp.btor2_text, "inv_NotFour") != null);
}

test "BTOR2 export: multi-state Init emits __init_done latch and witness decodes cleanly" {
    const gpa = std.testing.allocator;
    const tla =
        \\---- MODULE MultiCounter ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\TypeOK == x \in 0..4 /\ y \in 0..4
        \\Init == x \in 0..2 /\ y = x
        \\Next == x < 4 /\ x' = x + 1 /\ y' = y + 1
        \\Inv == x < 4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var tm = try simulate.TestModel.create(gpa, tla, cfg);
    defer tm.destroy(gpa);
    var exp = try export_model(gpa, &tm.env, .{});
    defer exp.deinit(gpa);
    try std.testing.expect(exp.use_init_done);
    try std.testing.expect(std.mem.indexOf(u8, exp.btor2_text, "__init_done") != null);
    // Construct a minimal BTOR2 witness using #0..#3 state assignments and verify replay.
    const wit_text =
        \\sat
        \\b0
        \\#0
        \\0 0 __init_done#0
        \\1 000 x#0
        \\2 000 y#0
        \\@0
        \\0 010 __init_x@0
        \\1 010 __init_y@0
        \\#1
        \\0 1 __init_done#1
        \\1 010 x#1
        \\2 010 y#1
        \\@1
        \\#2
        \\0 1 __init_done#2
        \\1 011 x#2
        \\2 011 y#2
        \\@2
        \\#3
        \\0 1 __init_done#3
        \\1 100 x#3
        \\2 100 y#3
        \\@3
        \\.
    ;
    var parsed = try parse_witness(gpa, wit_text, 1);
    defer parsed.deinit(gpa);
    try std.testing.expectEqual(WitnessVerdict.sat, parsed.verdict);
    var res = try decode_and_verify_witness(gpa, &tm.env, &exp, &parsed, false);
    defer res.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.invariant, res.status);
    try std.testing.expectEqual(@as(u32, 3), res.depth);
    try std.testing.expect(res.trace_text != null);
}

test "BTOR2 export: records, fixed-domain functions, bitsets, and witness unsat parsing" {
    const gpa = std.testing.allocator;
    const tla =
        \\---- MODULE MiniCommit ----
        \\VARIABLES st, done, msgs
        \\Nodes == {"a", "b"}
        \\TypeOK == /\ st \in [Nodes -> {"work", "prep", "comm"}]
        \\          /\ done \in BOOLEAN
        \\          /\ msgs \subseteq Nodes
        \\Init == st = [n \in Nodes |-> "work"] /\ done = FALSE /\ msgs = {}
        \\Prep(n) == /\ st[n] = "work"
        \\           /\ st' = [st EXCEPT ![n] = "prep"]
        \\           /\ msgs' = msgs \cup {n}
        \\           /\ UNCHANGED done
        \\Finish == /\ ~done /\ msgs = Nodes /\ done' = TRUE /\ UNCHANGED <<st, msgs>>
        \\Next == Finish \/ \E n \in Nodes : Prep(n)
        \\Safe == done => msgs = Nodes
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Safe\nCHECK_DEADLOCK FALSE\n";
    var tm = try simulate.TestModel.create(gpa, tla, cfg);
    defer tm.destroy(gpa);
    var exp = try export_model(gpa, &tm.env, .{});
    defer exp.deinit(gpa);
    try std.testing.expect(exp.exact_domains);
    try std.testing.expectEqual(@as(usize, 4), exp.states.len);
    try std.testing.expectEqual(@as(usize, 2), exp.bads.len);
    // Partial unsat (only b0) must stay unknown; both b0 and b1 => unsat.
    var p_partial = try parse_witness(gpa, "unsat\nb0\n", 2);
    defer p_partial.deinit(gpa);
    try std.testing.expectEqual(WitnessVerdict.unknown, p_partial.verdict);
    var p_all = try parse_witness(gpa, "unsat\nb0\nunsat\nb1\n", 2);
    defer p_all.deinit(gpa);
    try std.testing.expectEqual(WitnessVerdict.unsat, p_all.verdict);
}

test "BTOR2 witness simulator reconstructs intermediate states from input-only trace" {
    const gpa = std.testing.allocator;
    const tla =
        \\---- MODULE StepSim ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\TypeOK == x \in 0..3
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\Inv == x < 2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var tm = try simulate.TestModel.create(gpa, tla, cfg);
    defer tm.destroy(gpa);
    var exp = try export_model(gpa, &tm.env, .{});
    defer exp.deinit(gpa);
    // Input-only witness (no #1, #2 state lines): simulator must reconstruct x=0 -> 1 -> 2!
    const wit_text =
        \\sat
        \\b0
        \\#0
        \\0 00 x#0
        \\@0
        \\@1
        \\@2
        \\.
    ;
    var parsed = try parse_witness(gpa, wit_text, 1);
    defer parsed.deinit(gpa);
    var res = try decode_and_verify_witness(gpa, &tm.env, &exp, &parsed, false);
    defer res.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.invariant, res.status);
    try std.testing.expectEqual(@as(u32, 3), res.depth);
}

fn constraint_witness(gpa: Allocator, steps: u32) BtorError!ParsedWitness {
    assert(steps >= 1);
    assert(steps <= 8);
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    w.writeAll("sat\nb0\n#0\n0 000 x#0\n") catch unreachable;
    var f: u32 = 0;
    while (f <= steps) : (f += 1) w.print("@{d}\n", .{f}) catch unreachable;
    w.writeAll(".\n") catch unreachable;
    return parse_witness(gpa, w.buffered(), 1);
}

test "BTOR2 CONSTRAINT: invariants are checked on generated successors outside CONSTRAINT" {
    const gpa = std.testing.allocator;
    // pipeline.zig's ConstraintTrap: TLC generates x = 3 (outside C), checks Inv on it, and
    // reports the violation; only exploration *from* x = 3 is cut off.
    const tla =
        \\---- MODULE ConstraintTrap ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\TypeOK == x \in 0..7
        \\Init == x = 0
        \\Next == x' = x + 1
        \\C == x < 3
        \\Inv == x < 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCONSTRAINT C\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var tm = try simulate.TestModel.create(gpa, tla, cfg);
    defer tm.destroy(gpa);
    var exp = try export_model(gpa, &tm.env, .{});
    defer exp.deinit(gpa);
    try std.testing.expect(exp.exact_domains);
    try std.testing.expectEqual(@as(usize, 1), exp.states.len);
    try std.testing.expectEqual(@as(usize, 1), exp.bads.len);
    // Three steps from x = 0 must reach x = 3 (the old encoding folded C over the successor
    // into the guard, so x stuttered at 2 and the violation was unreachable for IC3).
    var parsed = try constraint_witness(gpa, 3);
    defer parsed.deinit(gpa);
    var res = try decode_and_verify_witness(gpa, &tm.env, &exp, &parsed, false);
    defer res.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.invariant, res.status);
    try std.testing.expectEqual(@as(u32, 4), res.depth);
    // A fourth step must not happen: x = 3 is outside C, so it is never expanded.
    var parsed4 = try constraint_witness(gpa, 4);
    defer parsed4.deinit(gpa);
    const frames = try simulate_witness(gpa, &exp, &parsed4);
    defer free_frame_states(gpa, frames);
    try std.testing.expectEqual(@as(usize, 5), frames.len);
    try std.testing.expectEqual(frames[3].values[0], frames[4].values[0]);
}

test "BTOR2 CONSTRAINT: deadlock is only reported on states inside the model" {
    const gpa = std.testing.allocator;
    const tla =
        \\---- MODULE ConstraintNoDeadlock ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\TypeOK == x \in 0..7
        \\Init == x = 0
        \\Next == x' = x + 1
        \\C == x < 3
        \\====
    ;
    var tm = try simulate.TestModel.create(gpa, tla, "INIT Init\nNEXT Next\nCONSTRAINT C\n");
    defer tm.destroy(gpa);
    var exp = try export_model(gpa, &tm.env, .{ .check_deadlock = true });
    defer exp.deinit(gpa);
    try std.testing.expect(exp.deadlock_encoded);
    try std.testing.expectEqual(@as(usize, 1), exp.bads.len);
    try std.testing.expectEqual(BadKind.deadlock, exp.bads[0].kind);
    // x = 3 is reachable but outside C: TLC never expands it, so it is no deadlock. A witness
    // ending there must not replay as one (Next is always enabled, so no state deadlocks).
    var parsed = try constraint_witness(gpa, 3);
    defer parsed.deinit(gpa);
    try std.testing.expectError(
        error.TraceReplayFailed,
        decode_and_verify_witness(gpa, &tm.env, &exp, &parsed, false),
    );
}

test "BTOR2 ACTION_CONSTRAINT: violating step is generated and checked, then not expanded" {
    const gpa = std.testing.allocator;
    const tla =
        \\---- MODULE ActionTrap ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\TypeOK == x \in 0..7
        \\Init == x = 0
        \\Next == x' = x + 1
        \\AC == x' < 2
        \\Inv == x < 2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nACTION_CONSTRAINT AC\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var tm = try simulate.TestModel.create(gpa, tla, cfg);
    defer tm.destroy(gpa);
    var exp = try export_model(gpa, &tm.env, .{});
    defer exp.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), exp.states.len);
    try std.testing.expect(std.mem.indexOf(u8, exp.btor2_text, "__ac_ok") != null);
    // x = 2 comes from a step violating AC: TLC still checks Inv on it (violated, depth 3).
    var parsed = try constraint_witness(gpa, 2);
    defer parsed.deinit(gpa);
    var res = try decode_and_verify_witness(gpa, &tm.env, &exp, &parsed, false);
    defer res.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.invariant, res.status);
    try std.testing.expectEqual(@as(u32, 3), res.depth);
    // ...but x = 2 is never expanded: the next step stutters.
    var parsed3 = try constraint_witness(gpa, 3);
    defer parsed3.deinit(gpa);
    const frames = try simulate_witness(gpa, &exp, &parsed3);
    defer free_frame_states(gpa, frames);
    try std.testing.expectEqual(frames[2].values[0], frames[3].values[0]);
}

test "IC3 never claims a proof while temporal or action PROPERTYs are unchecked" {
    if (comptime builtin.os.tag == .freestanding) return;
    const gpa = std.testing.allocator;
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const lasso =
        \\---- MODULE Lasso ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\Spec == Init /\ [][Next]_x /\ WF_x(Next)
        \\Prop == <>(x = 5)
        \\Inv == x \in 0..1
        \\Steps == [][x' # x]_x
        \\====
    ;
    const cfgs = [_][]const u8{
        // Astra's repro: no invariant at all, so BTOR2 has zero bads.
        "SPECIFICATION Spec\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
        // Passing invariant + failing liveness.
        "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n",
        // Action property only.
        "SPECIFICATION Spec\nPROPERTY Steps\nCHECK_DEADLOCK FALSE\n",
    };
    for (cfgs) |cfg| {
        var tm = try simulate.TestModel.create(gpa, lasso, cfg);
        defer tm.destroy(gpa);
        try std.testing.expect(unencoded_obligation(&tm.env) != null);
        try std.testing.expect((try ic3_fallback_reason(gpa, &tm.env, true)) != null);
        var res = try run_ic3(gpa, io, &tm.env, .{ .solver_path = "/usr/bin/false" });
        defer res.deinit(gpa);
        try std.testing.expect(res.status != .ok);
        try std.testing.expect(!res.symbolic_proved);
    }
    // A pure-safety spec keeps the IC3 route (no fallback reason).
    var safe = try simulate.TestModel.create(gpa, lasso, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    defer safe.destroy(gpa);
    try std.testing.expect(unencoded_obligation(&safe.env) == null);
    try std.testing.expect((try ic3_fallback_reason(gpa, &safe.env, true)) == null);
}

test "IC3 evaluates ASSUME before claiming anything" {
    if (comptime builtin.os.tag == .freestanding) return;
    const gpa = std.testing.allocator;
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const tla =
        \\---- MODULE AssumeBad ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\ASSUME 1 = 2
        \\Init == x = 0
        \\Next == x' = x
        \\====
    ;
    var tm = try simulate.TestModel.create(gpa, tla, "INIT Init\nNEXT Next\n");
    defer tm.destroy(gpa);
    var res = try run_ic3(gpa, threaded.io(), &tm.env, .{ .solver_path = "/usr/bin/false" });
    defer res.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.assumption, res.status);
    try std.testing.expect(!res.symbolic_proved);
}
