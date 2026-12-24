//! Immutable flat Structure-of-Arrays CoreIR, domain lattice, and PINS transition contract.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Desugared CoreIR contains ZERO `prime`, `label`,
//! `case_expr`, `subexpr`, or `at_val` nodes. Zero recursion in every helper.

const std = @import("std");
const assert = std.debug.assert;
const core_ir_const = @import("core_ir_const.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");

pub const invalid_id: u32 = intern.invalid_id;
pub const StrId = intern.StrId;
pub const ValueId = value.ValueId;
pub const ExprId = u32;
pub const SymId = u32;
pub const DomId = u32;
pub const GroupId = u32;
pub const ConstIdx = u32;

pub const Range = struct {
    start: u32 = 0,
    len: u32 = 0,
};

pub const SrcLoc = struct {
    line_start: u32 = 0,
    col_start: u32 = 0,
    line_end: u32 = 0,
    col_end: u32 = 0,
    module_name: StrId = invalid_id,
};

pub const Phase = enum(u1) { cur = 0, nxt = 1 };

/// Canonical pure/temporal/action operators (no `prime`, `label`, `case_expr`, `subexpr`,
/// `at_val`, `conj_list`, `disj_list`, or `unchanged`).
pub const CoreOp = enum(u8) {
    not_op,
    and_,
    or_,
    imp,
    eqv,
    eq,
    ne,
    lt,
    le,
    gt,
    ge,
    neg,
    add,
    sub,
    mul,
    div_floor,
    div_real,
    mod_op,
    pow_op,
    dot_dot,
    in_set,
    not_in_set,
    subseteq,
    cup,
    cap,
    set_diff,
    powerset,
    big_union,
    set_enum,
    cross,
    domain,
    tuple,
    fcn_set,
    seq_cat,
    fcn_combine,
    fcn_single,
    enabled,
    box_act,
    angle_act,
    always,
    eventually,
    leads_to,
    wf,
    sf,
    cdot,
    guarantee,
    sum_fold,
    tuple_check_len,
    check_enum_seq,
};

/// CoreIR node tags (no `prime`, `label`, `case_expr`, `subexpr`, or `at_val`).
pub const ExprTag = enum(u8) {
    bool_lit,
    int_lit,
    str_lit,
    const_val,
    state_var,
    local_ref,
    op,
    builtin_call,
    op_call,
    apply_expr,
    fcn_apply,
    field_get,
    tuple_proj,
    if_expr,
    let_bind,
    quant_all,
    quant_ex,
    choose,
    set_filter,
    set_map,
    fcn_def,
    record,
    record_set,
    except_one,
    lambda,
    temporal_quant,
    trap,
};

pub const ExprFlags = packed struct(u8) {
    may_error: bool = true,
    has_arith: bool = false,
    level: u2 = 0,
    closed: bool = true,
    impure: bool = false,
    _pad: u2 = 0,
};

pub const ExprMeta = struct {
    dom: DomId = invalid_id,
    flags: ExprFlags = .{},
};

pub const CoreField = struct { name: StrId, expr: ExprId };

pub const FcnDefInfo = struct {
    sym: SymId,
    set_expr: ExprId,
    body: ExprId,
    rec_sym: SymId = invalid_id,
};

pub const ExceptStep = struct {
    base: ExprId,
    is_field: bool,
    key_or_field: u32,
    val_sym: SymId,
    val_expr: ExprId,
};

pub const SymKind = enum(u8) {
    binder,
    let_val,
    let_op,
    param_val,
    param_op,
    user_def,
    rec_fcn,
    at_val,
    temporal_var,
};

pub const SymInfo = struct {
    name: StrId,
    kind: SymKind,
    arity: u8 = 0,
    is_rec: bool = false,
    /// Set by `core_desugar` when a non-`.binder` symbol is referenced under `.nxt` phase, where
    /// CoreIR cannot preserve primed evaluation (`LET v == x IN v' = 1`, `SetOne(v) == v' = 1`).
    nxt_phase_lost: bool = false,
    def_in_nxt: bool = false,
    def_idx: u32 = invalid_id,
};

pub const DomKind = enum(u8) {
    bot,
    top,
    boolean,
    int_range,
    int_any,
    str_enum,
    fin_set,
    subset,
    tuple,
    record,
    fcn,
    seq,
};

pub const DomField = struct { name: StrId, dom: DomId };

pub const DomNode = struct {
    kind: DomKind,
    lo: i64 = 0,
    hi: i64 = -1,
    a: DomId = invalid_id,
    b: DomId = invalid_id,
    range: Range = .{},
};

pub const DomStore = struct {
    nodes: std.ArrayList(DomNode) = .empty,
    vals: std.ArrayList(ValueId) = .empty,
    elems: std.ArrayList(DomId) = .empty,
    fields: std.ArrayList(DomField) = .empty,

    pub const bot_id: DomId = 0;
    pub const top_id: DomId = 1;
    pub const bool_id: DomId = 2;
    pub const int_any_id: DomId = 3;

    pub fn deinit(self: *DomStore, gpa: std.mem.Allocator) void {
        assert(self.nodes.items.len < invalid_id);
        assert(self.elems.items.len < invalid_id);
        mem_util.deinit_fields(self, gpa);
    }

    pub fn add(self: *DomStore, gpa: std.mem.Allocator, node: DomNode) !DomId {
        assert(self.nodes.items.len < invalid_id);
        const id: DomId = @intCast(self.nodes.items.len);
        try self.nodes.append(gpa, node);
        assert(self.nodes.items.len == id + 1);
        return id;
    }

    pub fn init_builtins(self: *DomStore, gpa: std.mem.Allocator) !void {
        assert(self.nodes.items.len == 0);
        _ = try self.add(gpa, .{ .kind = .bot });
        _ = try self.add(gpa, .{ .kind = .top });
        _ = try self.add(gpa, .{ .kind = .boolean });
        _ = try self.add(gpa, .{ .kind = .int_any });
        assert(self.nodes.items.len == 4);
    }

    pub fn get(self: *const DomStore, id: DomId) DomNode {
        assert(id < self.nodes.items.len);
        assert(self.nodes.items.len >= 4);
        return self.nodes.items[id];
    }

    pub fn is_subtype(self: *const DomStore, sub: DomId, sup: DomId) bool {
        assert(sub < self.nodes.items.len);
        assert(sup < self.nodes.items.len);
        if (sub == sup or sub == bot_id or sup == top_id) return true;
        if (sup == bot_id or sub == top_id) return false;
        const a = self.nodes.items[sub];
        const b = self.nodes.items[sup];
        if (a.kind == .int_range and b.kind == .int_any) return true;
        if (a.kind == .int_range and b.kind == .int_range) {
            return a.lo >= b.lo and a.hi <= b.hi;
        }
        return false;
    }

    pub fn lattice_op(
        self: *DomStore,
        gpa: std.mem.Allocator,
        x: DomId,
        y: DomId,
        is_join: bool,
    ) !DomId {
        assert(x < self.nodes.items.len);
        assert(y < self.nodes.items.len);
        const unit = if (is_join) bot_id else top_id;
        const absorb = if (is_join) top_id else bot_id;
        if (x == y or y == unit) return x;
        if (x == unit) return y;
        if (x == absorb or y == absorb) return absorb;
        const a = self.nodes.items[x];
        const b = self.nodes.items[y];
        if (a.kind == .int_range and b.kind == .int_range) {
            const lo = if (is_join) @min(a.lo, b.lo) else @max(a.lo, b.lo);
            const hi = if (is_join) @max(a.hi, b.hi) else @min(a.hi, b.hi);
            if (!is_join and lo > hi) return bot_id;
            return self.add(gpa, .{ .kind = .int_range, .lo = lo, .hi = hi });
        }
        if ((a.kind == .int_range or a.kind == .int_any) and
            (b.kind == .int_range or b.kind == .int_any))
        {
            if (is_join) return int_any_id;
            return if (a.kind == .int_range) x else y;
        }
        return absorb;
    }

    pub fn join(self: *DomStore, gpa: std.mem.Allocator, x: DomId, y: DomId) !DomId {
        return self.lattice_op(gpa, x, y, true);
    }

    pub fn meet(self: *DomStore, gpa: std.mem.Allocator, x: DomId, y: DomId) !DomId {
        return self.lattice_op(gpa, x, y, false);
    }

    pub fn card_estimate(self: *const DomStore, id: DomId) ?u64 {
        assert(id < self.nodes.items.len);
        assert(self.nodes.items.len >= 4);
        const d = self.nodes.items[id];
        return switch (d.kind) {
            .bot => 0,
            .boolean => 2,
            .int_range => blk: {
                if (d.hi < d.lo) break :blk 0;
                const span: i128 = @as(i128, d.hi) - @as(i128, d.lo) + 1;
                break :blk if (span <= std.math.maxInt(u64)) @intCast(span) else null;
            },
            .str_enum, .fin_set => d.range.len,
            .subset => if (d.hi >= 0) @intCast(d.hi) else null,
            else => null,
        };
    }
};

pub const CoreIr = struct {
    tags: []ExprTag = &.{},
    a: []u32 = &.{},
    b: []u32 = &.{},
    c: []u32 = &.{},
    locs: []SrcLoc = &.{},
    meta: []ExprMeta = &.{},
    extra_ids: []ExprId = &.{},
    extra_syms: []SymId = &.{},
    fields: []CoreField = &.{},
    fcn_defs: []FcnDefInfo = &.{},
    except_steps: []ExceptStep = &.{},
    consts: []ValueId = &.{},
    syms: []SymInfo = &.{},
    doms: DomStore = .{},
    const_pool: ?*value.ValuePool = null,

    pub fn deinit(self: *CoreIr, gpa: std.mem.Allocator) void {
        gpa.free(self.tags);
        gpa.free(self.a);
        gpa.free(self.b);
        gpa.free(self.c);
        gpa.free(self.locs);
        gpa.free(self.meta);
        gpa.free(self.extra_ids);
        gpa.free(self.extra_syms);
        gpa.free(self.fields);
        gpa.free(self.fcn_defs);
        gpa.free(self.except_steps);
        gpa.free(self.consts);
        gpa.free(self.syms);
        self.doms.deinit(gpa);
        if (self.const_pool) |cp| core_ir_const.destroy_const_pool(gpa, cp);
        self.* = .{};
    }

    pub fn ids_slice(self: *const CoreIr, start: u32, len: u32) []const ExprId {
        const end: usize = @as(usize, start) + len;
        assert(end <= self.extra_ids.len);
        assert(start <= end);
        return self.extra_ids[start..end];
    }

    pub fn syms_slice(self: *const CoreIr, start: u32, len: u32) []const SymId {
        const end: usize = @as(usize, start) + len;
        assert(end <= self.extra_syms.len);
        assert(start <= end);
        return self.extra_syms[start..end];
    }

    pub fn fields_slice(self: *const CoreIr, start: u32, len: u32) []const CoreField {
        const end: usize = @as(usize, start) + len;
        assert(end <= self.fields.len);
        assert(start <= end);
        return self.fields[start..end];
    }

    pub fn int_lit_val(self: *const CoreIr, id: ExprId) i64 {
        assert(id < self.tags.len);
        assert(self.tags[id] == .int_lit);
        const bits: u64 = @as(u64, self.a[id]) | (@as(u64, self.b[id]) << 32);
        return @bitCast(bits);
    }

    pub fn op_of(self: *const CoreIr, id: ExprId) CoreOp {
        assert(id < self.tags.len);
        assert(self.tags[id] == .op);
        return @fromBackingInt(@intCast(@as(u8, @intCast(self.a[id]))));
    }

    pub fn op_from_text(text: []const u8) ?CoreOp {
        if (text.len == 0) return null;
        if (text.len == 1) return switch (text[0]) {
            '+' => .add,
            '-' => .sub,
            '*' => .mul,
            '%' => .mod_op,
            '^' => .pow_op,
            '#' => .ne,
            '/' => .div_real,
            '=' => .eq,
            '<' => .lt,
            '>' => .gt,
            '\\' => .set_diff,
            else => null,
        };
        if (text[0] == '\\') return op_from_backslash(text);
        if (std.mem.eql(u8, text, "@@")) return .fcn_combine;
        if (std.mem.eql(u8, text, ":>")) return .fcn_single;
        if (std.mem.eql(u8, text, "/=")) return .ne;
        if (std.mem.eql(u8, text, "/\\")) return .and_;
        if (std.mem.eql(u8, text, "=<") or std.mem.eql(u8, text, "<=")) return .le;
        if (std.mem.eql(u8, text, ">=")) return .ge;
        if (std.mem.eql(u8, text, "=>")) return .imp;
        if (std.mem.eql(u8, text, "<=>")) return .eqv;
        return null;
    }

    fn op_from_backslash(text: []const u8) ?CoreOp {
        assert(text.len > 1);
        assert(text[0] == '\\');
        if (std.mem.eql(u8, text, "\\div")) return .div_floor;
        if (std.mem.eql(u8, text, "\\leq")) return .le;
        if (std.mem.eql(u8, text, "\\geq")) return .ge;
        if (std.mem.eql(u8, text, "\\cup") or std.mem.eql(u8, text, "\\union")) return .cup;
        if (std.mem.eql(u8, text, "\\cap") or std.mem.eql(u8, text, "\\intersect")) return .cap;
        if (std.mem.eql(u8, text, "\\subseteq")) return .subseteq;
        if (std.mem.eql(u8, text, "\\in")) return .in_set;
        if (std.mem.eql(u8, text, "\\notin")) return .not_in_set;
        if (std.mem.eql(u8, text, "\\o") or std.mem.eql(u8, text, "\\circ")) return .seq_cat;
        if (std.mem.eql(u8, text, "\\land")) return .and_;
        if (std.mem.eql(u8, text, "\\/") or std.mem.eql(u8, text, "\\lor")) return .or_;
        return null;
    }

    pub fn verify_invariants(self: *const CoreIr) void {
        const n = self.tags.len;
        assert(self.a.len == n);
        assert(self.b.len == n);
        assert(self.c.len == n);
        assert(self.locs.len == n);
        assert(self.meta.len == n);
        for (self.tags, 0..) |tag, i| self.verify_node(tag, self.a[i], self.b[i], self.c[i]);
        for (self.fcn_defs) |fd| {
            assert(fd.sym < self.syms.len);
            assert(fd.set_expr < n);
            assert(fd.body < n);
            assert(fd.rec_sym == invalid_id or fd.rec_sym < self.syms.len);
        }
        for (self.except_steps) |es| {
            assert(es.base < n);
            assert(es.val_expr < n);
            assert(es.val_sym < self.syms.len);
            if (!es.is_field) assert(es.key_or_field < n);
        }
    }

    fn verify_node(self: *const CoreIr, tag: ExprTag, av: u32, bv: u32, cv: u32) void {
        const n = self.tags.len;
        switch (tag) {
            .bool_lit => assert(av <= 1),
            .int_lit, .str_lit, .trap => {},
            .state_var => assert(bv <= 1),
            .const_val => assert(av < self.consts.len),
            .local_ref => assert(av < self.syms.len),
            .op => {
                assert(av < std.enums.values(CoreOp).len);
                assert(@as(usize, bv) + cv <= self.extra_ids.len);
            },
            .builtin_call, .apply_expr, .fcn_apply => {
                if (tag != .builtin_call) assert(av < n);
                assert(@as(usize, bv) + cv <= self.extra_ids.len);
            },
            .op_call => {
                assert(av < self.syms.len);
                assert(@as(usize, bv) + cv <= self.extra_ids.len);
            },
            .field_get, .tuple_proj => assert(av < n),
            .if_expr => {
                assert(av < n);
                assert(bv < n);
                assert(cv < n);
            },
            .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
                assert(av < self.syms.len);
                assert(bv < n);
                assert(cv < n);
            },
            .fcn_def => assert(av < self.fcn_defs.len),
            .record, .record_set => assert(@as(usize, av) + bv <= self.fields.len),
            .except_one => assert(av < self.except_steps.len),
            .lambda => {
                assert(@as(usize, av) + bv <= self.extra_syms.len);
                assert(cv < n);
            },
            .temporal_quant => {
                assert(av < self.syms.len);
                assert(bv < n);
                assert(cv <= 1);
            },
        }
    }
};

pub const CoreIrBuilder = struct {
    tags: std.ArrayList(ExprTag) = .empty,
    a: std.ArrayList(u32) = .empty,
    b: std.ArrayList(u32) = .empty,
    c: std.ArrayList(u32) = .empty,
    locs: std.ArrayList(SrcLoc) = .empty,
    meta: std.ArrayList(ExprMeta) = .empty,
    doms: DomStore = .{},
    extra_ids: std.ArrayList(ExprId) = .empty,
    extra_syms: std.ArrayList(SymId) = .empty,
    fields: std.ArrayList(CoreField) = .empty,
    fcn_defs: std.ArrayList(FcnDefInfo) = .empty,
    except_steps: std.ArrayList(ExceptStep) = .empty,
    consts: std.ArrayList(ValueId) = .empty,
    syms: std.ArrayList(SymInfo) = .empty,
    const_pool: ?*value.ValuePool = null,

    pub fn init(gpa: std.mem.Allocator) !CoreIrBuilder {
        var self: CoreIrBuilder = .{};
        try self.doms.init_builtins(gpa);
        assert(self.doms.nodes.items.len == 4);
        assert(self.tags.items.len == 0);
        return self;
    }

    pub fn deinit(self: *CoreIrBuilder, gpa: std.mem.Allocator) void {
        self.doms.deinit(gpa);
        if (self.const_pool) |cp| core_ir_const.destroy_const_pool(gpa, cp);
        mem_util.deinit_fields_except(self, gpa, &.{ "doms", "const_pool" });
    }

    pub fn emit(
        self: *CoreIrBuilder,
        gpa: std.mem.Allocator,
        tag: ExprTag,
        av: u32,
        bv: u32,
        cv: u32,
        loc: SrcLoc,
    ) !ExprId {
        const id: ExprId = @intCast(self.tags.items.len);
        assert(id < invalid_id);
        assert(self.tags.items.len == self.locs.items.len);
        try self.tags.append(gpa, tag);
        try self.a.append(gpa, av);
        try self.b.append(gpa, bv);
        try self.c.append(gpa, cv);
        try self.locs.append(gpa, loc);
        try self.meta.append(gpa, .{});
        return id;
    }

    pub fn add_sym(self: *CoreIrBuilder, gpa: std.mem.Allocator, info: SymInfo) !SymId {
        const id: SymId = @intCast(self.syms.items.len);
        assert(id < invalid_id);
        try self.syms.append(gpa, info);
        assert(self.syms.items.len == id + 1);
        return id;
    }

    pub fn add_const(self: *CoreIrBuilder, gpa: std.mem.Allocator, v: ValueId) !ConstIdx {
        const idx: ConstIdx = @intCast(self.consts.items.len);
        assert(idx < invalid_id);
        try self.consts.append(gpa, v);
        assert(self.consts.items.len == idx + 1);
        return idx;
    }

    fn push_slice(T: type, list: *std.ArrayList(T), gpa: std.mem.Allocator, xs: []const T) !Range {
        const start: u32 = @intCast(list.items.len);
        assert(start < invalid_id);
        try list.appendSlice(gpa, xs);
        assert(list.items.len == start + xs.len);
        return .{ .start = start, .len = @intCast(xs.len) };
    }

    pub fn add_ids(self: *CoreIrBuilder, gpa: std.mem.Allocator, xs: []const ExprId) !Range {
        return push_slice(ExprId, &self.extra_ids, gpa, xs);
    }

    pub fn add_syms(self: *CoreIrBuilder, gpa: std.mem.Allocator, xs: []const SymId) !Range {
        return push_slice(SymId, &self.extra_syms, gpa, xs);
    }

    pub fn add_fields(self: *CoreIrBuilder, gpa: std.mem.Allocator, xs: []const CoreField) !Range {
        return push_slice(CoreField, &self.fields, gpa, xs);
    }

    pub fn emit_int(self: *CoreIrBuilder, gpa: std.mem.Allocator, v: i64, loc: SrcLoc) !ExprId {
        assert(self.tags.items.len < invalid_id);
        assert(self.tags.items.len == self.meta.items.len);
        const bits: u64 = @bitCast(v);
        return self.emit(gpa, .int_lit, @truncate(bits), @truncate(bits >> 32), 0, loc);
    }

    pub fn emit_op(
        self: *CoreIrBuilder,
        gpa: std.mem.Allocator,
        kind: CoreOp,
        args: []const ExprId,
        loc: SrcLoc,
    ) !ExprId {
        assert(args.len <= std.math.maxInt(u32));
        const r = try self.add_ids(gpa, args);
        assert(r.len == args.len);
        return self.emit(gpa, .op, @backingInt(kind), r.start, r.len, loc);
    }

    pub fn emit_trap(
        self: *CoreIrBuilder,
        gpa: std.mem.Allocator,
        msg_id: StrId,
        loc: SrcLoc,
    ) !ExprId {
        assert(msg_id != invalid_id);
        assert(self.tags.items.len == self.locs.items.len);
        return self.emit(gpa, .trap, msg_id, 0, 0, loc);
    }

    pub fn finalize(self: *CoreIrBuilder, gpa: std.mem.Allocator) !CoreIr {
        assert(self.tags.items.len == self.locs.items.len);
        assert(self.tags.items.len == self.meta.items.len);
        var out: CoreIr = .{};
        errdefer out.deinit(gpa);
        out.tags = try self.tags.toOwnedSlice(gpa);
        out.a = try self.a.toOwnedSlice(gpa);
        out.b = try self.b.toOwnedSlice(gpa);
        out.c = try self.c.toOwnedSlice(gpa);
        out.locs = try self.locs.toOwnedSlice(gpa);
        out.meta = try self.meta.toOwnedSlice(gpa);
        out.extra_ids = try self.extra_ids.toOwnedSlice(gpa);
        out.extra_syms = try self.extra_syms.toOwnedSlice(gpa);
        out.fields = try self.fields.toOwnedSlice(gpa);
        out.fcn_defs = try self.fcn_defs.toOwnedSlice(gpa);
        out.except_steps = try self.except_steps.toOwnedSlice(gpa);
        out.consts = try self.consts.toOwnedSlice(gpa);
        out.syms = try self.syms.toOwnedSlice(gpa);
        out.doms = self.doms;
        self.doms = .{};
        out.const_pool = self.const_pool;
        self.const_pool = null;
        out.verify_invariants();
        return out;
    }
};

pub const PinsKind = enum(u8) {
    init,
    action,
    invariant,
    constraint,
    action_constraint,
    implied_init,
    implied_action,
    view,
    symmetry,
    alias,
    fairness,
    live_prop,
    assume,
    postcondition,
    possible,
    rl_reward,
};

pub const PinsGroup = struct {
    id: GroupId,
    kind: PinsKind,
    name: StrId,
    params: Range = .{},
    root: ExprId,
    level: u2 = 0,
    read_cur: u64 = 0,
    read_nxt: u64 = 0,
    write_nxt: u64 = 0,
    copy_mask: u64 = 0,
    may_error: bool = true,
    closed: bool = true,
    impure: bool = false,
};

pub const CoreDef = struct {
    sym: SymId,
    name: StrId,
    params: Range = .{},
    body: ExprId,
    cur_peer: u32 = invalid_id,
    is_recursive: bool = false,
    level: u2 = 0,
    may_error: bool = true,
    impure: bool = false,
};

pub const CoreModel = struct {
    ir: CoreIr = .{},
    var_names: []StrId = &.{},
    var_doms: []DomId = &.{},
    groups: []PinsGroup = &.{},
    defs: []CoreDef = &.{},
    inv_read_union: [64]u64 = @splat(0),
    inv_always_mask: u64 = 0,
    action_dirty_inv: []u64 = &.{},
    any_shadowed_ops: u64 = 0,
    check_deadlock: bool = true,
    has_next: bool = false,
    var_count: u16 = 0,

    pub fn deinit(self: *CoreModel, gpa: std.mem.Allocator) void {
        self.ir.deinit(gpa);
        gpa.free(self.var_names);
        gpa.free(self.var_doms);
        gpa.free(self.groups);
        gpa.free(self.defs);
        gpa.free(self.action_dirty_inv);
        self.* = .{};
    }

    pub fn verify_invariants(self: *const CoreModel) void {
        self.ir.verify_invariants();
        assert(self.var_names.len == self.var_count);
        assert(self.var_doms.len == self.var_count);
        const var_mask: u64 = if (self.var_count >= 64)
            std.math.maxInt(u64)
        else if (self.var_count == 0)
            0
        else
            (@as(u64, 1) << @intCast(self.var_count)) - 1;
        for (self.groups, 0..) |g, gi| {
            assert(g.id == gi);
            assert(g.root < self.ir.tags.len);
            assert((g.read_cur & ~var_mask) == 0);
            assert((g.read_nxt & ~var_mask) == 0);
            assert((g.write_nxt & ~var_mask) == 0);
            assert((g.copy_mask & ~g.write_nxt) == 0);
            assert(@as(usize, g.params.start) + g.params.len <= self.ir.extra_syms.len);
        }
        for (self.defs) |d| {
            assert(d.sym < self.ir.syms.len);
            assert(d.body < self.ir.tags.len);
            assert(d.cur_peer == invalid_id or d.cur_peer < self.defs.len);
            assert(@as(usize, d.params.start) + d.params.len <= self.ir.extra_syms.len);
        }
    }
};
