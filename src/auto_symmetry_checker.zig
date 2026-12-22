//! CoreIR equivariance checker for `--auto-symmetry` (see `auto_symmetry.zig`).
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero runtime recursion.

const std = @import("std");
const assert = std.debug.assert;
const builtins = @import("auto_symmetry_builtins.zig");
const cand_mod = @import("auto_symmetry_cand.zig");
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const CoreIr = core_ir.CoreIr;
const CoreModel = core_ir.CoreModel;
const CoreOp = core_ir.CoreOp;
const ExprId = core_ir.ExprId;
const StrId = intern.StrId;
const SymId = core_ir.SymId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const invalid = core_ir.invalid_id;
const OomError = cand_mod.OomError;
const CandidateSet = cand_mod.CandidateSet;
const max_blocks = cand_mod.max_blocks;
const blocks_equal = cand_mod.blocks_equal;
const extract_model_block_pool = cand_mod.extract_model_block_pool;
const collect_model_vals_in = cand_mod.collect_model_vals_in;
const is_equivariant_builtin = builtins.is_equivariant_builtin;
const is_order_or_arith_builtin = builtins.is_order_or_arith_builtin;

const max_ir_steps: u32 = 65536;
const max_ir_work: usize = 4096;
const max_def_visits: u32 = 4096;

pub const CoreChecker = struct {
    gpa: Allocator,
    model: *const CoreModel,
    const_pool: *ValuePool,
    cand: *CandidateSet,
    work: std.ArrayList(ExprId) = .empty,
    sym_masks: []u8 = &.{},
    sym_is_seq: []bool = &.{},
    sym_to_def: []u32 = &.{},
    def_visited: []bool = &.{},
    checked_consts: []bool = &.{},
    def_visit_count: u32 = 0,
    global_fail: ?[]const u8 = null,

    pub fn deinit(self: *CoreChecker) void {
        assert(self.cand.count <= max_blocks);
        assert(self.model.ir.tags.len == self.model.ir.a.len);
        self.work.deinit(self.gpa);
        if (self.sym_masks.len > 0) self.gpa.free(self.sym_masks);
        if (self.sym_is_seq.len > 0) self.gpa.free(self.sym_is_seq);
        if (self.sym_to_def.len > 0) self.gpa.free(self.sym_to_def);
        if (self.def_visited.len > 0) self.gpa.free(self.def_visited);
        if (self.checked_consts.len > 0) self.gpa.free(self.checked_consts);
    }

    pub fn check_model(self: *CoreChecker) OomError!?[]const u8 {
        assert(self.cand.count > 0);
        assert(self.cand.count <= max_blocks);
        for (self.model.ir.syms) |si| {
            if (si.nxt_phase_lost) return "primed local/param reference unsupported";
        }
        try self.alloc_tables();
        if (try self.seed_roots()) |reason| return reason;
        var steps: u32 = 0;
        while (self.work.pop()) |e| : (steps += 1) {
            if (self.global_fail) |why| return why;
            if (!self.cand.any_remaining()) return self.cand.first_reject;
            if (steps >= max_ir_steps) return "CoreIR analysis budget exceeded";
            try self.visit_expr(e);
        }
        return self.global_fail;
    }

    fn alloc_tables(self: *CoreChecker) OomError!void {
        assert(self.sym_masks.len == 0);
        assert(self.def_visited.len == 0);
        const n_syms = self.model.ir.syms.len;
        const n_defs = self.model.defs.len;
        const n_consts = self.model.ir.consts.len;
        self.sym_masks = try self.gpa.alloc(u8, n_syms);
        @memset(self.sym_masks, 0);
        self.sym_is_seq = try self.gpa.alloc(bool, n_syms);
        @memset(self.sym_is_seq, false);
        self.sym_to_def = try self.gpa.alloc(u32, n_syms);
        @memset(self.sym_to_def, invalid);
        for (self.model.defs, 0..) |d, di| {
            assert(d.sym < n_syms);
            self.sym_to_def[d.sym] = @intCast(di);
        }
        self.def_visited = try self.gpa.alloc(bool, n_defs);
        @memset(self.def_visited, false);
        self.checked_consts = try self.gpa.alloc(bool, n_consts);
        @memset(self.checked_consts, false);
    }

    fn seed_roots(self: *CoreChecker) OomError!?[]const u8 {
        assert(self.work.items.len == 0);
        assert(self.model.var_count > 0);
        for (self.model.groups) |g| {
            switch (g.kind) {
                .init,
                .action,
                .invariant,
                .constraint,
                .action_constraint,
                .implied_init,
                .implied_action,
                .view,
                => try self.push_expr(g.root),
                else => return "unsupported group in CoreIR",
            }
        }
        return self.global_fail;
    }

    fn push_expr(self: *CoreChecker, e: ExprId) OomError!void {
        assert(e < self.model.ir.tags.len);
        assert(self.cand.count <= max_blocks);
        if (self.work.items.len >= max_ir_work) {
            self.global_fail = "CoreIR analysis stack overflow";
            return;
        }
        try self.work.append(self.gpa, e);
    }

    fn disqualify_mask(self: *CoreChecker, mask: u8, reason: []const u8) void {
        assert(reason.len > 0);
        assert(self.cand.count <= max_blocks);
        var b: u8 = 0;
        while (b < self.cand.count) : (b += 1) {
            if ((mask & (@as(u8, 1) << @intCast(b))) != 0) self.cand.disqualify(b, reason);
        }
    }

    fn visit_expr(self: *CoreChecker, e: ExprId) OomError!void {
        const ir = &self.model.ir;
        assert(e < ir.tags.len);
        assert(self.cand.count <= max_blocks);
        switch (ir.tags[e]) {
            .bool_lit, .int_lit, .str_lit, .state_var, .local_ref, .trap => {},
            .choose => self.global_fail = "CHOOSE expression present",
            .temporal_quant => self.global_fail = "temporal quantifier present",
            .const_val => try self.check_const_val(ir.a[e]),
            .op => try self.visit_op(ir.op_of(e), ir.ids_slice(ir.b[e], ir.c[e])),
            .builtin_call => try self.visit_builtin_call(ir.a[e], ir.ids_slice(ir.b[e], ir.c[e])),
            .op_call => try self.visit_op_call(ir.a[e], ir.ids_slice(ir.b[e], ir.c[e])),
            .apply_expr => try self.visit_apply_expr(ir.a[e], ir.ids_slice(ir.b[e], ir.c[e])),
            .fcn_apply => try self.visit_fcn_apply(ir.a[e], ir.ids_slice(ir.b[e], ir.c[e])),
            .field_get, .tuple_proj => try self.push_expr(ir.a[e]),
            .if_expr => {
                try self.push_expr(ir.c[e]);
                try self.push_expr(ir.b[e]);
                try self.push_expr(ir.a[e]);
            },
            .let_bind => try self.visit_let_bind(ir.a[e], ir.b[e], ir.c[e]),
            .quant_all, .quant_ex, .set_filter, .set_map => {
                try self.visit_binder(ir.a[e], ir.b[e], ir.c[e]);
            },
            .fcn_def => {
                const fd = ir.fcn_defs[ir.a[e]];
                try self.visit_binder(fd.sym, fd.set_expr, fd.body);
            },
            .record, .record_set => {
                for (ir.fields_slice(ir.a[e], ir.b[e])) |fld| try self.push_expr(fld.expr);
            },
            .except_one => {
                const es = ir.except_steps[ir.a[e]];
                try self.push_expr(es.val_expr);
                if (!es.is_field) try self.push_expr(es.key_or_field);
                try self.push_expr(es.base);
            },
            .lambda => try self.push_expr(ir.c[e]),
        }
    }

    fn visit_let_bind(self: *CoreChecker, sym: SymId, val_e: ExprId, body: ExprId) OomError!void {
        assert(sym < self.sym_masks.len);
        assert(body < self.model.ir.tags.len);
        const m = (try self.expr_sym_mask(val_e)) | (try self.set_expr_sym_mask(val_e));
        self.sym_masks[sym] |= m;
        if (self.is_seq_expr(val_e)) self.sym_is_seq[sym] = true;
        try self.push_expr(body);
        try self.push_expr(val_e);
    }

    fn visit_binder(self: *CoreChecker, sym: SymId, set_e: ExprId, body: ExprId) OomError!void {
        assert(sym < self.sym_masks.len);
        assert(body < self.model.ir.tags.len);
        self.sym_masks[sym] |= try self.set_expr_sym_mask(set_e);
        try self.push_expr(body);
        try self.push_expr(set_e);
    }

    fn visit_op(self: *CoreChecker, kind: CoreOp, args: []const ExprId) OomError!void {
        assert(self.cand.count <= max_blocks);
        assert(args.len < 65536);
        switch (kind) {
            .always, .eventually, .leads_to, .wf, .sf, .guarantee, .cdot => {
                self.global_fail = "temporal/composition operator present";
                return;
            },
            .lt,
            .le,
            .gt,
            .ge,
            .neg,
            .add,
            .sub,
            .mul,
            .div_floor,
            .div_real,
            .mod_op,
            .pow_op,
            .dot_dot,
            .sum_fold,
            => {
                for (args) |a| {
                    const m = (try self.expr_sym_mask(a)) | (try self.set_expr_sym_mask(a));
                    if (m != 0) self.disqualify_mask(m, "order/arithmetic on symmetric domain");
                }
            },
            else => {},
        }
        for (args) |a| try self.push_expr(a);
    }

    fn visit_builtin_call(self: *CoreChecker, bi: u32, args: []const ExprId) OomError!void {
        assert(bi < stdlib.table.len);
        assert(self.cand.count <= max_blocks);
        const id = stdlib.table[bi].info.id;
        if (!is_equivariant_builtin(id)) {
            self.global_fail = "non-equivariant builtin operator";
            return;
        }
        if (is_order_or_arith_builtin(id)) {
            for (args) |a| {
                const m = try self.expr_sym_mask(a);
                if (m != 0) self.disqualify_mask(m, "order/arithmetic builtin on symmetric domain");
            }
        }
        for (args) |a| try self.push_expr(a);
    }

    fn visit_op_call(self: *CoreChecker, sym: SymId, args: []const ExprId) OomError!void {
        assert(sym < self.sym_to_def.len);
        assert(self.cand.count <= max_blocks);
        for (args) |a| try self.push_expr(a);
        const di = self.sym_to_def[sym];
        if (di == invalid) {
            self.global_fail = "unresolved operator reference";
            return;
        }
        const def = self.model.defs[di];
        const params = self.model.ir.syms_slice(def.params.start, def.params.len);
        const grew = try self.propagate_call_masks(params, args);
        if (!self.def_visited[di] or grew) {
            if (self.def_visit_count >= max_def_visits) {
                self.global_fail = "definition walk limit exceeded";
                return;
            }
            self.def_visited[di] = true;
            self.def_visit_count += 1;
            try self.push_expr(def.body);
        }
    }

    fn visit_apply_expr(self: *CoreChecker, callee: ExprId, args: []const ExprId) OomError!void {
        const ir = &self.model.ir;
        assert(callee < ir.tags.len);
        assert(self.cand.count <= max_blocks);
        if (ir.tags[callee] == .lambda) {
            const params = ir.syms_slice(ir.a[callee], ir.b[callee]);
            _ = try self.propagate_call_masks(params, args);
        }
        for (args) |a| try self.push_expr(a);
        try self.push_expr(callee);
    }

    fn propagate_call_masks(
        self: *CoreChecker,
        params: []const SymId,
        args: []const ExprId,
    ) OomError!bool {
        assert(self.cand.count <= max_blocks);
        assert(self.sym_masks.len == self.model.ir.syms.len);
        if (params.len != args.len) return false;
        var grew = false;
        for (params, args) |psym, arg| {
            const m = (try self.expr_sym_mask(arg)) | (try self.set_expr_sym_mask(arg));
            if ((m & ~self.sym_masks[psym]) != 0) {
                self.sym_masks[psym] |= m;
                grew = true;
            }
            if (self.is_seq_expr(arg) and !self.sym_is_seq[psym]) {
                self.sym_is_seq[psym] = true;
                grew = true;
            }
        }
        return grew;
    }

    fn visit_fcn_apply(self: *CoreChecker, fcn: ExprId, args: []const ExprId) OomError!void {
        assert(fcn < self.model.ir.tags.len);
        assert(self.cand.count <= max_blocks);
        if (self.is_seq_expr(fcn)) {
            for (args) |a| {
                const m = try self.expr_sym_mask(a);
                if (m != 0) self.disqualify_mask(m, "sequence indexed by symmetric element");
            }
        }
        for (args) |a| try self.push_expr(a);
        try self.push_expr(fcn);
    }

    fn is_seq_expr(self: *const CoreChecker, e: ExprId) bool {
        const ir = &self.model.ir;
        assert(e < ir.tags.len);
        assert(self.sym_is_seq.len == ir.syms.len);
        return switch (ir.tags[e]) {
            .local_ref => self.sym_is_seq[ir.a[e]],
            .op => ir.op_of(e) == .tuple or ir.op_of(e) == .seq_cat,
            .builtin_call => switch (stdlib.table[ir.a[e]].info.id) {
                .append, .tail, .sub_seq, .select_seq, .cons, .front, .reverse => true,
                else => false,
            },
            else => false,
        };
    }

    fn check_const_val(self: *CoreChecker, ci: u32) OomError!void {
        assert(ci < self.checked_consts.len);
        assert(ci < self.model.ir.consts.len);
        if (self.checked_consts[ci]) return;
        self.checked_consts[ci] = true;
        const val = self.model.ir.consts[ci];
        if ((try self.match_cand_block(val)) != null) return;
        var found: std.AutoHashMapUnmanaged(StrId, void) = .empty;
        defer found.deinit(self.gpa);
        if ((try collect_model_vals_in(self.gpa, self.const_pool, val, &found)) != .complete) {
            self.global_fail = "pinned-value traversal budget exceeded";
            return;
        }
        var it = found.keyIterator();
        while (it.next()) |sp| {
            if (self.cand.elem_block.get(sp.*)) |b| {
                self.cand.disqualify(b, "constant value mentions symmetric element");
            }
        }
    }

    fn match_cand_block(self: *CoreChecker, val: ValueId) OomError!?u8 {
        assert(val != value.none);
        assert(self.cand.count <= max_blocks);
        const blk = (try extract_model_block_pool(self.const_pool, val)) orelse return null;
        var i: u8 = 0;
        while (i < self.cand.count) : (i += 1) {
            if (blocks_equal(&self.cand.blocks[i], &blk)) return i;
        }
        return null;
    }

    fn set_expr_sym_mask(self: *CoreChecker, root: ExprId) OomError!u8 {
        const ir: *const CoreIr = &self.model.ir;
        assert(root < ir.tags.len);
        assert(self.cand.count <= max_blocks);
        var stack: [16]ExprId = undefined;
        var sp: usize = 1;
        stack[0] = root;
        var mask: u8 = 0;
        var steps: u32 = 0;
        while (sp > 0 and steps < 64) : (steps += 1) {
            sp -= 1;
            const e = stack[sp];
            switch (ir.tags[e]) {
                .const_val => {
                    if (try self.match_cand_block(ir.consts[ir.a[e]])) |b| {
                        mask |= @as(u8, 1) << @intCast(b);
                    }
                },
                .local_ref => mask |= self.sym_masks[ir.a[e]],
                .set_filter => push_bounded(&stack, &sp, ir.b[e]),
                .op_call => {
                    if (ir.c[e] == 0) {
                        const di = self.sym_to_def[ir.a[e]];
                        if (di != invalid) push_bounded(&stack, &sp, self.model.defs[di].body);
                    }
                },
                .op => switch (ir.op_of(e)) {
                    .cup, .cap, .set_diff => {
                        for (ir.ids_slice(ir.b[e], ir.c[e])) |a| push_bounded(&stack, &sp, a);
                    },
                    .set_enum => {
                        for (ir.ids_slice(ir.b[e], ir.c[e])) |a| {
                            mask |= try self.expr_sym_mask(a);
                        }
                    },
                    else => {},
                },
                else => {},
            }
        }
        return mask;
    }

    fn expr_sym_mask(self: *CoreChecker, e: ExprId) OomError!u8 {
        const ir = &self.model.ir;
        assert(e < ir.tags.len);
        assert(self.cand.count <= max_blocks);
        return switch (ir.tags[e]) {
            .local_ref => self.sym_masks[ir.a[e]],
            .const_val => if (try self.match_cand_block(ir.consts[ir.a[e]])) |b|
                @as(u8, 1) << @intCast(b)
            else
                0,
            else => 0,
        };
    }
};

fn push_bounded(stack: *[16]ExprId, sp: *usize, id: ExprId) void {
    assert(sp.* <= stack.len);
    assert(id != invalid);
    if (sp.* < stack.len) {
        stack[sp.*] = id;
        sp.* += 1;
    }
}
