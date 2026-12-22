//! Concrete counterexample replay helpers over immutable CoreIR for the symbolic backend.

const std = @import("std");
const assert = std.debug.assert;
const core_eval = @import("core_eval.zig");
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const schema_mod = @import("symbolic_schema.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreModel = core_ir.CoreModel;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const invalid = schema_mod.invalid;
const none_val = schema_mod.none_val;
const max_call_depth = schema_mod.max_call_depth;
const const_eval_budget = schema_mod.const_eval_budget;
const SymError = schema_mod.SymError;

pub const ConcreteWitness = struct {
    quant_node: ExprId,
    var_sym: SymId,
    val: ValueId,
};

const BindNode = struct {
    sym: SymId,
    val: ValueId,
    prev: u32,
};

pub fn eval_pred_bounded(
    gpa: Allocator,
    model: *const CoreModel,
    pool: *ValuePool,
    std_ctx: *stdlib.Ctx,
    node: ExprId,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    binds: []const core_eval.InitBind,
) SymError!bool {
    assert(node < model.ir.tags.len);
    assert(cur.len == model.var_count);
    const out = core_eval.eval_expr_with_binds(
        gpa,
        model,
        pool,
        std_ctx,
        node,
        cur,
        nxt,
        binds,
        .{ .step_budget = const_eval_budget },
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.MayErrorSoundnessViolation => return error.EvalFailed,
    };
    return switch (out) {
        .ok => |v| blk: {
            if (!ValuePool.is_bool(v)) return error.EvalFailed;
            break :blk pool.bool_of(v);
        },
        .err => error.EvalFailed,
    };
}

pub fn first_holding_action(
    gpa: Allocator,
    model: *const CoreModel,
    actions: []const core_ir.PinsGroup,
    pool: *ValuePool,
    std_ctx: *stdlib.Ctx,
    cur: []const ValueId,
    nxt: []const ValueId,
    witnesses: []const ConcreteWitness,
) SymError!i32 {
    assert(cur.len == model.var_count);
    assert(nxt.len == cur.len);
    for (actions, 0..) |a, ai| {
        const ok = verify_pred_concrete(
            gpa,
            model,
            pool,
            std_ctx,
            a.root,
            cur,
            nxt,
            witnesses,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            continue;
        };
        if (ok) return @intCast(ai);
    }
    return -1;
}

pub fn verify_pred_concrete(
    gpa: Allocator,
    model: *const CoreModel,
    pool: *ValuePool,
    std_ctx: *stdlib.Ctx,
    node: ExprId,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    witnesses: []const ConcreteWitness,
) SymError!bool {
    assert(node < model.ir.tags.len);
    assert(cur.len == model.var_count);
    if (witnesses.len > 0) {
        return verify_with_witnesses(gpa, model, pool, std_ctx, node, cur, nxt, witnesses);
    }
    return eval_pred_bounded(gpa, model, pool, std_ctx, node, cur, nxt, &.{});
}

pub fn verify_preds_concrete(
    gpa: Allocator,
    model: *const CoreModel,
    pool: *ValuePool,
    std_ctx: *stdlib.Ctx,
    preds: []const core_ir.PinsGroup,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    witnesses: []const ConcreteWitness,
) SymError!bool {
    assert(cur.len == model.var_count);
    for (preds) |p| {
        if (!try verify_pred_concrete(gpa, model, pool, std_ctx, p.root, cur, nxt, witnesses)) {
            return false;
        }
    }
    return true;
}

pub fn first_failing_inv_concrete(
    gpa: Allocator,
    model: *const CoreModel,
    pool: *ValuePool,
    std_ctx: *stdlib.Ctx,
    invariants: []const core_ir.PinsGroup,
    st: []const ValueId,
) SymError!?StrId {
    assert(st.len == model.var_count);
    for (invariants) |inv| {
        if (!try verify_pred_concrete(gpa, model, pool, std_ctx, inv.root, st, null, &.{})) {
            return inv.name;
        }
    }
    return null;
}

const VerifyGoal = struct { node: ExprId, bind_head: u32, depth: u16 };
const VerifyChoice = struct {
    is_witness: bool = false,
    args_start: u32,
    args_len: u32,
    next_idx: u32,
    bind_head: u32,
    depth: u16,
    snap_start: u32,
    snap_len: u32,
};
const VerifyStepOutcome = enum { progress, fail };

const VerifyCtx = struct {
    gpa: Allocator,
    model: *const CoreModel,
    pool: *ValuePool,
    std_ctx: *stdlib.Ctx,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    witnesses: []const ConcreteWitness,
    goals: std.ArrayList(VerifyGoal) = .empty,
    choices: std.ArrayList(VerifyChoice) = .empty,
    snaps: std.ArrayList(VerifyGoal) = .empty,
    binds: std.ArrayList(BindNode) = .empty,

    fn deinit(self: *VerifyCtx) void {
        assert(self.cur.len == self.model.var_count);
        assert(self.snaps.items.len < invalid);
        self.goals.deinit(self.gpa);
        self.choices.deinit(self.gpa);
        self.snaps.deinit(self.gpa);
        self.binds.deinit(self.gpa);
    }

    fn collect_binds(
        self: *const VerifyCtx,
        head: u32,
        out: *std.ArrayList(core_eval.InitBind),
    ) !void {
        var cur = head;
        var guard: u32 = 0;
        while (cur != invalid) : (guard += 1) {
            assert(guard <= self.binds.items.len);
            const bn = self.binds.items[cur];
            try out.append(self.gpa, .{ .sym = bn.sym, .val = bn.val });
            cur = bn.prev;
        }
        std.mem.reverse(core_eval.InitBind, out.items);
    }

    fn eval_node_val(self: *VerifyCtx, node: ExprId, bind_head: u32) SymError!?ValueId {
        assert(node < self.model.ir.tags.len);
        var flat: std.ArrayList(core_eval.InitBind) = .empty;
        defer flat.deinit(self.gpa);
        try self.collect_binds(bind_head, &flat);
        const out = core_eval.eval_expr_with_binds(
            self.gpa,
            self.model,
            self.pool,
            self.std_ctx,
            node,
            self.cur,
            self.nxt,
            flat.items,
            .{ .step_budget = const_eval_budget },
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.MayErrorSoundnessViolation => return null,
        };
        return switch (out) {
            .ok => |v| v,
            .err => null,
        };
    }

    fn eval_node_bool(self: *VerifyCtx, node: ExprId, bind_head: u32) SymError!bool {
        var flat: std.ArrayList(core_eval.InitBind) = .empty;
        defer flat.deinit(self.gpa);
        try self.collect_binds(bind_head, &flat);
        return eval_pred_bounded(
            self.gpa,
            self.model,
            self.pool,
            self.std_ctx,
            node,
            self.cur,
            self.nxt,
            flat.items,
        );
    }

    fn verify_witness_domain(
        self: *VerifyCtx,
        set_node: ExprId,
        bind_head: u32,
        wval: ValueId,
    ) SymError!bool {
        assert(set_node < self.model.ir.tags.len);
        assert(wval != none_val);
        const sv = (try self.eval_node_val(set_node, bind_head)) orelse return false;
        return self.pool.contains(sv, wval) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => false,
        };
    }

    fn step_quant_ex(self: *VerifyCtx, g: VerifyGoal) SymError!?VerifyStepOutcome {
        const ir = &self.model.ir;
        const vsym = ir.a[g.node];
        const wi = find_witness_from(self.witnesses, g.node, vsym, 0) orelse return null;
        if (find_witness_from(self.witnesses, g.node, vsym, wi + 1)) |next_wi| {
            if (self.choices.items.len >= 64) return .fail;
            const snap_start: u32 = @intCast(self.snaps.items.len);
            try self.snaps.appendSlice(self.gpa, self.goals.items);
            try self.choices.append(self.gpa, .{
                .is_witness = true,
                .args_start = g.node,
                .args_len = vsym,
                .next_idx = @intCast(next_wi),
                .bind_head = g.bind_head,
                .depth = g.depth,
                .snap_start = snap_start,
                .snap_len = @intCast(self.goals.items.len),
            });
        }
        const wval = self.witnesses[wi].val;
        if (!try self.verify_witness_domain(ir.b[g.node], g.bind_head, wval)) return .fail;
        const next_head: u32 = @intCast(self.binds.items.len);
        try self.binds.append(self.gpa, .{ .sym = vsym, .val = wval, .prev = g.bind_head });
        try self.goals.append(self.gpa, .{
            .node = ir.c[g.node],
            .bind_head = next_head,
            .depth = g.depth + 1,
        });
        return .progress;
    }

    fn step(self: *VerifyCtx, g: VerifyGoal) SymError!VerifyStepOutcome {
        const ir = &self.model.ir;
        assert(g.node < ir.tags.len);
        switch (ir.tags[g.node]) {
            .trap => return .fail,
            .quant_ex => if (try self.step_quant_ex(g)) |out| return out,
            .let_bind => {
                if (try self.eval_node_val(ir.b[g.node], g.bind_head)) |val| {
                    const next_head: u32 = @intCast(self.binds.items.len);
                    try self.binds.append(self.gpa, .{
                        .sym = ir.a[g.node],
                        .val = val,
                        .prev = g.bind_head,
                    });
                    try self.goals.append(self.gpa, .{
                        .node = ir.c[g.node],
                        .bind_head = next_head,
                        .depth = g.depth + 1,
                    });
                    return .progress;
                }
            },
            .if_expr => {
                const cond = self.eval_node_bool(ir.a[g.node], g.bind_head) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    return .fail;
                };
                const br = if (cond) ir.b[g.node] else ir.c[g.node];
                try self.goals.append(self.gpa, .{
                    .node = br,
                    .bind_head = g.bind_head,
                    .depth = g.depth + 1,
                });
                return .progress;
            },
            else => if (try self.step_compound(g)) |out| return out,
        }
        const ok = self.eval_node_bool(g.node, g.bind_head) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return .fail;
        };
        return if (ok) .progress else .fail;
    }

    fn step_compound(self: *VerifyCtx, g: VerifyGoal) SymError!?VerifyStepOutcome {
        const ir = &self.model.ir;
        assert(g.node < ir.tags.len);
        assert(g.depth < max_call_depth);
        switch (ir.tags[g.node]) {
            .op => {
                const k = ir.op_of(g.node);
                const args = ir.ids_slice(ir.b[g.node], ir.c[g.node]);
                if (k == .and_) {
                    for (args) |a| {
                        try self.goals.append(self.gpa, .{
                            .node = a,
                            .bind_head = g.bind_head,
                            .depth = g.depth + 1,
                        });
                    }
                    return .progress;
                }
                if (k == .or_ or k == .box_act) {
                    return try self.push_disj(ir.b[g.node], ir.c[g.node], g, args);
                }
                if (k == .angle_act and args.len == 2) {
                    const unch = self.eval_node_bool(args[1], g.bind_head) catch |err| {
                        if (err == error.OutOfMemory) return error.OutOfMemory;
                        return .fail;
                    };
                    if (unch) return .fail;
                    try self.goals.append(self.gpa, .{
                        .node = args[0],
                        .bind_head = g.bind_head,
                        .depth = g.depth + 1,
                    });
                    return .progress;
                }
            },
            .op_call => return try self.step_op_call(g),
            else => {},
        }
        return null;
    }

    fn step_op_call(self: *VerifyCtx, g: VerifyGoal) SymError!?VerifyStepOutcome {
        const ir = &self.model.ir;
        const sym = ir.a[g.node];
        const si = ir.syms[sym];
        if (si.def_idx == invalid or si.def_idx >= self.model.defs.len) return null;
        const def = self.model.defs[si.def_idx];
        const params = ir.syms_slice(def.params.start, def.params.len);
        const args = ir.ids_slice(ir.b[g.node], ir.c[g.node]);
        if (def.is_recursive or args.len != params.len) return null;
        const save_binds = self.binds.items.len;
        var next_head = g.bind_head;
        for (params, args) |psym, arg_node| {
            const val = (try self.eval_node_val(arg_node, g.bind_head)) orelse {
                self.binds.items.len = save_binds;
                return null;
            };
            const bh: u32 = @intCast(self.binds.items.len);
            try self.binds.append(self.gpa, .{ .sym = psym, .val = val, .prev = next_head });
            next_head = bh;
        }
        try self.goals.append(self.gpa, .{
            .node = def.body,
            .bind_head = next_head,
            .depth = g.depth + 1,
        });
        return .progress;
    }

    fn push_disj(
        self: *VerifyCtx,
        start: u32,
        len: u32,
        g: VerifyGoal,
        args: []const ExprId,
    ) SymError!VerifyStepOutcome {
        assert(args.len == len);
        if (args.len == 0) return .fail;
        if (args.len > 1) {
            if (self.choices.items.len >= 64) return .fail;
            const snap_start: u32 = @intCast(self.snaps.items.len);
            try self.snaps.appendSlice(self.gpa, self.goals.items);
            try self.choices.append(self.gpa, .{
                .args_start = start,
                .args_len = len,
                .next_idx = 1,
                .bind_head = g.bind_head,
                .depth = g.depth,
                .snap_start = snap_start,
                .snap_len = @intCast(self.goals.items.len),
            });
        }
        try self.goals.append(self.gpa, .{
            .node = args[0],
            .bind_head = g.bind_head,
            .depth = g.depth + 1,
        });
        return .progress;
    }

    fn backtrack(self: *VerifyCtx) SymError!bool {
        assert(self.snaps.items.len < invalid);
        while (self.choices.items.len > 0) {
            const ch = &self.choices.items[self.choices.items.len - 1];
            const snap = self.snaps.items[ch.snap_start .. ch.snap_start + ch.snap_len];
            self.goals.clearRetainingCapacity();
            try self.goals.appendSlice(self.gpa, snap);
            const ch_bind = ch.bind_head;
            const ch_depth = ch.depth;
            if (ch.is_witness) {
                const wi: usize = ch.next_idx;
                const qnode: ExprId = ch.args_start;
                const vsym: SymId = ch.args_len;
                const wval = self.witnesses[wi].val;
                if (find_witness_from(self.witnesses, qnode, vsym, wi + 1)) |nwi| {
                    ch.next_idx = @intCast(nwi);
                } else {
                    self.snaps.items.len = ch.snap_start;
                    _ = self.choices.pop();
                }
                if (!try self.verify_witness_domain(self.model.ir.b[qnode], ch_bind, wval)) {
                    continue;
                }
                const next_head: u32 = @intCast(self.binds.items.len);
                try self.binds.append(self.gpa, .{ .sym = vsym, .val = wval, .prev = ch_bind });
                try self.goals.append(self.gpa, .{
                    .node = self.model.ir.c[qnode],
                    .bind_head = next_head,
                    .depth = ch_depth + 1,
                });
                return true;
            }
            assert(ch.next_idx < ch.args_len);
            const nid = self.model.ir.extra_ids[ch.args_start + ch.next_idx];
            ch.next_idx += 1;
            if (ch.next_idx >= ch.args_len) {
                self.snaps.items.len = ch.snap_start;
                _ = self.choices.pop();
            }
            try self.goals.append(self.gpa, .{
                .node = nid,
                .bind_head = ch_bind,
                .depth = ch_depth + 1,
            });
            return true;
        }
        return false;
    }
};

fn verify_with_witnesses(
    gpa: Allocator,
    model: *const CoreModel,
    pool: *ValuePool,
    std_ctx: *stdlib.Ctx,
    root: ExprId,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    witnesses: []const ConcreteWitness,
) SymError!bool {
    assert(root < model.ir.tags.len);
    assert(witnesses.len > 0);
    var ctx: VerifyCtx = .{
        .gpa = gpa,
        .model = model,
        .pool = pool,
        .std_ctx = std_ctx,
        .cur = cur,
        .nxt = nxt,
        .witnesses = witnesses,
    };
    defer ctx.deinit();
    try ctx.goals.append(gpa, .{ .node = root, .bind_head = invalid, .depth = 0 });
    var steps: u32 = 0;
    while (ctx.goals.pop()) |g| : (steps += 1) {
        if (steps >= 2048) return false;
        const out = if (g.depth >= max_call_depth)
            VerifyStepOutcome.fail
        else
            try ctx.step(g);
        if (out == .fail and !try ctx.backtrack()) return false;
    }
    return true;
}

fn find_witness_from(ws: []const ConcreteWitness, qnode: ExprId, vsym: SymId, start: usize) ?usize {
    assert(qnode != invalid);
    assert(vsym != invalid);
    for (ws[start..], start..) |w, i| {
        if (w.quant_node == qnode and w.var_sym == vsym) return i;
    }
    return null;
}
