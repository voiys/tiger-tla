//! Opt-in symbolic model checking backend (`--symbolic`, `--symbolic-depth N`):
//! Bounded Model Checking (BMC) + simple-path k-Induction over the pure-Zig `QF_LIA` + Boolean
//! CDCL(T) solver (`smt.zig`).
//!
//! Capabilities:
//! - Huge integer domains (`1..10^9`) and unbounded integers (`Nat`, `Int`) encoded purely via
//!   linear bounds (never enumerated).
//! - Booleans, finite enums (strings & model values with bijective decode table), fixed-shape
//!   records, tuples/fixed sequences, and finite-domain functions (`[D -> R]`, `EXCEPT`,
//!   symbolic `f[i]` via bounded ITE chains).
//! - Polarity-aware Skolemization of `\E v \in lo..hi / Nat / Int : Body` (and `\A` in negative
//!   polarity) plus iterative finite quantifier expansion.
//! - Exact deadlock enabledness encoding (`\E s' : Next(s, s')`) when `check_deadlock` is active;
//!   unsupported action shapes fail loudly with `.runtime_error` instead of silently passing.
//! - Every BMC counterexample is independently replayed and verified through `eval.ModelEnv`
//!   before returning `.invariant` (`rc = 12`) or `.deadlock` (`rc = 11`).
//!
//! Zero runtime recursion and zero `std.Io`/filesystem/thread imports (100% wasm32 compatible).

const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const stdlib = @import("stdlib.zig");
const smt = @import("smt.zig");

const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;
const none_val = value.none;

const max_fcn_dom: u32 = 64;
const max_quant_expand: u32 = 64;
const max_lower_steps: u32 = 500_000;
const max_lower_frames: u32 = 4096;
const max_call_depth: u32 = 32;
const max_schema_steps: u32 = 65_536;
const const_eval_budget: u64 = 100_000;

comptime {
    assert(max_fcn_dom <= 256);
    assert(max_quant_expand <= 256);
    assert(max_call_depth <= 128);
}

pub const SymError = error{
    OutOfMemory,
    Unsupported,
    ArithmeticOverflow,
    EvalFailed,
};

const Polarity = enum(u8) {
    pos,
    neg,
    both,

    fn flip(self: Polarity) Polarity {
        comptime assert(@typeInfo(Polarity).@"enum".fields.len == 3);
        return switch (self) {
            .pos => .neg,
            .neg => .pos,
            .both => .both,
        };
    }
};

// ==================================================================== Enum table & schemas

const EnumTable = struct {
    vals: std.ArrayList(ValueId) = .empty,
    map: std.AutoHashMapUnmanaged(ValueId, u32) = .empty,

    fn deinit(self: *EnumTable, gpa: Allocator) void {
        assert(self.vals.items.len == self.map.count());
        assert(self.vals.items.len < invalid);
        self.vals.deinit(gpa);
        self.map.deinit(gpa);
    }

    fn intern_val(self: *EnumTable, gpa: Allocator, env: *ModelEnv, v: ValueId) SymError!u32 {
        assert(v != none_val);
        const tag = env.pool.tag(v);
        assert(tag == .str_v or tag == .model_v);
        const perm = env.pool.promote(v) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return error.EvalFailed,
        };
        if (self.map.get(perm)) |code| return code;
        const code: u32 = @intCast(self.vals.items.len);
        try self.vals.append(gpa, perm);
        try self.map.put(gpa, perm, code);
        assert(self.vals.items.len == self.map.count());
        return code;
    }

    fn decode(self: *const EnumTable, code: i128) ?ValueId {
        assert(self.vals.items.len == self.map.count());
        if (code < 0 or code >= @as(i128, @intCast(self.vals.items.len))) return null;
        return self.vals.items[@intCast(code)];
    }
};

const SchemaKind = enum(u8) { int, bool_t, enum_t, record, tuple, fcn };

const SchemaField = struct {
    name: StrId,
    schema: u32,
};

const SchemaNode = struct {
    kind: SchemaKind,
    start: u32 = 0,
    len: u32 = 0,
    elem: u32 = invalid,
};

const SchemaPool = struct {
    nodes: std.ArrayList(SchemaNode) = .empty,
    fields: std.ArrayList(SchemaField) = .empty,
    elems: std.ArrayList(u32) = .empty,
    keys: std.ArrayList(ValueId) = .empty,

    fn deinit(self: *SchemaPool, gpa: Allocator) void {
        assert(self.nodes.items.len < invalid);
        assert(self.fields.items.len < invalid);
        self.nodes.deinit(gpa);
        self.fields.deinit(gpa);
        self.elems.deinit(gpa);
        self.keys.deinit(gpa);
    }

    fn add(self: *SchemaPool, gpa: Allocator, n: SchemaNode) SymError!u32 {
        assert(self.nodes.items.len < invalid);
        const id: u32 = @intCast(self.nodes.items.len);
        try self.nodes.append(gpa, n);
        assert(self.nodes.items.len == @as(usize, id) + 1);
        return id;
    }

    fn add_prim(self: *SchemaPool, gpa: Allocator, k: SchemaKind) SymError!u32 {
        assert(k == .int or k == .bool_t or k == .enum_t);
        return self.add(gpa, .{ .kind = k });
    }

    fn add_tuple(self: *SchemaPool, gpa: Allocator, kids: []const u32) SymError!u32 {
        assert(kids.len <= max_fcn_dom);
        const start: u32 = @intCast(self.elems.items.len);
        try self.elems.appendSlice(gpa, kids);
        return self.add(gpa, .{ .kind = .tuple, .start = start, .len = @intCast(kids.len) });
    }

    fn add_record(self: *SchemaPool, gpa: Allocator, flds: []const SchemaField) SymError!u32 {
        assert(flds.len > 0 and flds.len <= max_fcn_dom);
        var sorted: std.ArrayList(SchemaField) = .empty;
        defer sorted.deinit(gpa);
        try sorted.appendSlice(gpa, flds);
        std.mem.sort(SchemaField, sorted.items, {}, struct {
            fn lt(_: void, a: SchemaField, b: SchemaField) bool {
                return a.name < b.name;
            }
        }.lt);
        const start: u32 = @intCast(self.fields.items.len);
        try self.fields.appendSlice(gpa, sorted.items);
        return self.add(gpa, .{ .kind = .record, .start = start, .len = @intCast(flds.len) });
    }

    /// Canonicalizes `1..n` -> `.tuple`, all-strings -> `.record`, general -> `.fcn`.
    fn add_fcn_canon(
        self: *SchemaPool,
        gpa: Allocator,
        env: *const ModelEnv,
        dom: []const ValueId,
        elem_schema: u32,
    ) SymError!u32 {
        assert(elem_schema < self.nodes.items.len);
        if (dom.len == 0 or dom.len > max_fcn_dom) return error.Unsupported;
        if (env.pool.is_one_to_n(dom)) {
            var kids: [max_fcn_dom]u32 = undefined;
            for (0..dom.len) |i| kids[i] = elem_schema;
            return self.add_tuple(gpa, kids[0..dom.len]);
        }
        var all_str = true;
        for (dom) |k| {
            if (env.pool.tag(k) != .str_v) {
                all_str = false;
                break;
            }
        }
        if (all_str) {
            var flds: [max_fcn_dom]SchemaField = undefined;
            for (dom, 0..) |k, i| {
                flds[i] = .{ .name = env.pool.str_of(k), .schema = elem_schema };
            }
            return self.add_record(gpa, flds[0..dom.len]);
        }
        const start: u32 = @intCast(self.keys.items.len);
        try self.keys.appendSlice(gpa, dom);
        return self.add(gpa, .{
            .kind = .fcn,
            .start = start,
            .len = @intCast(dom.len),
            .elem = elem_schema,
        });
    }

    /// Iterative structural equality check between two schemas.
    fn eql(self: *const SchemaPool, env: *ModelEnv, a0: u32, b0: u32) bool {
        assert(a0 < self.nodes.items.len and b0 < self.nodes.items.len);
        var stack: [128][2]u32 = undefined;
        var sp: usize = 1;
        stack[0] = .{ a0, b0 };
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            assert(steps < 1024);
            sp -= 1;
            const a = stack[sp][0];
            const b = stack[sp][1];
            if (a == b) continue;
            const na = self.nodes.items[a];
            const nb = self.nodes.items[b];
            if (na.kind != nb.kind or na.len != nb.len) return false;
            switch (na.kind) {
                .int, .bool_t, .enum_t => {},
                .tuple => {
                    if (sp + na.len > stack.len) return false;
                    for (0..na.len) |i| {
                        stack[sp] = .{
                            self.elems.items[na.start + i],
                            self.elems.items[nb.start + i],
                        };
                        sp += 1;
                    }
                },
                .record => {
                    if (sp + na.len > stack.len) return false;
                    for (0..na.len) |i| {
                        const fa = self.fields.items[na.start + i];
                        const fb = self.fields.items[nb.start + i];
                        if (fa.name != fb.name) return false;
                        stack[sp] = .{ fa.schema, fb.schema };
                        sp += 1;
                    }
                },
                .fcn => {
                    for (0..na.len) |i| {
                        const ka = self.keys.items[na.start + i];
                        const kb = self.keys.items[nb.start + i];
                        const same = env.pool.value_eq(ka, kb) catch return false;
                        if (!same) return false;
                    }
                    if (sp >= stack.len) return false;
                    stack[sp] = .{ na.elem, nb.elem };
                    sp += 1;
                },
            }
        }
        return true;
    }
};

// ==================================================================== Schema & Enum inference

const SchemaInfer = struct {
    gpa: Allocator,
    env: *ModelEnv,
    enums: *EnumTable,
    schemas: *SchemaPool,
    var_schemas: []u32,
    hint_conflict: bool = false,

    fn run(self: *SchemaInfer) SymError!void {
        assert(self.var_schemas.len == self.env.var_count());
        try self.scan_constants();
        try self.scan_pred_list(self.env.init_preds.items);
        for (self.env.actions.items) |a| try self.scan_ast(a.node, a.env);
        try self.scan_pred_list(self.env.invariants.items);
        try self.scan_pred_list(self.env.constraints.items);
        try self.scan_pred_list(self.env.action_constraints.items);
        // Second pass resolves cross-variable assignments (e.g. y = x).
        var round: u32 = 0;
        while (round < self.var_schemas.len and !self.all_inferred()) : (round += 1) {
            try self.scan_pred_list(self.env.init_preds.items);
            for (self.env.actions.items) |a| try self.scan_ast(a.node, a.env);
        }
        if (self.hint_conflict or !self.all_inferred()) return error.Unsupported;
    }

    fn all_inferred(self: *const SchemaInfer) bool {
        assert(self.var_schemas.len == self.env.var_count());
        for (self.var_schemas) |s| {
            if (s == invalid) return false;
        }
        return true;
    }

    fn scan_pred_list(self: *SchemaInfer, preds: []const eval.Pred) SymError!void {
        assert(preds.len < invalid);
        for (preds) |p| try self.scan_ast(p.node, p.env);
        assert(self.var_schemas.len == self.env.var_count());
    }

    fn scan_constants(self: *SchemaInfer) SymError!void {
        assert(self.env.frozen);
        var it = self.env.const_vals.valueIterator();
        while (it.next()) |ov| {
            if (ov.val != none_val) try self.collect_value_enums(ov.val);
        }
        assert(self.enums.vals.items.len == self.enums.map.count());
    }

    /// Iterative walk over a `ValueId` tree to intern every string/model constant into `enums`.
    fn collect_value_enums(self: *SchemaInfer, root: ValueId) SymError!void {
        assert(root != none_val);
        var stack: std.ArrayList(ValueId) = .empty;
        defer stack.deinit(self.gpa);
        try stack.append(self.gpa, root);
        var steps: u32 = 0;
        while (stack.pop()) |v| : (steps += 1) {
            if (steps >= max_schema_steps) break;
            const e = self.env.pool.get(v);
            switch (e.tag) {
                .str_v, .model_v => _ = try self.enums.intern_val(self.gpa, self.env, v),
                .tuple, .set_enum, .cross => {
                    for (0..e.n) |i| try stack.append(
                        self.gpa,
                        self.env.pool.kid(v, @intCast(i)),
                    );
                },
                .record, .rec_set => {
                    for (0..e.n) |i| try stack.append(
                        self.gpa,
                        self.env.pool.kid(v, e.n + @as(u32, @intCast(i))),
                    );
                },
                .fcn => {
                    for (0..2 * e.n) |i| try stack.append(
                        self.gpa,
                        self.env.pool.kid(v, @intCast(i)),
                    );
                },
                .fcn_set, .cup, .cap, .diff => {
                    try stack.append(self.gpa, e.a);
                    try stack.append(self.gpa, e.b);
                },
                else => {},
            }
        }
    }

    fn record_var_schema(self: *SchemaInfer, vi: u32, sid: u32) void {
        assert(vi < self.var_schemas.len);
        assert(sid < self.schemas.nodes.items.len);
        if (self.var_schemas[vi] == invalid) {
            self.var_schemas[vi] = sid;
        } else if (!self.schemas.eql(self.env, self.var_schemas[vi], sid)) {
            self.hint_conflict = true;
        }
    }

    fn state_var_of(self: *SchemaInfer, n: NodeId, env_id: u32) ?u32 {
        assert(n != invalid and env_id < self.env.cells.items.len);
        var cur = n;
        const e = self.env.node(cur);
        if (e == .op and e.op.kind == .prime) {
            cur = self.env.node_ids(e.op.args)[0];
        }
        const e2 = self.env.node(cur);
        if (e2 != .ident) return null;
        const res = self.env.resolve_ref(
            e2.ident.name,
            e2.ident.module_alias,
            env_id,
            &.{},
        ) catch return null;
        if (res.kind == .sym and res.sym.kind == .variable) {
            return self.env.var_index.get(res.name);
        }
        return null;
    }

    /// Iterative AST walk to collect enum literals and infer variable schemas from `=`/`\in`.
    fn scan_ast(self: *SchemaInfer, root: NodeId, env0: u32) SymError!void {
        assert(root != invalid and env0 < self.env.cells.items.len);
        const Item = struct { node: NodeId, env: u32, depth: u16 };
        var stack: std.ArrayList(Item) = .empty;
        defer stack.deinit(self.gpa);
        var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer seen.deinit(self.gpa);
        try stack.append(self.gpa, .{ .node = root, .env = env0, .depth = 0 });
        var steps: u32 = 0;
        while (stack.pop()) |it| : (steps += 1) {
            if (steps >= max_schema_steps) return error.Unsupported;
            const key = (@as(u64, it.node) << 32) | it.env;
            if ((try seen.getOrPut(self.gpa, key)).found_existing) continue;
            try self.scan_one(it.node, it.env, it.depth, &stack);
        }
    }

    fn scan_push(
        self: *SchemaInfer,
        stack: anytype,
        nid: NodeId,
        env_id: u32,
        d: u16,
    ) SymError!void {
        assert(nid != invalid and env_id < self.env.cells.items.len);
        assert(d <= max_call_depth);
        try stack.append(self.gpa, .{ .node = nid, .env = env_id, .depth = d });
    }

    fn scan_one(
        self: *SchemaInfer,
        n: NodeId,
        env_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(n != invalid and env_id < self.env.cells.items.len);
        switch (self.env.node(n)) {
            .str_lit => |sid| {
                const sv = self.env.pool.mk_str(sid) catch return error.EvalFailed;
                _ = try self.enums.intern_val(self.gpa, self.env, sv);
            },
            .ident => |id| {
                try self.scan_ident(id.name, id.module_alias, &.{}, env_id, depth, stack);
            },
            .apply => |ap| {
                const args = self.env.node_ids(ap.args);
                for (args) |a| try self.scan_push(stack, a, env_id, depth);
                try self.scan_ident(ap.op_name, ap.module_alias, args, env_id, depth, stack);
            },
            .op => |o| try self.scan_op(o.kind, self.env.node_ids(o.args), env_id, depth, stack),
            .if_expr => |ie| {
                if (self.state_var_of(ie.cond, env_id)) |vi| {
                    self.record_var_schema(vi, try self.schemas.add_prim(self.gpa, .bool_t));
                }
                try self.scan_push(stack, ie.cond, env_id, depth);
                try self.scan_push(stack, ie.then_br, env_id, depth);
                try self.scan_push(stack, ie.else_br, env_id, depth);
            },
            .case_expr => |ce| {
                const arms = ast.AstStore.get_slice(
                    ast.CaseArm,
                    &self.env.store.case_arms,
                    ce.arms,
                );
                for (arms) |a| {
                    try self.scan_push(stack, a.guard, env_id, depth);
                    try self.scan_push(stack, a.body, env_id, depth);
                }
                if (ce.other != invalid) try self.scan_push(stack, ce.other, env_id, depth);
            },
            .let_in => |li| {
                const ds = ast.AstStore.get_slice(DefId, &self.env.store.def_ids, li.defs);
                for (ds) |d| {
                    const body = self.env.def_of(d).body;
                    if (body != invalid) try self.scan_push(stack, body, env_id, depth);
                }
                try self.scan_push(stack, li.body, env_id, depth);
            },
            .quant => |q| try self.scan_bound_body(q.bounds, q.body, env_id, depth, stack),
            .fcn_def => |fd| try self.scan_bound_body(fd.bounds, fd.body, env_id, depth, stack),
            .record, .record_set => |rs| {
                const fns = ast.AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, rs);
                for (fns) |f| try self.scan_push(stack, f.node, env_id, depth);
            },
            .fcn_apply => |fa| {
                try self.scan_push(stack, fa.fcn, env_id, depth);
                for (self.env.node_ids(fa.args)) |a| try self.scan_push(stack, a, env_id, depth);
            },
            .field_access => |fa| try self.scan_push(stack, fa.rec, env_id, depth),
            .except => |ex| try self.scan_except(ex, env_id, depth, stack),
            .label => |lb| try self.scan_push(stack, lb.body, env_id, depth),
            else => {},
        }
    }

    fn scan_bound_body(
        self: *SchemaInfer,
        bounds: ast.RangeSlice,
        body: NodeId,
        env_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(body != invalid and env_id < self.env.cells.items.len);
        for (ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds)) |b| {
            if (b.set_node != invalid) try self.scan_push(stack, b.set_node, env_id, depth);
        }
        try self.scan_push(stack, body, env_id, depth);
    }

    fn scan_except(
        self: *SchemaInfer,
        ex: anytype,
        env_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(ex.base != invalid and env_id < self.env.cells.items.len);
        try self.scan_push(stack, ex.base, env_id, depth);
        const upds = ast.AstStore.get_slice(
            ast.ExceptUpdate,
            &self.env.store.except_updates,
            ex.updates,
        );
        for (upds) |u| {
            try self.scan_push(stack, u.value, env_id, depth);
            const ps = ast.AstStore.get_slice(
                ast.ExceptPathElem,
                &self.env.store.except_paths,
                u.path,
            );
            for (ps) |pe| {
                if (!pe.is_field and pe.key_node != invalid) {
                    try self.scan_push(stack, pe.key_node, env_id, depth);
                }
            }
        }
    }

    fn scan_ident(
        self: *SchemaInfer,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
        env_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(name != invalid and env_id < self.env.cells.items.len);
        const res = self.env.resolve_ref(name, alias, env_id, args) catch return;
        switch (res.kind) {
            .local => {
                const c = self.env.cells.items[res.cell];
                if (c.kind == .val and c.a != none_val) try self.collect_value_enums(c.a);
            },
            .value => if (res.node != none_val) try self.collect_value_enums(res.node),
            .expr => if (depth < max_call_depth) {
                try self.scan_push(stack, res.node, res.env, depth + 1);
            },
            .sym => switch (res.sym.kind) {
                .constant => {
                    if (self.env.const_vals.get(res.name)) |ov| {
                        if (ov.val != none_val) try self.collect_value_enums(ov.val);
                    }
                },
                .def => {
                    if (depth >= max_call_depth) return;
                    const d = self.env.def_of(res.sym.id);
                    if (d.is_recursive or d.inst_id != invalid or d.body == invalid) return;
                    const denv = self.env.scopes.items[res.scope].root;
                    try self.scan_push(stack, d.body, denv, depth + 1);
                },
                else => {},
            },
            else => {},
        }
    }

    fn scan_op(
        self: *SchemaInfer,
        kind: ast.OpKind,
        args: []const NodeId,
        env_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(args.len < invalid);
        for (args) |a| try stack.append(self.gpa, .{ .node = a, .env = env_id, .depth = depth });
        if ((kind == .eq or kind == .ne) and args.len == 2) {
            if (self.state_var_of(args[0], env_id)) |vi| {
                if (try self.infer_expr_schema(args[1], env_id, 0)) |sid| {
                    self.record_var_schema(vi, sid);
                }
            }
            if (self.state_var_of(args[1], env_id)) |vi| {
                if (try self.infer_expr_schema(args[0], env_id, 0)) |sid| {
                    self.record_var_schema(vi, sid);
                }
            }
        } else if ((kind == .in_set or kind == .not_in_set) and args.len == 2) {
            if (self.state_var_of(args[0], env_id)) |vi| {
                if (try self.infer_set_elem_schema(args[1], env_id, 0)) |sid| {
                    self.record_var_schema(vi, sid);
                }
            }
        } else if (kind == .lt or kind == .le or kind == .gt or kind == .ge or
            kind == .add or kind == .sub or kind == .mul or kind == .div_floor or
            kind == .mod_op or kind == .neg or kind == .dot_dot)
        {
            for (args) |a| {
                if (self.state_var_of(a, env_id)) |vi| {
                    self.record_var_schema(vi, try self.schemas.add_prim(self.gpa, .int));
                }
            }
        } else if (kind == .not_op or kind == .and_op or kind == .or_op or
            kind == .imp or kind == .eqv or kind == .conj_list or kind == .disj_list)
        {
            for (args) |a| {
                if (self.state_var_of(a, env_id)) |vi| {
                    self.record_var_schema(vi, try self.schemas.add_prim(self.gpa, .bool_t));
                }
            }
        }
    }

    /// Non-recursive flat expression schema inference for composite children.
    fn infer_expr_flat(self: *SchemaInfer, root: NodeId, env0: u32) SymError!?u32 {
        assert(root != invalid and env0 < self.env.cells.items.len);
        const InferStep = struct { node: NodeId, env: u32 };
        var cur: InferStep = .{ .node = root, .env = env0 };
        var steps: u32 = 0;
        while (steps < 16) : (steps += 1) {
            switch (self.env.node(cur.node)) {
                .int_lit => return try self.schemas.add_prim(self.gpa, .int),
                .bool_lit => return try self.schemas.add_prim(self.gpa, .bool_t),
                .str_lit => return try self.schemas.add_prim(self.gpa, .enum_t),
                .if_expr => |ie| cur = .{ .node = ie.then_br, .env = cur.env },
                .except => |ex| cur = .{ .node = ex.base, .env = cur.env },
                .label => |lb| cur = .{ .node = lb.body, .env = cur.env },
                .op => |o| {
                    if (o.kind == .prime) {
                        cur = .{ .node = self.env.node_ids(o.args)[0], .env = cur.env };
                        continue;
                    }
                    return self.infer_scalar_op_schema(o.kind);
                },
                .ident => |id| {
                    if (self.state_var_of(cur.node, cur.env)) |vi| {
                        const ex = self.var_schemas[vi];
                        return if (ex != invalid) ex else null;
                    }
                    if (try self.eval_const_if_level0(cur.node, cur.env)) |cv| {
                        return self.schema_from_value_flat(cv);
                    }
                    const next = self.unwrap_zero_arg_def(id.name, id.module_alias, cur.env) orelse
                        return null;
                    cur = .{ .node = next.node, .env = next.env };
                },
                else => {
                    if (try self.eval_const_if_level0(cur.node, cur.env)) |cv| {
                        return self.schema_from_value_flat(cv);
                    }
                    return null;
                },
            }
        }
        return null;
    }

    fn unwrap_zero_arg_def(
        self: *SchemaInfer,
        name: StrId,
        alias: StrId,
        env_id: u32,
    ) ?struct { node: NodeId, env: u32 } {
        assert(name != invalid and env_id < self.env.cells.items.len);
        const res = self.env.resolve_ref(name, alias, env_id, &.{}) catch return null;
        if (res.kind != .sym or res.sym.kind != .def) return null;
        const d = self.env.def_of(res.sym.id);
        if (d.is_recursive or d.inst_id != invalid or d.body == invalid) return null;
        if (self.env.def_params(res.sym.id).len != 0) return null;
        return .{ .node = d.body, .env = self.env.scopes.items[res.scope].root };
    }

    fn infer_scalar_op_schema(self: *SchemaInfer, kind: ast.OpKind) SymError!?u32 {
        assert(self.schemas.nodes.items.len < invalid);
        return switch (kind) {
            .neg, .add, .sub, .mul, .div_floor, .mod_op, .pow_op => try self.schemas.add_prim(
                self.gpa,
                .int,
            ),
            .not_op, .and_op, .or_op, .imp, .eqv, .conj_list, .disj_list => try self.schemas
                .add_prim(self.gpa, .bool_t),
            .eq, .ne, .lt, .le, .gt, .ge, .in_set, .not_in_set => try self.schemas
                .add_prim(self.gpa, .bool_t),
            else => null,
        };
    }

    /// Iterative top-level expression schema inference (zero recursion).
    fn infer_expr_schema(self: *SchemaInfer, root: NodeId, env0: u32, _: u8) SymError!?u32 {
        assert(root != invalid and env0 < self.env.cells.items.len);
        const InferStep = struct { node: NodeId, env: u32 };
        var cur: InferStep = .{ .node = root, .env = env0 };
        var steps: u32 = 0;
        while (steps < 24) : (steps += 1) {
            switch (self.env.node(cur.node)) {
                .int_lit => return try self.schemas.add_prim(self.gpa, .int),
                .bool_lit => return try self.schemas.add_prim(self.gpa, .bool_t),
                .str_lit => return try self.schemas.add_prim(self.gpa, .enum_t),
                .if_expr => |ie| cur = .{ .node = ie.then_br, .env = cur.env },
                .except => |ex| cur = .{ .node = ex.base, .env = cur.env },
                .label => |lb| cur = .{ .node = lb.body, .env = cur.env },
                .record => |rs| return self.infer_record_lit_schema(rs, cur.env),
                .fcn_def => |fd| return self.infer_fcn_def_schema(fd, cur.env),
                .op => |o| {
                    const args = self.env.node_ids(o.args);
                    if (o.kind == .prime and args.len == 1) {
                        cur = .{ .node = args[0], .env = cur.env };
                        continue;
                    }
                    return self.infer_op_expr_schema(o.kind, args, cur.env);
                },
                .ident => |id| {
                    if (self.state_var_of(cur.node, cur.env)) |vi| {
                        const existing = self.var_schemas[vi];
                        return if (existing != invalid) existing else null;
                    }
                    if (try self.eval_const_if_level0(cur.node, cur.env)) |cv| {
                        return self.schema_from_value(cv);
                    }
                    const next = self.unwrap_zero_arg_def(id.name, id.module_alias, cur.env) orelse
                        return null;
                    cur = .{ .node = next.node, .env = next.env };
                },
                else => {
                    if (try self.eval_const_if_level0(cur.node, cur.env)) |cv| {
                        return self.schema_from_value(cv);
                    }
                    return null;
                },
            }
        }
        return null;
    }

    fn infer_op_expr_schema(
        self: *SchemaInfer,
        kind: ast.OpKind,
        args: []const NodeId,
        env_id: u32,
    ) SymError!?u32 {
        assert(env_id < self.env.cells.items.len);
        if (try self.infer_scalar_op_schema(kind)) |s| return s;
        if (kind == .tuple and args.len > 0 and args.len <= max_fcn_dom) {
            var kids: [max_fcn_dom]u32 = undefined;
            for (args, 0..) |a, i| {
                kids[i] = (try self.infer_expr_flat(a, env_id)) orelse return null;
            }
            return try self.schemas.add_tuple(self.gpa, kids[0..args.len]);
        }
        return null;
    }

    fn infer_record_lit_schema(self: *SchemaInfer, rs: ast.RangeSlice, env_id: u32) SymError!?u32 {
        assert(env_id < self.env.cells.items.len);
        const fns = ast.AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, rs);
        if (fns.len == 0 or fns.len > max_fcn_dom) return null;
        var flds: [max_fcn_dom]SchemaField = undefined;
        for (fns, 0..) |f, i| {
            const sid = (try self.infer_expr_flat(f.node, env_id)) orelse return null;
            flds[i] = .{ .name = f.name, .schema = sid };
        }
        return try self.schemas.add_record(self.gpa, flds[0..fns.len]);
    }

    fn infer_fcn_def_schema(
        self: *SchemaInfer,
        fd: anytype,
        env_id: u32,
    ) SymError!?u32 {
        assert(env_id < self.env.cells.items.len);
        if (fd.rec_name != invalid) return null;
        const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds);
        if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1) return null;
        const dom_set = (try self.eval_const_if_level0(bs[0].set_node, env_id)) orelse return null;
        var dom_elems: std.ArrayList(ValueId) = .empty;
        defer dom_elems.deinit(self.gpa);
        if (!try collect_small_set(self.gpa, self.env, dom_set, max_fcn_dom, &dom_elems)) {
            return null;
        }
        if (dom_elems.items.len == 0) return null;
        const elem_s = (try self.infer_expr_flat(fd.body, env_id)) orelse blk: {
            const name = self.env.str_ids(bs[0].names)[0];
            const benv = self.env.bind_const(env_id, name, dom_elems.items[0]) catch return null;
            break :blk (try self.infer_expr_flat(fd.body, benv)) orelse return null;
        };
        return try self.schemas.add_fcn_canon(self.gpa, self.env, dom_elems.items, elem_s);
    }

    fn infer_set_elem_flat(self: *SchemaInfer, set_node: NodeId, env_id: u32) SymError!?u32 {
        assert(set_node != invalid and env_id < self.env.cells.items.len);
        if (try self.eval_const_if_level0(set_node, env_id)) |sv| {
            return self.schema_from_set_flat(sv);
        }
        if (self.env.node(set_node) == .op) {
            const o = self.env.node(set_node).op;
            const args = self.env.node_ids(o.args);
            if (o.kind == .dot_dot) return try self.schemas.add_prim(self.gpa, .int);
            if (o.kind == .set_enum and args.len > 0) return self.infer_expr_flat(args[0], env_id);
        }
        return null;
    }

    fn infer_set_elem_schema(
        self: *SchemaInfer,
        set_node: NodeId,
        env_id: u32,
        _: u8,
    ) SymError!?u32 {
        assert(set_node != invalid and env_id < self.env.cells.items.len);
        if (try self.eval_const_if_level0(set_node, env_id)) |sv| {
            return self.schema_from_set_value(sv);
        }
        switch (self.env.node(set_node)) {
            .op => |o| {
                const args = self.env.node_ids(o.args);
                if (o.kind == .dot_dot) return try self.schemas.add_prim(self.gpa, .int);
                if (o.kind == .set_enum and args.len > 0) {
                    return self.infer_expr_schema(args[0], env_id, 0);
                }
                if (o.kind == .fcn_set and args.len == 2) {
                    const dom_v = (try self.eval_const_if_level0(args[0], env_id)) orelse
                        return null;
                    var dom: std.ArrayList(ValueId) = .empty;
                    defer dom.deinit(self.gpa);
                    if (!try collect_small_set(self.gpa, self.env, dom_v, max_fcn_dom, &dom)) {
                        return null;
                    }
                    const rs = (try self.infer_set_elem_flat(args[1], env_id)) orelse return null;
                    return try self.schemas.add_fcn_canon(self.gpa, self.env, dom.items, rs);
                }
                if ((o.kind == .cup or o.kind == .cap or o.kind == .set_diff) and args.len == 2) {
                    return (try self.infer_set_elem_flat(args[0], env_id)) orelse
                        self.infer_set_elem_flat(args[1], env_id);
                }
                if (o.kind == .cross and args.len > 0 and args.len <= max_fcn_dom) {
                    var kids: [max_fcn_dom]u32 = undefined;
                    for (args, 0..) |a, i| {
                        kids[i] = (try self.infer_set_elem_flat(a, env_id)) orelse return null;
                    }
                    return try self.schemas.add_tuple(self.gpa, kids[0..args.len]);
                }
                return null;
            },
            .record_set => |rs| {
                const fns = ast.AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, rs);
                if (fns.len == 0 or fns.len > max_fcn_dom) return null;
                var flds: [max_fcn_dom]SchemaField = undefined;
                for (fns, 0..) |f, i| {
                    const sid = (try self.infer_set_elem_flat(f.node, env_id)) orelse return null;
                    flds[i] = .{ .name = f.name, .schema = sid };
                }
                return try self.schemas.add_record(self.gpa, flds[0..fns.len]);
            },
            else => return null,
        }
    }

    fn eval_const_if_level0(self: *SchemaInfer, n: NodeId, env_id: u32) SymError!?ValueId {
        assert(n != invalid and env_id < self.env.cells.items.len);
        const lvl = self.env.node_level_in_env(n, env_id) catch return null;
        if (lvl != 0) return null;
        defer self.env.reset_scratch();
        const v = self.env.eval_const_bounded(n, env_id, true, const_eval_budget) catch return null;
        const perm = self.env.pool.promote_keep_lazy(v) catch return null;
        return perm;
    }

    /// Iterative conversion from a concrete `ValueId` to its `SchemaId`.
    fn schema_from_value(self: *SchemaInfer, root: ValueId) SymError!?u32 {
        assert(root != none_val);
        const e = self.env.pool.get(root);
        return switch (e.tag) {
            .int_v => try self.schemas.add_prim(self.gpa, .int),
            .bool_v => try self.schemas.add_prim(self.gpa, .bool_t),
            .str_v, .model_v => blk: {
                _ = try self.enums.intern_val(self.gpa, self.env, root);
                break :blk try self.schemas.add_prim(self.gpa, .enum_t);
            },
            .tuple => blk: {
                if (e.n == 0 or e.n > max_fcn_dom) break :blk null;
                var kids: [max_fcn_dom]u32 = undefined;
                for (0..e.n) |i| {
                    const kv = self.env.pool.kid(root, @intCast(i));
                    kids[i] = (try self.schema_from_value_flat(kv)) orelse break :blk null;
                }
                break :blk try self.schemas.add_tuple(self.gpa, kids[0..e.n]);
            },
            .record => blk: {
                if (e.n == 0 or e.n > max_fcn_dom) break :blk null;
                var flds: [max_fcn_dom]SchemaField = undefined;
                for (0..e.n) |i| {
                    const nm = self.env.pool.kid(root, @intCast(i));
                    const kv = self.env.pool.kid(root, e.n + @as(u32, @intCast(i)));
                    const ks = (try self.schema_from_value_flat(kv)) orelse break :blk null;
                    flds[i] = .{ .name = nm, .schema = ks };
                }
                break :blk try self.schemas.add_record(self.gpa, flds[0..e.n]);
            },
            .fcn => blk: {
                if (e.n == 0 or e.n > max_fcn_dom) break :blk null;
                var dom: [max_fcn_dom]ValueId = undefined;
                var elem_s: u32 = invalid;
                for (0..e.n) |i| {
                    dom[i] = self.env.pool.kid(root, @intCast(i));
                    const kv = self.env.pool.kid(root, e.n + @as(u32, @intCast(i)));
                    const ks = (try self.schema_from_value_flat(kv)) orelse break :blk null;
                    if (elem_s == invalid) {
                        elem_s = ks;
                    } else if (!self.schemas.eql(self.env, elem_s, ks)) {
                        break :blk null;
                    }
                }
                break :blk try self.schemas.add_fcn_canon(self.gpa, self.env, dom[0..e.n], elem_s);
            },
            else => null,
        };
    }

    fn schema_from_value_flat(self: *SchemaInfer, v: ValueId) SymError!?u32 {
        assert(v != none_val);
        const e = self.env.pool.get(v);
        return switch (e.tag) {
            .int_v => try self.schemas.add_prim(self.gpa, .int),
            .bool_v => try self.schemas.add_prim(self.gpa, .bool_t),
            .str_v, .model_v => blk: {
                _ = try self.enums.intern_val(self.gpa, self.env, v);
                break :blk try self.schemas.add_prim(self.gpa, .enum_t);
            },
            else => null,
        };
    }

    /// Iterative conversion from a constant set `ValueId` to the schema of its elements.
    fn schema_from_set_value(self: *SchemaInfer, sv: ValueId) SymError!?u32 {
        assert(sv != none_val);
        const e = self.env.pool.get(sv);
        return switch (e.tag) {
            .inf_nat, .inf_int, .interval => try self.schemas.add_prim(self.gpa, .int),
            .set_enum => blk: {
                if (e.n == 0) break :blk null;
                var first: u32 = invalid;
                for (0..e.n) |i| {
                    const elem = self.env.pool.kid(sv, @intCast(i));
                    const es = (try self.schema_from_value(elem)) orelse break :blk null;
                    if (first == invalid) {
                        first = es;
                    } else if (!self.schemas.eql(self.env, first, es)) {
                        break :blk null;
                    }
                }
                break :blk first;
            },
            .rec_set => blk: {
                if (e.n == 0 or e.n > max_fcn_dom) break :blk null;
                var flds: [max_fcn_dom]SchemaField = undefined;
                for (0..e.n) |i| {
                    const nm = self.env.pool.kid(sv, @intCast(i));
                    const fset = self.env.pool.kid(sv, e.n + @as(u32, @intCast(i)));
                    const fs = (try self.schema_from_set_flat(fset)) orelse break :blk null;
                    flds[i] = .{ .name = nm, .schema = fs };
                }
                break :blk try self.schemas.add_record(self.gpa, flds[0..e.n]);
            },
            .fcn_set => blk: {
                var dom: std.ArrayList(ValueId) = .empty;
                defer dom.deinit(self.gpa);
                if (!try collect_small_set(self.gpa, self.env, e.a, max_fcn_dom, &dom)) {
                    break :blk null;
                }
                const rs = (try self.schema_from_set_flat(e.b)) orelse break :blk null;
                break :blk try self.schemas.add_fcn_canon(self.gpa, self.env, dom.items, rs);
            },
            .cross => blk: {
                if (e.n == 0 or e.n > max_fcn_dom) break :blk null;
                var kids: [max_fcn_dom]u32 = undefined;
                for (0..e.n) |i| {
                    const fset = self.env.pool.kid(sv, @intCast(i));
                    kids[i] = (try self.schema_from_set_flat(fset)) orelse break :blk null;
                }
                break :blk try self.schemas.add_tuple(self.gpa, kids[0..e.n]);
            },
            .cup, .cap, .diff => self.schema_from_set_flat(e.a),
            else => null,
        };
    }

    fn schema_from_set_flat(self: *SchemaInfer, sv: ValueId) SymError!?u32 {
        assert(sv != none_val);
        const e = self.env.pool.get(sv);
        return switch (e.tag) {
            .inf_nat, .inf_int, .interval => try self.schemas.add_prim(self.gpa, .int),
            .set_enum => blk: {
                if (e.n == 0) break :blk null;
                var first: u32 = invalid;
                for (0..e.n) |i| {
                    const elem = self.env.pool.kid(sv, @intCast(i));
                    const es = (try self.schema_from_value_flat(elem)) orelse break :blk null;
                    if (first == invalid) {
                        first = es;
                    } else if (!self.schemas.eql(self.env, first, es)) {
                        break :blk null;
                    }
                }
                break :blk first;
            },
            else => null,
        };
    }
};

/// Enumerates a constant finite set `sv` ONLY when size `<= limit` (never `1..10^9`).
fn collect_small_set(
    gpa: Allocator,
    env: *ModelEnv,
    sv: ValueId,
    limit: u32,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(sv != none_val and limit <= 256);
    if (!env.pool.is_set(sv)) return false;
    const sz = env.pool.known_size(sv);
    if (sz < 0 or sz > limit) return false;
    const c = env.pool.elems(sv) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    const n = env.pool.elem_count(c);
    if (n > limit) return false;
    try out.ensureUnusedCapacity(gpa, n);
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        const perm = env.pool.promote_keep_lazy(env.pool.elem_at(c, k)) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        out.appendAssumeCapacity(perm);
    }
    return true;
}

// ==================================================================== Symbolic value pool

const SymValId = u32;

const LinExpr = struct {
    offset: i128,
    start: u32 = 0,
    len: u32 = 0,
};

const EnumVal = union(enum) {
    constant: u32,
    sym: smt.ArithVar,
};

const SymField = struct {
    name: StrId,
    val: SymValId,
};

const SymFcnEntry = struct {
    key: ValueId,
    val: SymValId,
};

const Range = struct {
    start: u32 = 0,
    len: u32 = 0,
};

const SetBinKind = enum(u8) { cup, cap, diff };

const SymVal = union(enum) {
    bool_v: smt.Lit,
    int_v: LinExpr,
    enum_v: EnumVal,
    record_v: Range,
    tuple_v: Range,
    fcn_v: Range,
    set_const: ValueId,
    set_interval: struct { lo: SymValId, hi: SymValId },
    set_enum: Range,
    set_bin: struct { kind: SetBinKind, a: SymValId, b: SymValId },
    set_rec: Range,
    set_fcn: struct { dom: SymValId, range: SymValId },
    set_cross: Range,
};

const SymBindKind = enum(u8) { val, thunk, let_def };

const SymBind = struct {
    kind: SymBindKind,
    name: StrId,
    next: u32,
    a: u32 = 0,
    b: u32 = 0,
    c: u32 = 0,
};

const SkolemEntry = struct {
    step: u32,
    quant_node: NodeId,
    var_name: StrId,
    sym_val: SymValId,
    guard_lit: smt.Lit,
};

// ==================================================================== Lowerer (iterative!)

const FrameKind = enum(u8) {
    eval_node,
    not_op,
    and_seq,
    or_seq,
    imp_step,
    eqv_step,
    cmp_step,
    neg_op,
    arith_step,
    in_step,
    unchanged_step,
    box_act_step,
    angle_act_step,
    if_step,
    case_step,
    tuple_step,
    record_step,
    rec_set_step,
    set_enum_step,
    set_bin_step,
    fcn_set_step,
    cross_step,
    fcn_def_step,
    fcn_apply_step,
    field_access_step,
    except_step,
    quant_finite_step,
    quant_skolem_step,
    domain_step,
    builtin_step,
    restore_ctx,
};

const Frame = struct {
    kind: FrameKind,
    node: NodeId = invalid,
    env: u32 = invalid,
    bind: u32 = invalid,
    pol: Polarity = .pos,
    primed: bool = false,
    step: u32 = 0,
    a: u32 = 0,
    b: u32 = 0,
    c: u32 = 0,
    lit: smt.Lit = smt.lit_true,
};

const Lowerer = struct {
    gpa: Allocator,
    env: *ModelEnv,
    enums: *EnumTable,
    schemas: *const SchemaPool,
    solver: smt.Solver,

    vals: std.ArrayList(SymVal) = .empty,
    lin_terms: std.ArrayList(smt.LinTerm) = .empty,
    val_ids: std.ArrayList(SymValId) = .empty,
    fields: std.ArrayList(SymField) = .empty,
    fcn_entries: std.ArrayList(SymFcnEntry) = .empty,

    binds: std.ArrayList(SymBind) = .empty,
    frames: std.ArrayList(Frame) = .empty,
    vstack: std.ArrayList(SymValId) = .empty,
    active_defs: std.ArrayList(DefId) = .empty,
    lit_scratch: std.ArrayList(smt.Lit) = .empty,

    // Context during `lower_expr`
    cur_state: []const SymValId = &.{},
    nxt_state: ?[]const SymValId = null,
    cur_step: u32 = 0,
    record_skolems: bool = false,
    used_skolem: bool = false,
    skolems: std.ArrayList(SkolemEntry) = .empty,

    // Finite quantifier expansion storage
    quant_vals: std.ArrayList(ValueId) = .empty,
    div_mod_cache: std.ArrayList(DivModEntry) = .empty,

    const DivModEntry = struct {
        a: LinExpr,
        divisor: i128,
        q: smt.ArithVar,
        r: smt.ArithVar,
    };

    fn init(
        gpa: Allocator,
        env: *ModelEnv,
        enums: *EnumTable,
        schemas: *const SchemaPool,
    ) SymError!Lowerer {
        assert(env.frozen);
        assert(schemas.nodes.items.len > 0);
        return .{
            .gpa = gpa,
            .env = env,
            .enums = enums,
            .schemas = schemas,
            .solver = try smt.Solver.init(gpa),
        };
    }

    fn deinit(self: *Lowerer) void {
        assert(self.frames.items.len <= max_lower_frames);
        assert(self.active_defs.items.len <= max_call_depth);
        self.solver.deinit();
        inline for (.{
            &self.vals,          &self.lin_terms,   &self.val_ids, &self.fields,
            &self.fcn_entries,   &self.binds,       &self.frames,  &self.vstack,
            &self.active_defs,   &self.lit_scratch, &self.skolems, &self.quant_vals,
            &self.div_mod_cache,
        }) |list| list.deinit(self.gpa);
    }

    // ---------------------------------------------------------------- SymVal constructors

    fn add_val(self: *Lowerer, v: SymVal) SymError!SymValId {
        assert(self.vals.items.len < invalid);
        const id: SymValId = @intCast(self.vals.items.len);
        try self.vals.append(self.gpa, v);
        assert(self.vals.items.len == @as(usize, id) + 1);
        return id;
    }

    fn mk_bool_val(self: *Lowerer, lit: smt.Lit) SymError!SymValId {
        assert(lit < (1 << 31));
        return self.add_val(.{ .bool_v = lit });
    }

    fn mk_int_const(self: *Lowerer, c: i128) SymError!SymValId {
        assert(self.vals.items.len < invalid);
        return self.add_val(.{ .int_v = .{ .offset = c, .start = 0, .len = 0 } });
    }

    fn mk_int_var(self: *Lowerer, v: smt.ArithVar) SymError!SymValId {
        assert(v < self.solver.orig_vars.items.len);
        const start: u32 = @intCast(self.lin_terms.items.len);
        try self.lin_terms.append(self.gpa, .{ .var_id = v, .coeff = 1 });
        return self.add_val(.{ .int_v = .{ .offset = 0, .start = start, .len = 1 } });
    }

    fn mk_enum_sym(self: *Lowerer) SymError!SymValId {
        if (self.enums.vals.items.len == 0) return error.Unsupported;
        const av = try self.solver.new_int();
        const hi: i128 = @intCast(self.enums.vals.items.len - 1);
        const term = [1]smt.LinTerm{.{ .var_id = av, .coeff = 1 }};
        try self.solver.assert_lit(try self.solver.mk_ge(&term, 0, &.{}, 0));
        try self.solver.assert_lit(try self.solver.mk_le(&term, 0, &.{}, hi));
        return self.add_val(.{ .enum_v = .{ .sym = av } });
    }

    fn lin_slice(self: *const Lowerer, e: LinExpr) []const smt.LinTerm {
        assert(@as(usize, e.start) + e.len <= self.lin_terms.items.len);
        return self.lin_terms.items[e.start..][0..e.len];
    }

    const AllocItem = struct { sid: u32, stage: u8, base: u32 };

    /// Allocates one fresh symbolic value for schema `sid` (iterative over composite schemas).
    fn alloc_for_schema(self: *Lowerer, sid: u32) SymError!SymValId {
        assert(sid < self.schemas.nodes.items.len);
        var stack: [128]AllocItem = undefined;
        var sp: usize = 1;
        stack[0] = .{ .sid = sid, .stage = 0, .base = 0 };
        var res: std.ArrayList(SymValId) = .empty;
        defer res.deinit(self.gpa);
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            assert(steps < 4096);
            const top = &stack[sp - 1];
            const sn = self.schemas.nodes.items[top.sid];
            if (top.stage == 0) {
                if (try self.alloc_schema_open(sn, top, &stack, &sp, &res)) sp -= 1;
                continue;
            }
            const built = try self.alloc_schema_close(sn, res.items[top.base..]);
            res.items.len = top.base;
            try res.append(self.gpa, built);
            sp -= 1;
        }
        assert(res.items.len == 1);
        return res.items[0];
    }

    fn alloc_schema_open(
        self: *Lowerer,
        sn: SchemaNode,
        top: *AllocItem,
        stack: *[128]AllocItem,
        sp: *usize,
        res: *std.ArrayList(SymValId),
    ) SymError!bool {
        assert(sp.* > 0 and sp.* <= stack.len);
        switch (sn.kind) {
            .int => {
                try res.append(self.gpa, try self.mk_int_var(try self.solver.new_int()));
                return true;
            },
            .bool_t => {
                try res.append(self.gpa, try self.mk_bool_val(try self.solver.new_bool()));
                return true;
            },
            .enum_t => {
                try res.append(self.gpa, try self.mk_enum_sym());
                return true;
            },
            .tuple, .record, .fcn => {
                top.stage = 1;
                top.base = @intCast(res.items.len);
                if (sp.* + sn.len > stack.len) return error.Unsupported;
                var k: usize = sn.len;
                while (k > 0) {
                    k -= 1;
                    const csid = switch (sn.kind) {
                        .tuple => self.schemas.elems.items[sn.start + k],
                        .record => self.schemas.fields.items[sn.start + k].schema,
                        .fcn => sn.elem,
                        else => unreachable,
                    };
                    stack[sp.*] = .{ .sid = csid, .stage = 0, .base = 0 };
                    sp.* += 1;
                }
                return false;
            },
        }
    }

    fn alloc_schema_close(
        self: *Lowerer,
        sn: SchemaNode,
        items: []const SymValId,
    ) SymError!SymValId {
        assert(items.len == sn.len);
        assert(sn.len <= max_fcn_dom);
        return switch (sn.kind) {
            .tuple => blk: {
                const start: u32 = @intCast(self.val_ids.items.len);
                try self.val_ids.appendSlice(self.gpa, items);
                break :blk try self.add_val(.{ .tuple_v = .{ .start = start, .len = sn.len } });
            },
            .record => blk: {
                const start: u32 = @intCast(self.fields.items.len);
                for (0..sn.len) |i| {
                    try self.fields.append(self.gpa, .{
                        .name = self.schemas.fields.items[sn.start + i].name,
                        .val = items[i],
                    });
                }
                break :blk try self.add_val(.{ .record_v = .{ .start = start, .len = sn.len } });
            },
            .fcn => blk: {
                const start: u32 = @intCast(self.fcn_entries.items.len);
                for (0..sn.len) |i| {
                    try self.fcn_entries.append(self.gpa, .{
                        .key = self.schemas.keys.items[sn.start + i],
                        .val = items[i],
                    });
                }
                break :blk try self.add_val(.{ .fcn_v = .{ .start = start, .len = sn.len } });
            },
            else => unreachable,
        };
    }

    fn alloc_state(self: *Lowerer, var_schemas: []const u32) SymError![]SymValId {
        assert(var_schemas.len == self.env.var_count());
        const st = try self.gpa.alloc(SymValId, var_schemas.len);
        errdefer self.gpa.free(st);
        for (var_schemas, 0..) |sid, i| {
            st[i] = try self.alloc_for_schema(sid);
        }
        assert(st.len == var_schemas.len);
        return st;
    }

    // ---------------------------------------------------------------- ValueId <-> SymVal

    fn sym_from_const_value(self: *Lowerer, v: ValueId) SymError!SymValId {
        assert(v != none_val);
        const e = self.env.pool.get(v);
        return switch (e.tag) {
            .bool_v => self.mk_bool_val(if (e.i != 0) smt.lit_true else smt.lit_false),
            .int_v => self.mk_int_const(e.i),
            .str_v, .model_v => blk: {
                const code = try self.enums.intern_val(self.gpa, self.env, v);
                break :blk try self.add_val(.{ .enum_v = .{ .constant = code } });
            },
            .tuple => blk: {
                if (e.n > max_fcn_dom) return error.Unsupported;
                var kids: [max_fcn_dom]SymValId = undefined;
                for (0..e.n) |i| {
                    kids[i] = try self.sym_from_const_scalar(self.env.pool.kid(v, @intCast(i)));
                }
                const start: u32 = @intCast(self.val_ids.items.len);
                try self.val_ids.appendSlice(self.gpa, kids[0..e.n]);
                break :blk try self.add_val(.{ .tuple_v = .{ .start = start, .len = e.n } });
            },
            .record => blk: {
                if (e.n == 0 or e.n > max_fcn_dom) return error.Unsupported;
                var flds: [max_fcn_dom]SymField = undefined;
                for (0..e.n) |i| {
                    const nm = self.env.pool.kid(v, @intCast(i));
                    const kv = self.env.pool.kid(v, e.n + @as(u32, @intCast(i)));
                    flds[i] = .{ .name = nm, .val = try self.sym_from_const_scalar(kv) };
                }
                const start: u32 = @intCast(self.fields.items.len);
                try self.fields.appendSlice(self.gpa, flds[0..e.n]);
                break :blk try self.add_val(.{ .record_v = .{ .start = start, .len = e.n } });
            },
            .fcn => blk: {
                if (e.n == 0 or e.n > max_fcn_dom) return error.Unsupported;
                var ents: [max_fcn_dom]SymFcnEntry = undefined;
                for (0..e.n) |i| {
                    const k = self.env.pool.kid(v, @intCast(i));
                    const kv = self.env.pool.kid(v, e.n + @as(u32, @intCast(i)));
                    ents[i] = .{ .key = k, .val = try self.sym_from_const_scalar(kv) };
                }
                const start: u32 = @intCast(self.fcn_entries.items.len);
                try self.fcn_entries.appendSlice(self.gpa, ents[0..e.n]);
                break :blk try self.add_val(.{ .fcn_v = .{ .start = start, .len = e.n } });
            },
            else => blk: {
                if (!self.env.pool.is_set(v)) return error.Unsupported;
                const perm = self.env.pool.promote_keep_lazy(v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return error.EvalFailed,
                };
                break :blk try self.add_val(.{ .set_const = perm });
            },
        };
    }

    fn sym_from_const_scalar(self: *Lowerer, v: ValueId) SymError!SymValId {
        assert(v != none_val);
        const e = self.env.pool.get(v);
        return switch (e.tag) {
            .bool_v => self.mk_bool_val(if (e.i != 0) smt.lit_true else smt.lit_false),
            .int_v => self.mk_int_const(e.i),
            .str_v, .model_v => blk: {
                const code = try self.enums.intern_val(self.gpa, self.env, v);
                break :blk try self.add_val(.{ .enum_v = .{ .constant = code } });
            },
            else => error.Unsupported,
        };
    }

    // ---------------------------------------------------------------- Linear arithmetic & ITE/Eq

    fn lin_add_sub(self: *Lowerer, a: LinExpr, b: LinExpr, sub: bool) SymError!SymValId {
        assert(@as(usize, a.start) + a.len <= self.lin_terms.items.len);
        assert(@as(usize, b.start) + b.len <= self.lin_terms.items.len);
        const off = if (sub)
            try smt.checked_sub(a.offset, b.offset)
        else
            try smt.checked_add(a.offset, b.offset);
        try self.lin_terms.ensureUnusedCapacity(self.gpa, @as(usize, a.len) + b.len);
        const sa = self.lin_slice(a);
        const sb = self.lin_slice(b);
        const start: u32 = @intCast(self.lin_terms.items.len);
        var ia: usize = 0;
        var ib: usize = 0;
        while (ia < sa.len or ib < sb.len) {
            if (ia < sa.len and (ib >= sb.len or sa[ia].var_id < sb[ib].var_id)) {
                self.lin_terms.appendAssumeCapacity(sa[ia]);
                ia += 1;
            } else if (ib < sb.len and (ia >= sa.len or sb[ib].var_id < sa[ia].var_id)) {
                const c = if (sub) try smt.checked_neg(sb[ib].coeff) else sb[ib].coeff;
                self.lin_terms.appendAssumeCapacity(.{ .var_id = sb[ib].var_id, .coeff = c });
                ib += 1;
            } else {
                const bc = if (sub) try smt.checked_neg(sb[ib].coeff) else sb[ib].coeff;
                const sum = try smt.checked_add(sa[ia].coeff, bc);
                if (sum != 0) {
                    self.lin_terms.appendAssumeCapacity(.{ .var_id = sa[ia].var_id, .coeff = sum });
                }
                ia += 1;
                ib += 1;
            }
        }
        const len: u32 = @intCast(self.lin_terms.items.len - start);
        return self.add_val(.{ .int_v = .{ .offset = off, .start = start, .len = len } });
    }

    fn lin_scale(self: *Lowerer, a: LinExpr, factor: i128) SymError!SymValId {
        assert(@as(usize, a.start) + a.len <= self.lin_terms.items.len);
        if (factor == 0) return self.mk_int_const(0);
        const off = try smt.checked_mul(a.offset, factor);
        try self.lin_terms.ensureUnusedCapacity(self.gpa, a.len);
        const sa = self.lin_slice(a);
        const start: u32 = @intCast(self.lin_terms.items.len);
        for (sa) |t| {
            self.lin_terms.appendAssumeCapacity(.{
                .var_id = t.var_id,
                .coeff = try smt.checked_mul(t.coeff, factor),
            });
        }
        return self.add_val(.{
            .int_v = .{ .offset = off, .start = start, .len = @intCast(sa.len) },
        });
    }

    fn lin_expr_eql(self: *const Lowerer, a: LinExpr, b: LinExpr) bool {
        assert(@as(usize, a.start) + a.len <= self.lin_terms.items.len);
        assert(@as(usize, b.start) + b.len <= self.lin_terms.items.len);
        if (a.offset != b.offset or a.len != b.len) return false;
        const sa = self.lin_slice(a);
        const sb = self.lin_slice(b);
        for (sa, sb) |ta, tb| {
            if (ta.var_id != tb.var_id or ta.coeff != tb.coeff) return false;
        }
        return true;
    }

    /// Encodes `a \div c` or `a % c` for positive constant `c > 0`: `a = c*q + r /\ 0 <= r < c`.
    /// Deduplicates `(a, c)` pairs so shared `LET` / branch subexpressions reuse `(q, r)`.
    fn lin_div_mod(self: *Lowerer, a: LinExpr, c: i128, is_mod: bool) SymError!SymValId {
        if (c <= 0) return error.Unsupported;
        if (a.len == 0) {
            return self.mk_int_const(if (is_mod) @mod(a.offset, c) else @divFloor(a.offset, c));
        }
        for (self.div_mod_cache.items) |ent| {
            if (ent.divisor == c and self.lin_expr_eql(ent.a, a)) {
                return self.mk_int_var(if (is_mod) ent.r else ent.q);
            }
        }
        const q = try self.solver.new_int();
        const r = try self.solver.new_int();
        // 0 <= r <= c - 1
        const r_term = [1]smt.LinTerm{.{ .var_id = r, .coeff = 1 }};
        try self.solver.assert_lit(try self.solver.mk_ge(&r_term, 0, &.{}, 0));
        const cm1 = try smt.checked_sub(c, 1);
        try self.solver.assert_lit(try self.solver.mk_le(&r_term, 0, &.{}, cm1));
        // a = c*q + r
        const sa = self.lin_slice(a);
        const rhs = [2]smt.LinTerm{ .{ .var_id = q, .coeff = c }, .{ .var_id = r, .coeff = 1 } };
        try self.solver.assert_lit(try self.solver.mk_eq(sa, a.offset, &rhs, 0));
        try self.div_mod_cache.append(self.gpa, .{ .a = a, .divisor = c, .q = q, .r = r });
        return self.mk_int_var(if (is_mod) r else q);
    }

    fn encode_enum_eq(self: *Lowerer, a: EnumVal, b: EnumVal) SymError!smt.Lit {
        assert(self.enums.vals.items.len <= invalid);
        return switch (a) {
            .constant => |ca| switch (b) {
                .constant => |cb| if (ca == cb) smt.lit_true else smt.lit_false,
                .sym => |vb| self.solver.mk_eq(&.{.{ .var_id = vb, .coeff = 1 }}, 0, &.{}, ca),
            },
            .sym => |va| switch (b) {
                .constant => |cb| self.solver.mk_eq(&.{.{ .var_id = va, .coeff = 1 }}, 0, &.{}, cb),
                .sym => |vb| if (va == vb)
                    smt.lit_true
                else
                    self.solver.mk_eq(
                        &.{.{ .var_id = va, .coeff = 1 }},
                        0,
                        &.{.{ .var_id = vb, .coeff = 1 }},
                        0,
                    ),
            },
        };
    }

    /// Iterative structural equality between any two `SymValId`s.
    fn encode_eq(self: *Lowerer, a0: SymValId, b0: SymValId) SymError!smt.Lit {
        assert(a0 < self.vals.items.len and b0 < self.vals.items.len);
        if (a0 == b0) return smt.lit_true;
        var stack: [128][2]SymValId = undefined;
        var sp: usize = 1;
        stack[0] = .{ a0, b0 };
        var parts: std.ArrayList(smt.Lit) = .empty;
        defer parts.deinit(self.gpa);
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            assert(steps < 4096);
            sp -= 1;
            const a = stack[sp][0];
            const b = stack[sp][1];
            if (a == b) continue;
            const va = self.vals.items[a];
            const vb = self.vals.items[b];
            if (std.meta.activeTag(va) != std.meta.activeTag(vb)) return smt.lit_false;
            switch (va) {
                .bool_v => |la| try parts.append(self.gpa, try self.solver.mk_iff(la, vb.bool_v)),
                .int_v => |la| try parts.append(self.gpa, try self.solver.mk_eq(
                    self.lin_slice(la),
                    la.offset,
                    self.lin_slice(vb.int_v),
                    vb.int_v.offset,
                )),
                .enum_v => |ea| try parts.append(self.gpa, try self.encode_enum_eq(ea, vb.enum_v)),
                .tuple_v => |ta| {
                    const tb = vb.tuple_v;
                    if (ta.len != tb.len) return smt.lit_false;
                    if (sp + ta.len > stack.len) return error.Unsupported;
                    for (0..ta.len) |i| {
                        stack[sp] = .{
                            self.val_ids.items[ta.start + i],
                            self.val_ids.items[tb.start + i],
                        };
                        sp += 1;
                    }
                },
                .record_v => |ra| {
                    const rb = vb.record_v;
                    if (ra.len != rb.len) return smt.lit_false;
                    if (sp + ra.len > stack.len) return error.Unsupported;
                    for (0..ra.len) |i| {
                        const fa = self.fields.items[ra.start + i];
                        const fb = self.fields.items[rb.start + i];
                        if (fa.name != fb.name) return smt.lit_false;
                        stack[sp] = .{ fa.val, fb.val };
                        sp += 1;
                    }
                },
                .fcn_v => |fa| {
                    const fb = vb.fcn_v;
                    if (fa.len != fb.len) return smt.lit_false;
                    if (sp + fa.len > stack.len) return error.Unsupported;
                    for (0..fa.len) |i| {
                        const ea = self.fcn_entries.items[fa.start + i];
                        const eb = self.fcn_entries.items[fb.start + i];
                        const same = self.env.pool.value_eq(ea.key, eb.key) catch
                            return error.EvalFailed;
                        if (!same) return smt.lit_false;
                        stack[sp] = .{ ea.val, eb.val };
                        sp += 1;
                    }
                },
                else => return error.Unsupported,
            }
        }
        return self.solver.mk_and(parts.items);
    }

    fn encode_state_eq(self: *Lowerer, a: []const SymValId, b: []const SymValId) SymError!smt.Lit {
        assert(a.len == b.len and a.len == self.env.var_count());
        var parts: std.ArrayList(smt.Lit) = .empty;
        defer parts.deinit(self.gpa);
        try parts.ensureTotalCapacity(self.gpa, a.len);
        for (a, b) |va, vb| {
            parts.appendAssumeCapacity(try self.encode_eq(va, vb));
        }
        return self.solver.mk_and(parts.items);
    }

    const IteItem = struct { t: SymValId, e: SymValId, stage: u8, base: u32 };

    /// Iterative ITE (`IF cond THEN t ELSE e`) over any matching `SymVal` shapes.
    fn encode_ite(self: *Lowerer, cond: smt.Lit, t0: SymValId, e0: SymValId) SymError!SymValId {
        assert(t0 < self.vals.items.len and e0 < self.vals.items.len);
        if (cond == smt.lit_true or t0 == e0) return t0;
        if (cond == smt.lit_false) return e0;
        var stack: [128]IteItem = undefined;
        var sp: usize = 1;
        stack[0] = .{ .t = t0, .e = e0, .stage = 0, .base = 0 };
        var res: std.ArrayList(SymValId) = .empty;
        defer res.deinit(self.gpa);
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            assert(steps < 4096);
            const top = &stack[sp - 1];
            const vt = self.vals.items[top.t];
            const ve = self.vals.items[top.e];
            if (std.meta.activeTag(vt) != std.meta.activeTag(ve)) return error.Unsupported;
            if (top.stage == 0) {
                if (try self.step_ite_leaf(cond, vt, ve, &res)) {
                    sp -= 1;
                    continue;
                }
                top.stage = 1;
                top.base = @intCast(res.items.len);
                try self.push_ite_children(vt, ve, &stack, &sp);
                continue;
            }
            const built = try self.finish_ite_composite(vt, res.items[top.base..]);
            res.items.len = top.base;
            try res.append(self.gpa, built);
            sp -= 1;
        }
        assert(res.items.len == 1);
        return res.items[0];
    }

    fn step_ite_leaf(
        self: *Lowerer,
        cond: smt.Lit,
        vt: SymVal,
        ve: SymVal,
        res: *std.ArrayList(SymValId),
    ) SymError!bool {
        assert(std.meta.activeTag(vt) == std.meta.activeTag(ve));
        assert(cond != smt.lit_true and cond != smt.lit_false);
        switch (vt) {
            .bool_v => |lt| {
                const out = try self.solver.mk_ite_bool(cond, lt, ve.bool_v);
                try res.append(self.gpa, try self.mk_bool_val(out));
                return true;
            },
            .int_v => |lt| {
                try res.append(self.gpa, try self.encode_ite_int(cond, lt, ve.int_v));
                return true;
            },
            .enum_v => |et| {
                try res.append(self.gpa, try self.encode_ite_enum(cond, et, ve.enum_v));
                return true;
            },
            .tuple_v, .record_v, .fcn_v => return false,
            else => return error.Unsupported,
        }
    }

    fn push_ite_children(
        self: *Lowerer,
        vt: SymVal,
        ve: SymVal,
        stack: *[128]IteItem,
        sp: *usize,
    ) SymError!void {
        assert(sp.* > 0 and sp.* <= stack.len);
        assert(std.meta.activeTag(vt) == std.meta.activeTag(ve));
        switch (vt) {
            .tuple_v => |tt| {
                const te = ve.tuple_v;
                if (tt.len != te.len or sp.* + tt.len > stack.len) return error.Unsupported;
                var k: usize = tt.len;
                while (k > 0) {
                    k -= 1;
                    stack[sp.*] = .{
                        .t = self.val_ids.items[tt.start + k],
                        .e = self.val_ids.items[te.start + k],
                        .stage = 0,
                        .base = 0,
                    };
                    sp.* += 1;
                }
            },
            .record_v => |rt| {
                const re = ve.record_v;
                if (rt.len != re.len or sp.* + rt.len > stack.len) return error.Unsupported;
                var k: usize = rt.len;
                while (k > 0) {
                    k -= 1;
                    const ft = self.fields.items[rt.start + k];
                    const fe = self.fields.items[re.start + k];
                    if (ft.name != fe.name) return error.Unsupported;
                    stack[sp.*] = .{ .t = ft.val, .e = fe.val, .stage = 0, .base = 0 };
                    sp.* += 1;
                }
            },
            .fcn_v => |ft| {
                const fe = ve.fcn_v;
                if (ft.len != fe.len or sp.* + ft.len > stack.len) return error.Unsupported;
                var k: usize = ft.len;
                while (k > 0) {
                    k -= 1;
                    const et = self.fcn_entries.items[ft.start + k];
                    const ee = self.fcn_entries.items[fe.start + k];
                    const same = self.env.pool.value_eq(et.key, ee.key) catch
                        return error.EvalFailed;
                    if (!same) return error.Unsupported;
                    stack[sp.*] = .{ .t = et.val, .e = ee.val, .stage = 0, .base = 0 };
                    sp.* += 1;
                }
            },
            else => unreachable,
        }
    }

    fn finish_ite_composite(
        self: *Lowerer,
        tmpl: SymVal,
        kids: []const SymValId,
    ) SymError!SymValId {
        assert(kids.len <= max_fcn_dom);
        return switch (tmpl) {
            .tuple_v => blk: {
                const start: u32 = @intCast(self.val_ids.items.len);
                try self.val_ids.appendSlice(self.gpa, kids);
                break :blk try self.add_val(.{
                    .tuple_v = .{ .start = start, .len = @intCast(kids.len) },
                });
            },
            .record_v => |r| blk: {
                try self.fields.ensureUnusedCapacity(self.gpa, r.len);
                const start: u32 = @intCast(self.fields.items.len);
                for (0..r.len) |i| {
                    self.fields.appendAssumeCapacity(.{
                        .name = self.fields.items[r.start + i].name,
                        .val = kids[i],
                    });
                }
                break :blk try self.add_val(.{ .record_v = .{ .start = start, .len = r.len } });
            },
            .fcn_v => |f| blk: {
                try self.fcn_entries.ensureUnusedCapacity(self.gpa, f.len);
                const start: u32 = @intCast(self.fcn_entries.items.len);
                for (0..f.len) |i| {
                    self.fcn_entries.appendAssumeCapacity(.{
                        .key = self.fcn_entries.items[f.start + i].key,
                        .val = kids[i],
                    });
                }
                break :blk try self.add_val(.{ .fcn_v = .{ .start = start, .len = f.len } });
            },
            else => unreachable,
        };
    }

    fn encode_ite_int(self: *Lowerer, cond: smt.Lit, t: LinExpr, e: LinExpr) SymError!SymValId {
        assert(@as(usize, t.start) + t.len <= self.lin_terms.items.len);
        assert(@as(usize, e.start) + e.len <= self.lin_terms.items.len);
        const av = try self.solver.new_int();
        const eq_t = try self.solver.mk_eq(
            &.{.{ .var_id = av, .coeff = 1 }},
            0,
            self.lin_slice(t),
            t.offset,
        );
        const eq_e = try self.solver.mk_eq(
            &.{.{ .var_id = av, .coeff = 1 }},
            0,
            self.lin_slice(e),
            e.offset,
        );
        try self.solver.add_clause(&.{ smt.neg(cond), eq_t });
        try self.solver.add_clause(&.{ cond, eq_e });
        return self.mk_int_var(av);
    }

    fn encode_ite_enum(self: *Lowerer, cond: smt.Lit, t: EnumVal, e: EnumVal) SymError!SymValId {
        assert(self.enums.vals.items.len > 0);
        const sv = try self.mk_enum_sym();
        const ev = self.vals.items[sv].enum_v;
        const eq_t = try self.encode_enum_eq(ev, t);
        const eq_e = try self.encode_enum_eq(ev, e);
        try self.solver.add_clause(&.{ smt.neg(cond), eq_t });
        try self.solver.add_clause(&.{ cond, eq_e });
        return sv;
    }

    /// Fresh unconstrained symbolic value matching the shape of `tmpl` (for sound out-of-domain
    /// fallback in symbolic `f[i]` or unguarded `CASE`).
    fn alloc_fresh_like(self: *Lowerer, tmpl: SymValId) SymError!SymValId {
        assert(tmpl < self.vals.items.len);
        return switch (self.vals.items[tmpl]) {
            .bool_v => self.mk_bool_val(try self.solver.new_bool()),
            .int_v => self.mk_int_var(try self.solver.new_int()),
            .enum_v => self.mk_enum_sym(),
            .tuple_v => |t| blk: {
                var kids: [max_fcn_dom]SymValId = undefined;
                if (t.len > max_fcn_dom) return error.Unsupported;
                for (0..t.len) |i| {
                    kids[i] = try self.alloc_fresh_prim(self.val_ids.items[t.start + i]);
                }
                const start: u32 = @intCast(self.val_ids.items.len);
                try self.val_ids.appendSlice(self.gpa, kids[0..t.len]);
                break :blk try self.add_val(.{ .tuple_v = .{ .start = start, .len = t.len } });
            },
            .record_v => |r| blk: {
                var flds: [max_fcn_dom]SymField = undefined;
                if (r.len > max_fcn_dom) return error.Unsupported;
                for (0..r.len) |i| {
                    const f = self.fields.items[r.start + i];
                    flds[i] = .{ .name = f.name, .val = try self.alloc_fresh_prim(f.val) };
                }
                const start: u32 = @intCast(self.fields.items.len);
                try self.fields.appendSlice(self.gpa, flds[0..r.len]);
                break :blk try self.add_val(.{ .record_v = .{ .start = start, .len = r.len } });
            },
            else => error.Unsupported,
        };
    }

    fn alloc_fresh_prim(self: *Lowerer, tmpl: SymValId) SymError!SymValId {
        assert(tmpl < self.vals.items.len);
        return switch (self.vals.items[tmpl]) {
            .bool_v => self.mk_bool_val(try self.solver.new_bool()),
            .int_v => self.mk_int_var(try self.solver.new_int()),
            .enum_v => self.mk_enum_sym(),
            else => error.Unsupported,
        };
    }

    // ---------------------------------------------------------------- Set membership encoding

    /// Iterative set membership `x \in S` (never enumerates `1..10^9`, `Nat`, `Int`, `[D -> R]`).
    fn encode_in_set(self: *Lowerer, x: SymValId, set_id: SymValId) SymError!smt.Lit {
        assert(x < self.vals.items.len and set_id < self.vals.items.len);
        return switch (self.vals.items[set_id]) {
            .set_const => |sv| self.encode_in_const_set(x, sv),
            .set_interval => |iv| self.encode_in_sym_interval(x, iv.lo, iv.hi),
            .set_enum => |r| blk: {
                var disj: std.ArrayList(smt.Lit) = .empty;
                defer disj.deinit(self.gpa);
                for (0..r.len) |i| {
                    try disj.append(
                        self.gpa,
                        try self.encode_eq(x, self.val_ids.items[r.start + i]),
                    );
                }
                break :blk try self.solver.mk_or(disj.items);
            },
            .set_bin => |sb| blk: {
                const la = try self.encode_in_set_flat(x, sb.a);
                const lb = try self.encode_in_set_flat(x, sb.b);
                break :blk switch (sb.kind) {
                    .cup => try self.solver.mk_or(&.{ la, lb }),
                    .cap => try self.solver.mk_and(&.{ la, lb }),
                    .diff => try self.solver.mk_and(&.{ la, smt.neg(lb) }),
                };
            },
            .set_rec => |rs| self.encode_in_sym_rec(x, rs),
            .set_fcn => |sf| self.encode_in_sym_fcn_set(x, sf.dom, sf.range),
            .set_cross => |cr| self.encode_in_sym_cross(x, cr),
            else => error.Unsupported,
        };
    }

    fn encode_in_sym_interval(
        self: *Lowerer,
        x: SymValId,
        lo_id: SymValId,
        hi_id: SymValId,
    ) SymError!smt.Lit {
        assert(x < self.vals.items.len and lo_id < self.vals.items.len);
        assert(hi_id < self.vals.items.len);
        if (self.vals.items[x] != .int_v) return smt.lit_false;
        if (self.vals.items[lo_id] != .int_v or self.vals.items[hi_id] != .int_v) {
            return error.Unsupported;
        }
        const vx = self.vals.items[x].int_v;
        const vlo = self.vals.items[lo_id].int_v;
        const vhi = self.vals.items[hi_id].int_v;
        const ge = try self.solver.mk_ge(
            self.lin_slice(vx),
            vx.offset,
            self.lin_slice(vlo),
            vlo.offset,
        );
        const le = try self.solver.mk_le(
            self.lin_slice(vx),
            vx.offset,
            self.lin_slice(vhi),
            vhi.offset,
        );
        return self.solver.mk_and(&.{ ge, le });
    }

    fn encode_in_sym_rec(self: *Lowerer, x: SymValId, rs: Range) SymError!smt.Lit {
        assert(x < self.vals.items.len);
        assert(@as(usize, rs.start) + rs.len <= self.fields.items.len);
        if (self.vals.items[x] != .record_v) return smt.lit_false;
        const xr = self.vals.items[x].record_v;
        if (xr.len != rs.len) return smt.lit_false;
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (0..rs.len) |i| {
            const fx = self.fields.items[xr.start + i];
            const fs = self.fields.items[rs.start + i];
            if (fx.name != fs.name) return smt.lit_false;
            try conj.append(self.gpa, try self.encode_in_set_flat(fx.val, fs.val));
        }
        return self.solver.mk_and(conj.items);
    }

    fn encode_in_sym_cross(self: *Lowerer, x: SymValId, cr: Range) SymError!smt.Lit {
        assert(x < self.vals.items.len);
        assert(@as(usize, cr.start) + cr.len <= self.val_ids.items.len);
        if (self.vals.items[x] != .tuple_v) return smt.lit_false;
        const xt = self.vals.items[x].tuple_v;
        if (xt.len != cr.len) return smt.lit_false;
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (0..cr.len) |i| {
            try conj.append(self.gpa, try self.encode_in_set_flat(
                self.val_ids.items[xt.start + i],
                self.val_ids.items[cr.start + i],
            ));
        }
        return self.solver.mk_and(conj.items);
    }

    fn encode_in_set_flat(self: *Lowerer, x: SymValId, set_id: SymValId) SymError!smt.Lit {
        assert(x < self.vals.items.len and set_id < self.vals.items.len);
        return switch (self.vals.items[set_id]) {
            .set_const => |sv| self.encode_in_const_set_flat(x, sv),
            .set_interval => |iv| blk: {
                if (self.vals.items[x] != .int_v) break :blk smt.lit_false;
                const vx = self.vals.items[x].int_v;
                const vlo = self.vals.items[iv.lo].int_v;
                const vhi = self.vals.items[iv.hi].int_v;
                const ge = try self.solver.mk_ge(
                    self.lin_slice(vx),
                    vx.offset,
                    self.lin_slice(vlo),
                    vlo.offset,
                );
                const le = try self.solver.mk_le(
                    self.lin_slice(vx),
                    vx.offset,
                    self.lin_slice(vhi),
                    vhi.offset,
                );
                break :blk try self.solver.mk_and(&.{ ge, le });
            },
            .set_enum => |r| blk: {
                var disj: std.ArrayList(smt.Lit) = .empty;
                defer disj.deinit(self.gpa);
                for (0..r.len) |i| {
                    try disj.append(
                        self.gpa,
                        try self.encode_eq(x, self.val_ids.items[r.start + i]),
                    );
                }
                break :blk try self.solver.mk_or(disj.items);
            },
            else => error.Unsupported,
        };
    }

    fn encode_in_sym_fcn_set(
        self: *Lowerer,
        x: SymValId,
        dom_id: SymValId,
        rng_id: SymValId,
    ) SymError!smt.Lit {
        assert(x < self.vals.items.len and dom_id < self.vals.items.len);
        var dom_elems: std.ArrayList(ValueId) = .empty;
        defer dom_elems.deinit(self.gpa);
        if (!try self.extract_const_domain(dom_id, &dom_elems)) return error.Unsupported;
        return self.encode_fcn_members_in_range(x, dom_elems.items, rng_id);
    }

    fn extract_const_domain(
        self: *Lowerer,
        dom_id: SymValId,
        out: *std.ArrayList(ValueId),
    ) SymError!bool {
        assert(dom_id < self.vals.items.len);
        switch (self.vals.items[dom_id]) {
            .set_const => |sv| return collect_small_set(self.gpa, self.env, sv, max_fcn_dom, out),
            .set_interval => |iv| {
                const lo = self.vals.items[iv.lo];
                const hi = self.vals.items[iv.hi];
                if (lo != .int_v or hi != .int_v or lo.int_v.len != 0 or hi.int_v.len != 0) {
                    return false;
                }
                if (hi.int_v.offset < lo.int_v.offset) return true;
                const cnt = hi.int_v.offset - lo.int_v.offset + 1;
                if (cnt > max_fcn_dom) return false;
                var cur = lo.int_v.offset;
                while (cur <= hi.int_v.offset) : (cur += 1) {
                    const iv_id = self.env.pool.mk_int_in(.perm, @intCast(cur)) catch
                        return error.EvalFailed;
                    try out.append(self.gpa, iv_id);
                }
                return true;
            },
            .set_enum => |r| {
                if (r.len > max_fcn_dom) return false;
                var raw: [max_fcn_dom]ValueId = undefined;
                for (0..r.len) |i| {
                    raw[i] = self.try_const_value_of(self.val_ids.items[r.start + i]) orelse
                        return false;
                }
                const sv = self.env.pool.mk_set(raw[0..r.len]) catch return error.EvalFailed;
                return collect_small_set(self.gpa, self.env, sv, max_fcn_dom, out);
            },
            else => return false,
        }
    }

    fn try_const_value_of(self: *Lowerer, id: SymValId) ?ValueId {
        assert(id < self.vals.items.len);
        return switch (self.vals.items[id]) {
            .bool_v => |l| if (l == smt.lit_true)
                self.env.pool.mk_bool(true)
            else if (l == smt.lit_false)
                self.env.pool.mk_bool(false)
            else
                null,
            .int_v => |le| if (le.len == 0 and le.offset >= std.math.minInt(i64) and
                le.offset <= std.math.maxInt(i64))
                self.env.pool.mk_int_in(.perm, @intCast(le.offset)) catch null
            else
                null,
            .enum_v => |ev| switch (ev) {
                .constant => |c| self.enums.vals.items[c],
                .sym => null,
            },
            else => null,
        };
    }

    fn encode_fcn_members_in_range(
        self: *Lowerer,
        x: SymValId,
        dom: []const ValueId,
        rng_id: SymValId,
    ) SymError!smt.Lit {
        assert(x < self.vals.items.len);
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        switch (self.vals.items[x]) {
            .tuple_v => |t| {
                if (t.len != dom.len or (dom.len > 0 and !self.env.pool.is_one_to_n(dom))) {
                    return smt.lit_false;
                }
                for (0..t.len) |i| {
                    try conj.append(
                        self.gpa,
                        try self.encode_in_set_flat(self.val_ids.items[t.start + i], rng_id),
                    );
                }
            },
            .record_v => |r| {
                if (r.len != dom.len) return smt.lit_false;
                for (0..r.len) |i| {
                    if (self.env.pool.tag(dom[i]) != .str_v) return smt.lit_false;
                    if (self.env.pool.str_of(dom[i]) != self.fields.items[r.start + i].name) {
                        return smt.lit_false;
                    }
                    try conj.append(
                        self.gpa,
                        try self.encode_in_set_flat(self.fields.items[r.start + i].val, rng_id),
                    );
                }
            },
            .fcn_v => |f| {
                if (f.len != dom.len) return smt.lit_false;
                for (0..f.len) |i| {
                    const fe = self.fcn_entries.items[f.start + i];
                    const same = self.env.pool.value_eq(fe.key, dom[i]) catch
                        return error.EvalFailed;
                    if (!same) return smt.lit_false;
                    try conj.append(self.gpa, try self.encode_in_set_flat(fe.val, rng_id));
                }
            },
            else => return smt.lit_false,
        }
        return self.solver.mk_and(conj.items);
    }

    fn encode_in_const_set(self: *Lowerer, x: SymValId, sv: ValueId) SymError!smt.Lit {
        assert(x < self.vals.items.len and sv != none_val);
        const e = self.env.pool.get(sv);
        return switch (e.tag) {
            .inf_nat, .inf_int, .interval, .set_enum => self.encode_in_const_scalar(x, sv),
            .rec_set => self.encode_in_const_rec(x, sv, e.n),
            .fcn_set => blk: {
                var dom: std.ArrayList(ValueId) = .empty;
                defer dom.deinit(self.gpa);
                if (!try collect_small_set(self.gpa, self.env, e.a, max_fcn_dom, &dom)) {
                    return error.Unsupported;
                }
                const rng_sym = try self.add_val(.{ .set_const = e.b });
                break :blk try self.encode_fcn_members_in_range(x, dom.items, rng_sym);
            },
            .cross => self.encode_in_const_cross(x, sv, e.n),
            .cup => try self.solver.mk_or(&.{
                try self.encode_in_const_set_flat(x, e.a),
                try self.encode_in_const_set_flat(x, e.b),
            }),
            .cap => try self.solver.mk_and(&.{
                try self.encode_in_const_set_flat(x, e.a),
                try self.encode_in_const_set_flat(x, e.b),
            }),
            .diff => try self.solver.mk_and(&.{
                try self.encode_in_const_set_flat(x, e.a),
                smt.neg(try self.encode_in_const_set_flat(x, e.b)),
            }),
            else => error.Unsupported,
        };
    }

    fn encode_in_const_scalar(self: *Lowerer, x: SymValId, sv: ValueId) SymError!smt.Lit {
        assert(x < self.vals.items.len and sv != none_val);
        const e = self.env.pool.get(sv);
        return switch (e.tag) {
            .inf_nat => blk: {
                if (self.vals.items[x] != .int_v) break :blk smt.lit_false;
                const vx = self.vals.items[x].int_v;
                break :blk try self.solver.mk_ge(self.lin_slice(vx), vx.offset, &.{}, 0);
            },
            .inf_int => if (self.vals.items[x] == .int_v) smt.lit_true else smt.lit_false,
            .interval => blk: {
                if (self.vals.items[x] != .int_v) break :blk smt.lit_false;
                const lo = e.i;
                const hi = self.env.pool.interval_hi(sv);
                if (hi < lo) break :blk smt.lit_false;
                const vx = self.vals.items[x].int_v;
                const ge = try self.solver.mk_ge(self.lin_slice(vx), vx.offset, &.{}, lo);
                const le = try self.solver.mk_le(self.lin_slice(vx), vx.offset, &.{}, hi);
                break :blk try self.solver.mk_and(&.{ ge, le });
            },
            .set_enum => blk: {
                var disj: std.ArrayList(smt.Lit) = .empty;
                defer disj.deinit(self.gpa);
                for (0..e.n) |i| {
                    const kv = self.env.pool.kid(sv, @intCast(i));
                    const elem_sv = try self.sym_from_const_value(kv);
                    try disj.append(self.gpa, try self.encode_eq(x, elem_sv));
                }
                break :blk try self.solver.mk_or(disj.items);
            },
            else => unreachable,
        };
    }

    fn encode_in_const_rec(self: *Lowerer, x: SymValId, sv: ValueId, n: u32) SymError!smt.Lit {
        assert(x < self.vals.items.len and sv != none_val);
        if (self.vals.items[x] != .record_v) return smt.lit_false;
        const xr = self.vals.items[x].record_v;
        if (xr.len != n) return smt.lit_false;
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (0..n) |i| {
            const nm = self.env.pool.kid(sv, @intCast(i));
            const fset = self.env.pool.kid(sv, n + @as(u32, @intCast(i)));
            const fx = self.fields.items[xr.start + i];
            if (fx.name != nm) return smt.lit_false;
            try conj.append(self.gpa, try self.encode_in_const_set_flat(fx.val, fset));
        }
        return self.solver.mk_and(conj.items);
    }

    fn encode_in_const_cross(self: *Lowerer, x: SymValId, sv: ValueId, n: u32) SymError!smt.Lit {
        assert(x < self.vals.items.len and sv != none_val);
        if (self.vals.items[x] != .tuple_v) return smt.lit_false;
        const xt = self.vals.items[x].tuple_v;
        if (xt.len != n) return smt.lit_false;
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (0..n) |i| {
            const fset = self.env.pool.kid(sv, @intCast(i));
            try conj.append(
                self.gpa,
                try self.encode_in_const_set_flat(self.val_ids.items[xt.start + i], fset),
            );
        }
        return self.solver.mk_and(conj.items);
    }

    fn encode_in_const_set_flat(self: *Lowerer, x: SymValId, sv: ValueId) SymError!smt.Lit {
        assert(x < self.vals.items.len and sv != none_val);
        const e = self.env.pool.get(sv);
        return switch (e.tag) {
            .inf_nat => blk: {
                if (self.vals.items[x] != .int_v) break :blk smt.lit_false;
                const vx = self.vals.items[x].int_v;
                break :blk try self.solver.mk_ge(self.lin_slice(vx), vx.offset, &.{}, 0);
            },
            .inf_int => if (self.vals.items[x] == .int_v) smt.lit_true else smt.lit_false,
            .interval => blk: {
                if (self.vals.items[x] != .int_v) break :blk smt.lit_false;
                const lo = e.i;
                const hi = self.env.pool.interval_hi(sv);
                if (hi < lo) break :blk smt.lit_false;
                const vx = self.vals.items[x].int_v;
                const ge = try self.solver.mk_ge(self.lin_slice(vx), vx.offset, &.{}, lo);
                const le = try self.solver.mk_le(self.lin_slice(vx), vx.offset, &.{}, hi);
                break :blk try self.solver.mk_and(&.{ ge, le });
            },
            .set_enum => blk: {
                var disj: std.ArrayList(smt.Lit) = .empty;
                defer disj.deinit(self.gpa);
                for (0..e.n) |i| {
                    const kv = self.env.pool.kid(sv, @intCast(i));
                    const elem_sv = try self.sym_from_const_scalar(kv);
                    try disj.append(self.gpa, try self.encode_eq(x, elem_sv));
                }
                break :blk try self.solver.mk_or(disj.items);
            },
            else => error.Unsupported,
        };
    }

    // ---------------------------------------------------------------- Bindings & Frame Machine

    fn push_bind(self: *Lowerer, b: SymBind) SymError!u32 {
        assert(self.binds.items.len < invalid);
        const id: u32 = @intCast(self.binds.items.len);
        try self.binds.append(self.gpa, b);
        assert(self.binds.items[id].name == b.name);
        return id;
    }

    fn lookup_bind(self: *const Lowerer, head: u32, name: StrId) ?SymBind {
        assert(name != invalid);
        var cur = head;
        var guard: u32 = 0;
        while (cur != invalid) : (guard += 1) {
            assert(guard <= self.binds.items.len);
            const b = self.binds.items[cur];
            if (b.name == name) return b;
            cur = b.next;
        }
        return null;
    }

    fn push_frame(self: *Lowerer, f: Frame) SymError!void {
        if (self.frames.items.len >= max_lower_frames) return error.Unsupported;
        try self.frames.append(self.gpa, f);
        assert(self.frames.items.len <= max_lower_frames);
    }

    fn lower_pred(
        self: *Lowerer,
        node: NodeId,
        env_id: u32,
        cur: []const SymValId,
        nxt: ?[]const SymValId,
        pol: Polarity,
        step: u32,
        record_skolems: bool,
    ) SymError!smt.Lit {
        assert(node != invalid and cur.len == self.env.var_count());
        const sv = try self.lower_expr(node, env_id, cur, nxt, pol, step, record_skolems);
        if (self.vals.items[sv] != .bool_v) return error.Unsupported;
        return self.vals.items[sv].bool_v;
    }

    fn lower_expr(
        self: *Lowerer,
        node: NodeId,
        env_id: u32,
        cur: []const SymValId,
        nxt: ?[]const SymValId,
        pol: Polarity,
        step: u32,
        record_skolems: bool,
    ) SymError!SymValId {
        assert(node != invalid and env_id < self.env.cells.items.len);
        self.frames.clearRetainingCapacity();
        self.vstack.clearRetainingCapacity();
        self.active_defs.clearRetainingCapacity();
        self.cur_state = cur;
        self.nxt_state = nxt;
        self.cur_step = step;
        self.record_skolems = record_skolems;
        self.used_skolem = false;
        try self.push_frame(.{
            .kind = .eval_node,
            .node = node,
            .env = env_id,
            .bind = invalid,
            .pol = pol,
            .primed = false,
        });
        var steps: u32 = 0;
        while (self.frames.items.len > 0) : (steps += 1) {
            if (steps >= max_lower_steps) return error.Unsupported;
            try self.step_frame();
        }
        assert(self.vstack.items.len == 1);
        return self.vstack.pop().?;
    }

    fn step_frame(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        const f = self.frames.items[self.frames.items.len - 1];
        switch (f.kind) {
            .eval_node => {
                _ = self.frames.pop();
                try self.eval_node(f);
            },
            .not_op => try self.step_not(),
            .and_seq, .or_seq => try self.step_bool_seq(),
            .imp_step => try self.step_imp(),
            .eqv_step => try self.step_eqv(),
            .cmp_step => try self.step_cmp(),
            .neg_op => try self.step_neg(),
            .arith_step => try self.step_arith(),
            .in_step => try self.step_in(),
            .unchanged_step => try self.step_unchanged(),
            .box_act_step, .angle_act_step => try self.step_box_angle(),
            .if_step => try self.step_if(),
            .case_step => try self.step_case(),
            .tuple_step, .set_enum_step, .cross_step => try self.step_list_build(),
            .record_step, .rec_set_step => try self.step_record_build(),
            .set_bin_step => try self.step_set_bin(),
            .fcn_set_step => try self.step_fcn_set(),
            .fcn_def_step => try self.step_fcn_def(),
            .fcn_apply_step => try self.step_fcn_apply(),
            .field_access_step => try self.step_field_access(),
            .except_step => try self.step_except(),
            .quant_finite_step => try self.step_quant_finite(),
            .quant_skolem_step => try self.step_quant_skolem(),
            .domain_step => try self.step_domain(),
            .builtin_step => try self.step_builtin(),
            .restore_ctx => {
                _ = self.frames.pop();
                assert(self.active_defs.items.len == f.a);
                if (f.b != 0) _ = self.active_defs.pop();
            },
        }
    }

    fn eval_node(self: *Lowerer, f: Frame) SymError!void {
        assert(f.node != invalid and f.env < self.env.cells.items.len);
        switch (self.env.node(f.node)) {
            .bool_lit => |b| try self.vstack.append(
                self.gpa,
                try self.mk_bool_val(if (b) smt.lit_true else smt.lit_false),
            ),
            .int_lit => |x| try self.vstack.append(self.gpa, try self.mk_int_const(x)),
            .str_lit => |sid| {
                const sv = self.env.pool.mk_str(sid) catch return error.EvalFailed;
                const code = try self.enums.intern_val(self.gpa, self.env, sv);
                const ev = try self.add_val(.{ .enum_v = .{ .constant = code } });
                try self.vstack.append(self.gpa, ev);
            },
            .at_val => {
                const b = self.lookup_bind(f.bind, eval.at_name) orelse return error.Unsupported;
                if (b.kind != .val) return error.Unsupported;
                try self.vstack.append(self.gpa, b.a);
            },
            .ident => |id| try self.eval_call(id.name, id.module_alias, &.{}, f),
            .apply => |ap| try self.eval_call(
                ap.op_name,
                ap.module_alias,
                self.env.node_ids(ap.args),
                f,
            ),
            .op => |o| try self.eval_op(o.kind, o.args, f),
            .let_in => |li| try self.eval_let(li, f),
            .quant => |q| try self.eval_quant(q, f),
            .fcn_def => |fd| try self.eval_fcn_def(fd, f),
            .label => |lb| try self.push_eval(lb.body, f.env, f.bind, f.pol, f.primed),
            .if_expr,
            .case_expr,
            .record,
            .record_set,
            .fcn_apply,
            .field_access,
            .except,
            => try self.eval_node_compound(f),
            else => try self.eval_const_fallback(f),
        }
    }

    fn push_eval(
        self: *Lowerer,
        nid: NodeId,
        env_id: u32,
        bind_id: u32,
        pol: Polarity,
        primed: bool,
    ) SymError!void {
        assert(nid != invalid and env_id < self.env.cells.items.len);
        try self.push_frame(.{
            .kind = .eval_node,
            .node = nid,
            .env = env_id,
            .bind = bind_id,
            .pol = pol,
            .primed = primed,
        });
    }

    fn eval_node_compound(self: *Lowerer, f: Frame) SymError!void {
        assert(f.node != invalid and f.env < self.env.cells.items.len);
        const base: u32 = @intCast(self.vstack.items.len);
        switch (self.env.node(f.node)) {
            .if_expr => |ie| {
                try self.push_frame(.{
                    .kind = .if_step,
                    .node = f.node,
                    .env = f.env,
                    .bind = f.bind,
                    .pol = f.pol,
                    .primed = f.primed,
                });
                try self.push_eval(ie.cond, f.env, f.bind, .both, f.primed);
            },
            .case_expr => try self.push_frame(.{
                .kind = .case_step,
                .node = f.node,
                .env = f.env,
                .bind = f.bind,
                .pol = .both,
                .primed = f.primed,
                .a = base,
            }),
            .record, .record_set => |rs| try self.push_frame(.{
                .kind = if (self.env.node(f.node) == .record) .record_step else .rec_set_step,
                .node = f.node,
                .env = f.env,
                .bind = f.bind,
                .pol = .both,
                .primed = f.primed,
                .a = rs.start,
                .b = rs.len,
                .c = base,
            }),
            .fcn_apply => |fa| {
                try self.push_frame(.{
                    .kind = .fcn_apply_step,
                    .node = f.node,
                    .env = f.env,
                    .bind = f.bind,
                    .pol = .both,
                    .primed = f.primed,
                    .a = base,
                });
                try self.push_eval(fa.fcn, f.env, f.bind, .both, f.primed);
            },
            .field_access => |fa| {
                try self.push_frame(.{ .kind = .field_access_step, .node = f.node, .a = fa.field });
                try self.push_eval(fa.rec, f.env, f.bind, .both, f.primed);
            },
            .except => |ex| {
                try self.push_frame(.{
                    .kind = .except_step,
                    .node = f.node,
                    .env = f.env,
                    .bind = f.bind,
                    .pol = .both,
                    .primed = f.primed,
                });
                try self.push_eval(ex.base, f.env, f.bind, .both, f.primed);
            },
            else => unreachable,
        }
    }

    fn eval_const_fallback(self: *Lowerer, f: Frame) SymError!void {
        assert(f.node != invalid and f.env < self.env.cells.items.len);
        if (f.bind != invalid) return error.Unsupported;
        const lvl = self.env.node_level_in_env(f.node, f.env) catch return error.Unsupported;
        if (lvl != 0) return error.Unsupported;
        defer self.env.reset_scratch();
        const cv = self.env.eval_const_bounded(
            f.node,
            f.env,
            true,
            const_eval_budget,
        ) catch return error.Unsupported;
        const perm = self.env.pool.promote_keep_lazy(cv) catch return error.Unsupported;
        try self.vstack.append(self.gpa, try self.sym_from_const_value(perm));
    }

    fn eval_let(self: *Lowerer, li: anytype, f: Frame) SymError!void {
        assert(f.env < self.env.cells.items.len);
        if (li.insts.len > 0) return error.Unsupported;
        var bhead = f.bind;
        const defs = ast.AstStore.get_slice(DefId, &self.env.store.def_ids, li.defs);
        for (defs) |did| {
            const d = self.env.def_of(did);
            if (d.is_recursive or d.inst_id != invalid or d.body == invalid) {
                return error.Unsupported;
            }
            bhead = try self.push_bind(.{
                .kind = .let_def,
                .name = d.name,
                .next = bhead,
                .a = did,
                .b = f.env,
                .c = bhead,
            });
        }
        try self.push_frame(.{
            .kind = .eval_node,
            .node = li.body,
            .env = f.env,
            .bind = bhead,
            .pol = f.pol,
            .primed = f.primed,
        });
    }

    fn eval_call(
        self: *Lowerer,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
        f: Frame,
    ) SymError!void {
        assert(name != invalid and f.env < self.env.cells.items.len);
        if (alias == invalid) {
            if (self.lookup_bind(f.bind, name)) |lb| {
                return self.eval_local_bind(lb, args, f);
            }
        }
        const res = self.env.resolve_ref(name, alias, f.env, args) catch return error.Unsupported;
        const rest = args[res.skip..];
        switch (res.kind) {
            .local => return self.eval_env_cell(res.cell, rest, f),
            .value => {
                if (rest.len != 0) return error.Unsupported;
                try self.vstack.append(self.gpa, try self.sym_from_const_value(res.node));
            },
            .expr => {
                if (rest.len != 0) return error.Unsupported;
                try self.push_frame(.{
                    .kind = .eval_node,
                    .node = res.node,
                    .env = res.env,
                    .bind = invalid,
                    .pol = f.pol,
                    .primed = f.primed,
                });
            },
            .builtin => return self.eval_builtin(res.builtin, rest, f),
            .sym => return self.eval_sym(res, rest, alias != invalid, f),
            else => return error.Unsupported,
        }
    }

    fn eval_local_bind(self: *Lowerer, lb: SymBind, args: []const NodeId, f: Frame) SymError!void {
        assert(lb.name != invalid);
        switch (lb.kind) {
            .val => {
                if (args.len != 0) return error.Unsupported;
                try self.vstack.append(self.gpa, lb.a);
            },
            .thunk => {
                if (args.len != 0) return error.Unsupported;
                try self.push_frame(.{
                    .kind = .eval_node,
                    .node = lb.a,
                    .env = lb.b,
                    .bind = lb.c,
                    .pol = f.pol,
                    .primed = f.primed,
                });
            },
            .let_def => return self.inline_def(lb.a, lb.b, lb.c, args, f),
        }
    }

    fn eval_env_cell(self: *Lowerer, cell_id: u32, args: []const NodeId, f: Frame) SymError!void {
        assert(cell_id < self.env.cells.items.len);
        const c = self.env.cells.items[cell_id];
        switch (c.kind) {
            .val => {
                if (args.len != 0) return error.Unsupported;
                try self.vstack.append(self.gpa, try self.sym_from_const_value(c.a));
            },
            .thunk => {
                if (args.len != 0) return error.Unsupported;
                try self.push_frame(.{
                    .kind = .eval_node,
                    .node = c.a,
                    .env = c.b,
                    .bind = invalid,
                    .pol = f.pol,
                    .primed = f.primed,
                });
            },
            .let_val, .op_let, .op_def => return self.inline_def(c.a, c.b, invalid, args, f),
            else => return error.Unsupported,
        }
    }

    fn eval_sym(
        self: *Lowerer,
        res: eval.ModelEnv.Res,
        args: []const NodeId,
        qualified: bool,
        f: Frame,
    ) SymError!void {
        assert(res.kind == .sym);
        switch (res.sym.kind) {
            .variable => {
                if (args.len != 0) return error.Unsupported;
                const vi = self.env.var_index.get(res.name) orelse return error.Unsupported;
                const st = if (f.primed)
                    (self.nxt_state orelse return error.Unsupported)
                else
                    self.cur_state;
                try self.vstack.append(self.gpa, st[vi]);
            },
            .constant => {
                const ov = self.env.const_vals.get(res.name) orelse return error.Unsupported;
                if (ov.val != none_val and args.len == 0) {
                    try self.vstack.append(self.gpa, try self.sym_from_const_value(ov.val));
                    return;
                }
                if (ov.def != invalid) {
                    const denv = self.env.scopes.items[self.env.over_scope(ov)].root;
                    return self.inline_def(ov.def, denv, invalid, args, f);
                }
                return error.Unsupported;
            },
            .def => {
                var did = res.sym.id;
                var denv = self.env.scopes.items[res.scope].root;
                if (self.env.def_over.get(did)) |ov| {
                    const not_root = self.env.scope_of(f.env) != self.env.root_scope;
                    const skip = (ov.root_only and not_root) or (ov.skip_qualified and qualified);
                    if (!skip) {
                        if (ov.val != none_val) {
                            try self.vstack.append(self.gpa, try self.sym_from_const_value(ov.val));
                            return;
                        }
                        if (ov.def != invalid) {
                            did = ov.def;
                            denv = self.env.scopes.items[self.env.over_scope(ov)].root;
                        } else return error.Unsupported;
                    }
                }
                return self.inline_def(did, denv, invalid, args, f);
            },
            else => return error.Unsupported,
        }
    }

    fn inline_def(
        self: *Lowerer,
        did: DefId,
        denv: u32,
        dbind: u32,
        args: []const NodeId,
        f: Frame,
    ) SymError!void {
        assert(did < self.env.store.defs.items.len);
        const def = self.env.def_of(did);
        if (def.is_recursive or def.inst_id != invalid or def.body == invalid) {
            return error.Unsupported;
        }
        const params = self.env.def_params(did);
        if (params.len != args.len) return error.Unsupported;
        if (self.active_defs.items.len >= max_call_depth) return error.Unsupported;
        for (self.active_defs.items) |ad| {
            if (ad == did) return error.Unsupported;
        }
        var bhead = dbind;
        for (params, args) |prm, arg_node| {
            if (prm.arity != 0) return error.Unsupported;
            bhead = try self.push_bind(.{
                .kind = .thunk,
                .name = prm.name,
                .next = bhead,
                .a = arg_node,
                .b = f.env,
                .c = f.bind,
            });
        }
        try self.active_defs.append(self.gpa, did);
        try self.push_frame(.{
            .kind = .restore_ctx,
            .a = @intCast(self.active_defs.items.len),
            .b = 1,
        });
        try self.push_frame(.{
            .kind = .eval_node,
            .node = def.body,
            .env = denv,
            .bind = bhead,
            .pol = f.pol,
            .primed = f.primed,
        });
    }

    fn eval_builtin(self: *Lowerer, bi: u32, args: []const NodeId, f: Frame) SymError!void {
        assert(bi < stdlib.table.len);
        const bid = stdlib.table[bi].info.id;
        switch (bid) {
            .boolean_set => {
                if (args.len != 0) return error.Unsupported;
                const raw = self.env.pool.mk_set(&.{
                    self.env.pool.mk_bool(false),
                    self.env.pool.mk_bool(true),
                }) catch return error.EvalFailed;
                const bs = self.env.pool.promote(raw) catch return error.EvalFailed;
                try self.vstack.append(self.gpa, try self.add_val(.{ .set_const = bs }));
            },
            .nat => {
                if (args.len != 0) return error.Unsupported;
                const ns = self.env.pool.mk_inf(.inf_nat) catch return error.EvalFailed;
                try self.vstack.append(self.gpa, try self.add_val(.{ .set_const = ns }));
            },
            .int_set => {
                if (args.len != 0) return error.Unsupported;
                const is = self.env.pool.mk_inf(.inf_int) catch return error.EvalFailed;
                try self.vstack.append(self.gpa, try self.add_val(.{ .set_const = is }));
            },
            .len, .head, .tail, .cardinality => {
                if (args.len != 1) return error.Unsupported;
                try self.push_frame(.{ .kind = .builtin_step, .a = bi });
                try self.push_frame(.{
                    .kind = .eval_node,
                    .node = args[0],
                    .env = f.env,
                    .bind = f.bind,
                    .pol = .both,
                    .primed = f.primed,
                });
            },
            else => return self.eval_const_fallback(f),
        }
    }

    fn step_builtin(self: *Lowerer) SymError!void {
        const f = self.frames.pop().?;
        assert(f.a < stdlib.table.len);
        const arg = self.vstack.pop().?;
        const bid = stdlib.table[f.a].info.id;
        switch (bid) {
            .len => {
                if (self.vals.items[arg] != .tuple_v) return error.Unsupported;
                try self.vstack.append(
                    self.gpa,
                    try self.mk_int_const(self.vals.items[arg].tuple_v.len),
                );
            },
            .head => {
                if (self.vals.items[arg] != .tuple_v) return error.Unsupported;
                const t = self.vals.items[arg].tuple_v;
                if (t.len == 0) return error.Unsupported;
                try self.vstack.append(self.gpa, self.val_ids.items[t.start]);
            },
            .tail => {
                if (self.vals.items[arg] != .tuple_v) return error.Unsupported;
                const t = self.vals.items[arg].tuple_v;
                if (t.len == 0) return error.Unsupported;
                try self.vstack.append(self.gpa, try self.add_val(.{
                    .tuple_v = .{ .start = t.start + 1, .len = t.len - 1 },
                }));
            },
            .cardinality => {
                if (self.vals.items[arg] != .set_const) return error.Unsupported;
                const sz = self.env.pool.known_size(self.vals.items[arg].set_const);
                if (sz < 0) return error.Unsupported;
                try self.vstack.append(self.gpa, try self.mk_int_const(sz));
            },
            else => return error.Unsupported,
        }
    }

    // ---------------------------------------------------------------- Operator dispatch & steps

    fn push_unary_op(
        self: *Lowerer,
        fk: FrameKind,
        arg: NodeId,
        f: Frame,
        pol: Polarity,
    ) SymError!void {
        assert(arg != invalid and f.env < self.env.cells.items.len);
        try self.push_frame(.{ .kind = fk });
        try self.push_eval(arg, f.env, f.bind, pol, f.primed);
    }

    fn push_bin_op(
        self: *Lowerer,
        fk: FrameKind,
        args: []const NodeId,
        f: Frame,
        pol_l: Polarity,
        pol_r: Polarity,
        a: u32,
    ) SymError!void {
        assert(args.len == 2 and f.env < self.env.cells.items.len);
        try self.push_frame(.{
            .kind = fk,
            .node = args[1],
            .env = f.env,
            .bind = f.bind,
            .pol = pol_r,
            .primed = f.primed,
            .a = a,
        });
        try self.push_eval(args[0], f.env, f.bind, pol_l, f.primed);
    }

    fn push_seq_op(
        self: *Lowerer,
        fk: FrameKind,
        args_r: ast.RangeSlice,
        f: Frame,
        pol: Polarity,
    ) SymError!void {
        assert(f.env < self.env.cells.items.len);
        try self.push_frame(.{
            .kind = fk,
            .env = f.env,
            .bind = f.bind,
            .pol = pol,
            .primed = f.primed,
            .a = args_r.start,
            .b = args_r.len,
            .c = @intCast(self.vstack.items.len),
        });
    }

    fn eval_op(self: *Lowerer, kind: ast.OpKind, args_r: ast.RangeSlice, f: Frame) SymError!void {
        const args = self.env.node_ids(args_r);
        assert(args.len < invalid);
        switch (kind) {
            .not_op => try self.push_unary_op(.not_op, args[0], f, f.pol.flip()),
            .and_op, .conj_list => try self.push_seq_op(.and_seq, args_r, f, f.pol),
            .or_op, .disj_list => try self.push_seq_op(.or_seq, args_r, f, f.pol),
            .imp => try self.push_bin_op(.imp_step, args, f, f.pol.flip(), f.pol, 0),
            .eqv => try self.push_bin_op(.eqv_step, args, f, .both, .both, 0),
            .eq, .ne, .lt, .le, .gt, .ge => {
                try self.push_bin_op(.cmp_step, args, f, .both, .both, @intFromEnum(kind));
            },
            .neg => try self.push_unary_op(.neg_op, args[0], f, .both),
            .add, .sub, .mul, .div_floor, .mod_op, .pow_op, .dot_dot => {
                try self.push_bin_op(.arith_step, args, f, .both, .both, @intFromEnum(kind));
            },
            .in_set, .not_in_set => {
                const neg_f: u32 = @intFromBool(kind == .not_in_set);
                try self.push_bin_op(.in_step, args, f, .both, .both, neg_f);
            },
            .prime => {
                if (f.primed) return error.Unsupported;
                try self.push_eval(args[0], f.env, f.bind, f.pol, true);
            },
            .unchanged => {
                try self.push_frame(.{
                    .kind = .unchanged_step,
                    .node = args[0],
                    .env = f.env,
                    .bind = f.bind,
                    .pol = .both,
                });
                try self.push_eval(args[0], f.env, f.bind, .both, false);
            },
            .box_act, .angle_act => {
                const fk: FrameKind = if (kind == .box_act) .box_act_step else .angle_act_step;
                try self.push_frame(.{
                    .kind = fk,
                    .node = args[1],
                    .env = f.env,
                    .bind = f.bind,
                    .pol = f.pol,
                });
                try self.push_eval(args[0], f.env, f.bind, f.pol, false);
            },
            .tuple => try self.push_seq_op(.tuple_step, args_r, f, .both),
            .set_enum => try self.push_seq_op(.set_enum_step, args_r, f, .both),
            .cross => try self.push_seq_op(.cross_step, args_r, f, .both),
            .cup, .cap, .set_diff => {
                const sbk: SetBinKind = switch (kind) {
                    .cup => .cup,
                    .cap => .cap,
                    .set_diff => .diff,
                    else => unreachable,
                };
                try self.push_bin_op(.set_bin_step, args, f, .both, .both, @intFromEnum(sbk));
            },
            .fcn_set => try self.push_bin_op(.fcn_set_step, args, f, .both, .both, 0),
            .domain => try self.push_unary_op(.domain_step, args[0], f, .both),
            else => return error.Unsupported,
        }
    }

    fn step_not(self: *Lowerer) SymError!void {
        _ = self.frames.pop();
        const v = self.vstack.pop().?;
        assert(v < self.vals.items.len);
        if (self.vals.items[v] != .bool_v) return error.Unsupported;
        try self.vstack.append(self.gpa, try self.mk_bool_val(smt.neg(self.vals.items[v].bool_v)));
    }

    fn step_bool_seq(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        const is_and = f.kind == .and_seq;
        if (f.step > 0) {
            const last = self.vals.items[self.vstack.items[self.vstack.items.len - 1]];
            if (last != .bool_v) return error.Unsupported;
            const short_lit = if (is_and) smt.lit_false else smt.lit_true;
            if (last.bool_v == short_lit) {
                self.vstack.items.len = f.c;
                _ = self.frames.pop();
                try self.vstack.append(self.gpa, try self.mk_bool_val(short_lit));
                return;
            }
        }
        if (f.step < f.b) {
            const nid = self.env.store.node_ids.items[f.a + f.step];
            f.step += 1;
            const fcopy = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = nid,
                .env = fcopy.env,
                .bind = fcopy.bind,
                .pol = fcopy.pol,
                .primed = fcopy.primed,
            });
            return;
        }
        const base = f.c;
        _ = self.frames.pop();
        self.lit_scratch.clearRetainingCapacity();
        for (self.vstack.items[base..]) |vid| {
            if (self.vals.items[vid] != .bool_v) return error.Unsupported;
            try self.lit_scratch.append(self.gpa, self.vals.items[vid].bool_v);
        }
        self.vstack.items.len = base;
        const out = if (is_and)
            try self.solver.mk_and(self.lit_scratch.items)
        else
            try self.solver.mk_or(self.lit_scratch.items);
        try self.vstack.append(self.gpa, try self.mk_bool_val(out));
    }

    fn step_imp(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        if (f.step == 0) {
            const lhs = self.vstack.pop().?;
            if (self.vals.items[lhs] != .bool_v) return error.Unsupported;
            const a = self.vals.items[lhs].bool_v;
            if (a == smt.lit_false) {
                _ = self.frames.pop();
                try self.vstack.append(self.gpa, try self.mk_bool_val(smt.lit_true));
                return;
            }
            f.lit = a;
            f.step = 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = fc.node,
                .env = fc.env,
                .bind = fc.bind,
                .pol = fc.pol,
                .primed = fc.primed,
            });
            return;
        }
        const a = f.lit;
        _ = self.frames.pop();
        const rhs = self.vstack.pop().?;
        if (self.vals.items[rhs] != .bool_v) return error.Unsupported;
        const out = try self.solver.mk_imp(a, self.vals.items[rhs].bool_v);
        try self.vstack.append(self.gpa, try self.mk_bool_val(out));
    }

    fn step_eqv(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        if (f.step == 0) {
            const lhs = self.vstack.pop().?;
            if (self.vals.items[lhs] != .bool_v) return error.Unsupported;
            f.lit = self.vals.items[lhs].bool_v;
            f.step = 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = fc.node,
                .env = fc.env,
                .bind = fc.bind,
                .pol = .both,
                .primed = fc.primed,
            });
            return;
        }
        const a = f.lit;
        _ = self.frames.pop();
        const rhs = self.vstack.pop().?;
        if (self.vals.items[rhs] != .bool_v) return error.Unsupported;
        const out = try self.solver.mk_iff(a, self.vals.items[rhs].bool_v);
        try self.vstack.append(self.gpa, try self.mk_bool_val(out));
    }

    fn step_cmp(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = fc.node,
                .env = fc.env,
                .bind = fc.bind,
                .pol = .both,
                .primed = fc.primed,
            });
            return;
        }
        const kind: ast.OpKind = @enumFromInt(f.a);
        _ = self.frames.pop();
        const rhs = self.vstack.pop().?;
        const lhs = self.vstack.pop().?;
        const lit = switch (kind) {
            .eq => try self.encode_eq(lhs, rhs),
            .ne => smt.neg(try self.encode_eq(lhs, rhs)),
            .lt, .le, .gt, .ge => blk: {
                if (self.vals.items[lhs] != .int_v or self.vals.items[rhs] != .int_v) {
                    return error.Unsupported;
                }
                const a = self.vals.items[lhs].int_v;
                const b = self.vals.items[rhs].int_v;
                const sa = self.lin_slice(a);
                const sb = self.lin_slice(b);
                break :blk switch (kind) {
                    .lt => try self.solver.mk_lt(sa, a.offset, sb, b.offset),
                    .le => try self.solver.mk_le(sa, a.offset, sb, b.offset),
                    .gt => try self.solver.mk_gt(sa, a.offset, sb, b.offset),
                    .ge => try self.solver.mk_ge(sa, a.offset, sb, b.offset),
                    else => unreachable,
                };
            },
            else => unreachable,
        };
        try self.vstack.append(self.gpa, try self.mk_bool_val(lit));
    }

    fn step_neg(self: *Lowerer) SymError!void {
        _ = self.frames.pop();
        const v = self.vstack.pop().?;
        assert(v < self.vals.items.len);
        if (self.vals.items[v] != .int_v) return error.Unsupported;
        try self.vstack.append(self.gpa, try self.lin_scale(self.vals.items[v].int_v, -1));
    }

    fn step_arith(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = fc.node,
                .env = fc.env,
                .bind = fc.bind,
                .pol = .both,
                .primed = fc.primed,
            });
            return;
        }
        const kind: ast.OpKind = @enumFromInt(f.a);
        _ = self.frames.pop();
        const rhs = self.vstack.pop().?;
        const lhs = self.vstack.pop().?;
        if (self.vals.items[lhs] != .int_v or self.vals.items[rhs] != .int_v) {
            return error.Unsupported;
        }
        const a = self.vals.items[lhs].int_v;
        const b = self.vals.items[rhs].int_v;
        const out: SymValId = switch (kind) {
            .add => try self.lin_add_sub(a, b, false),
            .sub => try self.lin_add_sub(a, b, true),
            .mul => if (a.len == 0)
                try self.lin_scale(b, a.offset)
            else if (b.len == 0)
                try self.lin_scale(a, b.offset)
            else
                return error.Unsupported,
            .div_floor => if (b.len == 0)
                try self.lin_div_mod(a, b.offset, false)
            else
                return error.Unsupported,
            .mod_op => if (b.len == 0)
                try self.lin_div_mod(a, b.offset, true)
            else
                return error.Unsupported,
            .pow_op => try self.const_pow(a, b),
            .dot_dot => try self.add_val(.{ .set_interval = .{ .lo = lhs, .hi = rhs } }),
            else => unreachable,
        };
        try self.vstack.append(self.gpa, out);
    }

    fn const_pow(self: *Lowerer, a: LinExpr, b: LinExpr) SymError!SymValId {
        assert(self.vals.items.len < invalid);
        if (a.len != 0 or b.len != 0 or b.offset < 0 or b.offset > 62) return error.Unsupported;
        var res: i128 = 1;
        var i: i128 = 0;
        while (i < b.offset) : (i += 1) {
            res = try smt.checked_mul(res, a.offset);
        }
        return self.mk_int_const(res);
    }

    fn step_in(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = fc.node,
                .env = fc.env,
                .bind = fc.bind,
                .pol = .both,
                .primed = fc.primed,
            });
            return;
        }
        const negate = f.a != 0;
        _ = self.frames.pop();
        const set_v = self.vstack.pop().?;
        const elem_v = self.vstack.pop().?;
        const lit = try self.encode_in_set(elem_v, set_v);
        try self.vstack.append(self.gpa, try self.mk_bool_val(if (negate) smt.neg(lit) else lit));
    }

    fn step_unchanged(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = fc.node,
                .env = fc.env,
                .bind = fc.bind,
                .pol = .both,
                .primed = true,
            });
            return;
        }
        _ = self.frames.pop();
        const rhs = self.vstack.pop().?;
        const lhs = self.vstack.pop().?;
        try self.vstack.append(self.gpa, try self.mk_bool_val(try self.encode_eq(lhs, rhs)));
    }

    fn step_box_angle(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        if (f.step == 0) {
            const act_v = self.vstack.pop().?;
            if (self.vals.items[act_v] != .bool_v) return error.Unsupported;
            f.lit = self.vals.items[act_v].bool_v;
            f.step = 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .unchanged_step,
                .node = fc.node,
                .env = fc.env,
                .bind = fc.bind,
                .pol = .both,
                .step = 0,
            });
            try self.push_frame(.{
                .kind = .eval_node,
                .node = fc.node,
                .env = fc.env,
                .bind = fc.bind,
                .pol = .both,
                .primed = false,
            });
            return;
        }
        const is_box = f.kind == .box_act_step;
        const act_lit = f.lit;
        _ = self.frames.pop();
        const unch_v = self.vstack.pop().?;
        assert(self.vals.items[unch_v] == .bool_v);
        const ulit = self.vals.items[unch_v].bool_v;
        const out = if (is_box)
            try self.solver.mk_or(&.{ act_lit, ulit })
        else
            try self.solver.mk_and(&.{ act_lit, smt.neg(ulit) });
        try self.vstack.append(self.gpa, try self.mk_bool_val(out));
    }

    fn step_if(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        const ie = self.env.node(f.node).if_expr;
        if (f.step == 0) {
            const cv = self.vstack.pop().?;
            if (self.vals.items[cv] != .bool_v) return error.Unsupported;
            const clit = self.vals.items[cv].bool_v;
            if (clit == smt.lit_true or clit == smt.lit_false) {
                const fc = f.*;
                _ = self.frames.pop();
                try self.push_frame(.{
                    .kind = .eval_node,
                    .node = if (clit == smt.lit_true) ie.then_br else ie.else_br,
                    .env = fc.env,
                    .bind = fc.bind,
                    .pol = fc.pol,
                    .primed = fc.primed,
                });
                return;
            }
            f.lit = clit;
            f.step = 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = ie.then_br,
                .env = fc.env,
                .bind = fc.bind,
                .pol = fc.pol,
                .primed = fc.primed,
            });
            return;
        }
        if (f.step == 1) {
            f.step = 2;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = ie.else_br,
                .env = fc.env,
                .bind = fc.bind,
                .pol = fc.pol,
                .primed = fc.primed,
            });
            return;
        }
        const clit = f.lit;
        _ = self.frames.pop();
        const ev = self.vstack.pop().?;
        const tv = self.vstack.pop().?;
        try self.vstack.append(self.gpa, try self.encode_ite(clit, tv, ev));
    }

    fn step_case(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        const ce = self.env.node(f.node).case_expr;
        const arms = ast.AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, ce.arms);
        const total = arms.len * 2 + @as(usize, if (ce.other != invalid) 1 else 0);
        if (f.step < total) {
            const idx = f.step;
            f.step += 1;
            const fc = f.*;
            const nid = if (idx < arms.len * 2)
                (if (idx % 2 == 0) arms[idx / 2].guard else arms[idx / 2].body)
            else
                ce.other;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = nid,
                .env = fc.env,
                .bind = fc.bind,
                .pol = .both,
                .primed = fc.primed,
            });
            return;
        }
        const base = f.a;
        _ = self.frames.pop();
        const items = self.vstack.items[base..];
        assert(items.len == total and arms.len >= 1);
        var acc: SymValId = if (ce.other != invalid)
            items[total - 1]
        else
            try self.alloc_fresh_like(items[1]);
        var k: usize = arms.len;
        while (k > 0) {
            k -= 1;
            const g = items[k * 2];
            const b = items[k * 2 + 1];
            if (self.vals.items[g] != .bool_v) return error.Unsupported;
            acc = try self.encode_ite(self.vals.items[g].bool_v, b, acc);
        }
        self.vstack.items.len = base;
        try self.vstack.append(self.gpa, acc);
    }

    fn step_list_build(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        if (f.step < f.b) {
            const nid = self.env.store.node_ids.items[f.a + f.step];
            f.step += 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = nid,
                .env = fc.env,
                .bind = fc.bind,
                .pol = .both,
                .primed = fc.primed,
            });
            return;
        }
        const kind = f.kind;
        const base = f.c;
        const len = f.b;
        _ = self.frames.pop();
        const start: u32 = @intCast(self.val_ids.items.len);
        try self.val_ids.appendSlice(self.gpa, self.vstack.items[base..]);
        self.vstack.items.len = base;
        const r: Range = .{ .start = start, .len = len };
        const sv = switch (kind) {
            .tuple_step => try self.add_val(.{ .tuple_v = r }),
            .set_enum_step => try self.add_val(.{ .set_enum = r }),
            .cross_step => try self.add_val(.{ .set_cross = r }),
            else => unreachable,
        };
        try self.vstack.append(self.gpa, sv);
    }

    fn step_record_build(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        if (f.step < f.b) {
            const fn_node = self.env.store.field_nodes.items[f.a + f.step];
            f.step += 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = fn_node.node,
                .env = fc.env,
                .bind = fc.bind,
                .pol = .both,
                .primed = fc.primed,
            });
            return;
        }
        const is_set = f.kind == .rec_set_step;
        const base = f.c;
        const rstart = f.a;
        const rlen = f.b;
        _ = self.frames.pop();
        if (rlen == 0 or rlen > max_fcn_dom) return error.Unsupported;
        var tmp: [max_fcn_dom]SymField = undefined;
        for (0..rlen) |i| {
            tmp[i] = .{
                .name = self.env.store.field_nodes.items[rstart + i].name,
                .val = self.vstack.items[base + i],
            };
        }
        std.mem.sort(SymField, tmp[0..rlen], {}, struct {
            fn lt(_: void, a: SymField, b: SymField) bool {
                return a.name < b.name;
            }
        }.lt);
        const start: u32 = @intCast(self.fields.items.len);
        try self.fields.appendSlice(self.gpa, tmp[0..rlen]);
        self.vstack.items.len = base;
        const rg: Range = .{ .start = start, .len = rlen };
        try self.vstack.append(
            self.gpa,
            try self.add_val(if (is_set) .{ .set_rec = rg } else .{ .record_v = rg }),
        );
    }

    fn step_set_bin(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = fc.node,
                .env = fc.env,
                .bind = fc.bind,
                .pol = .both,
                .primed = fc.primed,
            });
            return;
        }
        const sbk: SetBinKind = @enumFromInt(f.a);
        _ = self.frames.pop();
        const b = self.vstack.pop().?;
        const a = self.vstack.pop().?;
        try self.vstack.append(self.gpa, try self.add_val(.{
            .set_bin = .{ .kind = sbk, .a = a, .b = b },
        }));
    }

    fn step_fcn_set(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = fc.node,
                .env = fc.env,
                .bind = fc.bind,
                .pol = .both,
                .primed = fc.primed,
            });
            return;
        }
        _ = self.frames.pop();
        const rng = self.vstack.pop().?;
        const dom = self.vstack.pop().?;
        try self.vstack.append(self.gpa, try self.add_val(.{
            .set_fcn = .{ .dom = dom, .range = rng },
        }));
    }

    // ---------------------------------------------------------------- Functions, Records, EXCEPT

    fn eval_fcn_def(self: *Lowerer, fd: anytype, f: Frame) SymError!void {
        assert(f.env < self.env.cells.items.len);
        if (fd.rec_name != invalid) return error.Unsupported;
        const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds);
        if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1) return error.Unsupported;
        try self.push_frame(.{
            .kind = .fcn_def_step,
            .node = f.node,
            .env = f.env,
            .bind = f.bind,
            .pol = .both,
            .primed = f.primed,
            .step = 0,
            .c = @intCast(self.vstack.items.len),
        });
        try self.push_frame(.{
            .kind = .eval_node,
            .node = bs[0].set_node,
            .env = f.env,
            .bind = f.bind,
            .pol = .both,
            .primed = f.primed,
        });
    }

    fn step_fcn_def(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        const fd = self.env.node(f.node).fcn_def;
        const b0 = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds)[0];
        const vname = self.env.str_ids(b0.names)[0];
        if (f.step == 0) {
            const dom_id = self.vstack.pop().?;
            const qstart: u32 = @intCast(self.quant_vals.items.len);
            if (!try self.extract_const_domain(dom_id, &self.quant_vals)) return error.Unsupported;
            f.a = qstart;
            f.b = @intCast(self.quant_vals.items.len - qstart);
            f.step = 1;
            f.c = @intCast(self.vstack.items.len);
        }
        const idx = f.step - 1;
        if (idx < f.b) {
            const kv = self.quant_vals.items[f.a + idx];
            const ksym = try self.sym_from_const_value(kv);
            const bhead = try self.push_bind(.{
                .kind = .val,
                .name = vname,
                .next = f.bind,
                .a = ksym,
            });
            f.step += 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = fd.body,
                .env = fc.env,
                .bind = bhead,
                .pol = .both,
                .primed = fc.primed,
            });
            return;
        }
        const qstart = f.a;
        const qlen = f.b;
        const base = f.c;
        _ = self.frames.pop();
        const dom = self.quant_vals.items[qstart..][0..qlen];
        const vals_slice = self.vstack.items[base..];
        assert(vals_slice.len == qlen);
        const built = try self.mk_fcn_canon(dom, vals_slice);
        self.quant_vals.items.len = qstart;
        self.vstack.items.len = base;
        try self.vstack.append(self.gpa, built);
    }

    fn mk_fcn_canon(self: *Lowerer, dom: []const ValueId, vs: []const SymValId) SymError!SymValId {
        assert(dom.len == vs.len);
        if (dom.len == 0) return self.add_val(.{ .tuple_v = .{} });
        if (self.env.pool.is_one_to_n(dom)) {
            const start: u32 = @intCast(self.val_ids.items.len);
            try self.val_ids.appendSlice(self.gpa, vs);
            return self.add_val(.{ .tuple_v = .{ .start = start, .len = @intCast(dom.len) } });
        }
        var all_str = true;
        for (dom) |k| {
            if (self.env.pool.tag(k) != .str_v) {
                all_str = false;
                break;
            }
        }
        if (all_str) {
            var tmp: [max_fcn_dom]SymField = undefined;
            if (dom.len > max_fcn_dom) return error.Unsupported;
            for (dom, vs, 0..) |k, v, i| tmp[i] = .{ .name = self.env.pool.str_of(k), .val = v };
            std.mem.sort(SymField, tmp[0..dom.len], {}, struct {
                fn lt(_: void, a: SymField, b: SymField) bool {
                    return a.name < b.name;
                }
            }.lt);
            const start: u32 = @intCast(self.fields.items.len);
            try self.fields.appendSlice(self.gpa, tmp[0..dom.len]);
            return self.add_val(.{ .record_v = .{ .start = start, .len = @intCast(dom.len) } });
        }
        const start: u32 = @intCast(self.fcn_entries.items.len);
        for (dom, vs) |k, v| try self.fcn_entries.append(self.gpa, .{ .key = k, .val = v });
        return self.add_val(.{ .fcn_v = .{ .start = start, .len = @intCast(dom.len) } });
    }

    fn step_field_access(self: *Lowerer) SymError!void {
        const f = self.frames.pop().?;
        const rec_id = self.vstack.pop().?;
        assert(rec_id < self.vals.items.len);
        if (self.vals.items[rec_id] != .record_v) return error.Unsupported;
        const r = self.vals.items[rec_id].record_v;
        for (0..r.len) |i| {
            const fld = self.fields.items[r.start + i];
            if (fld.name == f.a) {
                try self.vstack.append(self.gpa, fld.val);
                return;
            }
        }
        return error.Unsupported;
    }

    fn step_fcn_apply(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        const fa = self.env.node(f.node).fcn_apply;
        const args = self.env.node_ids(fa.args);
        if (f.step < args.len) {
            const nid = args[f.step];
            f.step += 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = nid,
                .env = fc.env,
                .bind = fc.bind,
                .pol = .both,
                .primed = fc.primed,
            });
            return;
        }
        const base = f.a;
        _ = self.frames.pop();
        const fcn_id = self.vstack.items[base];
        const key_id = if (args.len == 1)
            self.vstack.items[base + 1]
        else blk: {
            const start: u32 = @intCast(self.val_ids.items.len);
            try self.val_ids.appendSlice(self.gpa, self.vstack.items[base + 1 ..]);
            break :blk try self.add_val(.{
                .tuple_v = .{ .start = start, .len = @intCast(args.len) },
            });
        };
        self.vstack.items.len = base;
        try self.vstack.append(self.gpa, try self.encode_fcn_apply(fcn_id, key_id));
    }

    fn encode_fcn_apply(self: *Lowerer, fcn_id: SymValId, key_id: SymValId) SymError!SymValId {
        assert(fcn_id < self.vals.items.len and key_id < self.vals.items.len);
        switch (self.vals.items[fcn_id]) {
            .tuple_v => |t| {
                if (t.len == 0 or self.vals.items[key_id] != .int_v) return error.Unsupported;
                const k = self.vals.items[key_id].int_v;
                if (k.len == 0) {
                    if (k.offset < 1 or k.offset > t.len) return error.Unsupported;
                    return self.val_ids.items[t.start + @as(usize, @intCast(k.offset - 1))];
                }
                var acc = try self.alloc_fresh_like(self.val_ids.items[t.start]);
                var i: usize = t.len;
                while (i > 0) {
                    i -= 1;
                    const cond = try self.solver.mk_eq(
                        self.lin_slice(k),
                        k.offset,
                        &.{},
                        @intCast(i + 1),
                    );
                    acc = try self.encode_ite(cond, self.val_ids.items[t.start + i], acc);
                }
                return acc;
            },
            .record_v => |r| {
                if (r.len == 0 or self.vals.items[key_id] != .enum_v) return error.Unsupported;
                var acc = try self.alloc_fresh_like(self.fields.items[r.start].val);
                var i: usize = r.len;
                while (i > 0) {
                    i -= 1;
                    const fld = self.fields.items[r.start + i];
                    const sv = self.env.pool.mk_str(fld.name) catch return error.EvalFailed;
                    const code = try self.enums.intern_val(self.gpa, self.env, sv);
                    const cond = try self.encode_enum_eq(
                        self.vals.items[key_id].enum_v,
                        .{ .constant = code },
                    );
                    acc = try self.encode_ite(cond, fld.val, acc);
                }
                return acc;
            },
            .fcn_v => |f| {
                if (f.len == 0) return error.Unsupported;
                var acc = try self.alloc_fresh_like(self.fcn_entries.items[f.start].val);
                var i: usize = f.len;
                while (i > 0) {
                    i -= 1;
                    const ent = self.fcn_entries.items[f.start + i];
                    const ksym = try self.sym_from_const_value(ent.key);
                    const cond = try self.encode_eq(key_id, ksym);
                    acc = try self.encode_ite(cond, ent.val, acc);
                }
                return acc;
            },
            else => return error.Unsupported,
        }
    }

    fn step_except(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        const ex = self.env.node(f.node).except;
        const upds = ast.AstStore.get_slice(
            ast.ExceptUpdate,
            &self.env.store.except_updates,
            ex.updates,
        );
        if (f.a >= upds.len) {
            _ = self.frames.pop();
            return;
        }
        const upd = upds[f.a];
        const path = ast.AstStore.get_slice(
            ast.ExceptPathElem,
            &self.env.store.except_paths,
            upd.path,
        );
        if (path.len != 1) return error.Unsupported;
        const pe = path[0];
        if (f.step == 0) return self.step_except_start(f, pe, upd.value);
        if (f.step == 1) return self.step_except_key(f, upd.value);
        const new_val = self.vstack.pop().?;
        const base_id = self.vstack.pop().?;
        const updated = if (f.step == 2)
            try self.update_record_field(base_id, pe.field_name, new_val)
        else
            try self.update_fcn_key(base_id, f.b, new_val);
        try self.vstack.append(self.gpa, updated);
        f.a += 1;
        f.step = 0;
    }

    fn step_except_start(
        self: *Lowerer,
        f: *Frame,
        pe: ast.ExceptPathElem,
        val_node: NodeId,
    ) SymError!void {
        assert(f.step == 0 and val_node != invalid);
        if (pe.is_field) {
            f.step = 2;
            const base_id = self.vstack.items[self.vstack.items.len - 1];
            const old_v = self.lookup_record_field(base_id, pe.field_name) orelse {
                f.a += 1;
                f.step = 0;
                return;
            };
            const bhead = try self.push_bind(.{
                .kind = .val,
                .name = eval.at_name,
                .next = f.bind,
                .a = old_v,
            });
            const fc = f.*;
            try self.push_eval(val_node, fc.env, bhead, .both, fc.primed);
            return;
        }
        f.step = 1;
        const fc = f.*;
        try self.push_eval(pe.key_node, fc.env, fc.bind, .both, fc.primed);
    }

    fn step_except_key(self: *Lowerer, f: *Frame, val_node: NodeId) SymError!void {
        assert(f.step == 1 and val_node != invalid);
        const key_id = self.vstack.pop().?;
        const base_id = self.vstack.items[self.vstack.items.len - 1];
        f.b = key_id;
        f.step = 3;
        const old_at = self.encode_fcn_apply(base_id, key_id) catch
            try self.alloc_fresh_like_elem(base_id);
        const bhead = try self.push_bind(.{
            .kind = .val,
            .name = eval.at_name,
            .next = f.bind,
            .a = old_at,
        });
        const fc = f.*;
        try self.push_eval(val_node, fc.env, bhead, .both, fc.primed);
    }

    fn alloc_fresh_like_elem(self: *Lowerer, base_id: SymValId) SymError!SymValId {
        assert(base_id < self.vals.items.len);
        return switch (self.vals.items[base_id]) {
            .tuple_v => |t| if (t.len > 0)
                self.alloc_fresh_like(self.val_ids.items[t.start])
            else
                error.Unsupported,
            .record_v => |r| if (r.len > 0)
                self.alloc_fresh_like(self.fields.items[r.start].val)
            else
                error.Unsupported,
            .fcn_v => |f| if (f.len > 0)
                self.alloc_fresh_like(self.fcn_entries.items[f.start].val)
            else
                error.Unsupported,
            else => error.Unsupported,
        };
    }

    fn lookup_record_field(self: *const Lowerer, rec_id: SymValId, name: StrId) ?SymValId {
        assert(rec_id < self.vals.items.len);
        if (self.vals.items[rec_id] != .record_v) return null;
        const r = self.vals.items[rec_id].record_v;
        for (0..r.len) |i| {
            const fld = self.fields.items[r.start + i];
            if (fld.name == name) return fld.val;
        }
        return null;
    }

    fn update_record_field(
        self: *Lowerer,
        rec_id: SymValId,
        name: StrId,
        new_val: SymValId,
    ) SymError!SymValId {
        assert(rec_id < self.vals.items.len);
        if (self.vals.items[rec_id] != .record_v) return error.Unsupported;
        const r = self.vals.items[rec_id].record_v;
        const start: u32 = @intCast(self.fields.items.len);
        try self.fields.ensureUnusedCapacity(self.gpa, r.len);
        for (0..r.len) |i| {
            const fld = self.fields.items[r.start + i];
            self.fields.appendAssumeCapacity(.{
                .name = fld.name,
                .val = if (fld.name == name) new_val else fld.val,
            });
        }
        return self.add_val(.{ .record_v = .{ .start = start, .len = r.len } });
    }

    fn update_fcn_key(
        self: *Lowerer,
        base_id: SymValId,
        key_id: SymValId,
        new_val: SymValId,
    ) SymError!SymValId {
        assert(base_id < self.vals.items.len and key_id < self.vals.items.len);
        return switch (self.vals.items[base_id]) {
            .tuple_v => |t| self.update_tuple_key(base_id, t, key_id, new_val),
            .record_v => |r| self.update_record_key(base_id, r, key_id, new_val),
            .fcn_v => |f| self.update_map_key(base_id, f, key_id, new_val),
            else => error.Unsupported,
        };
    }

    fn update_tuple_key(
        self: *Lowerer,
        base_id: SymValId,
        t: Range,
        key_id: SymValId,
        new_val: SymValId,
    ) SymError!SymValId {
        assert(key_id < self.vals.items.len and new_val < self.vals.items.len);
        if (t.len == 0) return base_id;
        if (t.len > max_fcn_dom) return error.Unsupported;
        var kids: [max_fcn_dom]SymValId = undefined;
        for (0..t.len) |i| {
            const old = self.val_ids.items[t.start + i];
            if (self.vals.items[key_id] == .int_v) {
                const k = self.vals.items[key_id].int_v;
                const cond = try self.solver.mk_eq(
                    self.lin_slice(k),
                    k.offset,
                    &.{},
                    @intCast(i + 1),
                );
                kids[i] = try self.encode_ite(cond, new_val, old);
            } else {
                kids[i] = old;
            }
        }
        const start: u32 = @intCast(self.val_ids.items.len);
        try self.val_ids.appendSlice(self.gpa, kids[0..t.len]);
        return self.add_val(.{ .tuple_v = .{ .start = start, .len = t.len } });
    }

    fn update_record_key(
        self: *Lowerer,
        base_id: SymValId,
        r: Range,
        key_id: SymValId,
        new_val: SymValId,
    ) SymError!SymValId {
        assert(key_id < self.vals.items.len and new_val < self.vals.items.len);
        if (r.len == 0) return base_id;
        if (r.len > max_fcn_dom) return error.Unsupported;
        var flds: [max_fcn_dom]SymField = undefined;
        for (0..r.len) |i| {
            const fld = self.fields.items[r.start + i];
            if (self.vals.items[key_id] == .enum_v) {
                const sv = self.env.pool.mk_str(fld.name) catch return error.EvalFailed;
                const code = try self.enums.intern_val(self.gpa, self.env, sv);
                const cond = try self.encode_enum_eq(
                    self.vals.items[key_id].enum_v,
                    .{ .constant = code },
                );
                const val = try self.encode_ite(cond, new_val, fld.val);
                flds[i] = .{ .name = fld.name, .val = val };
            } else {
                flds[i] = fld;
            }
        }
        const start: u32 = @intCast(self.fields.items.len);
        try self.fields.appendSlice(self.gpa, flds[0..r.len]);
        return self.add_val(.{ .record_v = .{ .start = start, .len = r.len } });
    }

    fn update_map_key(
        self: *Lowerer,
        base_id: SymValId,
        f: Range,
        key_id: SymValId,
        new_val: SymValId,
    ) SymError!SymValId {
        assert(key_id < self.vals.items.len and new_val < self.vals.items.len);
        if (f.len == 0) return base_id;
        if (f.len > max_fcn_dom) return error.Unsupported;
        var ents: [max_fcn_dom]SymFcnEntry = undefined;
        for (0..f.len) |i| {
            const ent = self.fcn_entries.items[f.start + i];
            const ksym = try self.sym_from_const_value(ent.key);
            const cond = try self.encode_eq(key_id, ksym);
            ents[i] = .{ .key = ent.key, .val = try self.encode_ite(cond, new_val, ent.val) };
        }
        const start: u32 = @intCast(self.fcn_entries.items.len);
        try self.fcn_entries.appendSlice(self.gpa, ents[0..f.len]);
        return self.add_val(.{ .fcn_v = .{ .start = start, .len = f.len } });
    }

    fn step_domain(self: *Lowerer) SymError!void {
        _ = self.frames.pop();
        const v = self.vstack.pop().?;
        assert(v < self.vals.items.len);
        const out = switch (self.vals.items[v]) {
            .tuple_v => |t| blk: {
                const iv = self.env.pool.mk_interval(1, t.len) catch return error.EvalFailed;
                const perm = self.env.pool.promote_keep_lazy(iv) catch return error.EvalFailed;
                break :blk try self.add_val(.{ .set_const = perm });
            },
            .record_v => |r| blk: {
                var ks: [max_fcn_dom]ValueId = undefined;
                if (r.len > max_fcn_dom) return error.Unsupported;
                for (0..r.len) |i| {
                    ks[i] = self.env.pool.mk_str(self.fields.items[r.start + i].name) catch
                        return error.EvalFailed;
                }
                const sv = self.env.pool.mk_set(ks[0..r.len]) catch return error.EvalFailed;
                const perm = self.env.pool.promote_keep_lazy(sv) catch return error.EvalFailed;
                break :blk try self.add_val(.{ .set_const = perm });
            },
            .fcn_v => |f| blk: {
                var ks: [max_fcn_dom]ValueId = undefined;
                if (f.len > max_fcn_dom) return error.Unsupported;
                for (0..f.len) |i| ks[i] = self.fcn_entries.items[f.start + i].key;
                const sv = self.env.pool.mk_set(ks[0..f.len]) catch return error.EvalFailed;
                const perm = self.env.pool.promote_keep_lazy(sv) catch return error.EvalFailed;
                break :blk try self.add_val(.{ .set_const = perm });
            },
            else => return error.Unsupported,
        };
        try self.vstack.append(self.gpa, out);
    }

    // -------------------------------------------------------------- Quantifiers (finite & Skolem)

    fn eval_quant(self: *Lowerer, q: anytype, f: Frame) SymError!void {
        assert(f.env < self.env.cells.items.len);
        const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds);
        if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1 or bs[0].set_node == invalid) {
            return error.Unsupported;
        }
        const can_skolem = (!q.is_forall and f.pol == .pos) or (q.is_forall and f.pol == .neg);
        try self.push_frame(.{
            .kind = if (can_skolem) .quant_skolem_step else .quant_finite_step,
            .node = f.node,
            .env = f.env,
            .bind = f.bind,
            .pol = f.pol,
            .primed = f.primed,
            .step = 0,
            .c = @intCast(self.vstack.items.len),
        });
        try self.push_frame(.{
            .kind = .eval_node,
            .node = bs[0].set_node,
            .env = f.env,
            .bind = f.bind,
            .pol = .both,
            .primed = f.primed,
        });
    }

    fn step_quant_finite(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        const q = self.env.node(f.node).quant;
        const b0 = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds)[0];
        const vname = self.env.str_ids(b0.names)[0];
        if (f.step == 0) {
            const set_id = self.vstack.pop().?;
            const qstart: u32 = @intCast(self.quant_vals.items.len);
            if (!try self.extract_const_domain(set_id, &self.quant_vals)) return error.Unsupported;
            const qlen: u32 = @intCast(self.quant_vals.items.len - qstart);
            if (qlen > max_quant_expand) return error.Unsupported;
            f.a = qstart;
            f.b = qlen;
            f.step = 1;
            f.c = @intCast(self.vstack.items.len);
        }
        const idx = f.step - 1;
        if (idx < f.b) {
            const kv = self.quant_vals.items[f.a + idx];
            const ksym = try self.sym_from_const_value(kv);
            const bhead = try self.push_bind(.{
                .kind = .val,
                .name = vname,
                .next = f.bind,
                .a = ksym,
            });
            f.step += 1;
            const fc = f.*;
            try self.push_frame(.{
                .kind = .eval_node,
                .node = q.body,
                .env = fc.env,
                .bind = bhead,
                .pol = fc.pol,
                .primed = fc.primed,
            });
            return;
        }
        const qstart = f.a;
        const base = f.c;
        _ = self.frames.pop();
        self.lit_scratch.clearRetainingCapacity();
        for (self.vstack.items[base..]) |vid| {
            if (self.vals.items[vid] != .bool_v) return error.Unsupported;
            try self.lit_scratch.append(self.gpa, self.vals.items[vid].bool_v);
        }
        self.quant_vals.items.len = qstart;
        self.vstack.items.len = base;
        const out = if (q.is_forall)
            try self.solver.mk_and(self.lit_scratch.items)
        else
            try self.solver.mk_or(self.lit_scratch.items);
        try self.vstack.append(self.gpa, try self.mk_bool_val(out));
    }

    fn step_quant_skolem(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        const q = self.env.node(f.node).quant;
        const b0 = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds)[0];
        const vname = self.env.str_ids(b0.names)[0];
        if (f.step == 0) {
            const set_id = self.vstack.pop().?;
            const qstart: u32 = @intCast(self.quant_vals.items.len);
            if (try self.extract_const_domain(set_id, &self.quant_vals)) {
                const qlen: u32 = @intCast(self.quant_vals.items.len - qstart);
                if (qlen <= 16) {
                    f.kind = .quant_finite_step;
                    f.a = qstart;
                    f.b = qlen;
                    f.step = 1;
                    f.c = @intCast(self.vstack.items.len);
                    return;
                }
                self.quant_vals.items.len = qstart;
            }
            const sk = try self.alloc_skolem_for_set(set_id);
            const dom_lit = try self.encode_in_set(sk, set_id);
            const bhead = try self.push_bind(.{
                .kind = .val,
                .name = vname,
                .next = f.bind,
                .a = sk,
            });
            f.a = sk;
            f.lit = dom_lit;
            f.step = 1;
            const fc = f.*;
            try self.push_eval(q.body, fc.env, bhead, fc.pol, fc.primed);
            return;
        }
        try self.finish_quant_skolem(q.is_forall, vname);
    }

    fn finish_quant_skolem(self: *Lowerer, is_forall: bool, vname: StrId) SymError!void {
        const f = self.frames.pop().?;
        assert(f.a < self.vals.items.len and vname != invalid);
        const body_v = self.vstack.pop().?;
        if (self.vals.items[body_v] != .bool_v) return error.Unsupported;
        const body_lit = self.vals.items[body_v].bool_v;
        const arm = try self.solver.new_bool();
        self.used_skolem = true;
        const guard = if (!is_forall) blk: {
            try self.solver.add_clause(&.{ smt.neg(arm), f.lit });
            try self.solver.add_clause(&.{ smt.neg(arm), body_lit });
            break :blk arm;
        } else blk: {
            try self.solver.add_clause(&.{ arm, f.lit });
            try self.solver.add_clause(&.{ arm, smt.neg(body_lit) });
            break :blk smt.neg(arm);
        };
        if (self.record_skolems) {
            try self.skolems.append(self.gpa, .{
                .step = self.cur_step,
                .quant_node = f.node,
                .var_name = vname,
                .sym_val = f.a,
                .guard_lit = guard,
            });
        }
        try self.vstack.append(self.gpa, try self.mk_bool_val(arm));
    }

    fn alloc_skolem_for_set(self: *Lowerer, set_id: SymValId) SymError!SymValId {
        assert(set_id < self.vals.items.len);
        return switch (self.vals.items[set_id]) {
            .set_interval => self.mk_int_var(try self.solver.new_int()),
            .set_const => |sv| switch (self.env.pool.get(sv).tag) {
                .inf_nat, .inf_int, .interval => self.mk_int_var(try self.solver.new_int()),
                .set_enum => blk: {
                    const e = self.env.pool.get(sv);
                    if (e.n == 0) return error.Unsupported;
                    const first = self.env.pool.kid(sv, 0);
                    break :blk switch (self.env.pool.tag(first)) {
                        .int_v => self.mk_int_var(try self.solver.new_int()),
                        .bool_v => self.mk_bool_val(try self.solver.new_bool()),
                        .str_v, .model_v => self.mk_enum_sym(),
                        else => error.Unsupported,
                    };
                },
                else => error.Unsupported,
            },
            else => error.Unsupported,
        };
    }

    // ---------------------------------------------------------------- Exact Deadlock Enabledness

    /// Encodes exact `Enabled(cur) <=> \E s' : Next(cur, s')` or returns `error.Unsupported`.
    fn encode_next_enabled(self: *Lowerer, cur: []const SymValId) SymError!smt.Lit {
        assert(cur.len == self.env.var_count());
        if (self.env.actions.items.len == 0) return smt.lit_false;
        var disj: std.ArrayList(smt.Lit) = .empty;
        defer disj.deinit(self.gpa);
        for (self.env.actions.items) |act| {
            const lit = try self.encode_action_enabled(act.node, act.env, invalid, cur, 0);
            try disj.append(self.gpa, lit);
        }
        return self.solver.mk_or(disj.items);
    }

    const EnabledItem = struct {
        node: NodeId,
        env: u32,
        bind: u32,
        guard: smt.Lit,
        depth: u16,
    };

    /// Iterative exact enabledness extractor for one action formula (zero recursion).
    fn encode_action_enabled(
        self: *Lowerer,
        root: NodeId,
        env0: u32,
        bind0: u32,
        cur: []const SymValId,
        _: u32,
    ) SymError!smt.Lit {
        assert(root != invalid and cur.len == self.env.var_count());
        var work: std.ArrayList(EnabledItem) = .empty;
        defer work.deinit(self.gpa);
        try work.append(self.gpa, .{
            .node = root,
            .env = env0,
            .bind = bind0,
            .guard = smt.lit_true,
            .depth = 0,
        });
        var arms: std.ArrayList(smt.Lit) = .empty;
        defer arms.deinit(self.gpa);
        var steps: u32 = 0;
        while (work.pop()) |it| : (steps += 1) {
            if (steps >= 4096 or it.depth >= max_call_depth) return error.Unsupported;
            if (it.guard == smt.lit_false) continue;
            try self.step_enabled_item(it, cur, &work, &arms);
        }
        return self.solver.mk_or(arms.items);
    }

    fn step_enabled_item(
        self: *Lowerer,
        it: EnabledItem,
        cur: []const SymValId,
        work: *std.ArrayList(EnabledItem),
        arms: *std.ArrayList(smt.Lit),
    ) SymError!void {
        assert(it.node != invalid and cur.len == self.env.var_count());
        switch (self.env.node(it.node)) {
            .label => |lb| try work.append(self.gpa, .{
                .node = lb.body,
                .env = it.env,
                .bind = it.bind,
                .guard = it.guard,
                .depth = it.depth,
            }),
            .let_in => |li| try self.push_enabled_let(li, it, work),
            .ident, .apply => {
                if (try self.expand_enabled_def(it.node, it.env, it.bind)) |exp| {
                    try work.append(self.gpa, .{
                        .node = exp.node,
                        .env = exp.env,
                        .bind = exp.bind,
                        .guard = it.guard,
                        .depth = it.depth + 1,
                    });
                } else {
                    const g = try self.encode_conj_enabled(it.node, it.env, it.bind, cur);
                    try arms.append(self.gpa, try self.solver.mk_and(&.{ it.guard, g }));
                }
            },
            .if_expr => |ie| {
                if (self.node_has_prime(ie.cond, it.env, it.bind)) return error.Unsupported;
                const cl = try self.lower_pred_with_bind(ie.cond, it.env, it.bind, cur, .both);
                try work.append(self.gpa, .{
                    .node = ie.then_br,
                    .env = it.env,
                    .bind = it.bind,
                    .guard = try self.solver.mk_and(&.{ it.guard, cl }),
                    .depth = it.depth + 1,
                });
                try work.append(self.gpa, .{
                    .node = ie.else_br,
                    .env = it.env,
                    .bind = it.bind,
                    .guard = try self.solver.mk_and(&.{ it.guard, smt.neg(cl) }),
                    .depth = it.depth + 1,
                });
            },
            .op => |o| try self.step_enabled_op(o.kind, o.args, it, cur, work, arms),
            .quant => |q| try self.step_enabled_exists(q, it, cur, work, arms),
            else => {
                const g = try self.encode_conj_enabled(it.node, it.env, it.bind, cur);
                try arms.append(self.gpa, try self.solver.mk_and(&.{ it.guard, g }));
            },
        }
    }

    fn push_enabled_let(
        self: *Lowerer,
        li: anytype,
        it: EnabledItem,
        work: *std.ArrayList(EnabledItem),
    ) SymError!void {
        assert(it.node != invalid and it.env < self.env.cells.items.len);
        if (li.insts.len > 0) return error.Unsupported;
        var bh = it.bind;
        const defs = ast.AstStore.get_slice(DefId, &self.env.store.def_ids, li.defs);
        for (defs) |did| {
            const d = self.env.def_of(did);
            if (d.is_recursive or d.inst_id != invalid or d.body == invalid) {
                return error.Unsupported;
            }
            bh = try self.push_bind(.{
                .kind = .let_def,
                .name = d.name,
                .next = bh,
                .a = did,
                .b = it.env,
                .c = bh,
            });
        }
        try work.append(self.gpa, .{
            .node = li.body,
            .env = it.env,
            .bind = bh,
            .guard = it.guard,
            .depth = it.depth + 1,
        });
    }

    fn step_enabled_op(
        self: *Lowerer,
        kind: ast.OpKind,
        args_r: ast.RangeSlice,
        it: EnabledItem,
        cur: []const SymValId,
        work: *std.ArrayList(EnabledItem),
        arms: *std.ArrayList(smt.Lit),
    ) SymError!void {
        assert(it.node != invalid and cur.len == self.env.var_count());
        const args = self.env.node_ids(args_r);
        if (kind == .or_op or kind == .disj_list) {
            for (args) |a| try work.append(self.gpa, .{
                .node = a,
                .env = it.env,
                .bind = it.bind,
                .guard = it.guard,
                .depth = it.depth + 1,
            });
            return;
        }
        if (kind == .box_act) {
            try arms.append(self.gpa, it.guard);
            return;
        }
        if (kind == .and_op or kind == .conj_list) {
            var prime_cnt: u32 = 0;
            var prime_node: NodeId = invalid;
            for (args) |a| {
                if (self.node_has_prime(a, it.env, it.bind)) {
                    prime_cnt += 1;
                    prime_node = a;
                }
            }
            if (prime_cnt <= 1) {
                var guard = it.guard;
                for (args) |a| {
                    if (a == prime_node) continue;
                    const gl = try self.lower_pred_with_bind(a, it.env, it.bind, cur, .both);
                    guard = try self.solver.mk_and(&.{ guard, gl });
                }
                if (prime_cnt == 0) {
                    try arms.append(self.gpa, guard);
                } else {
                    try work.append(self.gpa, .{
                        .node = prime_node,
                        .env = it.env,
                        .bind = it.bind,
                        .guard = guard,
                        .depth = it.depth + 1,
                    });
                }
                return;
            }
        }
        const g = try self.encode_conj_enabled(it.node, it.env, it.bind, cur);
        try arms.append(self.gpa, try self.solver.mk_and(&.{ it.guard, g }));
    }

    const Expanded = struct { node: NodeId, env: u32, bind: u32 };

    fn expand_enabled_def(self: *Lowerer, n: NodeId, env_id: u32, bind_id: u32) SymError!?Expanded {
        assert(n != invalid and env_id < self.env.cells.items.len);
        const name, const alias, const args_r = switch (self.env.node(n)) {
            .ident => |i| .{ i.name, i.module_alias, ast.RangeSlice{} },
            .apply => |a| .{ a.op_name, a.module_alias, a.args },
            else => return null,
        };
        const args = self.env.node_ids(args_r);
        if (alias == invalid) {
            if (self.lookup_bind(bind_id, name)) |lb| {
                if (lb.kind == .let_def) {
                    const d = self.env.def_of(lb.a);
                    const params = self.env.def_params(lb.a);
                    if (d.is_recursive or d.body == invalid or params.len != args.len) return null;
                    var bh = lb.c;
                    for (params, args) |prm, a| {
                        bh = try self.push_bind(.{
                            .kind = .thunk,
                            .name = prm.name,
                            .next = bh,
                            .a = a,
                            .b = env_id,
                            .c = bind_id,
                        });
                    }
                    return .{ .node = d.body, .env = lb.b, .bind = bh };
                }
                return null;
            }
        }
        const res = self.env.resolve_ref(name, alias, env_id, args) catch return null;
        if (res.kind != .sym or res.sym.kind != .def) return null;
        const d = self.env.def_of(res.sym.id);
        const rest = args[res.skip..];
        const params = self.env.def_params(res.sym.id);
        if (d.is_recursive or d.inst_id != invalid or d.body == invalid or params.len != rest.len) {
            return null;
        }
        var bh: u32 = invalid;
        for (params, rest) |prm, a| {
            bh = try self.push_bind(.{
                .kind = .thunk,
                .name = prm.name,
                .next = bh,
                .a = a,
                .b = env_id,
                .c = bind_id,
            });
        }
        return .{ .node = d.body, .env = self.env.scopes.items[res.scope].root, .bind = bh };
    }

    fn step_enabled_exists(
        self: *Lowerer,
        q: anytype,
        it: EnabledItem,
        cur: []const SymValId,
        work: *std.ArrayList(EnabledItem),
        arms: *std.ArrayList(smt.Lit),
    ) SymError!void {
        assert(it.node != invalid and cur.len == self.env.var_count());
        if (q.is_forall) return error.Unsupported;
        const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds);
        if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1 or bs[0].set_node == invalid) {
            return error.Unsupported;
        }
        const set_v = try self.lower_expr_with_bind(bs[0].set_node, it.env, it.bind, cur, .both);
        var dom: std.ArrayList(ValueId) = .empty;
        defer dom.deinit(self.gpa);
        if (try self.extract_const_domain(set_v, &dom) and dom.items.len <= max_quant_expand) {
            const vname = self.env.str_ids(bs[0].names)[0];
            for (dom.items) |kv| {
                const ksym = try self.sym_from_const_value(kv);
                const bh = try self.push_bind(.{
                    .kind = .val,
                    .name = vname,
                    .next = it.bind,
                    .a = ksym,
                });
                try work.append(self.gpa, .{
                    .node = q.body,
                    .env = it.env,
                    .bind = bh,
                    .guard = it.guard,
                    .depth = it.depth + 1,
                });
            }
            return;
        }
        const g = try self.encode_huge_exists_enabled(
            bs[0],
            set_v,
            q.body,
            it.env,
            it.bind,
            cur,
        );
        try arms.append(self.gpa, try self.solver.mk_and(&.{ it.guard, g }));
    }

    fn init_huge_exists_bounds(
        self: *Lowerer,
        set_v: SymValId,
        lbs: *std.ArrayList(SymValId),
        ubs: *std.ArrayList(SymValId),
    ) SymError!void {
        assert(set_v < self.vals.items.len);
        assert(lbs.items.len == 0 and ubs.items.len == 0);
        switch (self.vals.items[set_v]) {
            .set_interval => |iv| {
                try lbs.append(self.gpa, iv.lo);
                try ubs.append(self.gpa, iv.hi);
            },
            .set_const => |sv| switch (self.env.pool.get(sv).tag) {
                .inf_nat => try lbs.append(self.gpa, try self.mk_int_const(0)),
                .inf_int => {},
                .interval => {
                    const e = self.env.pool.get(sv);
                    try lbs.append(self.gpa, try self.mk_int_const(e.i));
                    const hi = self.env.pool.interval_hi(sv);
                    try ubs.append(self.gpa, try self.mk_int_const(hi));
                },
                else => return error.Unsupported,
            },
            else => return error.Unsupported,
        }
    }

    fn encode_huge_exists_enabled(
        self: *Lowerer,
        b0: ast.Bound,
        set_v: SymValId,
        body: NodeId,
        env_id: u32,
        bind_id: u32,
        cur: []const SymValId,
    ) SymError!smt.Lit {
        assert(body != invalid and cur.len == self.env.var_count());
        const vname = self.env.str_ids(b0.names)[0];
        var lbs: std.ArrayList(SymValId) = .empty;
        defer lbs.deinit(self.gpa);
        var ubs: std.ArrayList(SymValId) = .empty;
        defer ubs.deinit(self.gpa);
        try self.init_huge_exists_bounds(set_v, &lbs, &ubs);
        var guards: std.ArrayList(smt.Lit) = .empty;
        defer guards.deinit(self.gpa);
        const assigned = try self.gpa.alloc(bool, self.env.var_count());
        defer self.gpa.free(assigned);
        @memset(assigned, false);
        const dvar = try self.solver.new_int();
        const dsym = try self.mk_int_var(dvar);
        const bh = try self.push_bind(.{ .kind = .val, .name = vname, .next = bind_id, .a = dsym });
        const ConjItem = struct { node: NodeId, env: u32, bind: u32 };
        var stack: std.ArrayList(ConjItem) = .empty;
        defer stack.deinit(self.gpa);
        try stack.append(self.gpa, .{ .node = body, .env = env_id, .bind = bh });
        var steps: u32 = 0;
        while (stack.pop()) |ci| : (steps += 1) {
            if (steps >= 1024) return error.Unsupported;
            if (try self.expand_enabled_def(ci.node, ci.env, ci.bind)) |exp| {
                try stack.append(self.gpa, .{ .node = exp.node, .env = exp.env, .bind = exp.bind });
                continue;
            }
            const e = self.env.node(ci.node);
            if (e == .op and (e.op.kind == .and_op or e.op.kind == .conj_list)) {
                for (self.env.node_ids(e.op.args)) |a| {
                    try stack.append(self.gpa, .{ .node = a, .env = ci.env, .bind = ci.bind });
                }
                continue;
            }
            const did_asgn = try self.try_consume_primed_assign(
                ci.node,
                ci.env,
                ci.bind,
                cur,
                assigned,
                &guards,
            );
            if (did_asgn) continue;
            if (self.node_has_prime(ci.node, ci.env, ci.bind)) return error.Unsupported;
            const ok = try self.try_extract_unit_bound(
                ci.node,
                ci.env,
                ci.bind,
                cur,
                dvar,
                &lbs,
                &ubs,
                &guards,
            );
            if (!ok) return error.Unsupported;
        }
        return self.finish_fm_bounds(lbs.items, ubs.items, &guards);
    }

    fn finish_fm_bounds(
        self: *Lowerer,
        lbs: []const SymValId,
        ubs: []const SymValId,
        guards: *std.ArrayList(smt.Lit),
    ) SymError!smt.Lit {
        assert(lbs.len < invalid and ubs.len < invalid);
        for (lbs) |l| {
            const vl = self.vals.items[l].int_v;
            for (ubs) |u| {
                const vu = self.vals.items[u].int_v;
                const le = try self.solver.mk_le(
                    self.lin_slice(vl),
                    vl.offset,
                    self.lin_slice(vu),
                    vu.offset,
                );
                try guards.append(self.gpa, le);
            }
        }
        return self.solver.mk_and(guards.items);
    }

    fn try_extract_unit_bound(
        self: *Lowerer,
        n: NodeId,
        env_id: u32,
        bind_id: u32,
        cur: []const SymValId,
        dvar: smt.ArithVar,
        lbs: *std.ArrayList(SymValId),
        ubs: *std.ArrayList(SymValId),
        guards: *std.ArrayList(smt.Lit),
    ) SymError!bool {
        assert(n != invalid and env_id < self.env.cells.items.len);
        const e = self.env.node(n);
        if (e != .op) {
            const glit = try self.lower_pred_with_bind(n, env_id, bind_id, cur, .both);
            if (self.expr_uses_var(n, env_id, bind_id, dvar)) return false;
            try guards.append(self.gpa, glit);
            return true;
        }
        const k = e.op.kind;
        const args = self.env.node_ids(e.op.args);
        if (args.len == 2 and (k == .lt or k == .le or k == .gt or k == .ge or k == .eq)) {
            const lv = try self.lower_expr_with_bind(args[0], env_id, bind_id, cur, .both);
            const rv = try self.lower_expr_with_bind(args[1], env_id, bind_id, cur, .both);
            if (self.vals.items[lv] != .int_v or self.vals.items[rv] != .int_v) {
                if (k != .eq or self.expr_uses_var(n, env_id, bind_id, dvar)) return false;
                try guards.append(self.gpa, try self.encode_eq(lv, rv));
                return true;
            }
            const diff_id = try self.lin_add_sub(
                self.vals.items[lv].int_v,
                self.vals.items[rv].int_v,
                true,
            );
            const diff = self.vals.items[diff_id].int_v;
            const dc = find_lin_coeff(self.lin_slice(diff), dvar);
            if (dc == 0) {
                const s = self.lin_slice(diff);
                const lit = switch (k) {
                    .lt => try self.solver.mk_lt(s, diff.offset, &.{}, 0),
                    .le => try self.solver.mk_le(s, diff.offset, &.{}, 0),
                    .gt => try self.solver.mk_gt(s, diff.offset, &.{}, 0),
                    .ge => try self.solver.mk_ge(s, diff.offset, &.{}, 0),
                    .eq => try self.solver.mk_eq(s, diff.offset, &.{}, 0),
                    else => unreachable,
                };
                try guards.append(self.gpa, lit);
                return true;
            }
            return self.push_unit_bound(diff, dc, k, dvar, lbs, ubs);
        }
        if (self.expr_uses_var(n, env_id, bind_id, dvar)) return false;
        try guards.append(self.gpa, try self.lower_pred_with_bind(n, env_id, bind_id, cur, .both));
        return true;
    }

    fn push_unit_bound(
        self: *Lowerer,
        diff: LinExpr,
        dc: i128,
        k: ast.OpKind,
        dvar: smt.ArithVar,
        lbs: *std.ArrayList(SymValId),
        ubs: *std.ArrayList(SymValId),
    ) SymError!bool {
        assert(dc != 0);
        assert(k == .lt or k == .le or k == .gt or k == .ge or k == .eq);
        if (dc != 1 and dc != -1) return false;
        const rest = try self.lin_without_var(diff, dvar);
        const neg_rest = try self.lin_scale(self.vals.items[rest].int_v, -1);
        const rhs_val = if (dc == 1) neg_rest else rest;
        const strict_up = (dc == 1 and k == .lt) or (dc == -1 and k == .gt);
        const strict_lo = (dc == 1 and k == .gt) or (dc == -1 and k == .lt);
        const is_up = (dc == 1 and (k == .le or k == .lt or k == .eq)) or
            (dc == -1 and (k == .ge or k == .gt or k == .eq));
        const is_lo = (dc == 1 and (k == .ge or k == .gt or k == .eq)) or
            (dc == -1 and (k == .le or k == .lt or k == .eq));
        if (is_up) {
            const bound = if (strict_up)
                try self.lin_add_sub(self.vals.items[rhs_val].int_v, .{ .offset = 1 }, true)
            else
                rhs_val;
            try ubs.append(self.gpa, bound);
        }
        if (is_lo) {
            const bound = if (strict_lo)
                try self.lin_add_sub(self.vals.items[rhs_val].int_v, .{ .offset = 1 }, false)
            else
                rhs_val;
            try lbs.append(self.gpa, bound);
        }
        return true;
    }

    fn find_lin_coeff(terms: []const smt.LinTerm, target: smt.ArithVar) i128 {
        assert(terms.len < invalid);
        for (terms) |t| {
            if (t.var_id == target) return t.coeff;
        }
        return 0;
    }

    fn lin_without_var(self: *Lowerer, e: LinExpr, target: smt.ArithVar) SymError!SymValId {
        assert(@as(usize, e.start) + e.len <= self.lin_terms.items.len);
        try self.lin_terms.ensureUnusedCapacity(self.gpa, e.len);
        const start: u32 = @intCast(self.lin_terms.items.len);
        for (self.lin_slice(e)) |t| {
            if (t.var_id != target) self.lin_terms.appendAssumeCapacity(t);
        }
        const len: u32 = @intCast(self.lin_terms.items.len - start);
        return self.add_val(.{ .int_v = .{ .offset = e.offset, .start = start, .len = len } });
    }

    fn expr_uses_var(
        self: *Lowerer,
        n: NodeId,
        env_id: u32,
        bind_id: u32,
        dvar: smt.ArithVar,
    ) bool {
        assert(n != invalid and env_id < self.env.cells.items.len);
        // Conservative check: check if `dvar` is referenced in `bind_id` and `n` mentions its name.
        var cur = bind_id;
        var vname: StrId = invalid;
        while (cur != invalid) {
            const b = self.binds.items[cur];
            if (b.kind == .val and self.vals.items[b.a] == .int_v) {
                const le = self.vals.items[b.a].int_v;
                if (le.len == 1 and self.lin_terms.items[le.start].var_id == dvar) {
                    vname = b.name;
                    break;
                }
            }
            cur = b.next;
        }
        if (vname == invalid) return false;
        var stack: [64]NodeId = undefined;
        var sp: usize = 1;
        stack[0] = n;
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            if (steps >= 512) return true;
            sp -= 1;
            switch (self.env.node(stack[sp])) {
                .ident => |id| if (id.module_alias == invalid and id.name == vname) return true,
                .op => |o| for (self.env.node_ids(o.args)) |a| {
                    if (sp >= stack.len) return true;
                    stack[sp] = a;
                    sp += 1;
                },
                .apply => |ap| for (self.env.node_ids(ap.args)) |a| {
                    if (sp >= stack.len) return true;
                    stack[sp] = a;
                    sp += 1;
                },
                else => return true,
            }
        }
        return false;
    }

    fn encode_conj_enabled(
        self: *Lowerer,
        root: NodeId,
        env0: u32,
        bind0: u32,
        cur: []const SymValId,
    ) SymError!smt.Lit {
        assert(root != invalid and cur.len == self.env.var_count());
        var guards: std.ArrayList(smt.Lit) = .empty;
        defer guards.deinit(self.gpa);
        const assigned = try self.gpa.alloc(bool, self.env.var_count());
        defer self.gpa.free(assigned);
        @memset(assigned, false);
        const Item = struct { node: NodeId, env: u32, bind: u32 };
        var stack: std.ArrayList(Item) = .empty;
        defer stack.deinit(self.gpa);
        try stack.append(self.gpa, .{ .node = root, .env = env0, .bind = bind0 });
        var steps: u32 = 0;
        while (stack.pop()) |it| : (steps += 1) {
            if (steps >= 2048) return error.Unsupported;
            if (try self.expand_enabled_def(it.node, it.env, it.bind)) |exp| {
                try stack.append(self.gpa, .{ .node = exp.node, .env = exp.env, .bind = exp.bind });
                continue;
            }
            const e = self.env.node(it.node);
            if (e == .label) {
                try stack.append(
                    self.gpa,
                    .{ .node = e.label.body, .env = it.env, .bind = it.bind },
                );
                continue;
            }
            if (e == .op and (e.op.kind == .and_op or e.op.kind == .conj_list)) {
                for (self.env.node_ids(e.op.args)) |a| {
                    try stack.append(self.gpa, .{ .node = a, .env = it.env, .bind = it.bind });
                }
                continue;
            }
            const did_asgn = try self.try_consume_primed_assign(
                it.node,
                it.env,
                it.bind,
                cur,
                assigned,
                &guards,
            );
            if (did_asgn) continue;
            if (self.node_has_prime(it.node, it.env, it.bind)) return error.Unsupported;
            try guards.append(
                self.gpa,
                try self.lower_pred_with_bind(it.node, it.env, it.bind, cur, .both),
            );
        }
        return self.solver.mk_and(guards.items);
    }

    fn try_consume_primed_assign(
        self: *Lowerer,
        n: NodeId,
        env_id: u32,
        bind_id: u32,
        cur: []const SymValId,
        assigned: []bool,
        guards: *std.ArrayList(smt.Lit),
    ) SymError!bool {
        assert(n != invalid and assigned.len == self.env.var_count());
        const e = self.env.node(n);
        if (e != .op) return false;
        const args = self.env.node_ids(e.op.args);
        if (e.op.kind == .unchanged and args.len == 1) {
            var vars_buf: [16]u8 = undefined;
            const len = (self.env.resolve_unchanged_vars(args[0], env_id, &vars_buf) catch
                return error.Unsupported) orelse return error.Unsupported;
            for (vars_buf[0..len]) |vi| {
                if (assigned[vi]) return error.Unsupported;
                assigned[vi] = true;
            }
            return true;
        }
        if (e.op.kind == .eq and args.len == 2) {
            if (self.primed_var_index(args[0], env_id)) |vi| {
                if (self.node_has_prime(args[1], env_id, bind_id)) return error.Unsupported;
                if (assigned[vi]) return error.Unsupported;
                assigned[vi] = true;
                return true;
            }
            if (self.primed_var_index(args[1], env_id)) |vi| {
                if (self.node_has_prime(args[0], env_id, bind_id)) return error.Unsupported;
                if (assigned[vi]) return error.Unsupported;
                assigned[vi] = true;
                return true;
            }
        }
        if (e.op.kind == .in_set and args.len == 2) {
            if (self.primed_var_index(args[0], env_id)) |vi| {
                if (self.node_has_prime(args[1], env_id, bind_id)) return error.Unsupported;
                if (assigned[vi]) return error.Unsupported;
                assigned[vi] = true;
                const set_v = try self.lower_expr_with_bind(args[1], env_id, bind_id, cur, .both);
                try guards.append(self.gpa, try self.encode_set_nonempty(set_v));
                return true;
            }
        }
        return false;
    }

    fn encode_set_nonempty(self: *Lowerer, set_id: SymValId) SymError!smt.Lit {
        assert(set_id < self.vals.items.len);
        return switch (self.vals.items[set_id]) {
            .set_const => |sv| if (self.env.pool.is_definitely_nonempty(sv))
                smt.lit_true
            else if (self.env.pool.known_size(sv) == 0)
                smt.lit_false
            else
                return error.Unsupported,
            .set_interval => |iv| blk: {
                const lo = self.vals.items[iv.lo].int_v;
                const hi = self.vals.items[iv.hi].int_v;
                break :blk try self.solver.mk_le(
                    self.lin_slice(lo),
                    lo.offset,
                    self.lin_slice(hi),
                    hi.offset,
                );
            },
            .set_enum => |r| if (r.len > 0) smt.lit_true else smt.lit_false,
            else => error.Unsupported,
        };
    }

    fn primed_var_index(self: *Lowerer, n: NodeId, env_id: u32) ?u32 {
        assert(n != invalid and env_id < self.env.cells.items.len);
        const e = self.env.node(n);
        if (e != .op or e.op.kind != .prime) return null;
        const inner = self.env.node_ids(e.op.args)[0];
        const ie = self.env.node(inner);
        if (ie != .ident) return null;
        const res = self.env.resolve_ref(
            ie.ident.name,
            ie.ident.module_alias,
            env_id,
            &.{},
        ) catch return null;
        if (res.kind == .sym and res.sym.kind == .variable) {
            return self.env.var_index.get(res.name);
        }
        return null;
    }

    const PrimeScanItem = struct { node: NodeId, env: u32, bind: u32, depth: u16 };

    fn node_has_prime(self: *Lowerer, root: NodeId, env0: u32, bind0: u32) bool {
        assert(root != invalid and env0 < self.env.cells.items.len);
        var stack: [128]PrimeScanItem = undefined;
        var sp: usize = 1;
        stack[0] = .{ .node = root, .env = env0, .bind = bind0, .depth = 0 };
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            if (steps >= 1024) return true;
            sp -= 1;
            const it = stack[sp];
            if (it.depth >= max_call_depth) return true;
            if (self.step_prime_scan(it, &stack, &sp)) return true;
        }
        return false;
    }

    fn push_prime_item(
        stack: *[128]PrimeScanItem,
        sp: *usize,
        nid: NodeId,
        env_id: u32,
        bind_id: u32,
        depth: u16,
    ) bool {
        assert(nid != invalid and sp.* <= stack.len);
        if (sp.* >= stack.len) return false;
        stack[sp.*] = .{ .node = nid, .env = env_id, .bind = bind_id, .depth = depth };
        sp.* += 1;
        return true;
    }

    fn step_prime_scan(
        self: *Lowerer,
        it: PrimeScanItem,
        stack: *[128]PrimeScanItem,
        sp: *usize,
    ) bool {
        assert(it.node != invalid and it.env < self.env.cells.items.len);
        switch (self.env.node(it.node)) {
            .op => |o| {
                if (o.kind == .prime or o.kind == .unchanged or o.kind == .box_act or
                    o.kind == .angle_act) return true;
                for (self.env.node_ids(o.args)) |a| {
                    if (!push_prime_item(stack, sp, a, it.env, it.bind, it.depth)) return true;
                }
            },
            .ident, .apply => {
                const ne = self.env.node(it.node);
                if (ne == .apply) {
                    for (self.env.node_ids(ne.apply.args)) |a| {
                        if (!push_prime_item(stack, sp, a, it.env, it.bind, it.depth)) return true;
                    }
                }
                if (self.expand_enabled_def(it.node, it.env, it.bind) catch return true) |exp| {
                    if (!push_prime_item(stack, sp, exp.node, exp.env, exp.bind, it.depth + 1)) {
                        return true;
                    }
                }
            },
            .if_expr => |ie| {
                if (!push_prime_item(stack, sp, ie.cond, it.env, it.bind, it.depth)) return true;
                if (!push_prime_item(stack, sp, ie.then_br, it.env, it.bind, it.depth)) return true;
                if (!push_prime_item(stack, sp, ie.else_br, it.env, it.bind, it.depth)) return true;
            },
            .quant => |q| {
                if (!push_prime_item(stack, sp, q.body, it.env, it.bind, it.depth)) return true;
                const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds);
                for (bs) |b| {
                    if (b.set_node != invalid) {
                        if (!push_prime_item(stack, sp, b.set_node, it.env, it.bind, it.depth)) {
                            return true;
                        }
                    }
                }
            },
            .let_in => |li| {
                if (!push_prime_item(stack, sp, li.body, it.env, it.bind, it.depth + 1)) {
                    return true;
                }
            },
            .label => |lb| {
                if (!push_prime_item(stack, sp, lb.body, it.env, it.bind, it.depth)) return true;
            },
            else => {},
        }
        return false;
    }

    fn lower_pred_with_bind(
        self: *Lowerer,
        node: NodeId,
        env_id: u32,
        bind_id: u32,
        cur: []const SymValId,
        pol: Polarity,
    ) SymError!smt.Lit {
        const sv = try self.lower_expr_with_bind(node, env_id, bind_id, cur, pol);
        if (self.vals.items[sv] != .bool_v) return error.Unsupported;
        return self.vals.items[sv].bool_v;
    }

    fn lower_expr_with_bind(
        self: *Lowerer,
        node: NodeId,
        env_id: u32,
        bind_id: u32,
        cur: []const SymValId,
        pol: Polarity,
    ) SymError!SymValId {
        assert(node != invalid and env_id < self.env.cells.items.len);
        self.frames.clearRetainingCapacity();
        self.vstack.clearRetainingCapacity();
        self.active_defs.clearRetainingCapacity();
        self.cur_state = cur;
        self.nxt_state = null;
        self.record_skolems = false;
        try self.push_frame(.{
            .kind = .eval_node,
            .node = node,
            .env = env_id,
            .bind = bind_id,
            .pol = pol,
            .primed = false,
        });
        var steps: u32 = 0;
        while (self.frames.items.len > 0) : (steps += 1) {
            if (steps >= max_lower_steps) return error.Unsupported;
            try self.step_frame();
        }
        assert(self.vstack.items.len == 1);
        return self.vstack.pop().?;
    }

    // ---------------------------------------------------------------- Model decoding (iterative!)

    fn eval_lin_model(self: *const Lowerer, e: LinExpr) SymError!i128 {
        assert(self.solver.has_model);
        var acc = e.offset;
        for (self.lin_slice(e)) |t| {
            const mv = self.solver.model_int(t.var_id);
            const prod = try smt.checked_mul(t.coeff, mv);
            acc = try smt.checked_add(acc, prod);
        }
        return acc;
    }

    const DecodeItem = struct { id: SymValId, stage: u8, base: u32 };

    fn decode_sym_val(self: *Lowerer, root: SymValId) SymError!ValueId {
        assert(self.solver.has_model and root < self.vals.items.len);
        var stack: [128]DecodeItem = undefined;
        var sp: usize = 1;
        stack[0] = .{ .id = root, .stage = 0, .base = 0 };
        var res: std.ArrayList(ValueId) = .empty;
        defer res.deinit(self.gpa);
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            assert(steps < 4096);
            const top = &stack[sp - 1];
            const sv = self.vals.items[top.id];
            if (top.stage == 0) {
                if (try self.decode_sym_leaf(sv, &res)) {
                    sp -= 1;
                    continue;
                }
                top.stage = 1;
                top.base = @intCast(res.items.len);
                try self.push_decode_children(sv, &stack, &sp);
                continue;
            }
            const built = try self.finish_decode_composite(sv, res.items[top.base..]);
            res.items.len = top.base;
            try res.append(self.gpa, built);
            sp -= 1;
        }
        assert(res.items.len == 1);
        return res.items[0];
    }

    fn decode_sym_leaf(
        self: *Lowerer,
        sv: SymVal,
        res: *std.ArrayList(ValueId),
    ) SymError!bool {
        assert(self.solver.has_model);
        switch (sv) {
            .bool_v => |l| {
                try res.append(self.gpa, self.env.pool.mk_bool(self.solver.model_bool(l)));
                return true;
            },
            .int_v => |le| {
                const iv = try self.eval_lin_model(le);
                if (iv < value.tlc_int_min or iv > value.tlc_int_max) {
                    return error.ArithmeticOverflow;
                }
                const vid = self.env.pool.mk_int_in(.perm, @intCast(iv)) catch
                    return error.EvalFailed;
                try res.append(self.gpa, vid);
                return true;
            },
            .enum_v => |ev| {
                const code: i128 = switch (ev) {
                    .constant => |c| c,
                    .sym => |av| self.solver.model_int(av),
                };
                const vid = self.enums.decode(code) orelse return error.EvalFailed;
                try res.append(self.gpa, vid);
                return true;
            },
            .tuple_v, .record_v, .fcn_v => return false,
            else => return error.Unsupported,
        }
    }

    fn push_decode_children(
        self: *Lowerer,
        sv: SymVal,
        stack: *[128]DecodeItem,
        sp: *usize,
    ) SymError!void {
        assert(sp.* > 0 and sp.* <= stack.len);
        switch (sv) {
            .tuple_v => |t| {
                if (sp.* + t.len > stack.len) return error.Unsupported;
                var k: usize = t.len;
                while (k > 0) {
                    k -= 1;
                    stack[sp.*] = .{ .id = self.val_ids.items[t.start + k], .stage = 0, .base = 0 };
                    sp.* += 1;
                }
            },
            .record_v => |r| {
                if (sp.* + r.len > stack.len) return error.Unsupported;
                var k: usize = r.len;
                while (k > 0) {
                    k -= 1;
                    stack[sp.*] = .{
                        .id = self.fields.items[r.start + k].val,
                        .stage = 0,
                        .base = 0,
                    };
                    sp.* += 1;
                }
            },
            .fcn_v => |f| {
                if (sp.* + f.len > stack.len) return error.Unsupported;
                var k: usize = f.len;
                while (k > 0) {
                    k -= 1;
                    stack[sp.*] = .{
                        .id = self.fcn_entries.items[f.start + k].val,
                        .stage = 0,
                        .base = 0,
                    };
                    sp.* += 1;
                }
            },
            else => unreachable,
        }
    }

    fn finish_decode_composite(
        self: *Lowerer,
        sv: SymVal,
        items: []const ValueId,
    ) SymError!ValueId {
        assert(items.len <= max_fcn_dom);
        const raw = switch (sv) {
            .tuple_v => self.env.pool.mk_tuple(items) catch return error.EvalFailed,
            .record_v => |r| blk: {
                var names: [max_fcn_dom]StrId = undefined;
                for (0..r.len) |i| names[i] = self.fields.items[r.start + i].name;
                break :blk self.env.pool.mk_record_sorted(
                    .scratch,
                    names[0..r.len],
                    items,
                ) catch return error.EvalFailed;
            },
            .fcn_v => |f| blk: {
                var keys: [max_fcn_dom]ValueId = undefined;
                for (0..f.len) |i| keys[i] = self.fcn_entries.items[f.start + i].key;
                break :blk self.env.pool.mk_fcn_sorted(
                    .scratch,
                    keys[0..f.len],
                    items,
                ) catch return error.EvalFailed;
            },
            else => unreachable,
        };
        return self.env.pool.promote(raw) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return error.EvalFailed,
        };
    }
};

// ==================================================================== Concrete Replay & Trace

const ConcreteWitness = struct {
    quant_node: NodeId,
    var_name: StrId,
    val: ValueId,
};

/// Independently verifies `pred` on `(cur, nxt)` through `eval.ModelEnv`.
/// For steps without huge Skolemized `\E`, calls `env.eval_pred` directly.
/// When Skolem witnesses are present (e.g. `\E amt \in 1..10^9 : ...`), checks `w \in eval(S)`
/// and verifies the body with `v := w` bound via `env.bind_const` (zero enumeration, 100% sound!).
fn eval_pred_bounded(
    env: *ModelEnv,
    node: NodeId,
    env_id: u32,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
) value.Error!bool {
    assert(node != invalid and cur.len == env.var_count());
    const prev = env.step_budget;
    env.step_budget = const_eval_budget;
    defer env.step_budget = prev;
    return env.eval_pred(.{ .name = env.vars.items[0], .node = node, .env = env_id }, cur, nxt);
}

fn verify_pred_concrete(
    gpa: Allocator,
    env: *ModelEnv,
    node: NodeId,
    env_id: u32,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    witnesses: []const ConcreteWitness,
) SymError!bool {
    assert(node != invalid and cur.len == env.var_count());
    defer env.reset_scratch();
    if (witnesses.len > 0) {
        return verify_with_witnesses(gpa, env, node, env_id, cur, nxt, witnesses);
    }
    const direct = eval_pred_bounded(env, node, env_id, cur, nxt);
    if (direct) |ok| return ok else |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        env.abort();
        env.reset_scratch();
        return error.EvalFailed;
    }
}

const VerifyGoal = struct { node: NodeId, env: u32, depth: u16 };
const VerifyChoice = struct {
    args_start: u32,
    args_len: u32,
    next_idx: u32,
    env: u32,
    depth: u16,
    snap_start: u32,
    snap_len: u32,
};
const VerifyStepOutcome = enum { progress, fail };

fn verify_with_witnesses(
    gpa: Allocator,
    env: *ModelEnv,
    root: NodeId,
    env0: u32,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    witnesses: []const ConcreteWitness,
) SymError!bool {
    assert(root != invalid and witnesses.len > 0);
    var goals: std.ArrayList(VerifyGoal) = .empty;
    defer goals.deinit(gpa);
    var choices: std.ArrayList(VerifyChoice) = .empty;
    defer choices.deinit(gpa);
    var snaps: std.ArrayList(VerifyGoal) = .empty;
    defer snaps.deinit(gpa);
    try goals.append(gpa, .{ .node = root, .env = env0, .depth = 0 });
    var steps: u32 = 0;
    while (goals.pop()) |g| : (steps += 1) {
        if (steps >= 2048) return false;
        const out = if (g.depth >= max_call_depth)
            VerifyStepOutcome.fail
        else
            try step_verify_goal(gpa, env, g, cur, nxt, witnesses, &goals, &choices, &snaps);
        if (out == .fail) {
            if (!try backtrack_verify(gpa, env, &goals, &choices, &snaps)) return false;
        }
    }
    return true;
}

fn step_verify_goal(
    gpa: Allocator,
    env: *ModelEnv,
    g: VerifyGoal,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    witnesses: []const ConcreteWitness,
    goals: *std.ArrayList(VerifyGoal),
    choices: *std.ArrayList(VerifyChoice),
    snaps: *std.ArrayList(VerifyGoal),
) SymError!VerifyStepOutcome {
    assert(g.node != invalid and cur.len == env.var_count());
    switch (env.node(g.node)) {
        .label => |lb| {
            try goals.append(gpa, .{ .node = lb.body, .env = g.env, .depth = g.depth });
            return .progress;
        },
        .quant => |q| if (!q.is_forall) {
            if (try try_verify_quant(gpa, env, q, g, cur, nxt, witnesses, goals)) |out| return out;
        },
        .if_expr => |ie| {
            const cond = eval_pred_clean(env, ie.cond, g.env, cur, nxt) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return .fail;
            };
            const br = if (cond) ie.then_br else ie.else_br;
            try goals.append(gpa, .{ .node = br, .env = g.env, .depth = g.depth + 1 });
            return .progress;
        },
        .op => |o| {
            const args = env.node_ids(o.args);
            if (o.kind == .and_op or o.kind == .conj_list) {
                for (args) |a| {
                    try goals.append(gpa, .{ .node = a, .env = g.env, .depth = g.depth + 1 });
                }
                return .progress;
            }
            if (o.kind == .or_op or o.kind == .disj_list) {
                return push_verify_disj(gpa, o.args, g, goals, choices, snaps, args);
            }
        },
        .ident, .apply => {
            if (env.expand_goal(g.node, g.env) catch null) |exp| {
                try env.end_persistent();
                try goals.append(gpa, .{ .node = exp.node, .env = exp.env, .depth = g.depth + 1 });
                return .progress;
            }
        },
        else => {},
    }
    const ok = eval_pred_clean(env, g.node, g.env, cur, nxt) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .fail;
    };
    return if (ok) .progress else .fail;
}

fn try_verify_quant(
    gpa: Allocator,
    env: *ModelEnv,
    q: anytype,
    g: VerifyGoal,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    witnesses: []const ConcreteWitness,
    goals: *std.ArrayList(VerifyGoal),
) SymError!?VerifyStepOutcome {
    assert(g.node != invalid and !q.is_forall);
    const bs = ast.AstStore.get_slice(ast.Bound, &env.store.bounds, q.bounds);
    if (bs.len != 1 or bs[0].names.len != 1) return null;
    const vname = env.str_ids(bs[0].names)[0];
    const wval = find_witness(witnesses, g.node, vname) orelse return null;
    const in_dom = try verify_witness_domain(env, bs[0].set_node, g.env, cur, nxt, wval);
    if (!in_dom) return .fail;
    const benv = env.bind_const(g.env, vname, wval) catch return .fail;
    try goals.append(gpa, .{ .node = q.body, .env = benv, .depth = g.depth + 1 });
    return .progress;
}

fn push_verify_disj(
    gpa: Allocator,
    args_r: ast.RangeSlice,
    g: VerifyGoal,
    goals: *std.ArrayList(VerifyGoal),
    choices: *std.ArrayList(VerifyChoice),
    snaps: *std.ArrayList(VerifyGoal),
    args: []const NodeId,
) SymError!VerifyStepOutcome {
    assert(args.len == args_r.len);
    if (args.len == 0) return .fail;
    if (args.len > 1) {
        if (choices.items.len >= 64) return .fail;
        const snap_start: u32 = @intCast(snaps.items.len);
        try snaps.appendSlice(gpa, goals.items);
        try choices.append(gpa, .{
            .args_start = args_r.start,
            .args_len = args_r.len,
            .next_idx = 1,
            .env = g.env,
            .depth = g.depth,
            .snap_start = snap_start,
            .snap_len = @intCast(goals.items.len),
        });
    }
    try goals.append(gpa, .{ .node = args[0], .env = g.env, .depth = g.depth + 1 });
    return .progress;
}

fn backtrack_verify(
    gpa: Allocator,
    env: *const ModelEnv,
    goals: *std.ArrayList(VerifyGoal),
    choices: *std.ArrayList(VerifyChoice),
    snaps: *std.ArrayList(VerifyGoal),
) SymError!bool {
    assert(snaps.items.len < invalid);
    if (choices.items.len == 0) return false;
    const ch = &choices.items[choices.items.len - 1];
    assert(ch.next_idx < ch.args_len);
    const snap = snaps.items[ch.snap_start .. ch.snap_start + ch.snap_len];
    goals.clearRetainingCapacity();
    try goals.appendSlice(gpa, snap);
    const nid = env.store.node_ids.items[ch.args_start + ch.next_idx];
    const ch_env = ch.env;
    const ch_depth = ch.depth;
    ch.next_idx += 1;
    if (ch.next_idx >= ch.args_len) {
        snaps.items.len = ch.snap_start;
        _ = choices.pop();
    }
    try goals.append(gpa, .{ .node = nid, .env = ch_env, .depth = ch_depth + 1 });
    return true;
}

fn eval_pred_clean(
    env: *ModelEnv,
    node: NodeId,
    env_id: u32,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
) value.Error!bool {
    assert(node != invalid and cur.len == env.var_count());
    const tried = eval_pred_bounded(env, node, env_id, cur, nxt);
    if (tried) |ok| {
        env.reset_scratch();
        return ok;
    } else |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        env.abort();
        env.reset_scratch();
        return err;
    }
}

fn verify_witness_domain(
    env: *ModelEnv,
    set_node: NodeId,
    env_id: u32,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    wval: ValueId,
) SymError!bool {
    assert(set_node != invalid and wval != none_val);
    const sv = env.eval_value(
        .{ .name = env.vars.items[0], .node = set_node, .env = env_id },
        cur,
        nxt,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            env.abort();
            env.reset_scratch();
            return false;
        },
    };
    const in_dom = env.pool.contains(sv, wval) catch false;
    env.reset_scratch();
    return in_dom;
}

fn find_witness(ws: []const ConcreteWitness, qnode: NodeId, vname: StrId) ?ValueId {
    assert(qnode != invalid and vname != invalid);
    for (ws) |w| {
        if (w.quant_node == qnode and w.var_name == vname) return w.val;
    }
    return null;
}

fn format_trace(
    gpa: Allocator,
    env: *ModelEnv,
    states: []const ValueId,
    acts: []const i32,
    diff_trace: bool,
) SymError![]u8 {
    const n = env.var_count();
    assert(n > 0 and states.len == acts.len * n);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (acts, 0..) |act, i| {
        const row = states[i * n .. (i + 1) * n];
        const prev: ?[]const ValueId = if (diff_trace and i > 0)
            states[(i - 1) * n .. i * n]
        else
            null;
        const nxt: ?[]const ValueId = if (i + 1 < acts.len)
            states[(i + 1) * n .. (i + 2) * n]
        else
            null;
        try format_trace_state(gpa, env, &out, i + 1, act, row, nxt, prev);
    }
    return out.toOwnedSlice(gpa);
}

fn format_trace_state(
    gpa: Allocator,
    env: *ModelEnv,
    out: *std.ArrayList(u8),
    num: usize,
    act: i32,
    row: []const ValueId,
    nxt: ?[]const ValueId,
    prev: ?[]const ValueId,
) SymError!void {
    assert(num >= 1 and row.len == env.var_count());
    if (num > 1) try out.append(gpa, '\n');
    try out.print(gpa, "State {d}: ", .{num});
    if (act < 0) {
        try out.appendSlice(gpa, "<Initial predicate>\n");
    } else {
        const a = env.actions.items[@intCast(act)];
        try out.print(gpa, "<{s}{s} ", .{ env.name_text(a.name), env.action_params(a) });
        env.loc_text(a.node, out) catch return error.OutOfMemory;
        try out.appendSlice(gpa, ">\n");
    }
    if (env.alias) |al| {
        const mark = out.items.len;
        if (format_alias(gpa, env, out, al, row, nxt)) return else |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            out.shrinkRetainingCapacity(mark);
        }
    }
    if (prev) |pr| return format_diff_vars(gpa, env, out, row, pr);
    for (env.vars.items, 0..) |v, k| {
        if (row.len > 1) try out.appendSlice(gpa, "/\\ ");
        try out.print(gpa, "{s} = ", .{env.name_text(v)});
        env.pool.format_value(row[k], out) catch return error.EvalFailed;
        try out.append(gpa, '\n');
    }
}

fn format_diff_vars(
    gpa: Allocator,
    env: *ModelEnv,
    out: *std.ArrayList(u8),
    row: []const ValueId,
    pr: []const ValueId,
) SymError!void {
    assert(row.len == pr.len and row.len == env.var_count());
    var changed: usize = 0;
    for (row, pr) |rv, pv| {
        const same = rv == pv or (env.pool.value_eq(rv, pv) catch false);
        if (!same) changed += 1;
    }
    if (changed == 0) {
        try out.appendSlice(gpa, "(unchanged)\n");
        return;
    }
    for (env.vars.items, 0..) |v, k| {
        const same = row[k] == pr[k] or (env.pool.value_eq(row[k], pr[k]) catch false);
        if (same) continue;
        if (changed > 1) try out.appendSlice(gpa, "/\\ ");
        try out.print(gpa, "{s} = ", .{env.name_text(v)});
        env.pool.format_value(row[k], out) catch return error.EvalFailed;
        try out.append(gpa, '\n');
    }
}

fn format_alias(
    gpa: Allocator,
    env: *ModelEnv,
    out: *std.ArrayList(u8),
    al: eval.Pred,
    row: []const ValueId,
    nxt: ?[]const ValueId,
) value.Error!void {
    assert(al.node != invalid and row.len == env.var_count());
    const rec = try env.eval_value(al, row, nxt orelse row);
    defer env.reset_scratch();
    const p = &env.pool;
    if (p.tag(rec) != .record) return p.fail_value("The ALIAS is not a record: ", rec, "");
    var k: u32 = 0;
    while (k < p.fcn_len(rec)) : (k += 1) {
        if (p.fcn_len(rec) > 1) try out.appendSlice(gpa, "/\\ ");
        try out.print(gpa, "{s} = ", .{env.name_text(p.kid(rec, k))});
        try p.format_value(p.fcn_val_at(rec, k), out);
        try out.append(gpa, '\n');
    }
}

// ==================================================================== BMC + k-Induction Driver

const Driver = struct {
    gpa: Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    check_deadlock: bool,
    enums: EnumTable = .{},
    schemas: SchemaPool = .{},
    var_schemas: []u32 = &.{},
    bmc: Lowerer = undefined,
    ind: Lowerer = undefined,
    solvers_ready: bool = false,
    bmc_states: std.ArrayList([]SymValId) = .empty,
    ind_states: std.ArrayList([]SymValId) = .empty,

    fn deinit(self: *Driver) void {
        assert(self.var_schemas.len == 0 or self.var_schemas.len == self.env.var_count());
        for (self.bmc_states.items) |st| self.gpa.free(st);
        self.bmc_states.deinit(self.gpa);
        for (self.ind_states.items) |st| self.gpa.free(st);
        self.ind_states.deinit(self.gpa);
        if (self.solvers_ready) {
            self.bmc.deinit();
            self.ind.deinit();
        }
        if (self.var_schemas.len > 0) self.gpa.free(self.var_schemas);
        self.schemas.deinit(self.gpa);
        self.enums.deinit(self.gpa);
    }

    fn setup(self: *Driver) SymError!void {
        assert(!self.solvers_ready and self.env.frozen);
        const n = self.env.var_count();
        self.var_schemas = try self.gpa.alloc(u32, n);
        @memset(self.var_schemas, invalid);
        var inf: SchemaInfer = .{
            .gpa = self.gpa,
            .env = self.env,
            .enums = &self.enums,
            .schemas = &self.schemas,
            .var_schemas = self.var_schemas,
        };
        try inf.run();
        self.bmc = try Lowerer.init(self.gpa, self.env, &self.enums, &self.schemas);
        errdefer self.bmc.deinit();
        self.ind = try Lowerer.init(self.gpa, self.env, &self.enums, &self.schemas);
        self.solvers_ready = true;
    }

    fn encode_init(self: *Driver, low: *Lowerer, st: []const SymValId) SymError!smt.Lit {
        assert(st.len == self.env.var_count());
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (self.env.init_preds.items) |p| {
            try conj.append(self.gpa, try low.lower_pred(p.node, p.env, st, null, .pos, 0, true));
        }
        return low.solver.mk_and(conj.items);
    }

    fn encode_next(
        self: *Driver,
        low: *Lowerer,
        cur: []const SymValId,
        nxt: []const SymValId,
        step: u32,
        record_skolems: bool,
    ) SymError!smt.Lit {
        assert(cur.len == self.env.var_count() and nxt.len == self.env.var_count());
        if (self.env.actions.items.len == 0) return smt.lit_false;
        var disj: std.ArrayList(smt.Lit) = .empty;
        defer disj.deinit(self.gpa);
        for (self.env.actions.items) |a| {
            try disj.append(
                self.gpa,
                try low.lower_pred(a.node, a.env, cur, nxt, .pos, step, record_skolems),
            );
        }
        return low.solver.mk_or(disj.items);
    }

    fn encode_constraints(self: *Driver, low: *Lowerer, st: []const SymValId) SymError!smt.Lit {
        assert(st.len == self.env.var_count());
        if (self.env.constraints.items.len == 0) return smt.lit_true;
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (self.env.constraints.items) |p| {
            try conj.append(self.gpa, try low.lower_pred(p.node, p.env, st, null, .pos, 0, false));
        }
        return low.solver.mk_and(conj.items);
    }

    fn encode_action_constraints(
        self: *Driver,
        low: *Lowerer,
        cur: []const SymValId,
        nxt: []const SymValId,
    ) SymError!smt.Lit {
        assert(cur.len == self.env.var_count() and nxt.len == self.env.var_count());
        if (self.env.action_constraints.items.len == 0) return smt.lit_true;
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (self.env.action_constraints.items) |p| {
            try conj.append(self.gpa, try low.lower_pred(p.node, p.env, cur, nxt, .pos, 0, false));
        }
        return low.solver.mk_and(conj.items);
    }

    fn encode_all_invs_pos(self: *Driver, low: *Lowerer, st: []const SymValId) SymError!smt.Lit {
        assert(st.len == self.env.var_count());
        if (self.env.invariants.items.len == 0) return smt.lit_true;
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (self.env.invariants.items) |p| {
            try conj.append(self.gpa, try low.lower_pred(p.node, p.env, st, null, .pos, 0, false));
        }
        return low.solver.mk_and(conj.items);
    }

    fn encode_any_inv_viol(
        self: *Driver,
        low: *Lowerer,
        st: []const SymValId,
        used_skolem_out: *bool,
    ) SymError!smt.Lit {
        assert(st.len == self.env.var_count());
        used_skolem_out.* = false;
        if (self.env.invariants.items.len == 0) return smt.lit_false;
        var disj: std.ArrayList(smt.Lit) = .empty;
        defer disj.deinit(self.gpa);
        for (self.env.invariants.items) |p| {
            const lit = try low.lower_pred(p.node, p.env, st, null, .neg, 0, false);
            if (low.used_skolem) used_skolem_out.* = true;
            try disj.append(self.gpa, smt.neg(lit));
        }
        return low.solver.mk_or(disj.items);
    }

    fn run(self: *Driver) SymError!types.CheckResult {
        assert(self.solvers_ready);
        const s0_bmc = try self.bmc.alloc_state(self.var_schemas);
        try self.bmc_states.append(self.gpa, s0_bmc);
        const init_lit = try self.encode_init(&self.bmc, s0_bmc);
        try self.bmc.solver.assert_lit(init_lit);

        // Validate deadlock enabledness encoding upfront if check_deadlock is active.
        if (self.check_deadlock) {
            _ = try self.bmc.encode_next_enabled(s0_bmc);
        }

        // Check whether Init itself is UNSAT (0 initial states => vacuously safe!).
        const init_st = try self.bmc.solver.solve(&.{});
        if (init_st == .unknown) return self.unknown_result("initial predicate", 0);
        if (init_st == .unsat) return self.proved_result(0);

        const s0_ind = try self.ind.alloc_state(self.var_schemas);
        try self.ind_states.append(self.gpa, s0_ind);

        const max_depth = self.opts.symbolic_depth;
        var k: u32 = 0;
        while (k <= max_depth) : (k += 1) {
            if (try self.step_bmc(k)) |res| return res;
            if (try self.step_kinduction(k)) |res| return res;
        }
        return self.bounded_ok_result(max_depth);
    }

    fn step_bmc(self: *Driver, k: u32) SymError!?types.CheckResult {
        assert(self.bmc_states.items.len == @max(@as(usize, 1), k));
        if (k > 0) {
            const prev = self.bmc_states.items[k - 1];
            try self.bmc.solver.assert_lit(try self.encode_constraints(&self.bmc, prev));
            if (k > 1) {
                try self.bmc.solver.assert_lit(try self.encode_action_constraints(
                    &self.bmc,
                    self.bmc_states.items[k - 2],
                    prev,
                ));
            }
            const sk = try self.bmc.alloc_state(self.var_schemas);
            try self.bmc_states.append(self.gpa, sk);
            const tlit = try self.encode_next(&self.bmc, prev, sk, k, true);
            try self.bmc.solver.assert_lit(tlit);
        }
        const cur = self.bmc_states.items[k];
        if (self.env.invariants.items.len > 0) {
            var used_sk = false;
            const bad_inv = try self.encode_any_inv_viol(&self.bmc, cur, &used_sk);
            switch (try self.bmc.solver.solve(&.{bad_inv})) {
                .sat => return try self.replay_and_report(k, false),
                .unknown => return try self.unknown_result("BMC invariant check", k),
                .unsat => if (!used_sk) try self.bmc.solver.assert_lit(smt.neg(bad_inv)),
            }
        }
        if (self.check_deadlock) {
            const en = try self.bmc.encode_next_enabled(cur);
            const c_ok = try self.encode_constraints(&self.bmc, cur);
            const ac_ok = if (k > 0)
                try self.encode_action_constraints(&self.bmc, self.bmc_states.items[k - 1], cur)
            else
                smt.lit_true;
            const dead_k = try self.bmc.solver.mk_and(&.{ c_ok, ac_ok, smt.neg(en) });
            switch (try self.bmc.solver.solve(&.{dead_k})) {
                .sat => return try self.replay_and_report(k, true),
                .unknown => return try self.unknown_result("BMC deadlock check", k),
                .unsat => try self.bmc.solver.assert_lit(smt.neg(dead_k)),
            }
        }
        return null;
    }

    fn step_kinduction(self: *Driver, k: u32) SymError!?types.CheckResult {
        assert(self.ind_states.items.len == k + 1);
        const sk = self.ind_states.items[k];
        try self.ind.solver.assert_lit(try self.encode_all_invs_pos(&self.ind, sk));
        try self.ind.solver.assert_lit(try self.encode_constraints(&self.ind, sk));
        if (self.check_deadlock) {
            try self.ind.solver.assert_lit(try self.ind.encode_next_enabled(sk));
        }
        if (k > 0) {
            try self.ind.solver.assert_lit(try self.encode_action_constraints(
                &self.ind,
                self.ind_states.items[k - 1],
                sk,
            ));
            // Simple-path distinctness: s_i != s_k for all 0 <= i < k.
            for (0..k) |i| {
                const eq = try self.ind.encode_state_eq(self.ind_states.items[i], sk);
                try self.ind.solver.assert_lit(smt.neg(eq));
            }
        }
        const sn = try self.ind.alloc_state(self.var_schemas);
        try self.ind_states.append(self.gpa, sn);
        const tlit = try self.encode_next(&self.ind, sk, sn, k, false);
        try self.ind.solver.assert_lit(tlit);

        var used_sk = false;
        const bad_inv = try self.encode_any_inv_viol(&self.ind, sn, &used_sk);
        const bad_next = if (self.check_deadlock) blk: {
            const en = try self.ind.encode_next_enabled(sn);
            const c_ok = try self.encode_constraints(&self.ind, sn);
            const ac_ok = try self.encode_action_constraints(&self.ind, sk, sn);
            const bad_dl = try self.ind.solver.mk_and(&.{ c_ok, ac_ok, smt.neg(en) });
            break :blk try self.ind.solver.mk_or(&.{ bad_inv, bad_dl });
        } else bad_inv;

        switch (try self.ind.solver.solve(&.{bad_next})) {
            .unsat => return try self.proved_result(k),
            .sat => return null,
            .unknown => return try self.unknown_result("k-induction step", k),
        }
    }

    /// Decodes the concrete BMC trace and independently replays EVERY step through `eval.ModelEnv`.
    fn replay_and_report(self: *Driver, k: u32, is_deadlock: bool) SymError!types.CheckResult {
        assert(self.bmc.solver.has_model and self.bmc_states.items.len == k + 1);
        const n = self.env.var_count();
        const trace_len: usize = k + 1;
        const rows = try self.gpa.alloc(ValueId, trace_len * n);
        defer self.gpa.free(rows);
        for (0..trace_len) |t| {
            for (0..n) |v| {
                rows[t * n + v] = try self.bmc.decode_sym_val(self.bmc_states.items[t][v]);
            }
        }
        const acts = try self.gpa.alloc(i32, trace_len);
        defer self.gpa.free(acts);
        acts[0] = -1;
        var step_ws: std.ArrayList(ConcreteWitness) = .empty;
        defer step_ws.deinit(self.gpa);
        try self.collect_step_witnesses(0, &step_ws);
        for (self.env.init_preds.items) |p| {
            const ok = try verify_pred_concrete(
                self.gpa,
                self.env,
                p.node,
                p.env,
                rows[0..n],
                null,
                step_ws.items,
            );
            if (!ok) return self.replay_mismatch(k, "initial predicate failed concrete replay");
        }
        for (0..k) |t| {
            if (try self.replay_verify_step(k, @intCast(t), rows, acts, &step_ws)) |fail_res| {
                return fail_res;
            }
        }
        const last = rows[k * n .. (k + 1) * n];
        if (!is_deadlock) return self.finish_inv_violation(k, rows, acts, last);
        return self.finish_deadlock_violation(k, rows, acts, last);
    }

    fn replay_verify_step(
        self: *Driver,
        k: u32,
        t: u32,
        rows: []const ValueId,
        acts: []i32,
        step_ws: *std.ArrayList(ConcreteWitness),
    ) SymError!?types.CheckResult {
        const n = self.env.var_count();
        assert(t < k and rows.len == (k + 1) * n);
        const cur = rows[t * n .. (t + 1) * n];
        const nxt = rows[(t + 1) * n .. (t + 2) * n];
        for (self.env.constraints.items) |c| {
            const ok = try verify_pred_concrete(
                self.gpa,
                self.env,
                c.node,
                c.env,
                cur,
                null,
                &.{},
            );
            if (!ok) return try self.replay_mismatch(k, "CONSTRAINT failed concrete replay");
        }
        if (t > 0) {
            const prev = rows[(t - 1) * n .. t * n];
            for (self.env.action_constraints.items) |ac| {
                const ok = try verify_pred_concrete(
                    self.gpa,
                    self.env,
                    ac.node,
                    ac.env,
                    prev,
                    cur,
                    &.{},
                );
                if (!ok) {
                    return try self.replay_mismatch(k, "ACTION_CONSTRAINT failed concrete replay");
                }
            }
        }
        step_ws.clearRetainingCapacity();
        try self.collect_step_witnesses(t + 1, step_ws);
        var matched: i32 = -1;
        for (self.env.actions.items, 0..) |a, ai| {
            const ok = verify_pred_concrete(
                self.gpa,
                self.env,
                a.node,
                a.env,
                cur,
                nxt,
                step_ws.items,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => false,
            };
            if (ok) {
                matched = @intCast(ai);
                break;
            }
        }
        if (matched < 0) {
            return try self.replay_mismatch(k, "transition step failed concrete replay");
        }
        acts[t + 1] = matched;
        return null;
    }

    fn collect_step_witnesses(
        self: *Driver,
        step: u32,
        out: *std.ArrayList(ConcreteWitness),
    ) SymError!void {
        assert(self.bmc.solver.has_model);
        for (self.bmc.skolems.items) |sk| {
            if (sk.step != step) continue;
            if (!self.bmc.solver.model_bool(sk.guard_lit)) continue;
            const val = self.bmc.decode_sym_val(sk.sym_val) catch continue;
            try out.append(self.gpa, .{
                .quant_node = sk.quant_node,
                .var_name = sk.var_name,
                .val = val,
            });
        }
    }

    fn finish_inv_violation(
        self: *Driver,
        k: u32,
        rows: []const ValueId,
        acts: []const i32,
        last: []const ValueId,
    ) SymError!types.CheckResult {
        assert(last.len == self.env.var_count());
        var violated: ?StrId = null;
        for (self.env.invariants.items) |inv| {
            const holds = try verify_pred_concrete(
                self.gpa,
                self.env,
                inv.node,
                inv.env,
                last,
                null,
                &.{},
            );
            if (!holds) {
                violated = inv.name;
                break;
            }
        }
        const vname = violated orelse return self.replay_mismatch(
            k,
            "invariant violation not confirmed by concrete replay",
        );
        const name_copy = try self.gpa.dupe(u8, self.env.name_text(vname));
        errdefer self.gpa.free(name_copy);
        const trace = try format_trace(self.gpa, self.env, rows, acts, self.opts.diff_trace);
        return .{
            .status = .invariant,
            .violated_name = name_copy,
            .trace_text = trace,
            .depth = k + 1,
            .initial_violation = (k == 0),
            .symbolic_active = true,
            .symbolic_proved = false,
            .symbolic_k = k,
        };
    }

    fn finish_deadlock_violation(
        self: *Driver,
        k: u32,
        rows: []const ValueId,
        acts: []const i32,
        last: []const ValueId,
    ) SymError!types.CheckResult {
        assert(last.len == self.env.var_count());
        for (self.env.constraints.items) |c| {
            const ok = try verify_pred_concrete(
                self.gpa,
                self.env,
                c.node,
                c.env,
                last,
                null,
                &.{},
            );
            if (!ok) return self.replay_mismatch(k, "deadlock state outside CONSTRAINT");
        }
        if (k > 0) {
            const prev = rows[(k - 1) * self.env.var_count() .. k * self.env.var_count()];
            for (self.env.action_constraints.items) |ac| {
                const ok = try verify_pred_concrete(
                    self.gpa,
                    self.env,
                    ac.node,
                    ac.env,
                    prev,
                    last,
                    &.{},
                );
                if (!ok) return self.replay_mismatch(k, "deadlock step outside ACTION_CONSTRAINT");
            }
        }
        // When concrete `eval_next` succeeds within budget (non-huge actions), verify 0 successors!
        var succ_rows: std.ArrayList(ValueId) = .empty;
        defer succ_rows.deinit(self.gpa);
        var succ_acts: std.ArrayList(u32) = .empty;
        defer succ_acts.deinit(self.gpa);
        const prev_budget = self.env.step_budget;
        self.env.step_budget = const_eval_budget;
        const next_res = self.env.eval_next(last, &succ_rows, &succ_acts);
        self.env.step_budget = prev_budget;
        if (next_res) {
            self.env.reset_scratch();
            if (succ_acts.items.len > 0) {
                return self.replay_mismatch(k, "deadlock state has enabled successor in replay");
            }
        } else |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            self.env.abort();
            self.env.reset_scratch();
        }
        const trace = try format_trace(self.gpa, self.env, rows, acts, self.opts.diff_trace);
        return .{
            .status = .deadlock,
            .trace_text = trace,
            .depth = k + 1,
            .symbolic_active = true,
            .symbolic_proved = false,
            .symbolic_k = k,
        };
    }

    fn proved_result(self: *Driver, k: u32) SymError!types.CheckResult {
        assert(self.solvers_ready);
        const msg = try std.fmt.allocPrint(
            self.gpa,
            "Proved safe for all depths via k-induction (k={d}).",
            .{k},
        );
        return .{
            .status = .ok,
            .message = msg,
            .depth = k + 1,
            .symbolic_active = true,
            .symbolic_proved = true,
            .symbolic_k = k,
        };
    }

    fn bounded_ok_result(self: *Driver, k: u32) SymError!types.CheckResult {
        assert(self.solvers_ready);
        const msg = try std.fmt.allocPrint(
            self.gpa,
            "Proved bounded-safe up to k={d}; unbounded proof open.",
            .{k},
        );
        return .{
            .status = .ok,
            .message = msg,
            .depth = k + 1,
            .symbolic_active = true,
            .symbolic_proved = false,
            .symbolic_k = k,
        };
    }

    fn unknown_result(self: *Driver, phase: []const u8, k: u32) SymError!types.CheckResult {
        assert(phase.len > 0);
        const why = if (self.ind.solver.last_unknown != .none)
            @tagName(self.ind.solver.last_unknown)
        else
            @tagName(self.bmc.solver.last_unknown);
        const msg = try std.fmt.allocPrint(
            self.gpa,
            "Symbolic solver returned unknown ({s}) during {s} at k={d}.",
            .{ why, phase, k },
        );
        return .{
            .status = .runtime_error,
            .message = msg,
            .symbolic_active = true,
            .symbolic_proved = false,
            .symbolic_k = k,
        };
    }

    fn replay_mismatch(self: *Driver, k: u32, why: []const u8) SymError!types.CheckResult {
        assert(why.len > 0);
        const msg = try std.fmt.allocPrint(
            self.gpa,
            "Symbolic counterexample rejected at k={d}: {s}.",
            .{ k, why },
        );
        return .{
            .status = .runtime_error,
            .message = msg,
            .symbolic_active = true,
            .symbolic_proved = false,
            .symbolic_k = k,
        };
    }
};

// ==================================================================== Public entry point

fn sym_fail(gpa: Allocator, msg: []const u8) error{OutOfMemory}!types.CheckResult {
    assert(msg.len > 0);
    return .{
        .status = .runtime_error,
        .message = try gpa.dupe(u8, msg),
        .symbolic_active = true,
    };
}

fn check_assumptions_sym(gpa: Allocator, env: *ModelEnv) error{OutOfMemory}!?types.CheckResult {
    assert(env.frozen and env.frames.items.len == 0);
    const got = env.check_assumptions() catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .{
            .status = .assumption,
            .message = try std.fmt.allocPrint(
                gpa,
                "Evaluating the assumptions failed.\n{s}",
                .{env.error_text()},
            ),
            .symbolic_active = true,
        };
    };
    const fa = got orelse return null;
    var at: std.ArrayList(u8) = .empty;
    defer at.deinit(gpa);
    env.loc_text(fa.node, &at) catch return error.OutOfMemory;
    if (!fa.errored) {
        return .{
            .status = .assumption,
            .message = try std.fmt.allocPrint(gpa, "Assumption {s} is false.", .{at.items}),
            .symbolic_active = true,
        };
    }
    const st: types.CheckStatus = if (env.ctx.assert_failed) .assertion else .assumption;
    return .{
        .status = st,
        .message = try std.fmt.allocPrint(
            gpa,
            "Evaluating assumption {s} failed.\n{s}",
            .{ at.items, env.error_text() },
        ),
        .symbolic_active = true,
    };
}

pub fn run_symbolic(
    gpa: Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
) error{OutOfMemory}!types.CheckResult {
    assert(env.frozen);
    assert(opts.symbolic);
    if (try check_assumptions_sym(gpa, env)) |r| return r;
    if (env.live_props.items.len > 0 or env.fairness.items.len > 0 or
        env.implied_inits.items.len > 0 or env.implied_actions.items.len > 0)
    {
        return sym_fail(
            gpa,
            "Symbolic mode (--symbolic) does not support temporal/liveness PROPERTIES or fairness.",
        );
    }
    if (env.postconditions.items.len > 0 or env.possible.items.len > 0) {
        return sym_fail(gpa, "Symbolic mode (--symbolic) does not support POSTCONDITION/POSSIBLE.");
    }
    if (env.symmetry != null or env.view != null) {
        return sym_fail(gpa, "Symbolic mode (--symbolic) does not support SYMMETRY or VIEW.");
    }
    if (env.var_count() == 0) {
        return sym_fail(gpa, "Symbolic mode (--symbolic) requires at least one state VARIABLE.");
    }

    var drv: Driver = .{
        .gpa = gpa,
        .env = env,
        .opts = opts,
        .check_deadlock = opts.check_deadlock and env.check_deadlock,
    };
    defer drv.deinit();

    drv.setup() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported => return sym_fail(
            gpa,
            "Symbolic mode (--symbolic): unsupported variable type or shape during setup.",
        ),
        error.ArithmeticOverflow => return sym_fail(
            gpa,
            "Symbolic mode (--symbolic): arithmetic overflow during symbolic setup.",
        ),
        error.EvalFailed => return sym_fail(
            gpa,
            "Symbolic mode (--symbolic): constant evaluation failed during symbolic setup.",
        ),
    };

    return drv.run() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported => sym_fail(
            gpa,
            "Symbolic mode (--symbolic): unsupported expression, recursion, or deadlock action.",
        ),
        error.ArithmeticOverflow => sym_fail(
            gpa,
            "Symbolic mode (--symbolic): integer arithmetic overflow; refusing unsound verdict.",
        ),
        error.EvalFailed => sym_fail(
            gpa,
            "Symbolic mode (--symbolic): concrete replay/evaluation error.",
        ),
    };
}
