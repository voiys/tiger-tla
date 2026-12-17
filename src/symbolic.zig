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
const max_except_path: usize = 16;
const const_eval_budget: u64 = 100_000;

comptime {
    assert(max_fcn_dom <= 256);
    assert(max_quant_expand <= 256);
    assert(max_call_depth <= 128);
    assert(max_except_path <= 64);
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
        comptime assert(@typeInfo(Polarity).@"enum".field_names.len == 3);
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
    frozen: bool = false,

    fn deinit(self: *EnumTable, gpa: Allocator) void {
        assert(self.vals.items.len == self.map.count());
        assert(self.vals.items.len < invalid);
        self.vals.deinit(gpa);
        self.map.deinit(gpa);
    }

    fn freeze(self: *EnumTable) void {
        assert(self.vals.items.len == self.map.count());
        assert(self.vals.items.len < invalid);
        self.frozen = true;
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
        if (self.frozen) return error.Unsupported;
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

const SchemaKind = enum(u8) { int, bool_t, enum_t, record, tuple, fcn, fin_set };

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

    fn add_fin_set(self: *SchemaPool, gpa: Allocator, dom: []const ValueId) SymError!u32 {
        assert(self.nodes.items.len < invalid);
        assert(self.keys.items.len < invalid);
        if (dom.len > max_fcn_dom) return error.Unsupported;
        const start: u32 = @intCast(self.keys.items.len);
        try self.keys.appendSlice(gpa, dom);
        return self.add(gpa, .{ .kind = .fin_set, .start = start, .len = @intCast(dom.len) });
    }

    fn merge_fin_set(
        self: *SchemaPool,
        gpa: Allocator,
        env: *ModelEnv,
        a: u32,
        b: u32,
    ) SymError!u32 {
        assert(a < self.nodes.items.len and b < self.nodes.items.len);
        const na = self.nodes.items[a];
        const nb = self.nodes.items[b];
        assert(na.kind == .fin_set and nb.kind == .fin_set);
        if (na.len == 0) return b;
        if (nb.len == 0) return a;
        var raw: std.ArrayList(ValueId) = .empty;
        defer raw.deinit(gpa);
        try raw.appendSlice(gpa, self.keys.items[na.start..][0..na.len]);
        try raw.appendSlice(gpa, self.keys.items[nb.start..][0..nb.len]);
        const sv = env.pool.mk_set(raw.items) catch return error.EvalFailed;
        var merged: std.ArrayList(ValueId) = .empty;
        defer merged.deinit(gpa);
        if (!try collect_small_set(gpa, env, sv, max_fcn_dom, &merged)) {
            return error.Unsupported;
        }
        return self.add_fin_set(gpa, merged.items);
    }

    const MergeTask = struct { a: u32, b: u32, stage: u8 = 0, base: u32 = 0 };

    /// Iterative schema join: merges `.fin_set` element universes and verifies structural match.
    fn merge_schemas(
        self: *SchemaPool,
        gpa: Allocator,
        env: *ModelEnv,
        a0: u32,
        b0: u32,
    ) SymError!?u32 {
        assert(a0 < self.nodes.items.len and b0 < self.nodes.items.len);
        assert(env.frozen);
        var stack: [128]MergeTask = undefined;
        var sp: usize = 1;
        stack[0] = .{ .a = a0, .b = b0 };
        var res: std.ArrayList(u32) = .empty;
        defer res.deinit(gpa);
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            assert(steps < 2048);
            const top = &stack[sp - 1];
            if (top.stage == 0) {
                const st = (try self.open_merge_task(gpa, env, top, &stack, &sp, &res)) orelse
                    return null;
                if (st) sp -= 1;
                continue;
            }
            const built = try self.close_merge_task(gpa, top.*, res.items[top.base..]);
            res.items.len = top.base;
            try res.append(gpa, built);
            sp -= 1;
        }
        assert(res.items.len == 1);
        return res.items[0];
    }

    fn open_merge_task(
        self: *SchemaPool,
        gpa: Allocator,
        env: *ModelEnv,
        top: *MergeTask,
        stack: *[128]MergeTask,
        sp: *usize,
        res: *std.ArrayList(u32),
    ) SymError!?bool {
        assert(sp.* > 0 and sp.* <= stack.len);
        assert(top.a < self.nodes.items.len and top.b < self.nodes.items.len);
        if (top.a == top.b or self.eql(env, top.a, top.b)) {
            try res.append(gpa, top.a);
            return true;
        }
        const na = self.nodes.items[top.a];
        const nb = self.nodes.items[top.b];
        if (na.kind != nb.kind) return null;
        switch (na.kind) {
            .int, .bool_t, .enum_t => unreachable,
            .fin_set => {
                try res.append(gpa, try self.merge_fin_set(gpa, env, top.a, top.b));
                return true;
            },
            .tuple, .record, .fcn => return self.push_merge_kids(na, nb, top, stack, sp, res, env),
        }
    }

    fn push_merge_kids(
        self: *const SchemaPool,
        na: SchemaNode,
        nb: SchemaNode,
        top: *MergeTask,
        stack: *[128]MergeTask,
        sp: *usize,
        res: *const std.ArrayList(u32),
        env: *ModelEnv,
    ) ?bool {
        assert(na.kind == nb.kind and sp.* <= stack.len);
        assert(na.kind == .tuple or na.kind == .record or na.kind == .fcn);
        if (na.len != nb.len) return null;
        if (na.kind == .fcn) {
            for (0..na.len) |i| {
                const ka = self.keys.items[na.start + i];
                const kb = self.keys.items[nb.start + i];
                if (!(env.pool.value_eq(ka, kb) catch return null)) return null;
            }
            if (sp.* >= stack.len) return null;
            top.stage = 1;
            top.base = @intCast(res.items.len);
            stack[sp.*] = .{ .a = na.elem, .b = nb.elem };
            sp.* += 1;
            return false;
        }
        if (sp.* + na.len > stack.len) return null;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        var k: usize = na.len;
        while (k > 0) {
            k -= 1;
            if (na.kind == .record and
                self.fields.items[na.start + k].name != self.fields.items[nb.start + k].name)
            {
                return null;
            }
            stack[sp.*] = if (na.kind == .tuple)
                .{ .a = self.elems.items[na.start + k], .b = self.elems.items[nb.start + k] }
            else
                .{
                    .a = self.fields.items[na.start + k].schema,
                    .b = self.fields.items[nb.start + k].schema,
                };
            sp.* += 1;
        }
        return false;
    }

    fn close_merge_task(
        self: *SchemaPool,
        gpa: Allocator,
        top: MergeTask,
        kids: []const u32,
    ) SymError!u32 {
        assert(top.stage == 1 and top.a < self.nodes.items.len);
        const na = self.nodes.items[top.a];
        assert(na.kind == .tuple or na.kind == .record or na.kind == .fcn);
        return switch (na.kind) {
            .tuple => self.add_tuple(gpa, kids),
            .record => blk: {
                assert(kids.len == na.len and na.len <= max_fcn_dom);
                var flds: [max_fcn_dom]SchemaField = undefined;
                for (0..na.len) |i| {
                    flds[i] = .{
                        .name = self.fields.items[na.start + i].name,
                        .schema = kids[i],
                    };
                }
                break :blk self.add_record(gpa, flds[0..na.len]);
            },
            .fcn => self.add(gpa, .{
                .kind = .fcn,
                .start = na.start,
                .len = na.len,
                .elem = kids[0],
            }),
            else => unreachable,
        };
    }

    /// Iterative containment check: true iff every value matching `sub0` also fits `sup0`.
    fn schema_contained_in(
        self: *const SchemaPool,
        env: *ModelEnv,
        sub0: u32,
        sup0: u32,
    ) bool {
        assert(sub0 < self.nodes.items.len and sup0 < self.nodes.items.len);
        assert(env.frozen);
        var stack: [128][2]u32 = undefined;
        var sp: usize = 1;
        stack[0] = .{ sub0, sup0 };
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            assert(steps < 1024);
            sp -= 1;
            const sub = stack[sp][0];
            const sup = stack[sp][1];
            if (sub == sup) continue;
            const na = self.nodes.items[sub];
            const nb = self.nodes.items[sup];
            if (na.kind != nb.kind) return false;
            if (!self.step_schema_contained(env, na, nb, &stack, &sp)) return false;
        }
        return true;
    }

    fn step_schema_contained(
        self: *const SchemaPool,
        env: *ModelEnv,
        na: SchemaNode,
        nb: SchemaNode,
        stack: *[128][2]u32,
        sp: *usize,
    ) bool {
        assert(na.kind == nb.kind and sp.* <= stack.len);
        assert(env.frozen);
        switch (na.kind) {
            .int, .bool_t, .enum_t => return true,
            .fin_set => {
                for (self.keys.items[na.start..][0..na.len]) |ka| {
                    var found = false;
                    for (self.keys.items[nb.start..][0..nb.len]) |kb| {
                        if (ka == kb or (env.pool.value_eq(ka, kb) catch false)) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) return false;
                }
                return true;
            },
            .tuple => {
                if (na.len != nb.len or sp.* + na.len > stack.len) return false;
                for (0..na.len) |i| {
                    const ea = self.elems.items[na.start + i];
                    const eb = self.elems.items[nb.start + i];
                    stack[sp.*] = .{ ea, eb };
                    sp.* += 1;
                }
                return true;
            },
            .record => {
                if (na.len != nb.len or sp.* + na.len > stack.len) return false;
                for (0..na.len) |i| {
                    const fa = self.fields.items[na.start + i];
                    const fb = self.fields.items[nb.start + i];
                    if (fa.name != fb.name) return false;
                    stack[sp.*] = .{ fa.schema, fb.schema };
                    sp.* += 1;
                }
                return true;
            },
            .fcn => {
                if (na.len != nb.len or sp.* >= stack.len) return false;
                for (0..na.len) |i| {
                    const ka = self.keys.items[na.start + i];
                    const kb = self.keys.items[nb.start + i];
                    if (!(env.pool.value_eq(ka, kb) catch return false)) return false;
                }
                stack[sp.*] = .{ na.elem, nb.elem };
                sp.* += 1;
                return true;
            },
        }
    }

    fn schema_is_bounded(self: *const SchemaPool, sid: u32) bool {
        assert(sid < self.nodes.items.len);
        assert(self.nodes.items.len < invalid);
        const k = self.nodes.items[sid].kind;
        return k == .fin_set or k == .tuple or k == .record or k == .fcn;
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
                .fin_set => {
                    for (0..na.len) |i| {
                        const ka = self.keys.items[na.start + i];
                        const kb = self.keys.items[nb.start + i];
                        const same = env.pool.value_eq(ka, kb) catch return false;
                        if (!same) return false;
                    }
                },
            }
        }
        return true;
    }
};

// ==================================================================== Schema & Enum inference

const max_schema_rounds: u32 = 64;

const InferBindKind = enum(u8) { val, thunk, let_def };

const InferBind = struct {
    kind: InferBindKind,
    name: StrId,
    next: u32,
    a: u32 = invalid,
    b: u32 = invalid,
    c: u32 = invalid,
};

const SchemaInfer = struct {
    gpa: Allocator,
    env: *ModelEnv,
    enums: *EnumTable,
    schemas: *SchemaPool,
    var_schemas: []u32,
    sym_int_consts: []const StrId = &.{},
    binds: std.ArrayList(InferBind) = .empty,
    changed: bool = false,
    in_invariant: bool = false,
    hint_conflict: bool = false,

    fn deinit(self: *SchemaInfer) void {
        assert(self.var_schemas.len == self.env.var_count());
        assert(self.binds.items.len < invalid);
        self.binds.deinit(self.gpa);
    }

    fn push_bind(self: *SchemaInfer, b: InferBind) SymError!u32 {
        assert(b.name != invalid);
        assert(self.binds.items.len < invalid);
        const id: u32 = @intCast(self.binds.items.len);
        try self.binds.append(self.gpa, b);
        return id;
    }

    fn lookup_bind(self: *const SchemaInfer, head: u32, name: StrId) ?InferBind {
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

    fn is_sym_int_const(self: *const SchemaInfer, name: StrId) bool {
        assert(name != invalid);
        assert(self.var_schemas.len == self.env.var_count());
        for (self.sym_int_consts) |c| {
            if (c == name) return true;
        }
        return false;
    }

    fn run(self: *SchemaInfer) SymError!void {
        assert(self.var_schemas.len == self.env.var_count());
        assert(!self.enums.frozen);
        try self.scan_constants();
        try self.scan_module_assumes();
        var round: u32 = 0;
        while (round < max_schema_rounds) : (round += 1) {
            self.changed = false;
            self.binds.clearRetainingCapacity();
            self.in_invariant = false;
            try self.scan_pred_list(self.env.init_preds.items);
            for (self.env.actions.items) |a| try self.scan_ast(a.node, a.env);
            try self.scan_pred_list(self.env.constraints.items);
            try self.scan_pred_list(self.env.action_constraints.items);
            self.in_invariant = true;
            try self.scan_pred_list(self.env.invariants.items);
            self.in_invariant = false;
            if (self.hint_conflict) return error.Unsupported;
            if (!self.changed) break;
        }
        if (self.changed or self.hint_conflict or !self.all_inferred()) return error.Unsupported;
        try self.verify_all_closure();
        self.enums.freeze();
    }

    fn scan_module_assumes(self: *SchemaInfer) SymError!void {
        assert(self.env.frozen);
        assert(self.env.root_module < self.env.store.modules.items.len);
        const root_env = self.env.scopes.items[self.env.root_scope].root;
        const m = self.env.store.modules.items[self.env.root_module];
        const assumes = ast.AstStore.get_slice(ast.AssumeDecl, &self.env.store.assumes, m.assumes);
        for (assumes) |a| {
            if (!a.is_axiom and a.body != invalid) try self.scan_ast(a.body, root_env);
        }
    }

    fn all_inferred(self: *const SchemaInfer) bool {
        assert(self.var_schemas.len == self.env.var_count());
        assert(self.schemas.nodes.items.len < invalid);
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
        var it = self.env.const_vals.iterator();
        while (it.next()) |entry| {
            if (self.is_sym_int_const(entry.key_ptr.*)) continue;
            const ov = entry.value_ptr.*;
            if (ov.val != none_val) try self.collect_value_enums(ov.val);
        }
        var dit = self.env.def_over.iterator();
        while (dit.next()) |entry| {
            const ov = entry.value_ptr.*;
            if (ov.val != none_val) try self.collect_value_enums(ov.val);
        }
        for (self.env.const_op_entries.items) |ent| {
            if (ent.val != none_val) try self.collect_value_enums(ent.val);
            const args = self.env.const_op_vals.items[ent.args_start..][0..ent.arity];
            for (args) |av| {
                if (av != none_val) try self.collect_value_enums(av);
            }
        }
        assert(self.enums.vals.items.len == self.enums.map.count());
    }

    /// Iterative walk over a `ValueId` tree to intern every string/model constant into `enums`.
    fn collect_value_enums(self: *SchemaInfer, root: ValueId) SymError!void {
        assert(root != none_val);
        assert(self.env.frozen);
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
                    for (0..e.n) |i| {
                        const fld_str = self.env.pool.kid(v, @intCast(i));
                        const sv = self.env.pool.mk_str(fld_str) catch return error.EvalFailed;
                        _ = try self.enums.intern_val(self.gpa, self.env, sv);
                        try stack.append(
                            self.gpa,
                            self.env.pool.kid(v, e.n + @as(u32, @intCast(i))),
                        );
                    }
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
                .subset => try stack.append(self.gpa, e.a),
                else => {},
            }
        }
    }

    fn record_var_schema(
        self: *SchemaInfer,
        vi: u32,
        sid: u32,
        allow_conflict: bool,
    ) SymError!void {
        assert(vi < self.var_schemas.len);
        assert(sid < self.schemas.nodes.items.len);
        const cur = self.var_schemas[vi];
        if (cur == invalid) {
            self.var_schemas[vi] = sid;
            self.changed = true;
            return;
        }
        if (self.schemas.eql(self.env, cur, sid)) return;
        const merged = try self.schemas.merge_schemas(self.gpa, self.env, cur, sid);
        if (merged) |ms| {
            if (!self.schemas.eql(self.env, cur, ms)) {
                self.var_schemas[vi] = ms;
                self.changed = true;
            }
            return;
        }
        if (allow_conflict and !self.in_invariant) self.hint_conflict = true;
    }

    fn state_var_of(
        self: *SchemaInfer,
        n: NodeId,
        env_id: u32,
        bind_id: u32,
    ) ?struct { vi: u32, primed: bool } {
        assert(n != invalid and env_id < self.env.cells.items.len);
        assert(self.var_schemas.len == self.env.var_count());
        var cur = n;
        var cur_env = env_id;
        var cur_bind = bind_id;
        var primed = false;
        var unwraps: u32 = 0;
        while (unwraps < 16) : (unwraps += 1) {
            const e = self.env.node(cur);
            if (e == .op and e.op.kind == .prime) {
                if (primed) return null;
                primed = true;
                cur = self.env.node_ids(e.op.args)[0];
                continue;
            }
            if (e == .ident and e.ident.module_alias == invalid and cur_bind != invalid) {
                if (self.lookup_bind(cur_bind, e.ident.name)) |lb| {
                    if (lb.kind == .thunk) {
                        cur = lb.a;
                        cur_env = lb.b;
                        cur_bind = lb.c;
                        continue;
                    }
                    return null;
                }
            }
            break;
        }
        const e2 = self.env.node(cur);
        if (e2 != .ident) return null;
        const res = self.env.resolve_ref(
            e2.ident.name,
            e2.ident.module_alias,
            cur_env,
            &.{},
        ) catch return null;
        if (res.kind == .sym and res.sym.kind == .variable) {
            const vi = self.env.var_index.get(res.name) orelse return null;
            return .{ .vi = vi, .primed = primed };
        }
        return null;
    }

    fn intern_str_id(self: *SchemaInfer, sid: StrId) SymError!void {
        assert(sid != invalid);
        assert(self.var_schemas.len == self.env.var_count());
        const sv = self.env.pool.mk_str(sid) catch return error.EvalFailed;
        _ = try self.enums.intern_val(self.gpa, self.env, sv);
    }

    /// Iterative AST walk to collect enum literals and infer variable schemas from `=`/`\in`.
    fn scan_ast(self: *SchemaInfer, root: NodeId, env0: u32) SymError!void {
        assert(root != invalid and env0 < self.env.cells.items.len);
        assert(self.var_schemas.len == self.env.var_count());
        const Item = struct { node: NodeId, env: u32, bind: u32, depth: u16 };
        var stack: std.ArrayList(Item) = .empty;
        defer stack.deinit(self.gpa);
        var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer seen.deinit(self.gpa);
        try stack.append(self.gpa, .{ .node = root, .env = env0, .bind = invalid, .depth = 0 });
        var steps: u32 = 0;
        while (stack.pop()) |it| : (steps += 1) {
            if (steps >= max_schema_steps) return error.Unsupported;
            var h = std.hash.Wyhash.init(0);
            h.update(std.mem.asBytes(&it.node));
            h.update(std.mem.asBytes(&it.env));
            h.update(std.mem.asBytes(&it.bind));
            if ((try seen.getOrPut(self.gpa, h.final())).found_existing) continue;
            try self.scan_one(it.node, it.env, it.bind, it.depth, &stack);
        }
    }

    fn scan_push(
        self: *SchemaInfer,
        stack: anytype,
        nid: NodeId,
        env_id: u32,
        bind_id: u32,
        d: u16,
    ) SymError!void {
        assert(nid != invalid and env_id < self.env.cells.items.len);
        assert(d <= max_call_depth);
        try stack.append(self.gpa, .{ .node = nid, .env = env_id, .bind = bind_id, .depth = d });
    }

    fn scan_one(
        self: *SchemaInfer,
        n: NodeId,
        env_id: u32,
        bind_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(n != invalid and env_id < self.env.cells.items.len);
        assert(depth <= max_call_depth);
        switch (self.env.node(n)) {
            .str_lit => |sid| try self.intern_str_id(sid),
            .ident => |id| {
                try self.scan_ident(id.name, id.module_alias, &.{}, env_id, bind_id, depth, stack);
            },
            .apply => |ap| {
                const args = self.env.node_ids(ap.args);
                for (args) |a| try self.scan_push(stack, a, env_id, bind_id, depth);
                try self.scan_ident(
                    ap.op_name,
                    ap.module_alias,
                    args,
                    env_id,
                    bind_id,
                    depth,
                    stack,
                );
            },
            .op => |o| try self.scan_op(
                o.kind,
                self.env.node_ids(o.args),
                env_id,
                bind_id,
                depth,
                stack,
            ),
            .if_expr => |ie| {
                if (self.state_var_of(ie.cond, env_id, bind_id)) |sv_ref| {
                    const bs = try self.schemas.add_prim(self.gpa, .bool_t);
                    try self.record_var_schema(sv_ref.vi, bs, true);
                }
                try self.scan_push(stack, ie.cond, env_id, bind_id, depth);
                try self.scan_push(stack, ie.then_br, env_id, bind_id, depth);
                try self.scan_push(stack, ie.else_br, env_id, bind_id, depth);
            },
            .label => |lb| try self.scan_push(stack, lb.body, env_id, bind_id, depth),
            else => try self.scan_one_compound(n, env_id, bind_id, depth, stack),
        }
    }

    fn scan_one_compound(
        self: *SchemaInfer,
        n: NodeId,
        env_id: u32,
        bind_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(n != invalid and env_id < self.env.cells.items.len);
        assert(depth <= max_call_depth);
        switch (self.env.node(n)) {
            .case_expr => |ce| try self.scan_case(ce, env_id, bind_id, depth, stack),
            .let_in => |li| try self.scan_let(li, env_id, bind_id, depth, stack),
            .quant => |q| try self.scan_bound_body(q.bounds, q.body, env_id, bind_id, depth, stack),
            .fcn_def => |fd| try self.scan_bound_body(
                fd.bounds,
                fd.body,
                env_id,
                bind_id,
                depth,
                stack,
            ),
            .record, .record_set => |rs| {
                const fns = ast.AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, rs);
                for (fns) |f| {
                    try self.intern_str_id(f.name);
                    try self.scan_push(stack, f.node, env_id, bind_id, depth);
                }
            },
            .fcn_apply => |fa| {
                try self.scan_push(stack, fa.fcn, env_id, bind_id, depth);
                for (self.env.node_ids(fa.args)) |a| {
                    try self.scan_push(stack, a, env_id, bind_id, depth);
                }
            },
            .field_access => |fa| {
                try self.intern_str_id(fa.field);
                try self.scan_push(stack, fa.rec, env_id, bind_id, depth);
            },
            .except => |ex| try self.scan_except(ex, env_id, bind_id, depth, stack),
            .set_filter => |sf| try self.scan_single_bound(
                sf.bound,
                sf.pred,
                env_id,
                bind_id,
                depth,
                stack,
            ),
            .set_map => |sm| try self.scan_bound_body(
                sm.bounds,
                sm.elem,
                env_id,
                bind_id,
                depth,
                stack,
            ),
            .choose => |ch| try self.scan_single_bound(
                ch.bound,
                ch.body,
                env_id,
                bind_id,
                depth,
                stack,
            ),
            else => {},
        }
    }

    fn scan_let(
        self: *SchemaInfer,
        li: anytype,
        env_id: u32,
        bind_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(env_id < self.env.cells.items.len);
        assert(depth <= max_call_depth);
        var bhead = bind_id;
        const ds = ast.AstStore.get_slice(DefId, &self.env.store.def_ids, li.defs);
        for (ds) |d| {
            const def = self.env.def_of(d);
            bhead = try self.push_bind(.{
                .kind = .let_def,
                .name = def.name,
                .next = bhead,
                .a = d,
                .b = env_id,
                .c = bhead,
            });
            if (def.body != invalid) try self.scan_push(stack, def.body, env_id, bhead, depth);
        }
        try self.scan_push(stack, li.body, env_id, bhead, depth);
    }

    fn scan_case(
        self: *SchemaInfer,
        ce: anytype,
        env_id: u32,
        bind_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(env_id < self.env.cells.items.len);
        assert(depth <= max_call_depth);
        const arms = ast.AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, ce.arms);
        for (arms) |a| {
            try self.scan_push(stack, a.guard, env_id, bind_id, depth);
            try self.scan_push(stack, a.body, env_id, bind_id, depth);
        }
        if (ce.other != invalid) try self.scan_push(stack, ce.other, env_id, bind_id, depth);
    }

    fn bind_ast_bound(
        self: *SchemaInfer,
        b: ast.Bound,
        env_id: u32,
        prev_bind: u32,
    ) SymError!u32 {
        assert(env_id < self.env.cells.items.len);
        assert(b.names.len < invalid);
        if (b.set_node == invalid) return prev_bind;
        const esid = (try self.infer_set_elem_schema_bound(b.set_node, env_id, prev_bind)) orelse
            invalid;
        const fdom = try self.infer_possible_values_set(b.set_node, env_id, prev_bind);
        const names = self.env.str_ids(b.names);
        var bh = prev_bind;
        if (!b.is_tuple) {
            for (names) |nm| {
                bh = try self.push_bind(.{
                    .kind = .val,
                    .name = nm,
                    .next = bh,
                    .a = esid,
                    .b = fdom,
                });
            }
            return bh;
        }
        const is_tup = esid != invalid and self.schemas.nodes.items[esid].kind == .tuple and
            self.schemas.nodes.items[esid].len == names.len;
        for (names, 0..) |nm, i| {
            const nsid = if (is_tup)
                self.schemas.elems.items[self.schemas.nodes.items[esid].start + i]
            else
                invalid;
            bh = try self.push_bind(.{ .kind = .val, .name = nm, .next = bh, .a = nsid });
        }
        return bh;
    }

    fn scan_single_bound(
        self: *SchemaInfer,
        b: ast.Bound,
        body: NodeId,
        env_id: u32,
        bind_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(body != invalid and env_id < self.env.cells.items.len);
        assert(depth <= max_call_depth);
        if (b.set_node != invalid) try self.scan_push(stack, b.set_node, env_id, bind_id, depth);
        const bh = try self.bind_ast_bound(b, env_id, bind_id);
        try self.scan_push(stack, body, env_id, bh, depth);
    }

    fn scan_bound_body(
        self: *SchemaInfer,
        bounds: ast.RangeSlice,
        body: NodeId,
        env_id: u32,
        bind_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(body != invalid and env_id < self.env.cells.items.len);
        assert(depth <= max_call_depth);
        var bh = bind_id;
        for (ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds)) |b| {
            if (b.set_node != invalid) try self.scan_push(stack, b.set_node, env_id, bh, depth);
            bh = try self.bind_ast_bound(b, env_id, bh);
        }
        try self.scan_push(stack, body, env_id, bh, depth);
    }

    fn scan_except(
        self: *SchemaInfer,
        ex: anytype,
        env_id: u32,
        bind_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(ex.base != invalid and env_id < self.env.cells.items.len);
        assert(depth <= max_call_depth);
        try self.scan_push(stack, ex.base, env_id, bind_id, depth);
        const upds = ast.AstStore.get_slice(
            ast.ExceptUpdate,
            &self.env.store.except_updates,
            ex.updates,
        );
        for (upds) |u| {
            try self.scan_push(stack, u.value, env_id, bind_id, depth);
            const ps = ast.AstStore.get_slice(
                ast.ExceptPathElem,
                &self.env.store.except_paths,
                u.path,
            );
            for (ps) |pe| {
                if (pe.is_field) {
                    try self.intern_str_id(pe.field_name);
                } else if (pe.key_node != invalid) {
                    try self.scan_push(stack, pe.key_node, env_id, bind_id, depth);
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
        bind_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(name != invalid and env_id < self.env.cells.items.len);
        assert(depth <= max_call_depth);
        if (alias == invalid) {
            if (self.lookup_bind(bind_id, name)) |lb| {
                if (depth >= max_call_depth) return;
                if (lb.kind == .thunk) {
                    try self.scan_push(stack, lb.a, lb.b, lb.c, depth + 1);
                } else if (lb.kind == .let_def) {
                    try self.scan_inline_def(lb.a, lb.b, lb.c, args, env_id, bind_id, depth, stack);
                }
                return;
            }
        }
        const res = self.env.resolve_ref(name, alias, env_id, args) catch return;
        const rest = args[res.skip..];
        switch (res.kind) {
            .local => {
                const c = self.env.cells.items[res.cell];
                if (c.kind == .val and c.a != none_val) try self.collect_value_enums(c.a);
            },
            .value => if (res.node != none_val) try self.collect_value_enums(res.node),
            .expr => if (depth < max_call_depth) {
                try self.scan_push(stack, res.node, res.env, invalid, depth + 1);
            },
            .sym => try self.scan_sym(res, rest, alias != invalid, env_id, bind_id, depth, stack),
            else => {},
        }
    }

    fn scan_sym(
        self: *SchemaInfer,
        res: eval.ModelEnv.Res,
        rest: []const NodeId,
        qualified: bool,
        env_id: u32,
        bind_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(res.kind == .sym and env_id < self.env.cells.items.len);
        assert(depth <= max_call_depth);
        if (res.sym.kind == .constant) {
            if (self.env.const_vals.get(res.name)) |ov| {
                if (ov.val != none_val) try self.collect_value_enums(ov.val);
                if (ov.def != invalid and depth < max_call_depth) {
                    const denv = self.env.scopes.items[self.env.over_scope(ov)].root;
                    try self.scan_inline_def(
                        ov.def,
                        denv,
                        invalid,
                        rest,
                        env_id,
                        bind_id,
                        depth,
                        stack,
                    );
                }
            }
            return;
        }
        if (res.sym.kind != .def or depth >= max_call_depth) return;
        var did = res.sym.id;
        var denv = self.env.scopes.items[res.scope].root;
        if (self.env.def_over.get(did)) |ov| {
            const not_root = self.env.scope_of(env_id) != self.env.root_scope;
            if (!((ov.root_only and not_root) or (ov.skip_qualified and qualified))) {
                if (ov.val != none_val) {
                    try self.collect_value_enums(ov.val);
                    return;
                }
                if (ov.def == invalid) return;
                did = ov.def;
                denv = self.env.scopes.items[self.env.over_scope(ov)].root;
            }
        }
        try self.scan_inline_def(did, denv, invalid, rest, env_id, bind_id, depth, stack);
    }

    fn scan_inline_def(
        self: *SchemaInfer,
        did: DefId,
        denv: u32,
        dbind: u32,
        args: []const NodeId,
        env_id: u32,
        bind_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(did < self.env.store.defs.items.len);
        assert(depth <= max_call_depth);
        if (depth >= max_call_depth) return;
        const d = self.env.def_of(did);
        if (d.is_recursive or d.inst_id != invalid or d.body == invalid) return;
        const params = self.env.def_params(did);
        if (params.len != args.len) return;
        var bh = dbind;
        for (params, args) |prm, a| {
            if (prm.arity != 0) return;
            bh = try self.push_bind(.{
                .kind = .thunk,
                .name = prm.name,
                .next = bh,
                .a = a,
                .b = env_id,
                .c = bind_id,
            });
        }
        try self.scan_push(stack, d.body, denv, bh, depth + 1);
    }

    fn scan_op(
        self: *SchemaInfer,
        kind: ast.OpKind,
        args: []const NodeId,
        env_id: u32,
        bind_id: u32,
        depth: u16,
        stack: anytype,
    ) SymError!void {
        assert(args.len < invalid and env_id < self.env.cells.items.len);
        assert(depth <= max_call_depth);
        for (args) |a| try self.scan_push(stack, a, env_id, bind_id, depth);
        if ((kind == .eq or kind == .ne) and args.len == 2) {
            const allow_conf = kind == .eq;
            if (self.state_var_of(args[0], env_id, bind_id)) |sr| {
                if (try self.infer_expr_schema_bound(args[1], env_id, bind_id)) |sid| {
                    try self.record_var_schema(sr.vi, sid, allow_conf);
                }
            }
            if (self.state_var_of(args[1], env_id, bind_id)) |sr| {
                if (try self.infer_expr_schema_bound(args[0], env_id, bind_id)) |sid| {
                    try self.record_var_schema(sr.vi, sid, allow_conf);
                }
            }
        } else if ((kind == .in_set or kind == .not_in_set) and args.len == 2) {
            if (self.state_var_of(args[0], env_id, bind_id)) |sr| {
                if (try self.infer_set_elem_schema_bound(args[1], env_id, bind_id)) |sid| {
                    try self.record_var_schema(sr.vi, sid, kind == .in_set);
                }
            }
        } else if (kind == .subseteq and args.len == 2) {
            if (self.state_var_of(args[0], env_id, bind_id)) |sr| {
                if (try self.infer_expr_schema_bound(args[1], env_id, bind_id)) |sid| {
                    if (self.schemas.nodes.items[sid].kind == .fin_set) {
                        try self.record_var_schema(sr.vi, sid, true);
                    }
                }
            }
        } else if (kind == .lt or kind == .le or kind == .gt or kind == .ge or
            kind == .add or kind == .sub or kind == .mul or kind == .div_floor or
            kind == .mod_op or kind == .neg or kind == .dot_dot)
        {
            for (args) |a| {
                if (self.state_var_of(a, env_id, bind_id)) |sr| {
                    const isid = try self.schemas.add_prim(self.gpa, .int);
                    try self.record_var_schema(sr.vi, isid, true);
                }
            }
        } else if (kind == .not_op or kind == .and_op or kind == .or_op or
            kind == .imp or kind == .eqv or kind == .conj_list or kind == .disj_list)
        {
            for (args) |a| {
                if (self.state_var_of(a, env_id, bind_id)) |sr| {
                    const bs = try self.schemas.add_prim(self.gpa, .bool_t);
                    try self.record_var_schema(sr.vi, bs, true);
                }
            }
        }
    }

    fn unwrap_zero_arg_def(
        self: *SchemaInfer,
        name: StrId,
        alias: StrId,
        env_id: u32,
    ) ?struct { node: NodeId, env: u32 } {
        assert(name != invalid and env_id < self.env.cells.items.len);
        assert(self.env.frozen);
        const res = self.env.resolve_ref(name, alias, env_id, &.{}) catch return null;
        if (res.kind == .expr) return .{ .node = res.node, .env = res.env };
        if (res.kind == .local) {
            const c = self.env.cells.items[res.cell];
            if (c.kind == .thunk) return .{ .node = c.a, .env = c.b };
            if (c.kind == .let_val or c.kind == .op_let or c.kind == .op_def) {
                const d = self.env.def_of(c.a);
                if (!d.is_recursive and d.inst_id == invalid and d.body != invalid and
                    self.env.def_params(c.a).len == 0)
                {
                    return .{ .node = d.body, .env = c.b };
                }
            }
            return null;
        }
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
            .eq, .ne, .lt, .le, .gt, .ge, .in_set, .not_in_set, .subseteq => try self.schemas
                .add_prim(self.gpa, .bool_t),
            else => null,
        };
    }

    fn eval_const_if_level0_bound(
        self: *SchemaInfer,
        root: NodeId,
        env_id: u32,
        bind_id: u32,
    ) SymError!?ValueId {
        assert(root != invalid and env_id < self.env.cells.items.len);
        assert(self.env.frozen);
        if (bind_id == invalid) return self.eval_const_if_level0(root, env_id);
        var stack: [64]NodeId = undefined;
        var sp: usize = 1;
        stack[0] = root;
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            if (steps >= 256) return null;
            sp -= 1;
            const n = stack[sp];
            switch (self.env.node(n)) {
                .int_lit, .bool_lit, .str_lit => {},
                .ident => |id| if (id.module_alias == invalid and
                    self.lookup_bind(bind_id, id.name) != null) return null,
                .apply => |ap| {
                    if (ap.module_alias == invalid and
                        self.lookup_bind(bind_id, ap.op_name) != null) return null;
                    for (self.env.node_ids(ap.args)) |a| {
                        if (sp >= stack.len) return null;
                        stack[sp] = a;
                        sp += 1;
                    }
                },
                .op => |o| for (self.env.node_ids(o.args)) |a| {
                    if (sp >= stack.len) return null;
                    stack[sp] = a;
                    sp += 1;
                },
                .if_expr => |ie| for ([_]NodeId{ ie.cond, ie.then_br, ie.else_br }) |a| {
                    if (sp >= stack.len) return null;
                    stack[sp] = a;
                    sp += 1;
                },
                .label => |lb| {
                    if (sp >= stack.len) return null;
                    stack[sp] = lb.body;
                    sp += 1;
                },
                .field_access => |fa| {
                    if (sp >= stack.len) return null;
                    stack[sp] = fa.rec;
                    sp += 1;
                },
                .record, .record_set => |rs| {
                    const fns = ast.AstStore.get_slice(
                        ast.FieldNode,
                        &self.env.store.field_nodes,
                        rs,
                    );
                    for (fns) |f| {
                        if (sp >= stack.len) return null;
                        stack[sp] = f.node;
                        sp += 1;
                    }
                },
                else => return null,
            }
        }
        return self.eval_const_if_level0(root, env_id);
    }

    fn eval_const_int_bound(
        self: *SchemaInfer,
        node: NodeId,
        env_id: u32,
        bind_id: u32,
    ) SymError!?i64 {
        assert(node != invalid and env_id < self.env.cells.items.len);
        assert(self.env.frozen);
        const v = (try self.eval_const_if_level0_bound(node, env_id, bind_id)) orelse return null;
        const e = self.env.pool.get(v);
        if (e.tag != .int_v) return null;
        return e.i;
    }

    fn append_schema_fin_keys(
        self: *SchemaInfer,
        sid: u32,
        out: *std.ArrayList(ValueId),
    ) SymError!bool {
        assert(sid < self.schemas.nodes.items.len);
        assert(self.env.frozen);
        const nd = self.schemas.nodes.items[sid];
        if (nd.kind != .fin_set) return false;
        if (out.items.len + nd.len > max_fcn_dom) return false;
        try out.appendSlice(self.gpa, self.schemas.keys.items[nd.start..][0..nd.len]);
        return true;
    }

    const ConstValMode = enum(u8) { val_expr, set_elems, domain_of };

    const ConstValItem = struct {
        node: NodeId,
        env: u32,
        bind: u32,
        mode: ConstValMode,
        depth: u16 = 0,
    };

    const ConstValCkpt = struct {
        sp: usize,
        out_len: usize,
        alt: ConstValItem,
    };

    fn infer_possible_values_set(
        self: *SchemaInfer,
        set_node: NodeId,
        env_id: u32,
        bind_id: u32,
    ) SymError!u32 {
        assert(set_node != invalid and env_id < self.env.cells.items.len);
        assert(self.env.frozen);
        var raw: std.ArrayList(ValueId) = .empty;
        defer raw.deinit(self.gpa);
        const ok = try self.collect_possible_const_values(
            set_node,
            env_id,
            bind_id,
            .set_elems,
            &raw,
        );
        if (!ok) return invalid;
        if (raw.items.len == 0) return try self.schemas.add_fin_set(self.gpa, &.{});
        const sv = self.env.pool.mk_set(raw.items) catch return error.EvalFailed;
        var dedup: std.ArrayList(ValueId) = .empty;
        defer dedup.deinit(self.gpa);
        if (!try collect_small_set(self.gpa, self.env, sv, max_fcn_dom, &dedup)) return invalid;
        for (dedup.items) |dv| try self.collect_value_enums(dv);
        return try self.schemas.add_fin_set(self.gpa, dedup.items);
    }

    fn collect_possible_const_values(
        self: *SchemaInfer,
        root: NodeId,
        env0: u32,
        bind0: u32,
        mode0: ConstValMode,
        out: *std.ArrayList(ValueId),
    ) SymError!bool {
        assert(root != invalid and env0 < self.env.cells.items.len);
        assert(self.env.frozen);
        var stack: [64]ConstValItem = undefined;
        var sp: usize = 1;
        stack[0] = .{ .node = root, .env = env0, .bind = bind0, .mode = mode0 };
        var ckpts: [8]ConstValCkpt = undefined;
        var csp: usize = 0;
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            if (steps >= 512) return false;
            sp -= 1;
            const ok = try self.step_const_val_item(stack[sp], &stack, &sp, &ckpts, &csp, out);
            if (!ok) {
                if (csp == 0) return false;
                csp -= 1;
                sp = ckpts[csp].sp;
                out.items.len = ckpts[csp].out_len;
                stack[sp] = ckpts[csp].alt;
                sp += 1;
            }
            if (out.items.len > max_fcn_dom * 4) return false;
        }
        return true;
    }

    fn push_const_item(
        stack: *[64]ConstValItem,
        sp: *usize,
        it: ConstValItem,
    ) bool {
        assert(it.node != invalid and it.depth <= max_call_depth);
        assert(sp.* <= stack.len);
        if (sp.* >= stack.len) return false;
        stack[sp.*] = it;
        sp.* += 1;
        return true;
    }

    fn step_const_val_item(
        self: *SchemaInfer,
        it: ConstValItem,
        stack: *[64]ConstValItem,
        sp: *usize,
        ckpts: *[8]ConstValCkpt,
        csp: *usize,
        out: *std.ArrayList(ValueId),
    ) SymError!bool {
        assert(it.node != invalid and it.env < self.env.cells.items.len);
        assert(sp.* <= stack.len);
        if (it.mode != .domain_of) {
            if (try self.eval_const_if_level0_bound(it.node, it.env, it.bind)) |cv| {
                if (it.mode == .val_expr) {
                    try out.append(self.gpa, cv);
                    return true;
                }
                return collect_small_set(self.gpa, self.env, cv, max_fcn_dom, out);
            }
        }
        switch (self.env.node(it.node)) {
            .label => |lb| return push_const_item(stack, sp, .{
                .node = lb.body,
                .env = it.env,
                .bind = it.bind,
                .mode = it.mode,
                .depth = it.depth,
            }),
            .if_expr => |ie| return push_const_item(stack, sp, .{
                .node = ie.then_br,
                .env = it.env,
                .bind = it.bind,
                .mode = it.mode,
                .depth = it.depth,
            }) and push_const_item(stack, sp, .{
                .node = ie.else_br,
                .env = it.env,
                .bind = it.bind,
                .mode = it.mode,
                .depth = it.depth,
            }),
            .case_expr => |ce| return self.push_const_case(ce, it, stack, sp),
            .let_in => |li| return self.push_const_let(li, it, stack, sp),
            .ident => |id| return self.step_const_val_ident(id, it, stack, sp, out),
            .apply => |ap| return self.step_const_val_apply(ap, it, stack, sp),
            .op => |o| return self.step_const_val_op(o, it, stack, sp, ckpts, csp, out),
            .record => |rs| return self.step_const_val_record(rs, it.mode, out),
            .fcn_def => |fd| return self.step_const_val_fcn_def(fd, it, stack, sp),
            .set_filter => |sf| return it.mode == .set_elems and sf.bound.set_node != invalid and
                push_const_item(stack, sp, .{
                    .node = sf.bound.set_node,
                    .env = it.env,
                    .bind = it.bind,
                    .mode = .set_elems,
                    .depth = it.depth,
                }),
            else => return false,
        }
    }

    fn push_const_case(
        self: *SchemaInfer,
        ce: anytype,
        it: ConstValItem,
        stack: *[64]ConstValItem,
        sp: *usize,
    ) bool {
        assert(it.env < self.env.cells.items.len);
        assert(sp.* <= stack.len);
        const arms = ast.AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, ce.arms);
        if (arms.len == 0) return false;
        for (arms) |a| {
            if (!push_const_item(stack, sp, .{
                .node = a.body,
                .env = it.env,
                .bind = it.bind,
                .mode = it.mode,
                .depth = it.depth,
            })) return false;
        }
        if (ce.other != invalid) {
            if (!push_const_item(stack, sp, .{
                .node = ce.other,
                .env = it.env,
                .bind = it.bind,
                .mode = it.mode,
                .depth = it.depth,
            })) return false;
        }
        return true;
    }

    fn push_const_let(
        self: *SchemaInfer,
        li: anytype,
        it: ConstValItem,
        stack: *[64]ConstValItem,
        sp: *usize,
    ) SymError!bool {
        assert(it.env < self.env.cells.items.len);
        assert(sp.* <= stack.len);
        const ds = ast.AstStore.get_slice(DefId, &self.env.store.def_ids, li.defs);
        if (ds.len > 16) return false;
        var bh = it.bind;
        for (ds) |d| {
            const def = self.env.def_of(d);
            if (def.is_recursive or def.body == invalid) return false;
            bh = try self.push_bind(.{
                .kind = .let_def,
                .name = def.name,
                .next = bh,
                .a = d,
                .b = it.env,
                .c = bh,
            });
        }
        return push_const_item(stack, sp, .{
            .node = li.body,
            .env = it.env,
            .bind = bh,
            .mode = it.mode,
            .depth = it.depth,
        });
    }

    fn step_const_val_record(
        self: *SchemaInfer,
        rs: ast.RangeSlice,
        mode: ConstValMode,
        out: *std.ArrayList(ValueId),
    ) SymError!bool {
        assert(self.env.frozen);
        if (mode != .domain_of) return false;
        const fs = ast.AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, rs);
        assert(fs.len < invalid);
        for (fs) |f| {
            try self.intern_str_id(f.name);
            const sv = self.env.pool.mk_str(f.name) catch return error.EvalFailed;
            try out.append(self.gpa, sv);
        }
        return true;
    }

    fn step_const_val_fcn_def(
        self: *SchemaInfer,
        fd: anytype,
        it: ConstValItem,
        stack: *[64]ConstValItem,
        sp: *usize,
    ) bool {
        assert(it.env < self.env.cells.items.len);
        assert(sp.* <= stack.len);
        if (it.mode != .domain_of or fd.rec_name != invalid) return false;
        const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds);
        if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1) return false;
        return bs[0].set_node != invalid and push_const_item(stack, sp, .{
            .node = bs[0].set_node,
            .env = it.env,
            .bind = it.bind,
            .mode = .set_elems,
            .depth = it.depth,
        });
    }

    fn append_schema_domain(
        self: *SchemaInfer,
        sid: u32,
        out: *std.ArrayList(ValueId),
    ) SymError!bool {
        assert(sid < self.schemas.nodes.items.len);
        assert(self.env.frozen);
        const nd = self.schemas.nodes.items[sid];
        switch (nd.kind) {
            .record => {
                for (self.schemas.fields.items[nd.start..][0..nd.len]) |f| {
                    try self.intern_str_id(f.name);
                    const sv = self.env.pool.mk_str(f.name) catch return error.EvalFailed;
                    try out.append(self.gpa, sv);
                }
                return true;
            },
            .fcn => {
                try out.appendSlice(self.gpa, self.schemas.keys.items[nd.start..][0..nd.len]);
                return true;
            },
            .tuple => {
                for (1..nd.len + 1) |idx| {
                    const iv = self.env.pool.mk_int(@intCast(idx)) catch return error.EvalFailed;
                    try out.append(self.gpa, iv);
                }
                return true;
            },
            else => return false,
        }
    }

    fn step_const_val_ident(
        self: *SchemaInfer,
        id: anytype,
        it: ConstValItem,
        stack: *[64]ConstValItem,
        sp: *usize,
        out: *std.ArrayList(ValueId),
    ) SymError!bool {
        assert(id.name != invalid and it.env < self.env.cells.items.len);
        assert(sp.* <= stack.len);
        if (id.module_alias == invalid and it.bind != invalid) {
            if (self.lookup_bind(it.bind, id.name)) |lb| {
                if (lb.kind == .val) {
                    const sid = if (it.mode == .val_expr) lb.b else lb.a;
                    if (sid == invalid) return false;
                    return if (it.mode == .domain_of)
                        self.append_schema_domain(sid, out)
                    else
                        self.append_schema_fin_keys(sid, out);
                }
                if (it.depth >= max_call_depth) return false;
                if (lb.kind == .thunk) {
                    return push_const_item(stack, sp, .{
                        .node = lb.a,
                        .env = lb.b,
                        .bind = lb.c,
                        .mode = it.mode,
                        .depth = it.depth + 1,
                    });
                }
                const d = self.env.def_of(lb.a);
                if (d.is_recursive or d.body == invalid or self.env.def_params(lb.a).len != 0) {
                    return false;
                }
                return push_const_item(stack, sp, .{
                    .node = d.body,
                    .env = lb.b,
                    .bind = lb.c,
                    .mode = it.mode,
                    .depth = it.depth + 1,
                });
            }
        }
        if (it.mode != .val_expr) {
            if (self.state_var_of(it.node, it.env, it.bind)) |sr| {
                const sid = self.var_schemas[sr.vi];
                if (sid == invalid) return false;
                return if (it.mode == .domain_of)
                    self.append_schema_domain(sid, out)
                else
                    self.append_schema_fin_keys(sid, out);
            }
        }
        const nxt = self.unwrap_zero_arg_def(id.name, id.module_alias, it.env) orelse return false;
        if (it.depth >= max_call_depth) return false;
        return push_const_item(stack, sp, .{
            .node = nxt.node,
            .env = nxt.env,
            .bind = invalid,
            .mode = it.mode,
            .depth = it.depth + 1,
        });
    }

    fn step_const_val_apply(
        self: *SchemaInfer,
        ap: anytype,
        it: ConstValItem,
        stack: *[64]ConstValItem,
        sp: *usize,
    ) SymError!bool {
        assert(it.env < self.env.cells.items.len);
        assert(sp.* <= stack.len);
        if (it.depth >= max_call_depth) return false;
        const args = self.env.node_ids(ap.args);
        var did: DefId = invalid;
        var denv: u32 = it.env;
        var dbind: u32 = invalid;
        if (ap.module_alias == invalid and it.bind != invalid) {
            if (self.lookup_bind(it.bind, ap.op_name)) |lb| {
                if (lb.kind != .let_def) return false;
                did = lb.a;
                denv = lb.b;
                dbind = lb.c;
            }
        }
        if (did == invalid) {
            const res = self.env.resolve_ref(
                ap.op_name,
                ap.module_alias,
                it.env,
                args,
            ) catch return false;
            if (res.kind != .sym or res.sym.kind != .def or res.skip > 0) return false;
            did = res.sym.id;
            denv = self.env.scopes.items[res.scope].root;
            if (self.env.def_over.get(did)) |ov| {
                const not_root = self.env.scope_of(it.env) != self.env.root_scope;
                const skip_q = ov.skip_qualified and ap.module_alias != invalid;
                if (!((ov.root_only and not_root) or skip_q)) {
                    if (ov.val != none_val or ov.table_len > 0 or ov.def == invalid) return false;
                    did = ov.def;
                    denv = self.env.scopes.items[self.env.over_scope(ov)].root;
                }
            }
        }
        const d = self.env.def_of(did);
        const params = self.env.def_params(did);
        if (d.is_recursive or d.inst_id != invalid or d.body == invalid or params.len != args.len) {
            return false;
        }
        var bh = dbind;
        for (params, args) |prm, a| {
            if (prm.arity != 0) return false;
            bh = try self.push_bind(.{
                .kind = .thunk,
                .name = prm.name,
                .next = bh,
                .a = a,
                .b = it.env,
                .c = it.bind,
            });
        }
        return push_const_item(stack, sp, .{
            .node = d.body,
            .env = denv,
            .bind = bh,
            .mode = it.mode,
            .depth = it.depth + 1,
        });
    }

    fn step_const_val_domain_op(
        self: *SchemaInfer,
        kind: ast.OpKind,
        args: []const NodeId,
        it: ConstValItem,
        stack: *[64]ConstValItem,
        sp: *usize,
        out: *std.ArrayList(ValueId),
    ) SymError!bool {
        assert(it.env < self.env.cells.items.len);
        assert(sp.* <= stack.len);
        if (kind == .prime and args.len == 1) {
            return push_const_item(stack, sp, .{
                .node = args[0],
                .env = it.env,
                .bind = it.bind,
                .mode = .domain_of,
                .depth = it.depth,
            });
        }
        if (kind == .fcn_single and args.len == 2) {
            return push_const_item(stack, sp, .{
                .node = args[0],
                .env = it.env,
                .bind = it.bind,
                .mode = .val_expr,
                .depth = it.depth,
            });
        }
        if (kind == .tuple and args.len > 0 and args.len <= max_fcn_dom) {
            for (1..args.len + 1) |idx| {
                const iv = self.env.pool.mk_int(@intCast(idx)) catch return error.EvalFailed;
                try out.append(self.gpa, iv);
            }
            return true;
        }
        return false;
    }

    fn step_const_val_cap(
        it: ConstValItem,
        rhs: NodeId,
        lhs: NodeId,
        stack: *[64]ConstValItem,
        sp: *usize,
        ckpts: *[8]ConstValCkpt,
        csp: *usize,
        out_len: usize,
    ) bool {
        assert(sp.* <= stack.len);
        assert(lhs != invalid and rhs != invalid);
        if (csp.* >= ckpts.len) return false;
        ckpts[csp.*] = .{
            .sp = sp.*,
            .out_len = out_len,
            .alt = .{
                .node = rhs,
                .env = it.env,
                .bind = it.bind,
                .mode = .set_elems,
                .depth = it.depth,
            },
        };
        csp.* += 1;
        return push_const_item(stack, sp, .{
            .node = lhs,
            .env = it.env,
            .bind = it.bind,
            .mode = .set_elems,
            .depth = it.depth,
        });
    }

    fn push_const_set_list(
        nodes: []const NodeId,
        mode: ConstValMode,
        it: ConstValItem,
        stack: *[64]ConstValItem,
        sp: *usize,
    ) bool {
        assert(nodes.len <= max_fcn_dom);
        assert(sp.* <= stack.len);
        for (nodes) |n| {
            if (!push_const_item(stack, sp, .{
                .node = n,
                .env = it.env,
                .bind = it.bind,
                .mode = mode,
                .depth = it.depth,
            })) return false;
        }
        return true;
    }

    fn step_const_val_op(
        self: *SchemaInfer,
        o: anytype,
        it: ConstValItem,
        stack: *[64]ConstValItem,
        sp: *usize,
        ckpts: *[8]ConstValCkpt,
        csp: *usize,
        out: *std.ArrayList(ValueId),
    ) SymError!bool {
        assert(it.env < self.env.cells.items.len);
        assert(sp.* <= stack.len);
        const args = self.env.node_ids(o.args);
        if (it.mode == .domain_of) {
            return self.step_const_val_domain_op(o.kind, args, it, stack, sp, out);
        }
        if (it.mode == .val_expr) return false;
        return switch (o.kind) {
            .set_enum => args.len <= max_fcn_dom and
                push_const_set_list(args, .val_expr, it, stack, sp),
            .cup => args.len == 2 and push_const_set_list(args, .set_elems, it, stack, sp),
            .set_diff => args.len == 2 and
                push_const_set_list(args[0..1], .set_elems, it, stack, sp),
            .cap => args.len == 2 and step_const_val_cap(
                it,
                args[1],
                args[0],
                stack,
                sp,
                ckpts,
                csp,
                out.items.len,
            ),
            .domain => args.len == 1 and
                push_const_set_list(args[0..1], .domain_of, it, stack, sp),
            else => false,
        };
    }

    const InferTaskKind = enum(u8) { expr, set_elem };

    const InferMergeMode = enum(u8) {
        none,
        merge_all,
        cap_either,
        field_get,
        fcn_idx,
        fcn_comb,
        except_base,
        except_upd,
        head_elem,
        set_map_dom,
    };

    const InferTask = struct {
        kind: InferTaskKind,
        node: NodeId,
        env: u32,
        bind: u32 = invalid,
        stage: u8 = 0,
        base: u32 = 0,
        dom_start: u32 = 0,
        dom_len: u32 = 0,
        depth: u16 = 0,
        merge_mode: InferMergeMode = .none,
        field: StrId = invalid,
    };

    fn infer_expr_schema_bound(
        self: *SchemaInfer,
        root: NodeId,
        env0: u32,
        bind0: u32,
    ) SymError!?u32 {
        assert(root != invalid and env0 < self.env.cells.items.len);
        assert(self.env.frozen);
        return self.run_infer_stack(.{ .kind = .expr, .node = root, .env = env0, .bind = bind0 });
    }

    fn infer_set_elem_schema_bound(
        self: *SchemaInfer,
        root: NodeId,
        env0: u32,
        bind0: u32,
    ) SymError!?u32 {
        assert(root != invalid and env0 < self.env.cells.items.len);
        assert(self.env.frozen);
        return self.run_infer_stack(.{
            .kind = .set_elem,
            .node = root,
            .env = env0,
            .bind = bind0,
        });
    }

    fn unwind_cap_fail(
        self: *SchemaInfer,
        stack: *[64]InferTask,
        sp: *usize,
        res: *std.ArrayList(u32),
        dom_buf: *std.ArrayList(ValueId),
    ) bool {
        assert(sp.* <= stack.len);
        assert(self.env.frozen);
        while (sp.* > 0 and stack[sp.* - 1].merge_mode != .cap_either) {
            sp.* -= 1;
        }
        if (sp.* == 0) return false;
        const cap_t = &stack[sp.* - 1];
        res.items.len = cap_t.base;
        dom_buf.items.len = cap_t.dom_start;
        cap_t.merge_mode = .none;
        const args = self.env.node_ids(self.env.node(cap_t.node).op.args);
        cap_t.node = args[1];
        cap_t.stage = 0;
        return true;
    }

    fn run_infer_stack(self: *SchemaInfer, first: InferTask) SymError!?u32 {
        assert(first.node != invalid and first.env < self.env.cells.items.len);
        var stack: [64]InferTask = undefined;
        var sp: usize = 1;
        stack[0] = first;
        var res: std.ArrayList(u32) = .empty;
        defer res.deinit(self.gpa);
        var dom_buf: std.ArrayList(ValueId) = .empty;
        defer dom_buf.deinit(self.gpa);
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            if (steps >= 1024) return null;
            const top = &stack[sp - 1];
            if (top.stage == 0) {
                const st = if (top.kind == .expr)
                    try self.step_infer_expr_open(top, &stack, &sp, &res, &dom_buf)
                else
                    try self.step_infer_set_open(top, &stack, &sp, &res, &dom_buf);
                if (st == .done) sp -= 1;
                if (st == .fail and !self.unwind_cap_fail(&stack, &sp, &res, &dom_buf)) return null;
                continue;
            }
            if (top.merge_mode == .except_base or top.merge_mode == .set_map_dom) {
                const cont = try self.continue_infer_phase(top, &stack, &sp, &res);
                if (!cont and !self.unwind_cap_fail(&stack, &sp, &res, &dom_buf)) return null;
                continue;
            }
            const built_opt = try self.step_infer_close(top.*, res.items[top.base..], &dom_buf);
            const built = built_opt orelse {
                if (!self.unwind_cap_fail(&stack, &sp, &res, &dom_buf)) return null;
                continue;
            };
            res.items.len = top.base;
            try res.append(self.gpa, built);
            if (top.dom_len > 0) dom_buf.items.len = top.dom_start;
            sp -= 1;
        }
        assert(res.items.len == 1);
        return res.items[0];
    }

    const InferStepRes = enum(u8) { done, pushed, fail };

    fn step_infer_expr_open(
        self: *SchemaInfer,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *std.ArrayList(u32),
        dom_buf: *std.ArrayList(ValueId),
    ) SymError!InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        var cur_n = top.node;
        var cur_e = top.env;
        var cur_b = top.bind;
        var cur_d = top.depth;
        var unwraps: u32 = 0;
        while (unwraps < 16) : (unwraps += 1) {
            switch (self.env.node(cur_n)) {
                .int_lit => {
                    try res.append(self.gpa, try self.schemas.add_prim(self.gpa, .int));
                    return .done;
                },
                .bool_lit => {
                    try res.append(self.gpa, try self.schemas.add_prim(self.gpa, .bool_t));
                    return .done;
                },
                .str_lit => |sid| {
                    try self.intern_str_id(sid);
                    try res.append(self.gpa, try self.schemas.add_prim(self.gpa, .enum_t));
                    return .done;
                },
                .label => |lb| cur_n = lb.body,
                .let_in => |li| {
                    cur_b = (try self.push_infer_let_binds(li, cur_e, cur_b)) orelse return .fail;
                    cur_n = li.body;
                },
                .ident => |id| {
                    if (try self.resolve_infer_ident(
                        id.name,
                        id.module_alias,
                        &cur_n,
                        &cur_e,
                        &cur_b,
                        &cur_d,
                        res,
                    )) |st| return st;
                },
                .apply => |ap| {
                    if (try self.open_infer_apply(
                        ap,
                        &cur_n,
                        &cur_e,
                        &cur_b,
                        &cur_d,
                        top,
                        stack,
                        sp,
                        res,
                    )) |st| return st;
                },
                else => {
                    top.node = cur_n;
                    top.env = cur_e;
                    top.bind = cur_b;
                    top.depth = cur_d;
                    return self.open_infer_expr_compound(top, stack, sp, res, dom_buf);
                },
            }
        }
        return .fail;
    }

    fn open_infer_expr_compound(
        self: *SchemaInfer,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *std.ArrayList(u32),
        dom_buf: *std.ArrayList(ValueId),
    ) SymError!InferStepRes {
        assert(sp.* > 0 and sp.* <= stack.len);
        assert(top.node != invalid);
        switch (self.env.node(top.node)) {
            .if_expr => |ie| return self.push_pair_merge(
                ie.then_br,
                ie.else_br,
                top,
                stack,
                sp,
                res,
            ),
            .case_expr => |ce| return self.open_infer_case(ce, .expr, top, stack, sp, res),
            .field_access => |fa| return self.open_infer_field_get(fa, top, stack, sp, res),
            .fcn_apply => |fa| return self.open_infer_fcn_apply(fa, top, stack, sp, res),
            .except => |ex| return self.open_infer_except(ex, top, stack, sp, res),
            .set_filter => |sf| {
                const fdom = if (sf.bound.set_node != invalid)
                    try self.infer_possible_values_set(sf.bound.set_node, top.env, top.bind)
                else
                    invalid;
                if (fdom == invalid) return .fail;
                try res.append(self.gpa, fdom);
                return .done;
            },
            .at_val => {
                const lb = self.lookup_bind(top.bind, eval.at_name) orelse return .fail;
                if (lb.kind != .val or lb.a == invalid) return .fail;
                try res.append(self.gpa, lb.a);
                return .done;
            },
            .quant => {
                try res.append(self.gpa, try self.schemas.add_prim(self.gpa, .bool_t));
                return .done;
            },
            .choose => |ch| {
                if (ch.bound.set_node == invalid) return .fail;
                top.kind = .set_elem;
                top.node = ch.bound.set_node;
                return .pushed;
            },
            .op => |o| {
                const args = self.env.node_ids(o.args);
                if (o.kind == .prime and args.len == 1) {
                    top.node = args[0];
                    return .pushed;
                }
                return self.open_infer_op_expr(o.kind, args, top, stack, sp, res, dom_buf);
            },
            .record => |rs| return self.open_infer_record(rs, false, top, stack, sp, res),
            .fcn_def => |fd| return self.open_infer_fcn_def(fd, top, stack, sp, res, dom_buf),
            else => return self.resolve_infer_const(top.node, top.env, top.bind, res),
        }
    }

    fn push_infer_let_binds(
        self: *SchemaInfer,
        li: anytype,
        env_id: u32,
        bind_id: u32,
    ) SymError!?u32 {
        assert(env_id < self.env.cells.items.len);
        assert(self.env.frozen);
        const ds = ast.AstStore.get_slice(DefId, &self.env.store.def_ids, li.defs);
        if (ds.len > 16) return null;
        var bh = bind_id;
        for (ds) |d| {
            const def = self.env.def_of(d);
            if (def.is_recursive or def.body == invalid) return null;
            bh = try self.push_bind(.{
                .kind = .let_def,
                .name = def.name,
                .next = bh,
                .a = d,
                .b = env_id,
                .c = bh,
            });
        }
        return bh;
    }

    fn push_pair_merge(
        _: *SchemaInfer,
        a: NodeId,
        b: NodeId,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *const std.ArrayList(u32),
    ) InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        if (sp.* + 2 > stack.len) return .fail;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.merge_mode = .merge_all;
        stack[sp.*] = .{
            .kind = top.kind,
            .node = b,
            .env = top.env,
            .bind = top.bind,
            .depth = top.depth,
        };
        stack[sp.* + 1] = .{
            .kind = top.kind,
            .node = a,
            .env = top.env,
            .bind = top.bind,
            .depth = top.depth,
        };
        sp.* += 2;
        return .pushed;
    }

    fn resolve_infer_ident(
        self: *SchemaInfer,
        name: StrId,
        alias: StrId,
        cur_n: *NodeId,
        cur_e: *u32,
        cur_b: *u32,
        cur_d: *u16,
        res: *std.ArrayList(u32),
    ) SymError!?InferStepRes {
        assert(cur_n.* != invalid and cur_e.* < self.env.cells.items.len);
        assert(name != invalid);
        if (alias == invalid and cur_b.* != invalid) {
            if (self.lookup_bind(cur_b.*, name)) |lb| {
                if (lb.kind == .val) {
                    if (lb.a == invalid) return .fail;
                    try res.append(self.gpa, lb.a);
                    return .done;
                }
                if (cur_d.* >= max_call_depth) return .fail;
                cur_d.* += 1;
                if (lb.kind == .thunk) {
                    cur_n.* = lb.a;
                    cur_e.* = lb.b;
                    cur_b.* = lb.c;
                    return null;
                }
                const d = self.env.def_of(lb.a);
                if (d.is_recursive or d.body == invalid or self.env.def_params(lb.a).len != 0) {
                    return .fail;
                }
                cur_n.* = d.body;
                cur_e.* = lb.b;
                cur_b.* = lb.c;
                return null;
            }
        }
        if (self.is_sym_int_const(name)) {
            try res.append(self.gpa, try self.schemas.add_prim(self.gpa, .int));
            return .done;
        }
        if (self.state_var_of(cur_n.*, cur_e.*, cur_b.*)) |sr| {
            const existing = self.var_schemas[sr.vi];
            if (existing == invalid) return .fail;
            try res.append(self.gpa, existing);
            return .done;
        }
        if (try self.eval_const_if_level0_bound(cur_n.*, cur_e.*, cur_b.*)) |cv| {
            const sid = (try self.schema_from_value(cv)) orelse return .fail;
            try res.append(self.gpa, sid);
            return .done;
        }
        const next = self.unwrap_zero_arg_def(name, alias, cur_e.*) orelse return .fail;
        if (cur_d.* >= max_call_depth) return .fail;
        cur_d.* += 1;
        cur_n.* = next.node;
        cur_e.* = next.env;
        cur_b.* = invalid;
        return null;
    }

    fn push_infer_def_call(
        self: *SchemaInfer,
        did: DefId,
        denv: u32,
        dbind: u32,
        args: []const NodeId,
        cur_n: *NodeId,
        cur_e: *u32,
        cur_b: *u32,
        cur_d: *u16,
    ) SymError!?InferStepRes {
        assert(did < self.env.store.defs.items.len);
        assert(denv < self.env.cells.items.len);
        const d = self.env.def_of(did);
        const params = self.env.def_params(did);
        if (d.is_recursive or d.inst_id != invalid or d.body == invalid or params.len != args.len) {
            return .fail;
        }
        if (cur_d.* >= max_call_depth) return .fail;
        var bh = dbind;
        for (params, args) |prm, a| {
            if (prm.arity != 0) return .fail;
            bh = try self.push_bind(.{
                .kind = .thunk,
                .name = prm.name,
                .next = bh,
                .a = a,
                .b = cur_e.*,
                .c = cur_b.*,
            });
        }
        cur_d.* += 1;
        cur_n.* = d.body;
        cur_e.* = denv;
        cur_b.* = bh;
        return null;
    }

    fn open_infer_apply(
        self: *SchemaInfer,
        ap: anytype,
        cur_n: *NodeId,
        cur_e: *u32,
        cur_b: *u32,
        cur_d: *u16,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *std.ArrayList(u32),
    ) SymError!?InferStepRes {
        assert(cur_e.* < self.env.cells.items.len);
        assert(sp.* <= stack.len);
        const args = self.env.node_ids(ap.args);
        var did: DefId = invalid;
        var denv: u32 = cur_e.*;
        var dbind: u32 = invalid;
        if (ap.module_alias == invalid and cur_b.* != invalid) {
            if (self.lookup_bind(cur_b.*, ap.op_name)) |lb| {
                if (lb.kind != .let_def) return .fail;
                did = lb.a;
                denv = lb.b;
                dbind = lb.c;
            }
        }
        if (did == invalid) {
            const r = self.env.resolve_ref(ap.op_name, ap.module_alias, cur_e.*, args) catch
                return .fail;
            if (r.kind == .builtin) {
                return try self.open_infer_builtin(
                    r.builtin,
                    args,
                    cur_n.*,
                    cur_e.*,
                    cur_b.*,
                    cur_d.*,
                    top,
                    stack,
                    sp,
                    res,
                );
            }
            if (r.kind != .sym or r.skip > 0) return .fail;
            if (r.sym.kind == .constant) {
                const ov = self.env.const_vals.get(r.name) orelse return .fail;
                if (try self.apply_infer_override(ov, &did, &denv, res)) |st| return st;
            } else if (r.sym.kind == .def) {
                did = r.sym.id;
                denv = self.env.scopes.items[r.scope].root;
                if (self.env.def_over.get(did)) |ov| {
                    const not_root = self.env.scope_of(cur_e.*) != self.env.root_scope;
                    const skip = (ov.root_only and not_root) or
                        (ov.skip_qualified and ap.module_alias != invalid);
                    if (!skip) {
                        if (try self.apply_infer_override(ov, &did, &denv, res)) |st| return st;
                    }
                }
            } else return .fail;
        }
        return self.push_infer_def_call(did, denv, dbind, args, cur_n, cur_e, cur_b, cur_d);
    }

    fn apply_infer_override(
        self: *SchemaInfer,
        ov: anytype,
        did: *DefId,
        denv: *u32,
        res: *std.ArrayList(u32),
    ) SymError!?InferStepRes {
        assert(self.env.frozen);
        assert(res.items.len < invalid);
        if (ov.table_len > 0) {
            const sid = (try self.infer_const_op_table_schema(ov)) orelse return .fail;
            try res.append(self.gpa, sid);
            return .done;
        }
        if (ov.val != none_val) {
            const sid = (try self.schema_from_value(ov.val)) orelse return .fail;
            try res.append(self.gpa, sid);
            return .done;
        }
        if (ov.def == invalid) return .fail;
        did.* = ov.def;
        denv.* = self.env.scopes.items[self.env.over_scope(ov)].root;
        return null;
    }

    fn open_infer_builtin(
        self: *SchemaInfer,
        bi: u32,
        args: []const NodeId,
        cur_n: NodeId,
        cur_e: u32,
        cur_b: u32,
        cur_d: u16,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *std.ArrayList(u32),
    ) SymError!InferStepRes {
        assert(bi < stdlib.table.len);
        assert(sp.* <= stack.len);
        const bid = stdlib.table[bi].info.id;
        return switch (bid) {
            .len, .cardinality => blk: {
                try res.append(self.gpa, try self.schemas.add_prim(self.gpa, .int));
                break :blk .done;
            },
            .head => blk: {
                if (args.len != 1 or sp.* + 1 > stack.len) break :blk .fail;
                top.node = cur_n;
                top.env = cur_e;
                top.bind = cur_b;
                top.depth = cur_d;
                top.stage = 1;
                top.base = @intCast(res.items.len);
                top.merge_mode = .head_elem;
                stack[sp.*] = .{
                    .kind = .expr,
                    .node = args[0],
                    .env = cur_e,
                    .bind = cur_b,
                    .depth = cur_d,
                };
                sp.* += 1;
                break :blk .pushed;
            },
            else => .fail,
        };
    }

    fn infer_const_op_table_schema(self: *SchemaInfer, ov: anytype) SymError!?u32 {
        assert(ov.table_len > 0);
        assert(@as(usize, ov.table_start) + ov.table_len <= self.env.const_op_entries.items.len);
        var acc: u32 = invalid;
        for (self.env.const_op_entries.items[ov.table_start..][0..ov.table_len]) |ent| {
            if (ent.val == none_val) continue;
            const sid = (try self.schema_from_value(ent.val)) orelse return null;
            if (acc == invalid) {
                acc = sid;
            } else {
                const ms = try self.schemas.merge_schemas(self.gpa, self.env, acc, sid);
                acc = ms orelse return null;
            }
        }
        return if (acc == invalid) null else acc;
    }

    fn resolve_infer_const(
        self: *SchemaInfer,
        node: NodeId,
        env_id: u32,
        bind_id: u32,
        res: *std.ArrayList(u32),
    ) SymError!InferStepRes {
        assert(node != invalid);
        assert(env_id < self.env.cells.items.len);
        const cv_opt = try self.eval_const_if_level0_bound(node, env_id, bind_id);
        const cv = cv_opt orelse return .fail;
        const sid = (try self.schema_from_value(cv)) orelse return .fail;
        try res.append(self.gpa, sid);
        return .done;
    }

    fn open_infer_case(
        self: *SchemaInfer,
        ce: anytype,
        kind: InferTaskKind,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *const std.ArrayList(u32),
    ) InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        const arms = ast.AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, ce.arms);
        const extra: usize = if (ce.other != invalid) 1 else 0;
        const need = arms.len + extra;
        if (arms.len == 0 or need > max_fcn_dom or sp.* + need > stack.len) return .fail;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.merge_mode = .merge_all;
        if (ce.other != invalid) {
            stack[sp.*] = .{
                .kind = kind,
                .node = ce.other,
                .env = top.env,
                .bind = top.bind,
                .depth = top.depth,
            };
            sp.* += 1;
        }
        var k: usize = arms.len;
        while (k > 0) {
            k -= 1;
            stack[sp.*] = .{
                .kind = kind,
                .node = arms[k].body,
                .env = top.env,
                .bind = top.bind,
                .depth = top.depth,
            };
            sp.* += 1;
        }
        return .pushed;
    }

    fn open_infer_field_get(
        _: *SchemaInfer,
        fa: anytype,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *const std.ArrayList(u32),
    ) InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        if (sp.* + 1 > stack.len) return .fail;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.merge_mode = .field_get;
        top.field = fa.field;
        stack[sp.*] = .{
            .kind = .expr,
            .node = fa.rec,
            .env = top.env,
            .bind = top.bind,
            .depth = top.depth,
        };
        sp.* += 1;
        return .pushed;
    }

    fn open_infer_fcn_apply(
        _: *SchemaInfer,
        fa: anytype,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *const std.ArrayList(u32),
    ) InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        if (sp.* + 1 > stack.len) return .fail;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.merge_mode = .fcn_idx;
        stack[sp.*] = .{
            .kind = .expr,
            .node = fa.fcn,
            .env = top.env,
            .bind = top.bind,
            .depth = top.depth,
        };
        sp.* += 1;
        return .pushed;
    }

    fn open_infer_except(
        self: *SchemaInfer,
        ex: anytype,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *const std.ArrayList(u32),
    ) InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        const upds = ast.AstStore.get_slice(
            ast.ExceptUpdate,
            &self.env.store.except_updates,
            ex.updates,
        );
        if (upds.len == 0 or upds.len > max_fcn_dom or sp.* + 1 > stack.len) return .fail;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.merge_mode = .except_base;
        stack[sp.*] = .{
            .kind = .expr,
            .node = ex.base,
            .env = top.env,
            .bind = top.bind,
            .depth = top.depth,
        };
        sp.* += 1;
        return .pushed;
    }

    fn open_infer_op_compound(
        self: *SchemaInfer,
        kind: ast.OpKind,
        args: []const NodeId,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *std.ArrayList(u32),
        dom_buf: *std.ArrayList(ValueId),
    ) SymError!InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        if (kind == .tuple and args.len > 0 and args.len <= max_fcn_dom) {
            if (sp.* + args.len > stack.len) return .fail;
            top.stage = 1;
            top.base = @intCast(res.items.len);
            var k: usize = args.len;
            while (k > 0) {
                k -= 1;
                stack[sp.*] = .{
                    .kind = .expr,
                    .node = args[k],
                    .env = top.env,
                    .bind = top.bind,
                    .depth = top.depth,
                };
                sp.* += 1;
            }
            return .pushed;
        }
        if (kind == .fcn_single and args.len == 2 and sp.* + 1 <= stack.len) {
            const kv = (try self.eval_const_if_level0_bound(args[0], top.env, top.bind)) orelse
                return .fail;
            try self.collect_value_enums(kv);
            top.dom_start = @intCast(dom_buf.items.len);
            top.dom_len = 1;
            try dom_buf.append(self.gpa, kv);
            top.stage = 1;
            top.base = @intCast(res.items.len);
            stack[sp.*] = .{
                .kind = .expr,
                .node = args[1],
                .env = top.env,
                .bind = top.bind,
                .depth = top.depth,
            };
            sp.* += 1;
            return .pushed;
        }
        if (kind == .fcn_combine and args.len == 2 and sp.* + 2 <= stack.len) {
            const r = self.push_pair_merge(args[0], args[1], top, stack, sp, res);
            if (r == .pushed) top.merge_mode = .fcn_comb;
            return r;
        }
        return .fail;
    }

    fn open_infer_op_expr(
        self: *SchemaInfer,
        kind: ast.OpKind,
        args: []const NodeId,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *std.ArrayList(u32),
        dom_buf: *std.ArrayList(ValueId),
    ) SymError!InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        if (try self.infer_scalar_op_schema(kind)) |s| {
            try res.append(self.gpa, s);
            return .done;
        }
        if (kind == .tuple or kind == .fcn_single or kind == .fcn_combine) {
            return self.open_infer_op_compound(kind, args, top, stack, sp, res, dom_buf);
        }
        if (kind == .set_enum or kind == .domain) {
            const fsid = try self.infer_possible_values_set(top.node, top.env, top.bind);
            if (fsid == invalid) return .fail;
            try res.append(self.gpa, fsid);
            return .done;
        }
        if (kind == .cup and args.len == 2) {
            return self.push_pair_merge(args[0], args[1], top, stack, sp, res);
        }
        if (kind == .set_diff and args.len == 2) {
            top.node = args[0];
            return .pushed;
        }
        if (kind == .cap and args.len == 2 and sp.* + 1 <= stack.len) {
            top.stage = 1;
            top.base = @intCast(res.items.len);
            top.dom_start = @intCast(dom_buf.items.len);
            top.merge_mode = .cap_either;
            stack[sp.*] = .{
                .kind = .expr,
                .node = args[0],
                .env = top.env,
                .bind = top.bind,
                .depth = top.depth,
            };
            sp.* += 1;
            return .pushed;
        }
        if (kind == .big_union and args.len == 1) {
            const cv = (try self.eval_const_if_level0_bound(top.node, top.env, top.bind)) orelse
                return .fail;
            const sid = (try self.schema_from_value(cv)) orelse return .fail;
            try res.append(self.gpa, sid);
            return .done;
        }
        return .fail;
    }

    fn open_infer_record(
        self: *SchemaInfer,
        rs: ast.RangeSlice,
        is_set: bool,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *std.ArrayList(u32),
    ) SymError!InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        const fns = ast.AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, rs);
        if (fns.len == 0 or fns.len > max_fcn_dom or sp.* + fns.len > stack.len) return .fail;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        var k: usize = fns.len;
        while (k > 0) {
            k -= 1;
            stack[sp.*] = .{
                .kind = if (is_set) .set_elem else .expr,
                .node = fns[k].node,
                .env = top.env,
                .bind = top.bind,
                .depth = top.depth,
            };
            sp.* += 1;
        }
        return .pushed;
    }

    fn open_infer_fcn_def(
        self: *SchemaInfer,
        fd: anytype,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *std.ArrayList(u32),
        dom_buf: *std.ArrayList(ValueId),
    ) SymError!InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        if (fd.rec_name != invalid or sp.* + 1 > stack.len) return .fail;
        const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds);
        if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1 or bs[0].set_node == invalid) {
            return .fail;
        }
        const dstart: u32 = @intCast(dom_buf.items.len);
        const fdom = try self.infer_possible_values_set(bs[0].set_node, top.env, top.bind);
        if (fdom == invalid or !try self.append_schema_fin_keys(fdom, dom_buf)) {
            dom_buf.items.len = dstart;
            return .fail;
        }
        const dlen: u32 = @intCast(dom_buf.items.len - dstart);
        if (dlen == 0) {
            dom_buf.items.len = dstart;
            return .fail;
        }
        const esid = (try self.elem_schema_of_fin_set(fdom)) orelse {
            dom_buf.items.len = dstart;
            return .fail;
        };
        const name = self.env.str_ids(bs[0].names)[0];
        const benv_b = try self.push_bind(.{
            .kind = .val,
            .name = name,
            .next = top.bind,
            .a = esid,
            .b = fdom,
        });
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.dom_start = dstart;
        top.dom_len = dlen;
        stack[sp.*] = .{
            .kind = .expr,
            .node = fd.body,
            .env = top.env,
            .bind = benv_b,
            .depth = top.depth,
        };
        sp.* += 1;
        return .pushed;
    }

    fn elem_schema_of_fin_set(self: *SchemaInfer, fsid: u32) SymError!?u32 {
        assert(fsid < self.schemas.nodes.items.len);
        assert(self.env.frozen);
        const nd = self.schemas.nodes.items[fsid];
        if (nd.kind != .fin_set or nd.len == 0) return null;
        var acc: u32 = invalid;
        for (self.schemas.keys.items[nd.start..][0..nd.len]) |kv| {
            const ks = (try self.schema_from_value(kv)) orelse return null;
            if (acc == invalid) {
                acc = ks;
            } else {
                const ms = try self.schemas.merge_schemas(self.gpa, self.env, acc, ks);
                acc = ms orelse return null;
            }
        }
        return if (acc == invalid) null else acc;
    }

    fn is_empty_set_enum(self: *const SchemaInfer, n: NodeId) bool {
        assert(n != invalid);
        assert(self.env.frozen);
        return switch (self.env.node(n)) {
            .op => |o| o.kind == .set_enum and self.env.node_ids(o.args).len == 0,
            else => false,
        };
    }

    fn step_infer_set_open(
        self: *SchemaInfer,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *std.ArrayList(u32),
        dom_buf: *std.ArrayList(ValueId),
    ) SymError!InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        if (try self.eval_const_if_level0_bound(top.node, top.env, top.bind)) |sv| {
            const sid = (try self.schema_from_set_value(sv)) orelse return .fail;
            try res.append(self.gpa, sid);
            return .done;
        }
        switch (self.env.node(top.node)) {
            .op => |o| return self.open_infer_set_op(
                o.kind,
                self.env.node_ids(o.args),
                top,
                stack,
                sp,
                res,
                dom_buf,
            ),
            .record_set => |rs| return self.open_infer_record(rs, true, top, stack, sp, res),
            .if_expr => |ie| {
                if (self.is_empty_set_enum(ie.then_br)) {
                    top.node = ie.else_br;
                    return .pushed;
                }
                if (self.is_empty_set_enum(ie.else_br)) {
                    top.node = ie.then_br;
                    return .pushed;
                }
                return self.push_pair_merge(ie.then_br, ie.else_br, top, stack, sp, res);
            },
            .case_expr => |ce| return self.open_infer_case(ce, .set_elem, top, stack, sp, res),
            .let_in => |li| {
                const lb = try self.push_infer_let_binds(li, top.env, top.bind);
                top.bind = lb orelse return .fail;
                top.node = li.body;
                return .pushed;
            },
            .set_filter => |sf| {
                if (sf.bound.set_node == invalid) return .fail;
                top.node = sf.bound.set_node;
                return .pushed;
            },
            .set_map => |sm| return self.open_infer_set_map(sm, top, stack, sp, res),
            .ident => |id| return self.open_infer_set_ident(id, top, res),
            .apply => |ap| return self.open_infer_set_apply(ap, top, res),
            else => return .fail,
        }
    }

    fn open_infer_set_ident(
        self: *SchemaInfer,
        id: anytype,
        top: *InferTask,
        res: *std.ArrayList(u32),
    ) SymError!InferStepRes {
        assert(id.name != invalid);
        assert(top.env < self.env.cells.items.len);
        if (id.module_alias == invalid and top.bind != invalid) {
            if (self.lookup_bind(top.bind, id.name)) |lb| {
                if (lb.kind == .val) {
                    if (lb.a == invalid) return .fail;
                    const es = (try self.elem_schema_of_fin_set(lb.a)) orelse return .fail;
                    try res.append(self.gpa, es);
                    return .done;
                }
                if (top.depth >= max_call_depth) return .fail;
                top.depth += 1;
                if (lb.kind == .thunk) {
                    top.node = lb.a;
                    top.env = lb.b;
                    top.bind = lb.c;
                    return .pushed;
                }
                const d = self.env.def_of(lb.a);
                if (d.is_recursive or d.body == invalid or self.env.def_params(lb.a).len != 0) {
                    return .fail;
                }
                top.node = d.body;
                top.env = lb.b;
                top.bind = lb.c;
                return .pushed;
            }
        }
        if (self.state_var_of(top.node, top.env, top.bind)) |sr| {
            const existing = self.var_schemas[sr.vi];
            if (existing != invalid) {
                if (try self.elem_schema_of_fin_set(existing)) |es| {
                    try res.append(self.gpa, es);
                    return .done;
                }
            }
        }
        const nxt_opt = self.unwrap_zero_arg_def(id.name, id.module_alias, top.env);
        const next = nxt_opt orelse return .fail;
        if (top.depth >= max_call_depth) return .fail;
        top.depth += 1;
        top.node = next.node;
        top.env = next.env;
        top.bind = invalid;
        return .pushed;
    }

    fn open_infer_set_apply(
        self: *SchemaInfer,
        ap: anytype,
        top: *InferTask,
        res: *std.ArrayList(u32),
    ) SymError!InferStepRes {
        assert(top.env < self.env.cells.items.len);
        assert(self.env.frozen);
        if (top.depth >= max_call_depth) return .fail;
        const args = self.env.node_ids(ap.args);
        const r = self.env.resolve_ref(ap.op_name, ap.module_alias, top.env, args) catch
            return .fail;
        if (r.kind == .builtin) {
            const bid = stdlib.table[r.builtin].info.id;
            if (bid == .boolean_set) {
                try res.append(self.gpa, try self.schemas.add_prim(self.gpa, .bool_t));
                return .done;
            }
            if (bid == .nat or bid == .int_set) {
                try res.append(self.gpa, try self.schemas.add_prim(self.gpa, .int));
                return .done;
            }
            return .fail;
        }
        if (r.kind != .sym or r.sym.kind != .def or r.skip > 0) return .fail;
        var did = r.sym.id;
        var denv = self.env.scopes.items[r.scope].root;
        if (self.env.def_over.get(did)) |ov| {
            const not_root = self.env.scope_of(top.env) != self.env.root_scope;
            const skip_q = ov.skip_qualified and ap.module_alias != invalid;
            if (!((ov.root_only and not_root) or skip_q)) {
                if (ov.val != none_val) {
                    const sid = (try self.schema_from_set_value(ov.val)) orelse return .fail;
                    try res.append(self.gpa, sid);
                    return .done;
                }
                if (ov.def == invalid) return .fail;
                did = ov.def;
                denv = self.env.scopes.items[self.env.over_scope(ov)].root;
            }
        }
        const d = self.env.def_of(did);
        const params = self.env.def_params(did);
        if (d.is_recursive or d.inst_id != invalid or d.body == invalid or params.len != args.len) {
            return .fail;
        }
        var bh: u32 = invalid;
        for (params, args) |prm, a| {
            if (prm.arity != 0) return .fail;
            bh = try self.push_bind(.{
                .kind = .thunk,
                .name = prm.name,
                .next = bh,
                .a = a,
                .b = top.env,
                .c = top.bind,
            });
        }
        top.depth += 1;
        top.node = d.body;
        top.env = denv;
        top.bind = bh;
        return .pushed;
    }

    fn open_infer_set_map(
        self: *SchemaInfer,
        sm: anytype,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *const std.ArrayList(u32),
    ) InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, sm.bounds);
        if (bs.len == 0 or bs.len > 4 or sp.* + bs.len > stack.len) return .fail;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.merge_mode = .set_map_dom;
        var k: usize = bs.len;
        while (k > 0) {
            k -= 1;
            if (bs[k].set_node == invalid) return .fail;
            stack[sp.*] = .{
                .kind = .set_elem,
                .node = bs[k].set_node,
                .env = top.env,
                .bind = top.bind,
                .depth = top.depth,
            };
            sp.* += 1;
        }
        return .pushed;
    }

    fn open_infer_set_list(
        args: []const NodeId,
        elem_kind: InferTaskKind,
        merge_mode: InferMergeMode,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *const std.ArrayList(u32),
    ) InferStepRes {
        assert(sp.* > 0 and sp.* <= stack.len);
        assert(args.len > 0 and args.len <= max_fcn_dom);
        if (sp.* + args.len > stack.len) return .fail;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.merge_mode = merge_mode;
        var k: usize = args.len;
        while (k > 0) {
            k -= 1;
            stack[sp.*] = .{
                .kind = elem_kind,
                .node = args[k],
                .env = top.env,
                .bind = top.bind,
                .depth = top.depth,
            };
            sp.* += 1;
        }
        return .pushed;
    }

    fn open_infer_set_compound(
        self: *SchemaInfer,
        kind: ast.OpKind,
        args: []const NodeId,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *std.ArrayList(u32),
        dom_buf: *std.ArrayList(ValueId),
    ) SymError!InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        if (kind == .set_enum and args.len > 0 and args.len <= max_fcn_dom) {
            return open_infer_set_list(args, .expr, .merge_all, top, stack, sp, res);
        }
        if (kind == .cross and args.len > 0 and args.len <= max_fcn_dom) {
            return open_infer_set_list(args, .set_elem, .none, top, stack, sp, res);
        }
        if (kind == .fcn_set and args.len == 2 and sp.* + 1 <= stack.len) {
            const dstart: u32 = @intCast(dom_buf.items.len);
            const fdom = try self.infer_possible_values_set(args[0], top.env, top.bind);
            if (fdom == invalid or !try self.append_schema_fin_keys(fdom, dom_buf)) {
                dom_buf.items.len = dstart;
                return .fail;
            }
            const dlen: u32 = @intCast(dom_buf.items.len - dstart);
            if (dlen == 0) {
                dom_buf.items.len = dstart;
                return .fail;
            }
            top.stage = 1;
            top.base = @intCast(res.items.len);
            top.dom_start = dstart;
            top.dom_len = dlen;
            stack[sp.*] = .{
                .kind = .set_elem,
                .node = args[1],
                .env = top.env,
                .bind = top.bind,
                .depth = top.depth,
            };
            sp.* += 1;
            return .pushed;
        }
        return .fail;
    }

    fn open_infer_set_op(
        self: *SchemaInfer,
        kind: ast.OpKind,
        args: []const NodeId,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *std.ArrayList(u32),
        dom_buf: *std.ArrayList(ValueId),
    ) SymError!InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        if (kind == .dot_dot) {
            try res.append(self.gpa, try self.schemas.add_prim(self.gpa, .int));
            return .done;
        }
        if (kind == .powerset and args.len == 1) {
            const sid = try self.infer_possible_values_set(args[0], top.env, top.bind);
            if (sid == invalid) return .fail;
            try res.append(self.gpa, sid);
            return .done;
        }
        if (kind == .domain and args.len == 1) {
            const fsid = try self.infer_possible_values_set(top.node, top.env, top.bind);
            if (fsid == invalid) return .fail;
            const es = (try self.elem_schema_of_fin_set(fsid)) orelse return .fail;
            try res.append(self.gpa, es);
            return .done;
        }
        if (kind == .set_enum or kind == .fcn_set or kind == .cross) {
            return self.open_infer_set_compound(kind, args, top, stack, sp, res, dom_buf);
        }
        if (kind == .cup and args.len == 2) {
            if (self.is_empty_set_enum(args[0])) {
                top.node = args[1];
                return .pushed;
            }
            if (self.is_empty_set_enum(args[1])) {
                top.node = args[0];
                return .pushed;
            }
            return self.push_pair_merge(args[0], args[1], top, stack, sp, res);
        }
        if (kind == .set_diff and args.len == 2) {
            top.node = args[0];
            return .pushed;
        }
        if (kind == .cap and args.len == 2 and sp.* + 1 <= stack.len) {
            top.stage = 1;
            top.base = @intCast(res.items.len);
            top.dom_start = @intCast(dom_buf.items.len);
            top.merge_mode = .cap_either;
            stack[sp.*] = .{
                .kind = .set_elem,
                .node = args[0],
                .env = top.env,
                .bind = top.bind,
                .depth = top.depth,
            };
            sp.* += 1;
            return .pushed;
        }
        return .fail;
    }

    fn continue_infer_set_map(
        self: *SchemaInfer,
        top: *InferTask,
        res: *std.ArrayList(u32),
    ) SymError!bool {
        assert(top.merge_mode == .set_map_dom);
        assert(top.base <= res.items.len);
        const sm = self.env.node(top.node).set_map;
        const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, sm.bounds);
        const kids = res.items[top.base..];
        if (kids.len != bs.len) return false;
        var bh = top.bind;
        for (bs, kids) |b, esid| {
            const fdom = try self.infer_possible_values_set(b.set_node, top.env, bh);
            const nms = self.env.str_ids(b.names);
            if (!b.is_tuple) {
                for (nms) |nm| {
                    bh = try self.push_bind(.{
                        .kind = .val,
                        .name = nm,
                        .next = bh,
                        .a = esid,
                        .b = fdom,
                    });
                }
            } else {
                const nd = self.schemas.nodes.items[esid];
                if (nd.kind != .tuple or nd.len != nms.len) return false;
                for (nms, 0..) |nm, i| {
                    bh = try self.push_bind(.{
                        .kind = .val,
                        .name = nm,
                        .next = bh,
                        .a = self.schemas.elems.items[nd.start + i],
                    });
                }
            }
        }
        res.items.len = top.base;
        top.* = .{
            .kind = .expr,
            .node = sm.elem,
            .env = top.env,
            .bind = bh,
            .depth = top.depth,
        };
        return true;
    }

    fn continue_infer_phase(
        self: *SchemaInfer,
        top: *InferTask,
        stack: *[64]InferTask,
        sp: *usize,
        res: *std.ArrayList(u32),
    ) SymError!bool {
        assert(top.stage == 1);
        assert(sp.* > 0);
        if (top.merge_mode == .set_map_dom) {
            return self.continue_infer_set_map(top, res);
        }
        const ex = self.env.node(top.node).except;
        const upds = ast.AstStore.get_slice(
            ast.ExceptUpdate,
            &self.env.store.except_updates,
            ex.updates,
        );
        if (res.items.len != top.base + 1 or sp.* + upds.len > stack.len) return false;
        const base_sid = res.items[top.base];
        top.merge_mode = .except_upd;
        var k: usize = upds.len;
        while (k > 0) {
            k -= 1;
            const l_opt = try self.except_leaf_schema(base_sid, upds[k].path, top.env, top.bind);
            const leaf = l_opt orelse return false;
            const ub = try self.push_bind(.{
                .kind = .val,
                .name = eval.at_name,
                .next = top.bind,
                .a = leaf,
            });
            stack[sp.*] = .{
                .kind = .expr,
                .node = upds[k].value,
                .env = top.env,
                .bind = ub,
                .depth = top.depth,
            };
            sp.* += 1;
        }
        return true;
    }

    fn except_leaf_schema(
        self: *SchemaInfer,
        base_sid: u32,
        path_rs: ast.RangeSlice,
        env_id: u32,
        bind_id: u32,
    ) SymError!?u32 {
        assert(base_sid < self.schemas.nodes.items.len);
        assert(env_id < self.env.cells.items.len);
        const path = ast.AstStore.get_slice(
            ast.ExceptPathElem,
            &self.env.store.except_paths,
            path_rs,
        );
        if (path.len == 0 or path.len > max_except_path) return null;
        var cur = base_sid;
        for (path) |pe| {
            const nd = self.schemas.nodes.items[cur];
            if (pe.is_field) {
                if (nd.kind != .record) return null;
                var found: u32 = invalid;
                for (self.schemas.fields.items[nd.start..][0..nd.len]) |f| {
                    if (f.name == pe.field_name) {
                        found = f.schema;
                        break;
                    }
                }
                if (found == invalid) return null;
                cur = found;
            } else if (nd.kind == .fcn) {
                cur = nd.elem;
            } else if (nd.kind == .tuple) {
                const idx = try self.eval_const_int_bound(pe.key_node, env_id, bind_id);
                if (idx) |iv| {
                    if (iv < 1 or iv > nd.len) return null;
                    cur = self.schemas.elems.items[nd.start + @as(usize, @intCast(iv - 1))];
                } else {
                    var acc = self.schemas.elems.items[nd.start];
                    for (1..nd.len) |i| {
                        acc = (try self.schemas.merge_schemas(
                            self.gpa,
                            self.env,
                            acc,
                            self.schemas.elems.items[nd.start + i],
                        )) orelse return null;
                    }
                    cur = acc;
                }
            } else return null;
        }
        return cur;
    }

    fn fold_except_schema(
        self: *SchemaInfer,
        base_sid: u32,
        path_rs: ast.RangeSlice,
        upd_sid: u32,
        env_id: u32,
        bind_id: u32,
    ) SymError!?u32 {
        assert(base_sid < self.schemas.nodes.items.len);
        assert(upd_sid < self.schemas.nodes.items.len);
        const path = ast.AstStore.get_slice(
            ast.ExceptPathElem,
            &self.env.store.except_paths,
            path_rs,
        );
        if (path.len == 0 or path.len > max_except_path) return null;
        var chain: [max_except_path + 1]u32 = undefined;
        chain[0] = base_sid;
        for (path, 0..) |pe, i| {
            const nd = self.schemas.nodes.items[chain[i]];
            if (pe.is_field) {
                if (nd.kind != .record) return null;
                var found: u32 = invalid;
                for (self.schemas.fields.items[nd.start..][0..nd.len]) |f| {
                    if (f.name == pe.field_name) {
                        found = f.schema;
                        break;
                    }
                }
                if (found == invalid) return null;
                chain[i + 1] = found;
            } else if (nd.kind == .fcn) {
                chain[i + 1] = nd.elem;
            } else if (nd.kind == .tuple) {
                const idx = try self.eval_const_int_bound(pe.key_node, env_id, bind_id);
                if (idx) |iv| {
                    if (iv < 1 or iv > nd.len) return null;
                    const off = nd.start + @as(usize, @intCast(iv - 1));
                    chain[i + 1] = self.schemas.elems.items[off];
                } else {
                    var acc = self.schemas.elems.items[nd.start];
                    for (1..nd.len) |j| {
                        acc = (try self.schemas.merge_schemas(
                            self.gpa,
                            self.env,
                            acc,
                            self.schemas.elems.items[nd.start + j],
                        )) orelse return null;
                    }
                    chain[i + 1] = acc;
                }
            } else return null;
        }
        const leaf_m = try self.schemas.merge_schemas(self.gpa, self.env, chain[path.len], upd_sid);
        var child = leaf_m orelse return null;
        var i: usize = path.len;
        while (i > 0) {
            i -= 1;
            const rb = try self.rebuild_except_node(chain[i], path[i], child, env_id, bind_id);
            child = rb orelse return null;
        }
        return child;
    }

    fn rebuild_except_node(
        self: *SchemaInfer,
        sid: u32,
        pe: ast.ExceptPathElem,
        new_child: u32,
        env_id: u32,
        bind_id: u32,
    ) SymError!?u32 {
        assert(sid < self.schemas.nodes.items.len);
        assert(new_child < self.schemas.nodes.items.len);
        const nd = self.schemas.nodes.items[sid];
        if (pe.is_field) {
            var flds: [max_fcn_dom]SchemaField = undefined;
            for (0..nd.len) |j| {
                const f = self.schemas.fields.items[nd.start + j];
                const fsid = if (f.name == pe.field_name) new_child else f.schema;
                flds[j] = .{ .name = f.name, .schema = fsid };
            }
            return try self.schemas.add_record(self.gpa, flds[0..nd.len]);
        }
        if (nd.kind == .fcn) {
            return try self.schemas.add(self.gpa, .{
                .kind = .fcn,
                .start = nd.start,
                .len = nd.len,
                .elem = new_child,
            });
        }
        if (nd.kind != .tuple or nd.len > max_fcn_dom) return null;
        var elems: [max_fcn_dom]u32 = undefined;
        const idx = try self.eval_const_int_bound(pe.key_node, env_id, bind_id);
        for (0..nd.len) |j| {
            const orig = self.schemas.elems.items[nd.start + j];
            if (idx) |iv| {
                elems[j] = if (@as(usize, @intCast(iv - 1)) == j) new_child else orig;
            } else {
                const ms = try self.schemas.merge_schemas(self.gpa, self.env, orig, new_child);
                elems[j] = ms orelse return null;
            }
        }
        return try self.schemas.add_tuple(self.gpa, elems[0..nd.len]);
    }

    fn close_infer_merge_all(
        self: *SchemaInfer,
        kids: []const u32,
    ) SymError!?u32 {
        assert(kids.len > 0);
        assert(self.env.frozen);
        var acc = kids[0];
        for (kids[1..]) |ks| {
            const ms = try self.schemas.merge_schemas(self.gpa, self.env, acc, ks);
            acc = ms orelse return null;
        }
        return acc;
    }

    fn close_infer_fcn_comb(
        self: *SchemaInfer,
        kids: []const u32,
    ) SymError!?u32 {
        assert(kids.len == 2);
        assert(self.env.frozen);
        const na = self.schemas.nodes.items[kids[0]];
        const nb = self.schemas.nodes.items[kids[1]];
        if (na.kind != .fcn or nb.kind != .fcn) return null;
        var raw: [max_fcn_dom * 2]ValueId = undefined;
        if (na.len + nb.len > raw.len) return null;
        @memcpy(raw[0..na.len], self.schemas.keys.items[na.start..][0..na.len]);
        @memcpy(raw[na.len..][0..nb.len], self.schemas.keys.items[nb.start..][0..nb.len]);
        const sv = self.env.pool.mk_set(raw[0 .. na.len + nb.len]) catch return error.EvalFailed;
        var dom: std.ArrayList(ValueId) = .empty;
        defer dom.deinit(self.gpa);
        const ok = try collect_small_set(self.gpa, self.env, sv, max_fcn_dom, &dom);
        if (!ok or dom.items.len == 0) return null;
        const em = try self.schemas.merge_schemas(self.gpa, self.env, na.elem, nb.elem);
        const elem = em orelse return null;
        return try self.schemas.add_fcn_canon(self.gpa, self.env, dom.items, elem);
    }

    fn step_infer_close(
        self: *SchemaInfer,
        top: InferTask,
        kids: []const u32,
        dom_buf: *const std.ArrayList(ValueId),
    ) SymError!?u32 {
        assert(top.stage == 1);
        assert(top.node != invalid);
        switch (top.merge_mode) {
            .merge_all => return self.close_infer_merge_all(kids),
            .cap_either => return if (kids.len == 1) kids[0] else null,
            .fcn_comb => return self.close_infer_fcn_comb(kids),
            .field_get => {
                if (kids.len != 1) return null;
                const nd = self.schemas.nodes.items[kids[0]];
                if (nd.kind != .record) return null;
                for (self.schemas.fields.items[nd.start..][0..nd.len]) |f| {
                    if (f.name == top.field) return f.schema;
                }
                return null;
            },
            .head_elem => {
                if (kids.len != 1) return null;
                const nd = self.schemas.nodes.items[kids[0]];
                if (nd.kind != .tuple or nd.len == 0) return null;
                return self.schemas.elems.items[nd.start];
            },
            .fcn_idx => {
                if (kids.len != 1) return null;
                const nd = self.schemas.nodes.items[kids[0]];
                if (nd.kind == .fcn) return nd.elem;
                if (nd.kind != .tuple or nd.len == 0) return null;
                const fa = self.env.node(top.node).fcn_apply;
                const args = self.env.node_ids(fa.args);
                if (args.len == 1) {
                    if (try self.eval_const_int_bound(args[0], top.env, top.bind)) |iv| {
                        if (iv >= 1 and iv <= nd.len) {
                            const off = nd.start + @as(usize, @intCast(iv - 1));
                            return self.schemas.elems.items[off];
                        }
                        return null;
                    }
                }
                const es = self.schemas.elems.items[nd.start..][0..nd.len];
                return self.close_infer_merge_all(es);
            },
            .except_upd => {
                const upds = ast.AstStore.get_slice(
                    ast.ExceptUpdate,
                    &self.env.store.except_updates,
                    self.env.node(top.node).except.updates,
                );
                if (kids.len != upds.len + 1) return null;
                var acc = kids[0];
                for (upds, 0..) |u, i| {
                    const f_opt = try self.fold_except_schema(
                        acc,
                        u.path,
                        kids[1 + i],
                        top.env,
                        top.bind,
                    );
                    acc = f_opt orelse return null;
                }
                return acc;
            },
            else => return self.step_infer_close_ctor(top, kids, dom_buf),
        }
    }

    fn step_infer_close_ctor(
        self: *SchemaInfer,
        top: InferTask,
        kids: []const u32,
        dom_buf: *const std.ArrayList(ValueId),
    ) SymError!?u32 {
        assert(top.stage == 1);
        assert(top.node != invalid);
        return switch (self.env.node(top.node)) {
            .record, .record_set => |rs| blk: {
                const fns = ast.AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, rs);
                if (fns.len != kids.len or fns.len > max_fcn_dom) break :blk null;
                var flds: [max_fcn_dom]SchemaField = undefined;
                for (fns, kids, 0..) |f, sid, i| flds[i] = .{ .name = f.name, .schema = sid };
                break :blk try self.schemas.add_record(self.gpa, flds[0..fns.len]);
            },
            .fcn_def => blk: {
                if (kids.len != 1) break :blk null;
                const dom = dom_buf.items[top.dom_start..][0..top.dom_len];
                break :blk try self.schemas.add_fcn_canon(self.gpa, self.env, dom, kids[0]);
            },
            .op => |o| switch (o.kind) {
                .tuple, .cross => try self.schemas.add_tuple(self.gpa, kids),
                .fcn_set, .fcn_single => blk: {
                    if (kids.len != 1) break :blk null;
                    const dom = dom_buf.items[top.dom_start..][0..top.dom_len];
                    break :blk try self.schemas.add_fcn_canon(self.gpa, self.env, dom, kids[0]);
                },
                else => null,
            },
            else => null,
        };
    }

    fn node_uses_sym_const(self: *SchemaInfer, root: NodeId, env0: u32) bool {
        assert(root != invalid and env0 < self.env.cells.items.len);
        if (self.sym_int_consts.len == 0) return false;
        var stack: [128]struct { n: NodeId, e: u32 } = undefined;
        var sp: usize = 1;
        stack[0] = .{ .n = root, .e = env0 };
        var steps: u32 = 0;
        while (sp > 0 and steps < 512) : (steps += 1) {
            sp -= 1;
            const it = stack[sp];
            switch (self.env.node(it.n)) {
                .ident => |id| {
                    if (self.is_sym_int_const(id.name)) return true;
                    if (self.unwrap_zero_arg_def(id.name, id.module_alias, it.e)) |nxt| {
                        if (sp < stack.len) {
                            stack[sp] = .{ .n = nxt.node, .e = nxt.env };
                            sp += 1;
                        }
                    }
                },
                .apply => |ap| {
                    for (self.env.node_ids(ap.args)) |a| {
                        if (sp < stack.len) {
                            stack[sp] = .{ .n = a, .e = it.e };
                            sp += 1;
                        }
                    }
                },
                .op => |o| {
                    for (self.env.node_ids(o.args)) |a| {
                        if (sp < stack.len) {
                            stack[sp] = .{ .n = a, .e = it.e };
                            sp += 1;
                        }
                    }
                },
                .if_expr => |ie| {
                    for ([_]NodeId{ ie.cond, ie.then_br, ie.else_br }) |a| {
                        if (sp < stack.len) {
                            stack[sp] = .{ .n = a, .e = it.e };
                            sp += 1;
                        }
                    }
                },
                .record, .record_set => |rs| {
                    const fns = ast.AstStore.get_slice(
                        ast.FieldNode,
                        &self.env.store.field_nodes,
                        rs,
                    );
                    for (fns) |f| {
                        if (sp < stack.len) {
                            stack[sp] = .{ .n = f.node, .e = it.e };
                            sp += 1;
                        }
                    }
                },
                else => {},
            }
        }
        return false;
    }

    fn eval_const_if_level0(self: *SchemaInfer, n: NodeId, env_id: u32) SymError!?ValueId {
        assert(n != invalid and env_id < self.env.cells.items.len);
        if (self.node_uses_sym_const(n, env_id)) return null;
        const lvl = self.env.node_level_in_env(n, env_id) catch return null;
        if (lvl != 0) return null;
        defer self.env.reset_scratch();
        const v = self.env.eval_const_bounded(n, env_id, true, const_eval_budget) catch return null;
        const perm = self.env.pool.promote_keep_lazy(v) catch return null;
        return perm;
    }

    const ValSchemaTask = struct {
        is_set: bool,
        val: ValueId,
        stage: u8 = 0,
        base: u32 = 0,
        dom_start: u32 = 0,
        dom_len: u32 = 0,
    };

    /// Iterative conversion from a concrete `ValueId` to its `SchemaId` (arbitrary nesting).
    fn schema_from_value(self: *SchemaInfer, root: ValueId) SymError!?u32 {
        assert(root != none_val);
        assert(self.env.frozen);
        return self.run_val_schema_stack(.{ .is_set = false, .val = root });
    }

    /// Iterative conversion from a constant set `ValueId` to the schema of its elements.
    fn schema_from_set_value(self: *SchemaInfer, sv: ValueId) SymError!?u32 {
        assert(sv != none_val);
        assert(self.env.frozen);
        return self.run_val_schema_stack(.{ .is_set = true, .val = sv });
    }

    fn run_val_schema_stack(self: *SchemaInfer, first: ValSchemaTask) SymError!?u32 {
        assert(first.val != none_val);
        var stack: [64]ValSchemaTask = undefined;
        var sp: usize = 1;
        stack[0] = first;
        var res: std.ArrayList(u32) = .empty;
        defer res.deinit(self.gpa);
        var dom_buf: std.ArrayList(ValueId) = .empty;
        defer dom_buf.deinit(self.gpa);
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            if (steps >= 1024) return null;
            const top = &stack[sp - 1];
            if (top.stage == 0) {
                const st = if (!top.is_set)
                    try self.open_val_schema(top, &stack, &sp, &res, &dom_buf)
                else
                    try self.open_set_val_schema(top, &stack, &sp, &res, &dom_buf);
                switch (st) {
                    .done => sp -= 1,
                    .pushed => {},
                    .fail => return null,
                }
                continue;
            }
            const built = (try self.close_val_schema(top.*, res.items[top.base..], &dom_buf)) orelse
                return null;
            res.items.len = top.base;
            try res.append(self.gpa, built);
            if (top.dom_len > 0) dom_buf.items.len = top.dom_start;
            sp -= 1;
        }
        assert(res.items.len == 1);
        return res.items[0];
    }

    fn push_val_kids(
        self: *SchemaInfer,
        top: *ValSchemaTask,
        n: u32,
        off: u32,
        as_set: bool,
        stack: *[64]ValSchemaTask,
        sp: *usize,
        res: *const std.ArrayList(u32),
    ) InferStepRes {
        assert(sp.* > 0 and sp.* <= stack.len);
        assert(top.val != none_val);
        if (n == 0 or n > max_fcn_dom or sp.* + n > stack.len) return .fail;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        var k: usize = n;
        while (k > 0) {
            k -= 1;
            stack[sp.*] = .{
                .is_set = as_set,
                .val = self.env.pool.kid(top.val, off + @as(u32, @intCast(k))),
            };
            sp.* += 1;
        }
        return .pushed;
    }

    fn open_val_schema(
        self: *SchemaInfer,
        top: *ValSchemaTask,
        stack: *[64]ValSchemaTask,
        sp: *usize,
        res: *std.ArrayList(u32),
        dom_buf: *std.ArrayList(ValueId),
    ) SymError!InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        const e = self.env.pool.get(top.val);
        switch (e.tag) {
            .int_v => {
                try res.append(self.gpa, try self.schemas.add_prim(self.gpa, .int));
                return .done;
            },
            .bool_v => {
                try res.append(self.gpa, try self.schemas.add_prim(self.gpa, .bool_t));
                return .done;
            },
            .str_v, .model_v => {
                _ = try self.enums.intern_val(self.gpa, self.env, top.val);
                try res.append(self.gpa, try self.schemas.add_prim(self.gpa, .enum_t));
                return .done;
            },
            .set_enum => {
                if (e.n > max_fcn_dom) return .fail;
                if (e.n == 0) {
                    try res.append(self.gpa, try self.schemas.add_fin_set(self.gpa, &.{}));
                    return .done;
                }
                var dom: std.ArrayList(ValueId) = .empty;
                defer dom.deinit(self.gpa);
                if (!try collect_small_set(self.gpa, self.env, top.val, max_fcn_dom, &dom)) {
                    return .fail;
                }
                try res.append(self.gpa, try self.schemas.add_fin_set(self.gpa, dom.items));
                return .done;
            },
            .tuple, .record => {
                const off: u32 = if (e.tag == .record) e.n else 0;
                return self.push_val_kids(top, e.n, off, false, stack, sp, res);
            },
            .fcn => {
                if (e.n == 0 or e.n > max_fcn_dom or sp.* + e.n > stack.len) return .fail;
                top.dom_start = @intCast(dom_buf.items.len);
                top.dom_len = e.n;
                for (0..e.n) |i| {
                    try dom_buf.append(self.gpa, self.env.pool.kid(top.val, @intCast(i)));
                }
                return self.push_val_kids(top, e.n, e.n, false, stack, sp, res);
            },
            else => return .fail,
        }
    }

    fn open_set_val_cup(
        self: *SchemaInfer,
        a: ValueId,
        b: ValueId,
        top: *ValSchemaTask,
        stack: *[64]ValSchemaTask,
        sp: *usize,
        res: *const std.ArrayList(u32),
    ) InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        const ea = self.env.pool.get(a);
        const eb = self.env.pool.get(b);
        if (ea.tag == .set_enum and ea.n == 0) {
            top.val = b;
            return .pushed;
        }
        if (eb.tag == .set_enum and eb.n == 0) {
            top.val = a;
            return .pushed;
        }
        if (sp.* + 2 > stack.len) return .fail;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        stack[sp.*] = .{ .is_set = true, .val = b };
        stack[sp.* + 1] = .{ .is_set = true, .val = a };
        sp.* += 2;
        return .pushed;
    }

    fn open_set_val_schema(
        self: *SchemaInfer,
        top: *ValSchemaTask,
        stack: *[64]ValSchemaTask,
        sp: *usize,
        res: *std.ArrayList(u32),
        dom_buf: *std.ArrayList(ValueId),
    ) SymError!InferStepRes {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        const e = self.env.pool.get(top.val);
        switch (e.tag) {
            .inf_nat, .inf_int, .interval => {
                try res.append(self.gpa, try self.schemas.add_prim(self.gpa, .int));
                return .done;
            },
            .subset => {
                var dom: std.ArrayList(ValueId) = .empty;
                defer dom.deinit(self.gpa);
                if (!try collect_small_set(self.gpa, self.env, e.a, max_fcn_dom, &dom)) {
                    return .fail;
                }
                try res.append(self.gpa, try self.schemas.add_fin_set(self.gpa, dom.items));
                return .done;
            },
            .set_enum => return self.push_val_kids(top, e.n, 0, false, stack, sp, res),
            .rec_set, .cross => {
                const off: u32 = if (e.tag == .rec_set) e.n else 0;
                return self.push_val_kids(top, e.n, off, true, stack, sp, res);
            },
            .fcn_set => {
                if (sp.* + 1 > stack.len) return .fail;
                const dstart: u32 = @intCast(dom_buf.items.len);
                if (!try collect_small_set(self.gpa, self.env, e.a, max_fcn_dom, dom_buf)) {
                    dom_buf.items.len = dstart;
                    return .fail;
                }
                const dlen: u32 = @intCast(dom_buf.items.len - dstart);
                if (dlen == 0) {
                    dom_buf.items.len = dstart;
                    return .fail;
                }
                top.stage = 1;
                top.base = @intCast(res.items.len);
                top.dom_start = dstart;
                top.dom_len = dlen;
                stack[sp.*] = .{ .is_set = true, .val = e.b };
                sp.* += 1;
                return .pushed;
            },
            .cup => return self.open_set_val_cup(e.a, e.b, top, stack, sp, res),
            .cap, .diff => {
                top.val = e.a;
                return .pushed;
            },
            else => return .fail,
        }
    }

    fn close_val_schema(
        self: *SchemaInfer,
        top: ValSchemaTask,
        kids: []const u32,
        dom_buf: *const std.ArrayList(ValueId),
    ) SymError!?u32 {
        assert(top.stage == 1);
        assert(top.val != none_val);
        const e = self.env.pool.get(top.val);
        switch (e.tag) {
            .tuple, .cross => return try self.schemas.add_tuple(self.gpa, kids),
            .record, .rec_set => {
                if (kids.len != e.n or e.n > max_fcn_dom) return null;
                var flds: [max_fcn_dom]SchemaField = undefined;
                for (0..e.n) |i| {
                    flds[i] = .{
                        .name = self.env.pool.kid(top.val, @intCast(i)),
                        .schema = kids[i],
                    };
                }
                return try self.schemas.add_record(self.gpa, flds[0..e.n]);
            },
            .fcn => {
                if (kids.len != top.dom_len or kids.len == 0) return null;
                for (kids[1..]) |ks| {
                    if (!self.schemas.eql(self.env, kids[0], ks)) return null;
                }
                const dom = dom_buf.items[top.dom_start..][0..top.dom_len];
                return try self.schemas.add_fcn_canon(self.gpa, self.env, dom, kids[0]);
            },
            .fcn_set => {
                if (kids.len != 1) return null;
                const dom = dom_buf.items[top.dom_start..][0..top.dom_len];
                return try self.schemas.add_fcn_canon(self.gpa, self.env, dom, kids[0]);
            },
            .set_enum, .cup => {
                if (kids.len == 0) return null;
                var acc = kids[0];
                for (kids[1..]) |ks| {
                    acc = (try self.schemas.merge_schemas(self.gpa, self.env, acc, ks)) orelse
                        return null;
                }
                return acc;
            },
            else => return null,
        }
    }

    const ClosureOp = enum(u8) { eval, and_comb, or_comb };

    const invalid_parent: u16 = std.math.maxInt(u16);

    const ClosureFrame = struct {
        op: ClosureOp = .eval,
        stage: u8 = 0,
        contribute: bool = true,
        has_child: bool = false,
        parent_idx: u16 = invalid_parent,
        node: NodeId,
        env: u32,
        bind: u32 = invalid,
        depth: u16 = 0,
        mask: [2]u64 = .{ 0, 0 },
    };

    fn mask_set(m: *[2]u64, vi: u32) void {
        assert(vi < 128);
        m[vi >> 6] |= @as(u64, 1) << @intCast(vi & 63);
        assert(mask_has(m.*, vi));
    }

    fn mask_has(m: [2]u64, vi: u32) bool {
        assert(vi < 128);
        assert((vi >> 6) < m.len);
        return (m[vi >> 6] & (@as(u64, 1) << @intCast(vi & 63))) != 0;
    }

    fn mask_merge_child(parent: *ClosureFrame, child_m: [2]u64, contribute: bool) void {
        assert(parent.op == .and_comb or parent.op == .or_comb);
        assert(parent.stage == 1);
        if (!contribute) return;
        if (parent.op == .and_comb) {
            parent.mask[0] |= child_m[0];
            parent.mask[1] |= child_m[1];
            return;
        }
        if (!parent.has_child) {
            parent.mask = child_m;
            parent.has_child = true;
            return;
        }
        parent.mask[0] &= child_m[0];
        parent.mask[1] &= child_m[1];
    }

    fn verify_all_closure(self: *SchemaInfer) SymError!void {
        assert(self.var_schemas.len == self.env.var_count());
        assert(!self.enums.frozen);
        const nvars = self.env.var_count();
        if (nvars > 128) return error.Unsupported;
        var init_m: [2]u64 = .{ 0, 0 };
        for (self.env.init_preds.items) |p| {
            const pm = try self.eval_closure_mask(p.node, p.env, false);
            init_m[0] |= pm[0];
            init_m[1] |= pm[1];
        }
        for (0..nvars) |vi| {
            if (self.schemas.schema_is_bounded(self.var_schemas[vi]) and
                !mask_has(init_m, @intCast(vi)))
            {
                return error.Unsupported;
            }
        }
        for (self.env.actions.items) |a| {
            const am = try self.eval_closure_mask(a.node, a.env, true);
            for (0..nvars) |vi| {
                if (self.schemas.schema_is_bounded(self.var_schemas[vi]) and
                    !mask_has(am, @intCast(vi)))
                {
                    return error.Unsupported;
                }
            }
        }
        for (self.env.constraints.items) |p| _ = try self.eval_closure_mask(p.node, p.env, false);
        for (self.env.action_constraints.items) |p| {
            _ = try self.eval_closure_mask(p.node, p.env, true);
        }
    }

    fn eval_closure_mask(
        self: *SchemaInfer,
        root: NodeId,
        env0: u32,
        is_next: bool,
    ) SymError![2]u64 {
        assert(root != invalid and env0 < self.env.cells.items.len);
        assert(self.env.frozen);
        var stack: [128]ClosureFrame = undefined;
        var sp: usize = 1;
        stack[0] = .{ .node = root, .env = env0 };
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            if (steps >= 4096) return error.Unsupported;
            const top = &stack[sp - 1];
            if (top.stage == 1) {
                const m = top.mask;
                const contrib = top.contribute;
                const pidx = top.parent_idx;
                sp -= 1;
                if (pidx == invalid_parent) return m;
                mask_merge_child(&stack[pidx], m, contrib);
                continue;
            }
            const leaf = try self.step_closure_open(top, &stack, &sp, is_next);
            if (leaf) |m| {
                const contrib = top.contribute;
                const pidx = top.parent_idx;
                sp -= 1;
                if (pidx == invalid_parent) return m;
                mask_merge_child(&stack[pidx], m, contrib);
            }
        }
        unreachable;
    }

    fn push_closure_frame(
        stack: *[128]ClosureFrame,
        sp: *usize,
        fr: ClosureFrame,
    ) SymError!void {
        assert(fr.node != invalid and sp.* <= stack.len);
        assert(fr.depth <= max_call_depth);
        if (sp.* >= stack.len) return error.Unsupported;
        stack[sp.*] = fr;
        sp.* += 1;
    }

    fn step_closure_open(
        self: *SchemaInfer,
        top: *ClosureFrame,
        stack: *[128]ClosureFrame,
        sp: *usize,
        is_next: bool,
    ) SymError!?[2]u64 {
        assert(sp.* > 0 and sp.* <= stack.len);
        assert(top.node != invalid);
        switch (self.env.node(top.node)) {
            .label => |lb| {
                top.node = lb.body;
                return null;
            },
            .let_in => |li| {
                top.bind = (try self.push_infer_let_binds(li, top.env, top.bind)) orelse
                    return error.Unsupported;
                top.node = li.body;
                return null;
            },
            .ident => |id| return self.step_closure_ident(id, top),
            .apply => |ap| return self.step_closure_apply(ap, top),
            .if_expr => |ie| {
                const pidx: u16 = @intCast(sp.* - 1);
                top.op = .or_comb;
                top.stage = 1;
                top.has_child = false;
                try push_closure_frame(stack, sp, .{
                    .parent_idx = pidx,
                    .node = ie.cond,
                    .env = top.env,
                    .bind = top.bind,
                    .depth = top.depth,
                    .contribute = false,
                });
                try push_closure_frame(stack, sp, .{
                    .parent_idx = pidx,
                    .node = ie.else_br,
                    .env = top.env,
                    .bind = top.bind,
                    .depth = top.depth,
                });
                try push_closure_frame(stack, sp, .{
                    .parent_idx = pidx,
                    .node = ie.then_br,
                    .env = top.env,
                    .bind = top.bind,
                    .depth = top.depth,
                });
                return null;
            },
            .case_expr => |ce| return self.step_closure_case(ce, top, stack, sp),
            .quant => |q| return self.step_closure_quant(q, top, stack, sp),
            .op => |o| return self.step_closure_op(o, top, stack, sp, is_next),
            else => return .{ 0, 0 },
        }
    }

    fn step_closure_ident(
        self: *SchemaInfer,
        id: anytype,
        top: *ClosureFrame,
    ) SymError!?[2]u64 {
        assert(id.name != invalid);
        assert(top.env < self.env.cells.items.len);
        if (id.module_alias == invalid and top.bind != invalid) {
            if (self.lookup_bind(top.bind, id.name)) |lb| {
                if (lb.kind == .val) return .{ 0, 0 };
                if (top.depth >= max_call_depth) return error.Unsupported;
                top.depth += 1;
                if (lb.kind == .thunk) {
                    top.node = lb.a;
                    top.env = lb.b;
                    top.bind = lb.c;
                    return null;
                }
                const d = self.env.def_of(lb.a);
                if (d.is_recursive or d.body == invalid or self.env.def_params(lb.a).len != 0) {
                    return .{ 0, 0 };
                }
                top.node = d.body;
                top.env = lb.b;
                top.bind = lb.c;
                return null;
            }
        }
        const nxt = self.unwrap_zero_arg_def(id.name, id.module_alias, top.env) orelse
            return .{ 0, 0 };
        if (top.depth >= max_call_depth) return error.Unsupported;
        top.depth += 1;
        top.node = nxt.node;
        top.env = nxt.env;
        top.bind = invalid;
        return null;
    }

    fn step_closure_apply(
        self: *SchemaInfer,
        ap: anytype,
        top: *ClosureFrame,
    ) SymError!?[2]u64 {
        assert(top.env < self.env.cells.items.len);
        assert(self.env.frozen);
        if (top.depth >= max_call_depth) return error.Unsupported;
        const args = self.env.node_ids(ap.args);
        var did: DefId = invalid;
        var denv: u32 = top.env;
        var dbind: u32 = invalid;
        if (ap.module_alias == invalid and top.bind != invalid) {
            if (self.lookup_bind(top.bind, ap.op_name)) |lb| {
                if (lb.kind != .let_def) return .{ 0, 0 };
                did = lb.a;
                denv = lb.b;
                dbind = lb.c;
            }
        }
        if (did == invalid) {
            const r = self.env.resolve_ref(ap.op_name, ap.module_alias, top.env, args) catch
                return .{ 0, 0 };
            if (r.kind != .sym or r.sym.kind != .def or r.skip > 0) return .{ 0, 0 };
            did = r.sym.id;
            denv = self.env.scopes.items[r.scope].root;
            if (self.env.def_over.get(did)) |ov| {
                const not_root = self.env.scope_of(top.env) != self.env.root_scope;
                const skip_q = ov.skip_qualified and ap.module_alias != invalid;
                if (!((ov.root_only and not_root) or skip_q)) {
                    const bad_ov = ov.val != none_val or ov.table_len > 0 or ov.def == invalid;
                    if (bad_ov) return .{ 0, 0 };
                    did = ov.def;
                    denv = self.env.scopes.items[self.env.over_scope(ov)].root;
                }
            }
        }
        const d = self.env.def_of(did);
        const params = self.env.def_params(did);
        if (d.is_recursive or d.inst_id != invalid or d.body == invalid or params.len != args.len) {
            return error.Unsupported;
        }
        var bh = dbind;
        for (params, args) |prm, a| {
            if (prm.arity != 0) return error.Unsupported;
            bh = try self.push_bind(.{
                .kind = .thunk,
                .name = prm.name,
                .next = bh,
                .a = a,
                .b = top.env,
                .c = top.bind,
            });
        }
        top.depth += 1;
        top.node = d.body;
        top.env = denv;
        top.bind = bh;
        return null;
    }

    fn step_closure_case(
        self: *SchemaInfer,
        ce: anytype,
        top: *ClosureFrame,
        stack: *[128]ClosureFrame,
        sp: *usize,
    ) SymError!?[2]u64 {
        assert(top.env < self.env.cells.items.len);
        assert(sp.* <= stack.len);
        const arms = ast.AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, ce.arms);
        if (arms.len == 0) return .{ 0, 0 };
        const pidx: u16 = @intCast(sp.* - 1);
        const has_other = ce.other != invalid;
        top.op = if (has_other) .or_comb else .and_comb;
        top.stage = 1;
        top.has_child = false;
        if (has_other) {
            try push_closure_frame(stack, sp, .{
                .parent_idx = pidx,
                .node = ce.other,
                .env = top.env,
                .bind = top.bind,
                .depth = top.depth,
            });
        }
        var k: usize = arms.len;
        while (k > 0) {
            k -= 1;
            try push_closure_frame(stack, sp, .{
                .parent_idx = pidx,
                .node = arms[k].guard,
                .env = top.env,
                .bind = top.bind,
                .depth = top.depth,
                .contribute = false,
            });
            try push_closure_frame(stack, sp, .{
                .parent_idx = pidx,
                .node = arms[k].body,
                .env = top.env,
                .bind = top.bind,
                .depth = top.depth,
                .contribute = has_other,
            });
        }
        return null;
    }

    fn step_closure_quant(
        self: *SchemaInfer,
        q: anytype,
        top: *ClosureFrame,
        stack: *[128]ClosureFrame,
        sp: *usize,
    ) SymError!?[2]u64 {
        assert(top.env < self.env.cells.items.len);
        assert(sp.* <= stack.len);
        var bh = top.bind;
        for (ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds)) |b| {
            bh = try self.bind_ast_bound(b, top.env, bh);
        }
        const pidx: u16 = @intCast(sp.* - 1);
        top.op = .and_comb;
        top.stage = 1;
        top.mask = .{ 0, 0 };
        try push_closure_frame(stack, sp, .{
            .parent_idx = pidx,
            .node = q.body,
            .env = top.env,
            .bind = bh,
            .depth = top.depth,
            .contribute = !q.is_forall,
        });
        return null;
    }

    fn step_closure_op(
        self: *SchemaInfer,
        o: anytype,
        top: *ClosureFrame,
        stack: *[128]ClosureFrame,
        sp: *usize,
        is_next: bool,
    ) SymError!?[2]u64 {
        assert(top.env < self.env.cells.items.len);
        assert(sp.* <= stack.len);
        const args = self.env.node_ids(o.args);
        const pidx: u16 = @intCast(sp.* - 1);
        switch (o.kind) {
            .and_op, .conj_list => {
                if (args.len == 0) return .{ 0, 0 };
                top.op = .and_comb;
                top.stage = 1;
                top.mask = .{ 0, 0 };
                var k: usize = args.len;
                while (k > 0) {
                    k -= 1;
                    try push_closure_frame(stack, sp, .{
                        .parent_idx = pidx,
                        .node = args[k],
                        .env = top.env,
                        .bind = top.bind,
                        .depth = top.depth,
                    });
                }
                return null;
            },
            .or_op, .disj_list => {
                if (args.len == 0) return .{ 0, 0 };
                top.op = .or_comb;
                top.stage = 1;
                top.has_child = false;
                var k: usize = args.len;
                while (k > 0) {
                    k -= 1;
                    try push_closure_frame(stack, sp, .{
                        .parent_idx = pidx,
                        .node = args[k],
                        .env = top.env,
                        .bind = top.bind,
                        .depth = top.depth,
                    });
                }
                return null;
            },
            .imp, .not_op, .eqv => {
                if (args.len == 0) return .{ 0, 0 };
                top.op = .and_comb;
                top.stage = 1;
                top.mask = .{ 0, 0 };
                for (args) |a| {
                    try push_closure_frame(stack, sp, .{
                        .parent_idx = pidx,
                        .node = a,
                        .env = top.env,
                        .bind = top.bind,
                        .depth = top.depth,
                        .contribute = false,
                    });
                }
                return null;
            },
            else => return try self.check_closure_atomic(o.kind, args, top.*, is_next),
        }
    }

    fn check_closure_atomic(
        self: *SchemaInfer,
        kind: ast.OpKind,
        args: []const NodeId,
        fr: ClosureFrame,
        is_next: bool,
    ) SymError![2]u64 {
        assert(fr.env < self.env.cells.items.len);
        assert(args.len < invalid);
        var m: [2]u64 = .{ 0, 0 };
        if (kind == .eq and args.len == 2) {
            try self.check_closure_eq_side(args[0], args[1], fr, is_next, &m);
            try self.check_closure_eq_side(args[1], args[0], fr, is_next, &m);
        } else if (kind == .in_set and args.len == 2) {
            if (self.state_var_of(args[0], fr.env, fr.bind)) |sr| {
                if (sr.primed == is_next) {
                    const e_opt = try self.infer_set_elem_schema_bound(args[1], fr.env, fr.bind);
                    const esid = e_opt orelse return error.Unsupported;
                    const v_sid = self.var_schemas[sr.vi];
                    if (!self.schemas.schema_contained_in(self.env, esid, v_sid)) {
                        return error.Unsupported;
                    }
                    mask_set(&m, sr.vi);
                }
            }
        } else if (kind == .subseteq and args.len == 2) {
            if (self.state_var_of(args[0], fr.env, fr.bind)) |sr| {
                if (sr.primed == is_next and
                    self.schemas.nodes.items[self.var_schemas[sr.vi]].kind == .fin_set)
                {
                    const rsid = (try self.infer_expr_schema_bound(args[1], fr.env, fr.bind)) orelse
                        return error.Unsupported;
                    if (self.schemas.nodes.items[rsid].kind != .fin_set or
                        !self.schemas.schema_contained_in(self.env, rsid, self.var_schemas[sr.vi]))
                    {
                        return error.Unsupported;
                    }
                    mask_set(&m, sr.vi);
                }
            }
        } else if (kind == .unchanged and args.len == 1 and is_next) {
            self.mark_unchanged_mask(args[0], fr.env, fr.bind, &m);
        } else if (kind == .seq_cat) {
            return error.Unsupported;
        }
        return m;
    }

    fn check_closure_eq_side(
        self: *SchemaInfer,
        lhs: NodeId,
        rhs: NodeId,
        fr: ClosureFrame,
        is_next: bool,
        m: *[2]u64,
    ) SymError!void {
        assert(lhs != invalid and rhs != invalid);
        assert(fr.env < self.env.cells.items.len);
        const sr = self.state_var_of(lhs, fr.env, fr.bind) orelse return;
        if (sr.primed != is_next) return;
        const rsid = (try self.infer_expr_schema_bound(rhs, fr.env, fr.bind)) orelse
            return error.Unsupported;
        if (!self.schemas.schema_contained_in(self.env, rsid, self.var_schemas[sr.vi])) {
            return error.Unsupported;
        }
        mask_set(m, sr.vi);
    }

    fn mark_unchanged_mask(
        self: *SchemaInfer,
        root: NodeId,
        env0: u32,
        bind0: u32,
        m: *[2]u64,
    ) void {
        assert(root != invalid and env0 < self.env.cells.items.len);
        assert(self.env.frozen);
        var stack: [64]struct { n: NodeId, e: u32, b: u32, d: u16 } = undefined;
        var sp: usize = 1;
        stack[0] = .{ .n = root, .e = env0, .b = bind0, .d = 0 };
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            if (steps >= 256) break;
            sp -= 1;
            const it = stack[sp];
            if (self.state_var_of(it.n, it.e, it.b)) |sr| {
                if (!sr.primed) mask_set(m, sr.vi);
                continue;
            }
            switch (self.env.node(it.n)) {
                .op => |o| if (o.kind == .tuple) {
                    for (self.env.node_ids(o.args)) |a| {
                        if (sp < stack.len) {
                            stack[sp] = .{ .n = a, .e = it.e, .b = it.b, .d = it.d };
                            sp += 1;
                        }
                    }
                },
                .ident => |id| {
                    if (id.module_alias == invalid and it.b != invalid) {
                        if (self.lookup_bind(it.b, id.name)) |lb| {
                            if (lb.kind == .thunk and it.d < max_call_depth and sp < stack.len) {
                                stack[sp] = .{ .n = lb.a, .e = lb.b, .b = lb.c, .d = it.d + 1 };
                                sp += 1;
                                continue;
                            }
                        }
                    }
                    if (self.unwrap_zero_arg_def(id.name, id.module_alias, it.e)) |nxt| {
                        if (it.d < max_call_depth and sp < stack.len) {
                            stack[sp] = .{
                                .n = nxt.node,
                                .e = nxt.env,
                                .b = invalid,
                                .d = it.d + 1,
                            };
                            sp += 1;
                        }
                    }
                },
                else => {},
            }
        }
    }
};

/// Iterative safe upper-bound check for lazy sets whose `known_size` is -1 (never enumerates!).
fn is_bounded_small_set(pool: *const value.ValuePool, root: ValueId, limit: u32) bool {
    assert(root != none_val and limit <= 256);
    assert(pool.is_set(root));
    var stack: [32]ValueId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        if (steps >= 64) return false;
        sp -= 1;
        const cur = stack[sp];
        if (!pool.is_set(cur)) return false;
        const sz = pool.known_size(cur);
        if (sz >= 0) {
            if (sz > limit) return false;
            continue;
        }
        const e = pool.get(cur);
        switch (e.tag) {
            .set_enum => if (e.n > limit) return false,
            .cup, .cap => {
                if (sp + 2 > stack.len) return false;
                stack[sp] = e.a;
                stack[sp + 1] = e.b;
                sp += 2;
            },
            .diff => {
                if (sp + 1 > stack.len) return false;
                stack[sp] = e.a;
                sp += 1;
            },
            .union_set => {
                if (e.n > limit or sp + e.n > stack.len) return false;
                for (0..e.n) |i| {
                    stack[sp] = pool.kid(cur, @intCast(i));
                    sp += 1;
                }
            },
            else => return false,
        }
    }
    return true;
}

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
    if (sz > limit) return false;
    if (sz < 0 and !is_bounded_small_set(&env.pool, sv, limit)) return false;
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

const SymSetElem = struct {
    key: ValueId,
    lit: smt.Lit,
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
    fin_set_v: Range,
    set_powerset: SymValId,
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
    subseteq_step,
    powerset_step,
    big_union_step,
    set_filter_step,
    set_map_step,
    choose_step,
    const_op_table_step,
    fcn_single_step,
    fcn_combine_step,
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
    d: u32 = 0,
    lit: smt.Lit = smt.lit_true,
    def_lit: smt.Lit = smt.lit_true,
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
    set_elems: std.ArrayList(SymSetElem) = .empty,
    sym_consts: std.AutoHashMapUnmanaged(StrId, SymValId) = .empty,
    except_keys: std.ArrayList(SymValId) = .empty,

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
    quant_bits: std.ArrayList(smt.Lit) = .empty,
    div_mod_cache: std.ArrayList(DivModEntry) = .empty,

    // Definedness literal aligned 1:1 with `vals`
    val_defs: std.ArrayList(smt.Lit) = .empty,
    last_def: smt.Lit = smt.lit_true,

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
        assert(enums.frozen);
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
        self.sym_consts.deinit(self.gpa);
        inline for (.{
            &self.vals,        &self.lin_terms,  &self.val_ids,     &self.fields,
            &self.fcn_entries, &self.set_elems,  &self.except_keys, &self.binds,
            &self.frames,      &self.vstack,     &self.active_defs, &self.lit_scratch,
            &self.skolems,     &self.quant_vals, &self.quant_bits,  &self.div_mod_cache,
            &self.val_defs,
        }) |list| list.deinit(self.gpa);
    }

    // ---------------------------------------------------------------- SymVal constructors

    fn add_val(self: *Lowerer, v: SymVal) SymError!SymValId {
        assert(self.vals.items.len < invalid);
        assert(self.val_defs.items.len == self.vals.items.len);
        const id: SymValId = @intCast(self.vals.items.len);
        try self.vals.append(self.gpa, v);
        try self.val_defs.append(self.gpa, smt.lit_true);
        assert(self.vals.items.len == @as(usize, id) + 1);
        return id;
    }

    fn set_val_def(self: *Lowerer, id: SymValId, def_lit: smt.Lit) void {
        assert(id < self.vals.items.len);
        assert(self.val_defs.items.len == self.vals.items.len);
        self.val_defs.items[id] = def_lit;
    }

    fn get_val_def(self: *const Lowerer, id: SymValId) smt.Lit {
        assert(id < self.vals.items.len);
        assert(self.val_defs.items.len == self.vals.items.len);
        return self.val_defs.items[id];
    }

    fn mk_bool_val_def(self: *Lowerer, lit: smt.Lit, def_lit: smt.Lit) SymError!SymValId {
        assert(lit < (1 << 31));
        assert(def_lit < (1 << 31));
        const sv = try self.mk_bool_val(lit);
        self.set_val_def(sv, def_lit);
        return sv;
    }

    fn with_extra_def(self: *Lowerer, sv: SymValId, extra_def: smt.Lit) SymError!SymValId {
        assert(sv < self.vals.items.len);
        assert(extra_def < (1 << 31));
        if (extra_def == smt.lit_true) return sv;
        const orig = self.get_val_def(sv);
        const combined = if (orig == smt.lit_true)
            extra_def
        else
            try self.solver.mk_and(&.{ orig, extra_def });
        const copy = try self.add_val(self.vals.items[sv]);
        self.set_val_def(copy, combined);
        return copy;
    }

    fn combine_defs(self: *Lowerer, ids: []const SymValId) SymError!smt.Lit {
        assert(ids.len < invalid);
        assert(self.val_defs.items.len == self.vals.items.len);
        var acc: smt.Lit = smt.lit_true;
        for (ids) |id| {
            const d = self.get_val_def(id);
            if (d == smt.lit_false) return smt.lit_false;
            if (d != smt.lit_true) {
                acc = if (acc == smt.lit_true) d else try self.solver.mk_and(&.{ acc, d });
            }
        }
        return acc;
    }

    fn seq_definedness(
        self: *Lowerer,
        items: []const SymValId,
        is_and: bool,
    ) SymError!smt.Lit {
        assert(items.len < invalid);
        assert(self.val_defs.items.len == self.vals.items.len);
        var pref: smt.Lit = smt.lit_true;
        var acc: smt.Lit = smt.lit_true;
        for (items) |vid| {
            const d = self.get_val_def(vid);
            if (d != smt.lit_true) {
                const gd = try self.solver.mk_imp(pref, d);
                acc = if (acc == smt.lit_true) gd else try self.solver.mk_and(&.{ acc, gd });
            }
            const b = self.vals.items[vid].bool_v;
            const step_p = if (is_and) b else smt.neg(b);
            pref = try self.solver.mk_and(&.{ pref, step_p });
        }
        return acc;
    }

    fn push_const_quant_domain(self: *Lowerer, dom_id: SymValId) SymError!?u32 {
        assert(dom_id < self.vals.items.len);
        assert(self.quant_vals.items.len == self.quant_bits.items.len);
        const qstart: u32 = @intCast(self.quant_vals.items.len);
        if (!try self.extract_const_domain(dom_id, &self.quant_vals)) {
            self.quant_vals.items.len = qstart;
            return null;
        }
        const qlen: u32 = @intCast(self.quant_vals.items.len - qstart);
        try self.quant_bits.appendNTimes(self.gpa, smt.lit_true, qlen);
        assert(self.quant_vals.items.len == self.quant_bits.items.len);
        return qstart;
    }

    fn pop_quant_domain(self: *Lowerer, qstart: u32) void {
        assert(qstart <= self.quant_vals.items.len);
        assert(self.quant_vals.items.len == self.quant_bits.items.len);
        self.quant_vals.items.len = qstart;
        self.quant_bits.items.len = qstart;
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
            .fin_set => {
                const start: u32 = @intCast(self.set_elems.items.len);
                try self.set_elems.ensureUnusedCapacity(self.gpa, sn.len);
                for (0..sn.len) |i| {
                    const bit = try self.solver.new_bool();
                    self.set_elems.appendAssumeCapacity(.{
                        .key = self.schemas.keys.items[sn.start + i],
                        .lit = bit,
                    });
                }
                const sv = try self.add_val(.{ .fin_set_v = .{ .start = start, .len = sn.len } });
                try res.append(self.gpa, sv);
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

    const ConstItem = struct { val: ValueId, stage: u8, base: u32 };

    /// Iterative conversion from a constant `ValueId` to a `SymValId` (supports arbitrary nesting).
    fn sym_from_const_value(self: *Lowerer, root: ValueId) SymError!SymValId {
        assert(root != none_val);
        var stack: [128]ConstItem = undefined;
        var sp: usize = 1;
        stack[0] = .{ .val = root, .stage = 0, .base = 0 };
        var res: std.ArrayList(SymValId) = .empty;
        defer res.deinit(self.gpa);
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            assert(steps < 4096);
            const top = &stack[sp - 1];
            if (top.stage == 0) {
                if (try self.open_const_val(top, &stack, &sp, &res)) sp -= 1;
                continue;
            }
            const built = try self.close_const_val(top.val, res.items[top.base..]);
            res.items.len = top.base;
            try res.append(self.gpa, built);
            sp -= 1;
        }
        assert(res.items.len == 1);
        return res.items[0];
    }

    fn open_const_val(
        self: *Lowerer,
        top: *ConstItem,
        stack: *[128]ConstItem,
        sp: *usize,
        res: *std.ArrayList(SymValId),
    ) SymError!bool {
        assert(sp.* > 0 and sp.* <= stack.len);
        assert(top.val != none_val);
        const v = top.val;
        const e = self.env.pool.get(v);
        switch (e.tag) {
            .bool_v => {
                const l = if (e.i != 0) smt.lit_true else smt.lit_false;
                try res.append(self.gpa, try self.mk_bool_val(l));
                return true;
            },
            .int_v => {
                try res.append(self.gpa, try self.mk_int_const(e.i));
                return true;
            },
            .str_v, .model_v => {
                const code = try self.enums.intern_val(self.gpa, self.env, v);
                try res.append(self.gpa, try self.add_val(.{ .enum_v = .{ .constant = code } }));
                return true;
            },
            .tuple, .record, .fcn => {
                if (e.n > max_fcn_dom or sp.* + e.n > stack.len) return error.Unsupported;
                if (e.n == 0 and e.tag != .tuple) return error.Unsupported;
                top.stage = 1;
                top.base = @intCast(res.items.len);
                const off: u32 = if (e.tag == .tuple) 0 else e.n;
                var k: usize = e.n;
                while (k > 0) {
                    k -= 1;
                    const kv = self.env.pool.kid(v, off + @as(u32, @intCast(k)));
                    stack[sp.*] = .{ .val = kv, .stage = 0, .base = 0 };
                    sp.* += 1;
                }
                return false;
            },
            else => {
                if (!self.env.pool.is_set(v)) return error.Unsupported;
                const perm = self.env.pool.promote_keep_lazy(v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return error.EvalFailed,
                };
                try res.append(self.gpa, try self.add_val(.{ .set_const = perm }));
                return true;
            },
        }
    }

    fn close_const_val(
        self: *Lowerer,
        v: ValueId,
        kids: []const SymValId,
    ) SymError!SymValId {
        assert(v != none_val);
        const e = self.env.pool.get(v);
        assert(kids.len == e.n);
        return switch (e.tag) {
            .tuple => blk: {
                const start: u32 = @intCast(self.val_ids.items.len);
                try self.val_ids.appendSlice(self.gpa, kids);
                break :blk try self.add_val(.{ .tuple_v = .{ .start = start, .len = e.n } });
            },
            .record => blk: {
                const start: u32 = @intCast(self.fields.items.len);
                for (0..e.n) |i| {
                    try self.fields.append(self.gpa, .{
                        .name = self.env.pool.kid(v, @intCast(i)),
                        .val = kids[i],
                    });
                }
                break :blk try self.add_val(.{ .record_v = .{ .start = start, .len = e.n } });
            },
            .fcn => blk: {
                const start: u32 = @intCast(self.fcn_entries.items.len);
                for (0..e.n) |i| {
                    try self.fcn_entries.append(self.gpa, .{
                        .key = self.env.pool.kid(v, @intCast(i)),
                        .val = kids[i],
                    });
                }
                break :blk try self.add_val(.{ .fcn_v = .{ .start = start, .len = e.n } });
            },
            else => unreachable,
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
        assert(a.start + a.len <= self.lin_terms.items.len);
        assert(self.val_defs.items.len == self.vals.items.len);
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
        assert(self.val_defs.items.len == self.vals.items.len);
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
        assert(a0 < self.vals.items.len);
        assert(b0 < self.vals.items.len);
        return self.eval_rel(.eq, a0, b0);
    }

    fn encode_subseteq(self: *Lowerer, a0: SymValId, b0: SymValId) SymError!smt.Lit {
        assert(a0 < self.vals.items.len);
        assert(b0 < self.vals.items.len);
        return self.eval_rel(.subseteq, a0, b0);
    }

    /// Iterative set membership `x \in S` (supports arbitrary nesting, never enumerates huge sets).
    fn encode_in_set(self: *Lowerer, x0: SymValId, set0: SymValId) SymError!smt.Lit {
        assert(x0 < self.vals.items.len);
        assert(set0 < self.vals.items.len);
        return self.eval_rel(.in_set, x0, set0);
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
        if (is_set_sym(self.vals.items[t0]) and is_set_sym(self.vals.items[e0])) {
            return self.encode_ite_fin_set(cond, t0, e0);
        }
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
                if (try self.step_ite_leaf(cond, top.t, top.e, &res)) {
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
        top_t: SymValId,
        top_e: SymValId,
        res: *std.ArrayList(SymValId),
    ) SymError!bool {
        const vt = self.vals.items[top_t];
        const ve = self.vals.items[top_e];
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
            .fin_set_v => {
                const sv = try self.encode_ite_fin_set(cond, top_t, top_e);
                try res.append(self.gpa, sv);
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

    const FreshItem = struct { tmpl: SymValId, stage: u8, base: u32 };

    /// Fresh unconstrained symbolic value matching the shape of `tmpl` (arbitrary nesting).
    fn alloc_fresh_like(self: *Lowerer, root: SymValId) SymError!SymValId {
        assert(root < self.vals.items.len);
        var stack: [128]FreshItem = undefined;
        var sp: usize = 1;
        stack[0] = .{ .tmpl = root, .stage = 0, .base = 0 };
        var res: std.ArrayList(SymValId) = .empty;
        defer res.deinit(self.gpa);
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            assert(steps < 4096);
            const top = &stack[sp - 1];
            const sv = self.vals.items[top.tmpl];
            if (top.stage == 0) {
                if (try self.open_fresh_like(sv, top, &stack, &sp, &res)) sp -= 1;
                continue;
            }
            const built = try self.finish_ite_composite(sv, res.items[top.base..]);
            res.items.len = top.base;
            try res.append(self.gpa, built);
            sp -= 1;
        }
        assert(res.items.len == 1);
        return res.items[0];
    }

    fn open_fresh_like(
        self: *Lowerer,
        sv: SymVal,
        top: *FreshItem,
        stack: *[128]FreshItem,
        sp: *usize,
        res: *std.ArrayList(SymValId),
    ) SymError!bool {
        assert(sp.* > 0 and sp.* <= stack.len);
        switch (sv) {
            .bool_v => {
                try res.append(self.gpa, try self.mk_bool_val(try self.solver.new_bool()));
                return true;
            },
            .int_v => {
                try res.append(self.gpa, try self.mk_int_var(try self.solver.new_int()));
                return true;
            },
            .enum_v => {
                try res.append(self.gpa, try self.mk_enum_sym());
                return true;
            },
            .fin_set_v => |r| {
                const start: u32 = @intCast(self.set_elems.items.len);
                try self.set_elems.ensureUnusedCapacity(self.gpa, r.len);
                for (0..r.len) |i| {
                    const key = self.set_elems.items[r.start + i].key;
                    self.set_elems.appendAssumeCapacity(.{
                        .key = key,
                        .lit = try self.solver.new_bool(),
                    });
                }
                try res.append(
                    self.gpa,
                    try self.add_val(.{ .fin_set_v = .{ .start = start, .len = r.len } }),
                );
                return true;
            },
            .tuple_v, .record_v, .fcn_v => {
                try self.push_fresh_children(sv, top, stack, sp, res);
                return false;
            },
            else => return error.Unsupported,
        }
    }

    fn push_fresh_children(
        self: *Lowerer,
        sv: SymVal,
        top: *FreshItem,
        stack: *[128]FreshItem,
        sp: *usize,
        res: *const std.ArrayList(SymValId),
    ) SymError!void {
        assert(sp.* > 0 and sp.* <= stack.len);
        top.stage = 1;
        top.base = @intCast(res.items.len);
        switch (sv) {
            .tuple_v => |t| {
                if (t.len > max_fcn_dom or sp.* + t.len > stack.len) return error.Unsupported;
                var k: usize = t.len;
                while (k > 0) {
                    k -= 1;
                    stack[sp.*] = .{
                        .tmpl = self.val_ids.items[t.start + k],
                        .stage = 0,
                        .base = 0,
                    };
                    sp.* += 1;
                }
            },
            .record_v => |r| {
                if (r.len > max_fcn_dom or sp.* + r.len > stack.len) return error.Unsupported;
                var k: usize = r.len;
                while (k > 0) {
                    k -= 1;
                    stack[sp.*] = .{
                        .tmpl = self.fields.items[r.start + k].val,
                        .stage = 0,
                        .base = 0,
                    };
                    sp.* += 1;
                }
            },
            .fcn_v => |f| {
                if (f.len > max_fcn_dom or sp.* + f.len > stack.len) return error.Unsupported;
                var k: usize = f.len;
                while (k > 0) {
                    k -= 1;
                    stack[sp.*] = .{
                        .tmpl = self.fcn_entries.items[f.start + k].val,
                        .stage = 0,
                        .base = 0,
                    };
                    sp.* += 1;
                }
            },
            else => unreachable,
        }
    }

    // ---------------------------------------------------------------- Finite-domain set encoding

    fn is_set_sym(v: SymVal) bool {
        comptime assert(@typeInfo(SymVal).@"union".field_names.len >= 13);
        assert(@sizeOf(SymVal) > 0);
        return switch (v) {
            .set_const,
            .set_interval,
            .set_enum,
            .set_bin,
            .set_rec,
            .set_fcn,
            .set_cross,
            .fin_set_v,
            .set_powerset,
            => true,
            else => false,
        };
    }

    /// Collects candidate universe elements for any finite set expression (iterative).
    fn collect_fin_universe(
        self: *Lowerer,
        root: SymValId,
        out: *std.ArrayList(ValueId),
    ) SymError!bool {
        assert(root < self.vals.items.len);
        assert(self.env.frozen);
        var stack: [64]SymValId = undefined;
        var sp: usize = 1;
        stack[0] = root;
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            assert(steps < 512);
            sp -= 1;
            const id = stack[sp];
            switch (self.vals.items[id]) {
                .fin_set_v => |r| {
                    for (0..r.len) |i| {
                        try out.append(self.gpa, self.set_elems.items[r.start + i].key);
                    }
                },
                .set_const, .set_interval => {
                    if (!try self.extract_const_domain(id, out)) return false;
                },
                .set_enum => |r| {
                    if (!try self.collect_enum_set_universe(r, out)) return false;
                },
                .set_bin => |sb| {
                    if (sp + 2 > stack.len) return false;
                    stack[sp] = sb.a;
                    stack[sp + 1] = sb.b;
                    sp += 2;
                },
                else => return false,
            }
            if (out.items.len > max_fcn_dom * 4) return false;
        }
        return true;
    }

    fn collect_enum_set_universe(
        self: *Lowerer,
        r: Range,
        out: *std.ArrayList(ValueId),
    ) SymError!bool {
        assert(@as(usize, r.start) + r.len <= self.val_ids.items.len);
        assert(self.env.frozen);
        for (0..r.len) |i| {
            const eid = self.val_ids.items[r.start + i];
            if (self.try_const_value_of(eid)) |cv| {
                try out.append(self.gpa, cv);
                continue;
            }
            switch (self.vals.items[eid]) {
                .enum_v => {
                    if (self.enums.vals.items.len > max_fcn_dom) return false;
                    try out.appendSlice(self.gpa, self.enums.vals.items);
                },
                .bool_v => {
                    try out.append(self.gpa, self.env.pool.mk_bool(false));
                    try out.append(self.gpa, self.env.pool.mk_bool(true));
                },
                else => return false,
            }
        }
        return true;
    }

    fn canonicalize_universe(
        self: *Lowerer,
        raw: []const ValueId,
        out: *std.ArrayList(ValueId),
    ) SymError!bool {
        assert(raw.len <= max_fcn_dom * 8);
        assert(self.env.frozen);
        if (raw.len == 0) return true;
        const sv = self.env.pool.mk_set(raw) catch return error.EvalFailed;
        return collect_small_set(self.gpa, self.env, sv, max_fcn_dom, out);
    }

    fn find_in_sorted_keys(self: *Lowerer, keys: []const ValueId, target: ValueId) ?usize {
        assert(target != none_val);
        assert(keys.len <= max_fcn_dom * 4);
        for (keys, 0..) |k, i| {
            if (k == target) return i;
            if (self.env.pool.value_eq(k, target) catch false) return i;
        }
        return null;
    }

    const MatFrame = struct { id: SymValId, stage: u8, kind: SetBinKind = .cup };

    /// Materializes a finite set expression over sorted `univ`: fills `bits_out[0..univ.len]`
    /// and returns a literal that holds iff the set contains NO element outside `univ`.
    fn materialize_over_universe(
        self: *Lowerer,
        root: SymValId,
        univ: []const ValueId,
        bits_out: []smt.Lit,
    ) SymError!smt.Lit {
        assert(root < self.vals.items.len);
        assert(univ.len == bits_out.len and univ.len <= max_fcn_dom);
        var stack: [64]MatFrame = undefined;
        var sp: usize = 1;
        stack[0] = .{ .id = root, .stage = 0 };
        var bit_stack: std.ArrayList(smt.Lit) = .empty;
        defer bit_stack.deinit(self.gpa);
        var out_stack: std.ArrayList(smt.Lit) = .empty;
        defer out_stack.deinit(self.gpa);
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            assert(steps < 512);
            const top = &stack[sp - 1];
            if (top.stage == 0) {
                switch (self.vals.items[top.id]) {
                    .set_bin => |sb| {
                        if (sp + 2 > stack.len) return error.Unsupported;
                        top.stage = 1;
                        top.kind = sb.kind;
                        stack[sp] = .{ .id = sb.b, .stage = 0 };
                        stack[sp + 1] = .{ .id = sb.a, .stage = 0 };
                        sp += 2;
                    },
                    else => {
                        const base = bit_stack.items.len;
                        try bit_stack.resize(self.gpa, base + univ.len);
                        const out_lit = try self.materialize_leaf(
                            top.id,
                            univ,
                            bit_stack.items[base..][0..univ.len],
                        );
                        try out_stack.append(self.gpa, out_lit);
                        sp -= 1;
                    },
                }
                continue;
            }
            try self.combine_materialized_bin(top.kind, univ.len, &bit_stack, &out_stack);
            sp -= 1;
        }
        assert(out_stack.items.len == 1 and bit_stack.items.len == univ.len);
        @memcpy(bits_out, bit_stack.items);
        return out_stack.items[0];
    }

    fn combine_materialized_bin(
        self: *Lowerer,
        kind: SetBinKind,
        n: usize,
        bit_stack: *std.ArrayList(smt.Lit),
        out_stack: *std.ArrayList(smt.Lit),
    ) SymError!void {
        assert(out_stack.items.len >= 2 and bit_stack.items.len >= 2 * n);
        assert(n <= max_fcn_dom);
        const ob = out_stack.pop().?;
        const oa = out_stack.pop().?;
        const b_start = bit_stack.items.len - n;
        const a_start = b_start - n;
        for (0..n) |i| {
            const ba = bit_stack.items[a_start + i];
            const bb = bit_stack.items[b_start + i];
            bit_stack.items[a_start + i] = switch (kind) {
                .cup => try self.solver.mk_or(&.{ ba, bb }),
                .cap => try self.solver.mk_and(&.{ ba, bb }),
                .diff => try self.solver.mk_and(&.{ ba, smt.neg(bb) }),
            };
        }
        bit_stack.items.len = b_start;
        const combined_out = switch (kind) {
            .cup => try self.solver.mk_and(&.{ oa, ob }),
            .cap => try self.solver.mk_or(&.{ oa, ob }),
            .diff => oa,
        };
        try out_stack.append(self.gpa, combined_out);
    }

    fn materialize_leaf(
        self: *Lowerer,
        id: SymValId,
        univ: []const ValueId,
        bits_out: []smt.Lit,
    ) SymError!smt.Lit {
        assert(id < self.vals.items.len);
        assert(univ.len == bits_out.len);
        @memset(bits_out, smt.lit_false);
        switch (self.vals.items[id]) {
            .fin_set_v => |r| {
                var extra: std.ArrayList(smt.Lit) = .empty;
                defer extra.deinit(self.gpa);
                for (0..r.len) |i| {
                    const el = self.set_elems.items[r.start + i];
                    if (self.find_in_sorted_keys(univ, el.key)) |idx| {
                        bits_out[idx] = el.lit;
                    } else {
                        try extra.append(self.gpa, smt.neg(el.lit));
                    }
                }
                return self.solver.mk_and(extra.items);
            },
            .set_const, .set_interval => {
                var elems: std.ArrayList(ValueId) = .empty;
                defer elems.deinit(self.gpa);
                if (!try self.extract_const_domain(id, &elems)) return error.Unsupported;
                for (elems.items) |kv| {
                    if (self.find_in_sorted_keys(univ, kv)) |idx| {
                        bits_out[idx] = smt.lit_true;
                    } else return smt.lit_false;
                }
                return smt.lit_true;
            },
            .set_enum => |r| return self.materialize_enum_set(r, univ, bits_out),
            else => return error.Unsupported,
        }
    }

    fn encode_scalar_const_eq(
        self: *Lowerer,
        elem: SymValId,
        uk: ValueId,
        usym: SymValId,
    ) SymError!smt.Lit {
        assert(elem < self.vals.items.len);
        assert(usym < self.vals.items.len and uk != none_val);
        if (self.try_const_value_of(elem)) |cv| {
            const same = self.env.pool.value_eq(cv, uk) catch return error.EvalFailed;
            return if (same) smt.lit_true else smt.lit_false;
        }
        const ve = self.vals.items[elem];
        const vu = self.vals.items[usym];
        if (std.meta.activeTag(ve) != std.meta.activeTag(vu)) return smt.lit_false;
        return switch (ve) {
            .enum_v => |ea| self.encode_enum_eq(ea, vu.enum_v),
            .bool_v => |la| self.solver.mk_iff(la, vu.bool_v),
            else => error.Unsupported,
        };
    }

    fn materialize_enum_set(
        self: *Lowerer,
        r: Range,
        univ: []const ValueId,
        bits_out: []smt.Lit,
    ) SymError!smt.Lit {
        assert(@as(usize, r.start) + r.len <= self.val_ids.items.len);
        assert(univ.len == bits_out.len);
        var in_univ_all: std.ArrayList(smt.Lit) = .empty;
        defer in_univ_all.deinit(self.gpa);
        for (0..r.len) |ei| {
            const elem = self.val_ids.items[r.start + ei];
            var matched_any: std.ArrayList(smt.Lit) = .empty;
            defer matched_any.deinit(self.gpa);
            for (univ, 0..) |uk, ui| {
                const usym = try self.sym_from_const_value(uk);
                const eq_u = try self.encode_scalar_const_eq(elem, uk, usym);
                bits_out[ui] = try self.solver.mk_or(&.{ bits_out[ui], eq_u });
                try matched_any.append(self.gpa, eq_u);
            }
            try in_univ_all.append(self.gpa, try self.solver.mk_or(matched_any.items));
        }
        return self.solver.mk_and(in_univ_all.items);
    }

    fn try_encode_concrete_set_eq(
        self: *Lowerer,
        a: SymValId,
        b: SymValId,
    ) SymError!?smt.Lit {
        assert(a < self.vals.items.len and b < self.vals.items.len);
        assert(is_set_sym(self.vals.items[a]) and is_set_sym(self.vals.items[b]));
        var raw: std.ArrayList(ValueId) = .empty;
        defer raw.deinit(self.gpa);
        if (!try self.collect_fin_universe(a, &raw)) return null;
        if (!try self.collect_fin_universe(b, &raw)) return null;
        var univ: std.ArrayList(ValueId) = .empty;
        defer univ.deinit(self.gpa);
        if (!try self.canonicalize_universe(raw.items, &univ)) return null;
        var ba: [max_fcn_dom]smt.Lit = undefined;
        var bb: [max_fcn_dom]smt.Lit = undefined;
        const oa = try self.materialize_over_universe(a, univ.items, ba[0..univ.items.len]);
        const ob = try self.materialize_over_universe(b, univ.items, bb[0..univ.items.len]);
        if (oa != smt.lit_true or ob != smt.lit_true) return null;
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (0..univ.items.len) |i| {
            try conj.append(self.gpa, try self.solver.mk_iff(ba[i], bb[i]));
        }
        return try self.solver.mk_and(conj.items);
    }

    fn encode_ite_fin_set(
        self: *Lowerer,
        cond: smt.Lit,
        t: SymValId,
        e: SymValId,
    ) SymError!SymValId {
        assert(t < self.vals.items.len and e < self.vals.items.len);
        assert(is_set_sym(self.vals.items[t]) and is_set_sym(self.vals.items[e]));
        var raw: std.ArrayList(ValueId) = .empty;
        defer raw.deinit(self.gpa);
        if (!try self.collect_fin_universe(t, &raw)) return error.Unsupported;
        if (!try self.collect_fin_universe(e, &raw)) return error.Unsupported;
        var univ: std.ArrayList(ValueId) = .empty;
        defer univ.deinit(self.gpa);
        if (!try self.canonicalize_universe(raw.items, &univ)) return error.Unsupported;
        var bt: [max_fcn_dom]smt.Lit = undefined;
        var be: [max_fcn_dom]smt.Lit = undefined;
        const ot = try self.materialize_over_universe(t, univ.items, bt[0..univ.items.len]);
        const oe = try self.materialize_over_universe(e, univ.items, be[0..univ.items.len]);
        if (ot != smt.lit_true or oe != smt.lit_true) return error.Unsupported;
        const start: u32 = @intCast(self.set_elems.items.len);
        try self.set_elems.ensureUnusedCapacity(self.gpa, univ.items.len);
        for (univ.items, 0..) |uk, i| {
            const bit = try self.solver.mk_ite_bool(cond, bt[i], be[i]);
            self.set_elems.appendAssumeCapacity(.{ .key = uk, .lit = bit });
        }
        return self.add_val(.{
            .fin_set_v = .{ .start = start, .len = @intCast(univ.items.len) },
        });
    }

    const CandCkpt = struct { sp: usize, out_len: usize, alt: SymValId };

    fn collect_cand_sym_elems(
        self: *Lowerer,
        root: SymValId,
        out: *std.ArrayList(SymValId),
    ) SymError!bool {
        assert(root < self.vals.items.len);
        assert(self.env.frozen);
        var stack: [64]SymValId = undefined;
        var sp: usize = 1;
        stack[0] = root;
        var ckpts: [8]CandCkpt = undefined;
        var csp: usize = 0;
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            if (steps >= 512) return false;
            sp -= 1;
            const ok = try self.step_cand_item(stack[sp], &stack, &sp, &ckpts, &csp, out);
            if (!ok) {
                if (csp == 0) return false;
                csp -= 1;
                sp = ckpts[csp].sp;
                out.items.len = ckpts[csp].out_len;
                stack[sp] = ckpts[csp].alt;
                sp += 1;
            }
            if (out.items.len > max_fcn_dom) return false;
        }
        return true;
    }

    fn step_cand_item(
        self: *Lowerer,
        id: SymValId,
        stack: *[64]SymValId,
        sp: *usize,
        ckpts: *[8]CandCkpt,
        csp: *usize,
        out: *std.ArrayList(SymValId),
    ) SymError!bool {
        assert(id < self.vals.items.len);
        assert(sp.* <= stack.len);
        switch (self.vals.items[id]) {
            .fin_set_v => |r| {
                for (0..r.len) |i| {
                    const el = self.set_elems.items[r.start + i];
                    if (el.lit != smt.lit_false) {
                        try out.append(self.gpa, try self.sym_from_const_value(el.key));
                    }
                }
                return true;
            },
            .set_enum => |r| {
                for (0..r.len) |i| try out.append(self.gpa, self.val_ids.items[r.start + i]);
                return true;
            },
            .set_const, .set_interval => return self.step_cand_const(id, out),
            .set_bin => |sb| return self.step_cand_bin(sb, out.items.len, stack, sp, ckpts, csp),
            else => return false,
        }
    }

    fn step_cand_const(
        self: *Lowerer,
        id: SymValId,
        out: *std.ArrayList(SymValId),
    ) SymError!bool {
        assert(id < self.vals.items.len);
        assert(self.env.frozen);
        var elems: std.ArrayList(ValueId) = .empty;
        defer elems.deinit(self.gpa);
        if (!try self.extract_const_domain(id, &elems)) return false;
        for (elems.items) |kv| {
            try out.append(self.gpa, try self.sym_from_const_value(kv));
        }
        return true;
    }

    fn step_cand_bin(
        _: *Lowerer,
        sb: anytype,
        out_len: usize,
        stack: *[64]SymValId,
        sp: *usize,
        ckpts: *[8]CandCkpt,
        csp: *usize,
    ) bool {
        assert(sp.* <= stack.len);
        assert(csp.* <= ckpts.len);
        switch (sb.kind) {
            .cup => {
                if (sp.* + 2 > stack.len) return false;
                stack[sp.*] = sb.b;
                stack[sp.* + 1] = sb.a;
                sp.* += 2;
                return true;
            },
            .diff => {
                if (sp.* + 1 > stack.len) return false;
                stack[sp.*] = sb.a;
                sp.* += 1;
                return true;
            },
            .cap => {
                if (sp.* + 1 > stack.len or csp.* >= ckpts.len) return false;
                ckpts[csp.*] = .{ .sp = sp.*, .out_len = out_len, .alt = sb.b };
                csp.* += 1;
                stack[sp.*] = sb.a;
                sp.* += 1;
                return true;
            },
        }
    }

    const RelKind = enum(u8) { eq, subseteq, in_set, imp_in };
    const RelComb = enum(u8) { none, and_all, or_all, diff_pair, imp_pair };

    const RelTask = struct {
        kind: RelKind,
        a: SymValId,
        b: SymValId,
        alt_set: SymValId = invalid,
        stage: u8 = 0,
        comb: RelComb = .none,
        base: u32 = 0,
        guard: smt.Lit = smt.lit_true,
        guard_is_imp: bool = false,
    };

    const RelStepRes = enum(u8) { pushed, resolved };

    fn eval_rel(
        self: *Lowerer,
        kind0: RelKind,
        a0: SymValId,
        b0: SymValId,
    ) SymError!smt.Lit {
        assert(a0 < self.vals.items.len and b0 < self.vals.items.len);
        assert(kind0 != .imp_in);
        var stack: [256]RelTask = undefined;
        var sp: usize = 1;
        stack[0] = .{ .kind = kind0, .a = a0, .b = b0 };
        var res: std.ArrayList(smt.Lit) = .empty;
        defer res.deinit(self.gpa);
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            if (steps >= 16384) return error.Unsupported;
            const top = &stack[sp - 1];
            if (top.stage == 0) {
                const st = switch (top.kind) {
                    .eq => try self.open_rel_eq(top, &stack, &sp, &res),
                    .subseteq => try self.open_rel_subseteq(top, &stack, &sp, &res),
                    .in_set => try self.open_rel_in_set(top, &stack, &sp, &res),
                    .imp_in => self.open_rel_imp_in(top, &stack, &sp, &res),
                };
                if (st == .resolved) {
                    try self.apply_rel_guard(top.*, &res);
                    sp -= 1;
                }
                continue;
            }
            const slice = res.items[top.base..];
            const lit = try self.combine_rel_slice(top.comb, slice);
            res.items.len = top.base;
            try res.append(self.gpa, lit);
            try self.apply_rel_guard(top.*, &res);
            sp -= 1;
        }
        assert(res.items.len == 1);
        return res.items[0];
    }

    fn apply_rel_guard(self: *Lowerer, t: RelTask, res: *std.ArrayList(smt.Lit)) SymError!void {
        assert(res.items.len > 0);
        assert(t.guard < (1 << 31));
        if (t.guard == smt.lit_true) return;
        const last = res.items.len - 1;
        res.items[last] = if (t.guard_is_imp)
            try self.solver.mk_imp(t.guard, res.items[last])
        else
            try self.solver.mk_and(&.{ res.items[last], t.guard });
    }

    fn combine_rel_slice(
        self: *Lowerer,
        comb: RelComb,
        slice: []const smt.Lit,
    ) SymError!smt.Lit {
        assert(comb != .none);
        assert(slice.len < invalid);
        return switch (comb) {
            .and_all => self.solver.mk_and(slice),
            .or_all => self.solver.mk_or(slice),
            .diff_pair => blk: {
                assert(slice.len == 2);
                break :blk self.solver.mk_and(&.{ slice[0], smt.neg(slice[1]) });
            },
            .imp_pair => blk: {
                assert(slice.len == 2);
                break :blk self.solver.mk_imp(slice[0], slice[1]);
            },
            .none => unreachable,
        };
    }

    fn open_rel_imp_in(
        _: *Lowerer,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *const std.ArrayList(smt.Lit),
    ) RelStepRes {
        assert(sp.* + 2 <= stack.len);
        assert(top.alt_set != invalid);
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.comb = .imp_pair;
        stack[sp.*] = .{ .kind = .in_set, .a = top.a, .b = top.alt_set };
        stack[sp.* + 1] = .{ .kind = .in_set, .a = top.a, .b = top.b };
        sp.* += 2;
        return .pushed;
    }

    fn open_rel_eq(
        self: *Lowerer,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(top.a < self.vals.items.len and top.b < self.vals.items.len);
        assert(sp.* > 0 and sp.* <= stack.len);
        if (top.a == top.b) {
            try res.append(self.gpa, smt.lit_true);
            return .resolved;
        }
        const va = self.vals.items[top.a];
        const vb = self.vals.items[top.b];
        if (is_set_sym(va) and is_set_sym(vb)) {
            return self.open_rel_set_eq(top, stack, sp, res);
        }
        if (std.meta.activeTag(va) != std.meta.activeTag(vb)) {
            try res.append(self.gpa, smt.lit_false);
            return .resolved;
        }
        switch (va) {
            .bool_v => |la| {
                try res.append(self.gpa, try self.solver.mk_iff(la, vb.bool_v));
                return .resolved;
            },
            .int_v => |la| {
                try res.append(self.gpa, try self.solver.mk_eq(
                    self.lin_slice(la),
                    la.offset,
                    self.lin_slice(vb.int_v),
                    vb.int_v.offset,
                ));
                return .resolved;
            },
            .enum_v => |ea| {
                try res.append(self.gpa, try self.encode_enum_eq(ea, vb.enum_v));
                return .resolved;
            },
            .tuple_v, .record_v, .fcn_v => return self.push_rel_eq_children(
                va,
                vb,
                top,
                stack,
                sp,
                res,
            ),
            else => return error.Unsupported,
        }
    }

    fn open_rel_set_eq(
        self: *Lowerer,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(sp.* > 0 and sp.* <= stack.len);
        assert(top.a < self.vals.items.len and top.b < self.vals.items.len);
        const va = self.vals.items[top.a];
        const vb = self.vals.items[top.b];
        if (va == .set_const and vb == .set_const) {
            const ta = self.env.pool.get(va.set_const).tag;
            const tb = self.env.pool.get(vb.set_const).tag;
            if ((ta == .inf_nat or ta == .inf_int) and (tb == .inf_nat or tb == .inf_int)) {
                try res.append(self.gpa, if (ta == tb) smt.lit_true else smt.lit_false);
                return .resolved;
            }
        }
        if (try self.try_encode_concrete_set_eq(top.a, top.b)) |lit| {
            try res.append(self.gpa, lit);
            return .resolved;
        }
        if (sp.* + 2 > stack.len) return error.Unsupported;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.comb = .and_all;
        stack[sp.*] = .{ .kind = .subseteq, .a = top.b, .b = top.a };
        stack[sp.* + 1] = .{ .kind = .subseteq, .a = top.a, .b = top.b };
        sp.* += 2;
        return .pushed;
    }

    fn rel_eq_match_len(self: *const Lowerer, va: SymVal, vb: SymVal) SymError!?usize {
        assert(std.meta.activeTag(va) == std.meta.activeTag(vb));
        assert(self.env.frozen);
        switch (va) {
            .tuple_v => |ta| return if (ta.len == vb.tuple_v.len) ta.len else null,
            .record_v => |ra| {
                if (ra.len != vb.record_v.len) return null;
                for (0..ra.len) |i| {
                    if (self.fields.items[ra.start + i].name !=
                        self.fields.items[vb.record_v.start + i].name) return null;
                }
                return ra.len;
            },
            .fcn_v => |fa| {
                if (fa.len != vb.fcn_v.len) return null;
                for (0..fa.len) |i| {
                    const ea = self.fcn_entries.items[fa.start + i];
                    const eb = self.fcn_entries.items[vb.fcn_v.start + i];
                    const same = self.env.pool.value_eq(ea.key, eb.key) catch
                        return error.EvalFailed;
                    if (!same) return null;
                }
                return fa.len;
            },
            else => unreachable,
        }
    }

    fn push_rel_eq_children(
        self: *Lowerer,
        va: SymVal,
        vb: SymVal,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(std.meta.activeTag(va) == std.meta.activeTag(vb));
        assert(sp.* <= stack.len);
        const n = (try self.rel_eq_match_len(va, vb)) orelse {
            try res.append(self.gpa, smt.lit_false);
            return .resolved;
        };
        if (n == 0) {
            try res.append(self.gpa, smt.lit_true);
            return .resolved;
        }
        if (sp.* + n > stack.len) return error.Unsupported;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.comb = .and_all;
        for (0..n) |i| {
            const pa: [2]SymValId = switch (va) {
                .tuple_v => |ta| .{
                    self.val_ids.items[ta.start + i],
                    self.val_ids.items[vb.tuple_v.start + i],
                },
                .record_v => |ra| .{
                    self.fields.items[ra.start + i].val,
                    self.fields.items[vb.record_v.start + i].val,
                },
                .fcn_v => |fa| .{
                    self.fcn_entries.items[fa.start + i].val,
                    self.fcn_entries.items[vb.fcn_v.start + i].val,
                },
                else => unreachable,
            };
            stack[sp.*] = .{ .kind = .eq, .a = pa[0], .b = pa[1] };
            sp.* += 1;
        }
        return .pushed;
    }

    fn open_rel_subseteq(
        self: *Lowerer,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(top.a < self.vals.items.len and top.b < self.vals.items.len);
        assert(sp.* <= stack.len);
        if (top.a == top.b) {
            try res.append(self.gpa, smt.lit_true);
            return .resolved;
        }
        const va = self.vals.items[top.a];
        if (!is_set_sym(va)) {
            try res.append(self.gpa, smt.lit_false);
            return .resolved;
        }
        if (!is_set_sym(self.vals.items[top.b])) return error.Unsupported;
        switch (va) {
            .fin_set_v => |r| {
                if (r.len == 0) {
                    try res.append(self.gpa, smt.lit_true);
                    return .resolved;
                }
                if (sp.* + r.len > stack.len) return error.Unsupported;
                top.stage = 1;
                top.base = @intCast(res.items.len);
                top.comb = .and_all;
                for (0..r.len) |i| {
                    const el = self.set_elems.items[r.start + i];
                    const ks = try self.sym_from_const_value(el.key);
                    stack[sp.*] = .{
                        .kind = .in_set,
                        .a = ks,
                        .b = top.b,
                        .guard = el.lit,
                        .guard_is_imp = true,
                    };
                    sp.* += 1;
                }
                return .pushed;
            },
            .set_enum => |r| {
                if (r.len == 0) {
                    try res.append(self.gpa, smt.lit_true);
                    return .resolved;
                }
                if (sp.* + r.len > stack.len) return error.Unsupported;
                top.stage = 1;
                top.base = @intCast(res.items.len);
                top.comb = .and_all;
                for (0..r.len) |i| {
                    stack[sp.*] = .{
                        .kind = .in_set,
                        .a = self.val_ids.items[r.start + i],
                        .b = top.b,
                    };
                    sp.* += 1;
                }
                return .pushed;
            },
            .set_const, .set_interval => return self.open_rel_subset_const(top, stack, sp, res),
            .set_bin => |sb| return self.open_rel_subset_bin(sb, top, stack, sp, res),
            else => return error.Unsupported,
        }
    }

    fn open_rel_subset_const(
        self: *Lowerer,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(top.a < self.vals.items.len);
        assert(sp.* <= stack.len);
        var elems: std.ArrayList(ValueId) = .empty;
        defer elems.deinit(self.gpa);
        if (!try self.extract_const_domain(top.a, &elems)) return error.Unsupported;
        if (elems.items.len == 0) {
            try res.append(self.gpa, smt.lit_true);
            return .resolved;
        }
        if (sp.* + elems.items.len > stack.len) return error.Unsupported;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.comb = .and_all;
        for (elems.items) |kv| {
            stack[sp.*] = .{
                .kind = .in_set,
                .a = try self.sym_from_const_value(kv),
                .b = top.b,
            };
            sp.* += 1;
        }
        return .pushed;
    }

    fn open_rel_subset_bin(
        self: *Lowerer,
        sb: anytype,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(top.a < self.vals.items.len);
        assert(sp.* <= stack.len);
        if (sb.kind == .cup) {
            if (sp.* + 2 > stack.len) return error.Unsupported;
            top.stage = 1;
            top.base = @intCast(res.items.len);
            top.comb = .and_all;
            stack[sp.*] = .{ .kind = .subseteq, .a = sb.b, .b = top.b };
            stack[sp.* + 1] = .{ .kind = .subseteq, .a = sb.a, .b = top.b };
            sp.* += 2;
            return .pushed;
        }
        var cands: std.ArrayList(SymValId) = .empty;
        defer cands.deinit(self.gpa);
        if (!try self.collect_cand_sym_elems(top.a, &cands)) return error.Unsupported;
        if (cands.items.len == 0) {
            try res.append(self.gpa, smt.lit_true);
            return .resolved;
        }
        if (sp.* + cands.items.len + 2 > stack.len) return error.Unsupported;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.comb = .and_all;
        for (cands.items) |cid| {
            stack[sp.*] = .{ .kind = .imp_in, .a = cid, .b = top.a, .alt_set = top.b };
            sp.* += 1;
        }
        return .pushed;
    }

    fn open_rel_in_set(
        self: *Lowerer,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(top.a < self.vals.items.len and top.b < self.vals.items.len);
        assert(sp.* <= stack.len);
        const x = top.a;
        switch (self.vals.items[top.b]) {
            .set_const => |sv| return self.open_rel_in_const(x, sv, top, stack, sp, res),
            .set_interval => |iv| {
                try res.append(self.gpa, try self.encode_in_sym_interval(x, iv.lo, iv.hi));
                return .resolved;
            },
            .set_enum => |r| {
                if (r.len == 0) {
                    try res.append(self.gpa, smt.lit_false);
                    return .resolved;
                }
                if (sp.* + r.len > stack.len) return error.Unsupported;
                top.stage = 1;
                top.base = @intCast(res.items.len);
                top.comb = .or_all;
                for (0..r.len) |i| {
                    stack[sp.*] = .{ .kind = .eq, .a = x, .b = self.val_ids.items[r.start + i] };
                    sp.* += 1;
                }
                return .pushed;
            },
            .fin_set_v => |r| return self.open_rel_in_fin_set(x, r, top, stack, sp, res),
            .set_powerset => |base_s| {
                if (sp.* + 1 > stack.len) return error.Unsupported;
                top.stage = 1;
                top.base = @intCast(res.items.len);
                top.comb = .and_all;
                stack[sp.*] = .{ .kind = .subseteq, .a = x, .b = base_s };
                sp.* += 1;
                return .pushed;
            },
            .set_bin => |sb| {
                if (sp.* + 2 > stack.len) return error.Unsupported;
                top.stage = 1;
                top.base = @intCast(res.items.len);
                top.comb = switch (sb.kind) {
                    .cup => .or_all,
                    .cap => .and_all,
                    .diff => .diff_pair,
                };
                stack[sp.*] = .{ .kind = .in_set, .a = x, .b = sb.b };
                stack[sp.* + 1] = .{ .kind = .in_set, .a = x, .b = sb.a };
                sp.* += 2;
                return .pushed;
            },
            .set_rec => |rs| return self.push_in_sym_rec(x, rs, top, stack, sp, res),
            .set_fcn => |sf| return self.push_in_sym_fcn_set(
                x,
                sf.dom,
                sf.range,
                top,
                stack,
                sp,
                res,
            ),
            .set_cross => |cr| return self.push_in_sym_cross(x, cr, top, stack, sp, res),
            else => return error.Unsupported,
        }
    }

    fn open_rel_in_fin_set(
        self: *Lowerer,
        x: SymValId,
        r: Range,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(x < self.vals.items.len);
        assert(@as(usize, r.start) + r.len <= self.set_elems.items.len);
        var live: usize = 0;
        for (0..r.len) |i| {
            if (self.set_elems.items[r.start + i].lit != smt.lit_false) live += 1;
        }
        if (live == 0) {
            try res.append(self.gpa, smt.lit_false);
            return .resolved;
        }
        if (sp.* + live > stack.len) return error.Unsupported;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.comb = .or_all;
        for (0..r.len) |i| {
            const el = self.set_elems.items[r.start + i];
            if (el.lit == smt.lit_false) continue;
            const ks = try self.sym_from_const_value(el.key);
            stack[sp.*] = .{ .kind = .eq, .a = x, .b = ks, .guard = el.lit };
            sp.* += 1;
        }
        return .pushed;
    }

    fn open_rel_in_const_compound(
        self: *Lowerer,
        x: SymValId,
        e: anytype,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(sp.* > 0);
        assert(x < self.vals.items.len);
        if (e.tag == .fcn_set) {
            var dom: std.ArrayList(ValueId) = .empty;
            defer dom.deinit(self.gpa);
            if (!try collect_small_set(self.gpa, self.env, e.a, max_fcn_dom, &dom)) {
                return error.Unsupported;
            }
            const rng_sym = try self.add_val(.{ .set_const = e.b });
            return self.push_in_fcn_members(x, dom.items, rng_sym, top, stack, sp, res);
        }
        if (sp.* + 2 > stack.len) return error.Unsupported;
        const sa = try self.add_val(.{ .set_const = e.a });
        const sb = try self.add_val(.{ .set_const = e.b });
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.comb = switch (e.tag) {
            .cup => .or_all,
            .cap => .and_all,
            .diff => .diff_pair,
            else => unreachable,
        };
        stack[sp.*] = .{ .kind = .in_set, .a = x, .b = sb };
        stack[sp.* + 1] = .{ .kind = .in_set, .a = x, .b = sa };
        sp.* += 2;
        return .pushed;
    }

    fn open_rel_in_const(
        self: *Lowerer,
        x: SymValId,
        sv: ValueId,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(sp.* > 0 and sv != none_val);
        assert(x < self.vals.items.len);
        const e = self.env.pool.get(sv);
        switch (e.tag) {
            .inf_nat, .inf_int, .interval => {
                try res.append(self.gpa, try self.encode_in_const_scalar(x, sv));
                return .resolved;
            },
            .set_enum => {
                if (e.n == 0) {
                    try res.append(self.gpa, smt.lit_false);
                    return .resolved;
                }
                if (sp.* + e.n > stack.len) return error.Unsupported;
                top.stage = 1;
                top.base = @intCast(res.items.len);
                top.comb = .or_all;
                for (0..e.n) |i| {
                    const kv = self.env.pool.kid(sv, @intCast(i));
                    stack[sp.*] = .{
                        .kind = .eq,
                        .a = x,
                        .b = try self.sym_from_const_value(kv),
                    };
                    sp.* += 1;
                }
                return .pushed;
            },
            .subset => {
                if (sp.* + 1 > stack.len) return error.Unsupported;
                const base_sym = try self.add_val(.{ .set_const = e.a });
                top.stage = 1;
                top.base = @intCast(res.items.len);
                top.comb = .and_all;
                stack[sp.*] = .{ .kind = .subseteq, .a = x, .b = base_sym };
                sp.* += 1;
                return .pushed;
            },
            .rec_set => return self.push_in_const_rec(x, sv, e.n, top, stack, sp, res),
            .cross => return self.push_in_const_cross(x, sv, e.n, top, stack, sp, res),
            .fcn_set, .cup, .cap, .diff => {
                return self.open_rel_in_const_compound(x, e, top, stack, sp, res);
            },
            else => return error.Unsupported,
        }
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

    fn push_in_sym_rec(
        self: *Lowerer,
        x: SymValId,
        rs: Range,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(x < self.vals.items.len);
        assert(sp.* <= stack.len);
        if (self.vals.items[x] != .record_v or self.vals.items[x].record_v.len != rs.len) {
            try res.append(self.gpa, smt.lit_false);
            return .resolved;
        }
        const xr = self.vals.items[x].record_v;
        if (sp.* + rs.len > stack.len) return error.Unsupported;
        for (0..rs.len) |i| {
            if (self.fields.items[xr.start + i].name != self.fields.items[rs.start + i].name) {
                try res.append(self.gpa, smt.lit_false);
                return .resolved;
            }
        }
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.comb = .and_all;
        for (0..rs.len) |i| {
            stack[sp.*] = .{
                .kind = .in_set,
                .a = self.fields.items[xr.start + i].val,
                .b = self.fields.items[rs.start + i].val,
            };
            sp.* += 1;
        }
        return .pushed;
    }

    fn push_in_sym_cross(
        self: *Lowerer,
        x: SymValId,
        cr: Range,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(x < self.vals.items.len);
        assert(sp.* <= stack.len);
        if (self.vals.items[x] != .tuple_v or self.vals.items[x].tuple_v.len != cr.len) {
            try res.append(self.gpa, smt.lit_false);
            return .resolved;
        }
        if (sp.* + cr.len > stack.len) return error.Unsupported;
        const xt = self.vals.items[x].tuple_v;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.comb = .and_all;
        for (0..cr.len) |i| {
            stack[sp.*] = .{
                .kind = .in_set,
                .a = self.val_ids.items[xt.start + i],
                .b = self.val_ids.items[cr.start + i],
            };
            sp.* += 1;
        }
        return .pushed;
    }

    fn push_in_sym_fcn_set(
        self: *Lowerer,
        x: SymValId,
        dom_id: SymValId,
        rng_id: SymValId,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(x < self.vals.items.len);
        assert(dom_id < self.vals.items.len);
        var dom_elems: std.ArrayList(ValueId) = .empty;
        defer dom_elems.deinit(self.gpa);
        if (!try self.extract_const_domain(dom_id, &dom_elems)) return error.Unsupported;
        return self.push_in_fcn_members(x, dom_elems.items, rng_id, top, stack, sp, res);
    }

    fn push_in_fcn_members(
        self: *Lowerer,
        x: SymValId,
        dom: []const ValueId,
        rng_id: SymValId,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(x < self.vals.items.len);
        assert(sp.* <= stack.len);
        if (sp.* + dom.len > stack.len) return error.Unsupported;
        if (!try self.fcn_dom_matches(x, dom)) {
            try res.append(self.gpa, smt.lit_false);
            return .resolved;
        }
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.comb = .and_all;
        switch (self.vals.items[x]) {
            .tuple_v => |t| for (0..t.len) |i| {
                stack[sp.*] = .{
                    .kind = .in_set,
                    .a = self.val_ids.items[t.start + i],
                    .b = rng_id,
                };
                sp.* += 1;
            },
            .record_v => |r| for (0..r.len) |i| {
                stack[sp.*] = .{
                    .kind = .in_set,
                    .a = self.fields.items[r.start + i].val,
                    .b = rng_id,
                };
                sp.* += 1;
            },
            .fcn_v => |f| for (0..f.len) |i| {
                stack[sp.*] = .{
                    .kind = .in_set,
                    .a = self.fcn_entries.items[f.start + i].val,
                    .b = rng_id,
                };
                sp.* += 1;
            },
            else => unreachable,
        }
        return .pushed;
    }

    fn fcn_dom_matches(self: *const Lowerer, x: SymValId, dom: []const ValueId) SymError!bool {
        assert(x < self.vals.items.len);
        assert(dom.len <= max_fcn_dom);
        switch (self.vals.items[x]) {
            .tuple_v => |t| return t.len == dom.len and
                (dom.len == 0 or self.env.pool.is_one_to_n(dom)),
            .record_v => |r| {
                if (r.len != dom.len) return false;
                for (0..r.len) |i| {
                    if (self.env.pool.tag(dom[i]) != .str_v or
                        self.env.pool.str_of(dom[i]) != self.fields.items[r.start + i].name)
                    {
                        return false;
                    }
                }
                return true;
            },
            .fcn_v => |f| {
                if (f.len != dom.len) return false;
                for (0..f.len) |i| {
                    const fe = self.fcn_entries.items[f.start + i];
                    const same = self.env.pool.value_eq(fe.key, dom[i]) catch
                        return error.EvalFailed;
                    if (!same) return false;
                }
                return true;
            },
            else => return false,
        }
    }

    fn push_in_const_rec(
        self: *Lowerer,
        x: SymValId,
        sv: ValueId,
        n: u32,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(x < self.vals.items.len);
        assert(sv != none_val);
        if (self.vals.items[x] != .record_v or self.vals.items[x].record_v.len != n) {
            try res.append(self.gpa, smt.lit_false);
            return .resolved;
        }
        if (sp.* + n > stack.len) return error.Unsupported;
        const xr = self.vals.items[x].record_v;
        for (0..n) |i| {
            if (self.fields.items[xr.start + i].name != self.env.pool.kid(sv, @intCast(i))) {
                try res.append(self.gpa, smt.lit_false);
                return .resolved;
            }
        }
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.comb = .and_all;
        for (0..n) |i| {
            const fset = self.env.pool.kid(sv, n + @as(u32, @intCast(i)));
            const fsym = try self.add_val(.{ .set_const = fset });
            stack[sp.*] = .{ .kind = .in_set, .a = self.fields.items[xr.start + i].val, .b = fsym };
            sp.* += 1;
        }
        return .pushed;
    }

    fn push_in_const_cross(
        self: *Lowerer,
        x: SymValId,
        sv: ValueId,
        n: u32,
        top: *RelTask,
        stack: *[256]RelTask,
        sp: *usize,
        res: *std.ArrayList(smt.Lit),
    ) SymError!RelStepRes {
        assert(x < self.vals.items.len);
        assert(sv != none_val);
        if (self.vals.items[x] != .tuple_v or self.vals.items[x].tuple_v.len != n) {
            try res.append(self.gpa, smt.lit_false);
            return .resolved;
        }
        if (sp.* + n > stack.len) return error.Unsupported;
        const xt = self.vals.items[x].tuple_v;
        top.stage = 1;
        top.base = @intCast(res.items.len);
        top.comb = .and_all;
        for (0..n) |i| {
            const fset = self.env.pool.kid(sv, @intCast(i));
            const fsym = try self.add_val(.{ .set_const = fset });
            stack[sp.*] = .{ .kind = .in_set, .a = self.val_ids.items[xt.start + i], .b = fsym };
            sp.* += 1;
        }
        return .pushed;
    }

    fn extract_const_domain(
        self: *Lowerer,
        dom_id: SymValId,
        out: *std.ArrayList(ValueId),
    ) SymError!bool {
        assert(dom_id < self.vals.items.len);
        assert(self.env.frozen);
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
            .set_bin => {
                var raw: std.ArrayList(ValueId) = .empty;
                defer raw.deinit(self.gpa);
                if (!try self.collect_fin_universe(dom_id, &raw)) return false;
                var univ: std.ArrayList(ValueId) = .empty;
                defer univ.deinit(self.gpa);
                if (!try self.canonicalize_universe(raw.items, &univ)) return false;
                var bits: [max_fcn_dom]smt.Lit = undefined;
                const ok = try self.materialize_over_universe(
                    dom_id,
                    univ.items,
                    bits[0..univ.items.len],
                );
                if (ok != smt.lit_true) return false;
                for (univ.items, 0..) |uk, i| {
                    if (bits[i] == smt.lit_true) {
                        try out.append(self.gpa, uk);
                    } else if (bits[i] != smt.lit_false) {
                        return false;
                    }
                }
                return true;
            },
            else => return false,
        }
    }

    fn try_const_value_of(self: *Lowerer, id: SymValId) ?ValueId {
        assert(id < self.vals.items.len);
        assert(self.env.frozen);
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

    fn encode_in_const_scalar(self: *Lowerer, x: SymValId, sv: ValueId) SymError!smt.Lit {
        assert(x < self.vals.items.len);
        assert(sv != none_val);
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
            else => unreachable,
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
        assert(node != invalid and (cur.len == 0 or cur.len == self.env.var_count()));
        assert(self.val_defs.items.len == self.vals.items.len);
        const sv = try self.lower_expr(node, env_id, cur, nxt, pol, step, record_skolems);
        if (self.vals.items[sv] != .bool_v) return error.Unsupported;
        self.last_def = self.get_val_def(sv);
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
        assert(self.val_defs.items.len == self.vals.items.len);
        self.frames.clearRetainingCapacity();
        self.vstack.clearRetainingCapacity();
        self.active_defs.clearRetainingCapacity();
        self.quant_vals.clearRetainingCapacity();
        self.quant_bits.clearRetainingCapacity();
        self.cur_state = cur;
        self.nxt_state = nxt;
        self.cur_step = step;
        self.record_skolems = record_skolems;
        self.used_skolem = false;
        self.last_def = smt.lit_true;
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
        assert(self.quant_vals.items.len == self.quant_bits.items.len);
        const out = self.vstack.pop().?;
        self.last_def = self.get_val_def(out);
        return out;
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
            .subseteq_step => try self.step_subseteq(),
            .powerset_step => try self.step_powerset(),
            .big_union_step => try self.step_big_union(),
            .set_filter_step => try self.step_set_filter(),
            .set_map_step => try self.step_set_map(),
            .choose_step => try self.step_choose(),
            .const_op_table_step => try self.step_const_op_table(),
            .fcn_single_step => try self.step_fcn_single(),
            .fcn_combine_step => try self.step_fcn_combine(),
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
            .set_filter,
            .set_map,
            .choose,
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
            .set_filter, .set_map, .choose => try self.eval_node_set_comp(f, base),
            else => unreachable,
        }
    }

    fn eval_node_set_comp(self: *Lowerer, f: Frame, base: u32) SymError!void {
        assert(f.node != invalid and f.env < self.env.cells.items.len);
        switch (self.env.node(f.node)) {
            .set_filter => |sf| {
                if (sf.bound.is_tuple or sf.bound.names.len != 1 or sf.bound.set_node == invalid) {
                    return error.Unsupported;
                }
                try self.push_frame(.{
                    .kind = .set_filter_step,
                    .node = f.node,
                    .env = f.env,
                    .bind = f.bind,
                    .pol = .both,
                    .primed = f.primed,
                    .c = base,
                });
                try self.push_eval(sf.bound.set_node, f.env, f.bind, .both, f.primed);
            },
            .set_map => |sm| {
                const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, sm.bounds);
                if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1 or
                    bs[0].set_node == invalid)
                {
                    return error.Unsupported;
                }
                try self.push_frame(.{
                    .kind = .set_map_step,
                    .node = f.node,
                    .env = f.env,
                    .bind = f.bind,
                    .pol = .both,
                    .primed = f.primed,
                    .c = base,
                });
                try self.push_eval(bs[0].set_node, f.env, f.bind, .both, f.primed);
            },
            .choose => |ch| {
                if (ch.bound.is_tuple or ch.bound.names.len != 1 or ch.bound.set_node == invalid) {
                    return error.Unsupported;
                }
                try self.push_frame(.{
                    .kind = .choose_step,
                    .node = f.node,
                    .env = f.env,
                    .bind = f.bind,
                    .pol = .both,
                    .primed = f.primed,
                    .c = base,
                });
                try self.push_eval(ch.bound.set_node, f.env, f.bind, .both, f.primed);
            },
            else => unreachable,
        }
    }

    fn eval_const_fallback(self: *Lowerer, f: Frame) SymError!void {
        assert(f.node != invalid and f.env < self.env.cells.items.len);
        if (f.bind != invalid or self.sym_consts.count() > 0) return error.Unsupported;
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
                if (args.len == 0) {
                    if (self.sym_consts.get(res.name)) |sc_val| {
                        try self.vstack.append(self.gpa, sc_val);
                        return;
                    }
                }
                const ov = self.env.const_vals.get(res.name) orelse return error.Unsupported;
                if (ov.val != none_val and args.len == 0) {
                    try self.vstack.append(self.gpa, try self.sym_from_const_value(ov.val));
                    return;
                }
                if (ov.table_len > 0 and args.len > 0) {
                    return self.push_const_op_table(ov.table_start, ov.table_len, args, f);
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
        assert(arg < self.vals.items.len);
        const arg_def = self.get_val_def(arg);
        const bid = stdlib.table[f.a].info.id;
        const out: SymValId = switch (bid) {
            .len => blk: {
                if (self.vals.items[arg] != .tuple_v) return error.Unsupported;
                break :blk try self.mk_int_const(self.vals.items[arg].tuple_v.len);
            },
            .head => blk: {
                if (self.vals.items[arg] != .tuple_v) return error.Unsupported;
                const t = self.vals.items[arg].tuple_v;
                if (t.len == 0) return error.Unsupported;
                break :blk self.val_ids.items[t.start];
            },
            .tail => blk: {
                if (self.vals.items[arg] != .tuple_v) return error.Unsupported;
                const t = self.vals.items[arg].tuple_v;
                if (t.len == 0) return error.Unsupported;
                break :blk try self.add_val(.{
                    .tuple_v = .{ .start = t.start + 1, .len = t.len - 1 },
                });
            },
            .cardinality => try self.encode_cardinality(arg),
            else => return error.Unsupported,
        };
        try self.vstack.append(self.gpa, try self.with_extra_def(out, arg_def));
    }

    fn encode_cardinality(self: *Lowerer, set_id: SymValId) SymError!SymValId {
        assert(set_id < self.vals.items.len);
        assert(self.env.frozen);
        switch (self.vals.items[set_id]) {
            .set_const => |sv| {
                const sz = self.env.pool.known_size(sv);
                if (sz < 0) return error.Unsupported;
                return self.mk_int_const(sz);
            },
            .fin_set_v => |r| {
                var bits: [max_fcn_dom]smt.Lit = undefined;
                if (r.len > max_fcn_dom) return error.Unsupported;
                for (0..r.len) |i| bits[i] = self.set_elems.items[r.start + i].lit;
                const fs = try self.solver.finite_set_const(bits[0..r.len]);
                return self.mk_int_var(try self.solver.finite_set_card_var(fs));
            },
            .set_enum => |r| return self.encode_enum_set_card(r),
            .set_bin => {
                var raw: std.ArrayList(ValueId) = .empty;
                defer raw.deinit(self.gpa);
                if (!try self.collect_fin_universe(set_id, &raw)) return error.Unsupported;
                var univ: std.ArrayList(ValueId) = .empty;
                defer univ.deinit(self.gpa);
                if (!try self.canonicalize_universe(raw.items, &univ)) return error.Unsupported;
                var bits: [max_fcn_dom]smt.Lit = undefined;
                const out_ok = try self.materialize_over_universe(
                    set_id,
                    univ.items,
                    bits[0..univ.items.len],
                );
                if (out_ok != smt.lit_true) return error.Unsupported;
                const fs = try self.solver.finite_set_const(bits[0..univ.items.len]);
                return self.mk_int_var(try self.solver.finite_set_card_var(fs));
            },
            else => return error.Unsupported,
        }
    }

    fn encode_enum_set_card(self: *Lowerer, r: Range) SymError!SymValId {
        assert(@as(usize, r.start) + r.len <= self.val_ids.items.len);
        assert(self.env.frozen);
        if (r.len == 0) return self.mk_int_const(0);
        if (r.len == 1) return self.mk_int_const(1);
        if (r.len > max_fcn_dom) return error.Unsupported;
        var bits: [max_fcn_dom]smt.Lit = undefined;
        bits[0] = smt.lit_true;
        for (1..r.len) |i| {
            var neqs: std.ArrayList(smt.Lit) = .empty;
            defer neqs.deinit(self.gpa);
            for (0..i) |j| {
                const eq_ij = try self.encode_eq(
                    self.val_ids.items[r.start + i],
                    self.val_ids.items[r.start + j],
                );
                try neqs.append(self.gpa, smt.neg(eq_ij));
            }
            bits[i] = try self.solver.mk_and(neqs.items);
        }
        const fs = try self.solver.finite_set_const(bits[0..r.len]);
        return self.mk_int_var(try self.solver.finite_set_card_var(fs));
    }

    fn push_const_op_table(
        self: *Lowerer,
        tstart: u32,
        tlen: u32,
        args: []const NodeId,
        f: Frame,
    ) SymError!void {
        assert(tlen > 0 and args.len > 0);
        if (args.len > max_fcn_dom) return error.Unsupported;
        const base: u32 = @intCast(self.vstack.items.len);
        try self.push_frame(.{
            .kind = .const_op_table_step,
            .node = f.node,
            .env = f.env,
            .bind = f.bind,
            .pol = .both,
            .primed = f.primed,
            .a = tstart,
            .b = tlen,
            .c = base,
            .d = @intCast(args.len),
        });
        var k: usize = args.len;
        while (k > 0) {
            k -= 1;
            try self.push_eval(args[k], f.env, f.bind, .both, f.primed);
        }
    }

    fn step_const_op_table(self: *Lowerer) SymError!void {
        const f = self.frames.pop().?;
        assert(f.b > 0 and f.d > 0);
        assert(f.c + f.d <= self.vstack.items.len);
        const arg_vals = self.vstack.items[f.c..][0..f.d];
        const args_def = try self.combine_defs(arg_vals);
        const ents = self.env.const_op_entries.items[f.a..][0..f.b];
        const first_res = try self.sym_from_const_value(ents[0].val);
        var acc = try self.alloc_fresh_like(first_res);
        var acc_def: smt.Lit = smt.lit_false;
        var k: usize = ents.len;
        while (k > 0) {
            k -= 1;
            const ent = ents[k];
            if (ent.arity != arg_vals.len) continue;
            var conj: std.ArrayList(smt.Lit) = .empty;
            defer conj.deinit(self.gpa);
            for (0..ent.arity) |i| {
                const kv = self.env.const_op_vals.items[ent.args_start + i];
                const ksym = try self.sym_from_const_value(kv);
                try conj.append(self.gpa, try self.encode_eq(arg_vals[i], ksym));
            }
            const cond = try self.solver.mk_and(conj.items);
            const rsym = try self.sym_from_const_value(ent.val);
            acc = try self.encode_ite(cond, rsym, acc);
            acc_def = try self.solver.mk_ite_bool(cond, self.get_val_def(rsym), acc_def);
        }
        self.set_val_def(acc, try self.solver.mk_and(&.{ args_def, acc_def }));
        self.vstack.items.len = f.c;
        try self.vstack.append(self.gpa, acc);
    }

    /// Registers unbounded symbolic integer CONSTANTs and asserts module ASSUME constraints.
    fn init_sym_consts(self: *Lowerer, names: []const StrId) SymError!void {
        assert(self.env.frozen);
        assert(self.sym_consts.count() == 0);
        for (names) |nm| {
            const av = try self.solver.new_int();
            const sv = try self.mk_int_var(av);
            try self.sym_consts.put(self.gpa, nm, sv);
        }
        if (names.len == 0) return;
        const root_env = self.env.scopes.items[self.env.root_scope].root;
        const m = self.env.store.modules.items[self.env.root_module];
        const assumes = ast.AstStore.get_slice(ast.AssumeDecl, &self.env.store.assumes, m.assumes);
        for (assumes) |a| {
            if (a.is_axiom) continue;
            const lit = try self.lower_pred(a.body, root_env, &.{}, null, .pos, 0, false);
            try self.solver.assert_lit(lit);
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
                try self.push_bin_op(.cmp_step, args, f, .both, .both, @backingInt(kind));
            },
            .neg => try self.push_unary_op(.neg_op, args[0], f, .both),
            .add, .sub, .mul, .div_floor, .mod_op, .pow_op, .dot_dot => {
                try self.push_bin_op(.arith_step, args, f, .both, .both, @backingInt(kind));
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
                try self.push_bin_op(.set_bin_step, args, f, .both, .both, @backingInt(sbk));
            },
            .fcn_set => try self.push_bin_op(.fcn_set_step, args, f, .both, .both, 0),
            .subseteq => try self.push_bin_op(.subseteq_step, args, f, .both, .both, 0),
            .powerset => try self.push_unary_op(.powerset_step, args[0], f, .both),
            .big_union => try self.push_unary_op(.big_union_step, args[0], f, .both),
            .fcn_single => try self.push_bin_op(.fcn_single_step, args, f, .both, .both, 0),
            .fcn_combine => try self.push_bin_op(.fcn_combine_step, args, f, .both, .both, 0),
            .domain => try self.push_unary_op(.domain_step, args[0], f, .both),
            else => return error.Unsupported,
        }
    }

    fn step_not(self: *Lowerer) SymError!void {
        _ = self.frames.pop();
        const v = self.vstack.pop().?;
        assert(v < self.vals.items.len);
        assert(self.val_defs.items.len == self.vals.items.len);
        if (self.vals.items[v] != .bool_v) return error.Unsupported;
        const lit = smt.neg(self.vals.items[v].bool_v);
        try self.vstack.append(self.gpa, try self.mk_bool_val_def(lit, self.get_val_def(v)));
    }

    fn step_bool_seq(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(f.c <= self.vstack.items.len);
        assert(f.kind == .and_seq or f.kind == .or_seq);
        const is_and = f.kind == .and_seq;
        if (f.step > 0) {
            const last = self.vals.items[self.vstack.items[self.vstack.items.len - 1]];
            if (last != .bool_v) return error.Unsupported;
            const short_lit = if (is_and) smt.lit_false else smt.lit_true;
            if (last.bool_v == short_lit) {
                const def_seq = try self.seq_definedness(self.vstack.items[f.c..], is_and);
                self.vstack.items.len = f.c;
                _ = self.frames.pop();
                try self.vstack.append(self.gpa, try self.mk_bool_val_def(short_lit, def_seq));
                return;
            }
        }
        if (f.step < f.b) {
            const nid = self.env.store.node_ids.items[f.a + f.step];
            f.step += 1;
            const fcopy = f.*;
            try self.push_eval(nid, fcopy.env, fcopy.bind, fcopy.pol, fcopy.primed);
            return;
        }
        const base = f.c;
        _ = self.frames.pop();
        const slice = self.vstack.items[base..];
        const def_seq = try self.seq_definedness(slice, is_and);
        self.lit_scratch.clearRetainingCapacity();
        for (slice) |vid| {
            if (self.vals.items[vid] != .bool_v) return error.Unsupported;
            try self.lit_scratch.append(self.gpa, self.vals.items[vid].bool_v);
        }
        self.vstack.items.len = base;
        const out = if (is_and)
            try self.solver.mk_and(self.lit_scratch.items)
        else
            try self.solver.mk_or(self.lit_scratch.items);
        try self.vstack.append(self.gpa, try self.mk_bool_val_def(out, def_seq));
    }

    fn step_imp(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(f.env < self.env.cells.items.len);
        assert(f.step <= 1);
        if (f.step == 0) {
            const lhs = self.vstack.pop().?;
            if (self.vals.items[lhs] != .bool_v) return error.Unsupported;
            const a = self.vals.items[lhs].bool_v;
            const a_def = self.get_val_def(lhs);
            if (a == smt.lit_false) {
                _ = self.frames.pop();
                try self.vstack.append(self.gpa, try self.mk_bool_val_def(smt.lit_true, a_def));
                return;
            }
            f.lit = a;
            f.def_lit = a_def;
            f.step = 1;
            const fc = f.*;
            try self.push_eval(fc.node, fc.env, fc.bind, fc.pol, fc.primed);
            return;
        }
        const a = f.lit;
        const a_def = f.def_lit;
        _ = self.frames.pop();
        const rhs = self.vstack.pop().?;
        if (self.vals.items[rhs] != .bool_v) return error.Unsupported;
        const b = self.vals.items[rhs].bool_v;
        const out = try self.solver.mk_imp(a, b);
        const b_def = self.get_val_def(rhs);
        const out_def = try self.solver.mk_and(&.{ a_def, try self.solver.mk_imp(a, b_def) });
        try self.vstack.append(self.gpa, try self.mk_bool_val_def(out, out_def));
    }

    fn step_eqv(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(f.env < self.env.cells.items.len);
        assert(f.step <= 1);
        if (f.step == 0) {
            const lhs = self.vstack.pop().?;
            if (self.vals.items[lhs] != .bool_v) return error.Unsupported;
            f.lit = self.vals.items[lhs].bool_v;
            f.def_lit = self.get_val_def(lhs);
            f.step = 1;
            const fc = f.*;
            try self.push_eval(fc.node, fc.env, fc.bind, .both, fc.primed);
            return;
        }
        const a = f.lit;
        const a_def = f.def_lit;
        _ = self.frames.pop();
        const rhs = self.vstack.pop().?;
        if (self.vals.items[rhs] != .bool_v) return error.Unsupported;
        const out = try self.solver.mk_iff(a, self.vals.items[rhs].bool_v);
        const out_def = try self.solver.mk_and(&.{ a_def, self.get_val_def(rhs) });
        try self.vstack.append(self.gpa, try self.mk_bool_val_def(out, out_def));
    }

    fn step_cmp(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(f.step <= 1);
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_eval(fc.node, fc.env, fc.bind, .both, fc.primed);
            return;
        }
        const kind: ast.OpKind = @fromBackingInt(@intCast(f.a));
        _ = self.frames.pop();
        const rhs = self.vstack.pop().?;
        const lhs = self.vstack.pop().?;
        assert(lhs < self.vals.items.len and rhs < self.vals.items.len);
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
        const def_l = try self.combine_defs(&.{ lhs, rhs });
        try self.vstack.append(self.gpa, try self.mk_bool_val_def(lit, def_l));
    }

    fn step_neg(self: *Lowerer) SymError!void {
        _ = self.frames.pop();
        const v = self.vstack.pop().?;
        assert(v < self.vals.items.len);
        assert(self.val_defs.items.len == self.vals.items.len);
        if (self.vals.items[v] != .int_v) return error.Unsupported;
        const nv = try self.lin_scale(self.vals.items[v].int_v, -1);
        self.set_val_def(nv, self.get_val_def(v));
        try self.vstack.append(self.gpa, nv);
    }

    fn step_arith(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(f.step <= 1);
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_eval(fc.node, fc.env, fc.bind, .both, fc.primed);
            return;
        }
        const kind: ast.OpKind = @fromBackingInt(@intCast(f.a));
        _ = self.frames.pop();
        const rhs = self.vstack.pop().?;
        const lhs = self.vstack.pop().?;
        assert(lhs < self.vals.items.len and rhs < self.vals.items.len);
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
        self.set_val_def(out, try self.combine_defs(&.{ lhs, rhs }));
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
        assert(f.step <= 1);
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_eval(fc.node, fc.env, fc.bind, .both, fc.primed);
            return;
        }
        const negate = f.a != 0;
        _ = self.frames.pop();
        const set_v = self.vstack.pop().?;
        const elem_v = self.vstack.pop().?;
        assert(elem_v < self.vals.items.len and set_v < self.vals.items.len);
        const lit = try self.encode_in_set(elem_v, set_v);
        const def_l = try self.combine_defs(&.{ elem_v, set_v });
        const out = if (negate) smt.neg(lit) else lit;
        try self.vstack.append(self.gpa, try self.mk_bool_val_def(out, def_l));
    }

    fn step_unchanged(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(f.step <= 1);
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_eval(fc.node, fc.env, fc.bind, .both, true);
            return;
        }
        _ = self.frames.pop();
        const rhs = self.vstack.pop().?;
        const lhs = self.vstack.pop().?;
        assert(lhs < self.vals.items.len and rhs < self.vals.items.len);
        const lit = try self.encode_eq(lhs, rhs);
        const def_l = try self.combine_defs(&.{ lhs, rhs });
        try self.vstack.append(self.gpa, try self.mk_bool_val_def(lit, def_l));
    }

    fn step_box_angle(self: *Lowerer) SymError!void {
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(f.step <= 1);
        if (f.step == 0) {
            const act_v = self.vstack.pop().?;
            if (self.vals.items[act_v] != .bool_v) return error.Unsupported;
            f.lit = self.vals.items[act_v].bool_v;
            f.def_lit = self.get_val_def(act_v);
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
            try self.push_eval(fc.node, fc.env, fc.bind, .both, false);
            return;
        }
        const is_box = f.kind == .box_act_step;
        const act_lit = f.lit;
        const act_def = f.def_lit;
        _ = self.frames.pop();
        const unch_v = self.vstack.pop().?;
        assert(self.vals.items[unch_v] == .bool_v);
        const ulit = self.vals.items[unch_v].bool_v;
        const out = if (is_box)
            try self.solver.mk_or(&.{ act_lit, ulit })
        else
            try self.solver.mk_and(&.{ act_lit, smt.neg(ulit) });
        const out_def = try self.solver.mk_and(&.{ act_def, self.get_val_def(unch_v) });
        try self.vstack.append(self.gpa, try self.mk_bool_val_def(out, out_def));
    }

    fn step_if(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(f.step <= 3);
        const ie = self.env.node(f.node).if_expr;
        if (f.step == 0) {
            const cv = self.vstack.pop().?;
            if (self.vals.items[cv] != .bool_v) return error.Unsupported;
            const clit = self.vals.items[cv].bool_v;
            const cdef = self.get_val_def(cv);
            if (clit == smt.lit_true or clit == smt.lit_false) {
                const br = if (clit == smt.lit_true) ie.then_br else ie.else_br;
                if (cdef == smt.lit_true) {
                    const fc = f.*;
                    _ = self.frames.pop();
                    try self.push_eval(br, fc.env, fc.bind, fc.pol, fc.primed);
                    return;
                }
                f.def_lit = cdef;
                f.step = 3;
                const fc = f.*;
                try self.push_eval(br, fc.env, fc.bind, fc.pol, fc.primed);
                return;
            }
            f.lit = clit;
            f.def_lit = cdef;
            f.step = 1;
            const fc = f.*;
            try self.push_eval(ie.then_br, fc.env, fc.bind, fc.pol, fc.primed);
            return;
        }
        if (f.step == 1) {
            f.step = 2;
            const fc = f.*;
            try self.push_eval(ie.else_br, fc.env, fc.bind, fc.pol, fc.primed);
            return;
        }
        if (f.step == 3) {
            const cdef = f.def_lit;
            _ = self.frames.pop();
            const bv = self.vstack.pop().?;
            try self.vstack.append(self.gpa, try self.with_extra_def(bv, cdef));
            return;
        }
        const clit = f.lit;
        const cdef = f.def_lit;
        _ = self.frames.pop();
        const ev = self.vstack.pop().?;
        const tv = self.vstack.pop().?;
        const out = try self.encode_ite(clit, tv, ev);
        const br_def = try self.solver.mk_ite_bool(
            clit,
            self.get_val_def(tv),
            self.get_val_def(ev),
        );
        self.set_val_def(out, try self.solver.mk_and(&.{ cdef, br_def }));
        try self.vstack.append(self.gpa, out);
    }

    fn step_case(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(self.env.node(f.node) == .case_expr);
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
            try self.push_eval(nid, fc.env, fc.bind, .both, fc.primed);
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
        var acc_def: smt.Lit = if (ce.other != invalid)
            self.get_val_def(items[total - 1])
        else
            smt.lit_false;
        var k: usize = arms.len;
        while (k > 0) {
            k -= 1;
            const gv = items[k * 2];
            const bv = items[k * 2 + 1];
            if (self.vals.items[gv] != .bool_v) return error.Unsupported;
            const g_lit = self.vals.items[gv].bool_v;
            acc = try self.encode_ite(g_lit, bv, acc);
            const g_def = self.get_val_def(gv);
            const b_def = self.get_val_def(bv);
            acc_def = try self.solver.mk_and(&.{
                g_def,
                try self.solver.mk_ite_bool(g_lit, b_def, acc_def),
            });
        }
        const res_sv = try self.add_val(self.vals.items[acc]);
        self.set_val_def(res_sv, acc_def);
        self.vstack.items.len = base;
        try self.vstack.append(self.gpa, res_sv);
    }

    fn step_list_build(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(f.c <= self.vstack.items.len);
        if (f.step < f.b) {
            const nid = self.env.store.node_ids.items[f.a + f.step];
            f.step += 1;
            const fc = f.*;
            try self.push_eval(nid, fc.env, fc.bind, .both, fc.primed);
            return;
        }
        const kind = f.kind;
        const base = f.c;
        const len = f.b;
        _ = self.frames.pop();
        const def_l = try self.combine_defs(self.vstack.items[base..]);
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
        self.set_val_def(sv, def_l);
        try self.vstack.append(self.gpa, sv);
    }

    fn step_record_build(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(f.c <= self.vstack.items.len);
        if (f.step < f.b) {
            const fn_node = self.env.store.field_nodes.items[f.a + f.step];
            f.step += 1;
            const fc = f.*;
            try self.push_eval(fn_node.node, fc.env, fc.bind, .both, fc.primed);
            return;
        }
        const is_set = f.kind == .rec_set_step;
        const base = f.c;
        const rstart = f.a;
        const rlen = f.b;
        _ = self.frames.pop();
        if (rlen == 0 or rlen > max_fcn_dom) return error.Unsupported;
        const def_l = try self.combine_defs(self.vstack.items[base..]);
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
        const sv = try self.add_val(if (is_set) .{ .set_rec = rg } else .{ .record_v = rg });
        self.set_val_def(sv, def_l);
        try self.vstack.append(self.gpa, sv);
    }

    fn step_set_bin(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(f.step <= 1);
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_eval(fc.node, fc.env, fc.bind, .both, fc.primed);
            return;
        }
        const sbk: SetBinKind = @fromBackingInt(@intCast(f.a));
        _ = self.frames.pop();
        const b = self.vstack.pop().?;
        const a = self.vstack.pop().?;
        const sv = try self.add_val(.{ .set_bin = .{ .kind = sbk, .a = a, .b = b } });
        self.set_val_def(sv, try self.combine_defs(&.{ a, b }));
        try self.vstack.append(self.gpa, sv);
    }

    fn step_fcn_set(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(f.step <= 1);
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_eval(fc.node, fc.env, fc.bind, .both, fc.primed);
            return;
        }
        _ = self.frames.pop();
        const rng = self.vstack.pop().?;
        const dom = self.vstack.pop().?;
        const sv = try self.add_val(.{ .set_fcn = .{ .dom = dom, .range = rng } });
        self.set_val_def(sv, try self.combine_defs(&.{ dom, rng }));
        try self.vstack.append(self.gpa, sv);
    }

    fn step_subseteq(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        assert(self.vstack.items.len >= 1);
        const f = &self.frames.items[self.frames.items.len - 1];
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_eval(fc.node, fc.env, fc.bind, .both, fc.primed);
            return;
        }
        _ = self.frames.pop();
        const rhs = self.vstack.pop().?;
        const lhs = self.vstack.pop().?;
        const lit = try self.encode_subseteq(lhs, rhs);
        const def_l = try self.combine_defs(&.{ lhs, rhs });
        try self.vstack.append(self.gpa, try self.mk_bool_val_def(lit, def_l));
    }

    fn step_powerset(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        _ = self.frames.pop();
        const base_s = self.vstack.pop().?;
        assert(base_s < self.vals.items.len);
        const sv = try self.add_val(.{ .set_powerset = base_s });
        self.set_val_def(sv, self.get_val_def(base_s));
        try self.vstack.append(self.gpa, sv);
    }

    fn step_big_union(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        _ = self.frames.pop();
        const outer = self.vstack.pop().?;
        assert(outer < self.vals.items.len);
        var parts: std.ArrayList(SymValId) = .empty;
        defer parts.deinit(self.gpa);
        switch (self.vals.items[outer]) {
            .set_enum => |r| {
                for (0..r.len) |i| try parts.append(self.gpa, self.val_ids.items[r.start + i]);
            },
            .set_const => |sv| {
                var elems: std.ArrayList(ValueId) = .empty;
                defer elems.deinit(self.gpa);
                if (!try collect_small_set(self.gpa, self.env, sv, max_fcn_dom, &elems)) {
                    return error.Unsupported;
                }
                for (elems.items) |ev| {
                    try parts.append(self.gpa, try self.sym_from_const_value(ev));
                }
            },
            else => return error.Unsupported,
        }
        var raw: std.ArrayList(ValueId) = .empty;
        defer raw.deinit(self.gpa);
        for (parts.items) |ps| {
            if (!try self.collect_fin_universe(ps, &raw)) return error.Unsupported;
        }
        var univ: std.ArrayList(ValueId) = .empty;
        defer univ.deinit(self.gpa);
        if (!try self.canonicalize_universe(raw.items, &univ)) return error.Unsupported;
        var acc: [max_fcn_dom]smt.Lit = undefined;
        @memset(acc[0..univ.items.len], smt.lit_false);
        var cur: [max_fcn_dom]smt.Lit = undefined;
        for (parts.items) |ps| {
            const ok = try self.materialize_over_universe(ps, univ.items, cur[0..univ.items.len]);
            if (ok != smt.lit_true) return error.Unsupported;
            for (0..univ.items.len) |i| {
                acc[i] = try self.solver.mk_or(&.{ acc[i], cur[i] });
            }
        }
        const start: u32 = @intCast(self.set_elems.items.len);
        try self.set_elems.ensureUnusedCapacity(self.gpa, univ.items.len);
        for (univ.items, 0..) |uk, i| {
            self.set_elems.appendAssumeCapacity(.{ .key = uk, .lit = acc[i] });
        }
        const ulen: u32 = @intCast(univ.items.len);
        const fsv = try self.add_val(.{ .fin_set_v = .{ .start = start, .len = ulen } });
        self.set_val_def(fsv, self.get_val_def(outer));
        try self.vstack.append(self.gpa, fsv);
    }

    fn extract_fin_domain(
        self: *Lowerer,
        set_id: SymValId,
        vals_out: *std.ArrayList(ValueId),
        bits_out: *std.ArrayList(smt.Lit),
    ) SymError!bool {
        assert(set_id < self.vals.items.len and vals_out.items.len == bits_out.items.len);
        const start = vals_out.items.len;
        switch (self.vals.items[set_id]) {
            .fin_set_v => |r| {
                try vals_out.ensureUnusedCapacity(self.gpa, r.len);
                try bits_out.ensureUnusedCapacity(self.gpa, r.len);
                for (0..r.len) |i| {
                    const el = self.set_elems.items[r.start + i];
                    vals_out.appendAssumeCapacity(el.key);
                    bits_out.appendAssumeCapacity(el.lit);
                }
                return true;
            },
            .set_const, .set_interval, .set_enum => {
                if (!try self.extract_const_domain(set_id, vals_out)) return false;
                const added = vals_out.items.len - start;
                try bits_out.ensureUnusedCapacity(self.gpa, added);
                for (0..added) |_| bits_out.appendAssumeCapacity(smt.lit_true);
                return true;
            },
            .set_bin => {
                var raw: std.ArrayList(ValueId) = .empty;
                defer raw.deinit(self.gpa);
                if (!try self.collect_fin_universe(set_id, &raw)) return false;
                var univ: std.ArrayList(ValueId) = .empty;
                defer univ.deinit(self.gpa);
                if (!try self.canonicalize_universe(raw.items, &univ)) return false;
                var bits: [max_fcn_dom]smt.Lit = undefined;
                const ok = try self.materialize_over_universe(
                    set_id,
                    univ.items,
                    bits[0..univ.items.len],
                );
                if (ok != smt.lit_true) return false;
                try vals_out.appendSlice(self.gpa, univ.items);
                try bits_out.appendSlice(self.gpa, bits[0..univ.items.len]);
                return true;
            },
            else => return false,
        }
    }

    /// Starts iterating a quantifier domain of `qlen` values stored from `qstart` in `quant_vals`.
    fn enter_domain_frame(self: *Lowerer, f: *Frame, qstart: u32, qlen: u32) void {
        assert(f.step == 0);
        assert(qstart + qlen <= self.quant_vals.items.len);
        f.a = qstart;
        f.b = qlen;
        f.step = 1;
        f.c = @intCast(self.vstack.items.len);
    }

    /// Binds `vname` to the next domain value of `f` and schedules `body` under that binding.
    /// Returns false once every domain value has been visited (results are on `vstack`).
    fn push_next_domain_bind(
        self: *Lowerer,
        f: *Frame,
        vname: StrId,
        body: NodeId,
    ) SymError!bool {
        assert(f.step >= 1);
        const idx = f.step - 1;
        if (idx >= f.b) return false;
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
        try self.push_eval(body, fc.env, bhead, .both, fc.primed);
        return true;
    }

    fn step_set_filter(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(self.env.node(f.node) == .set_filter);
        const sf = self.env.node(f.node).set_filter;
        const vname = self.env.str_ids(sf.bound.names)[0];
        if (f.step == 0) {
            const set_id = self.vstack.pop().?;
            f.def_lit = self.get_val_def(set_id);
            const qstart: u32 = @intCast(self.quant_vals.items.len);
            if (!try self.extract_fin_domain(set_id, &self.quant_vals, &self.quant_bits)) {
                return error.Unsupported;
            }
            self.enter_domain_frame(f, qstart, @intCast(self.quant_vals.items.len - qstart));
        }
        if (try self.push_next_domain_bind(f, vname, sf.pred)) return;
        const qstart = f.a;
        const qlen = f.b;
        const base = f.c;
        const set_def = f.def_lit;
        _ = self.frames.pop();
        var acc_def = set_def;
        const start: u32 = @intCast(self.set_elems.items.len);
        try self.set_elems.ensureUnusedCapacity(self.gpa, qlen);
        for (0..qlen) |i| {
            const pv = self.vstack.items[base + i];
            if (self.vals.items[pv] != .bool_v) return error.Unsupported;
            const qbit = self.quant_bits.items[qstart + i];
            const pd = self.get_val_def(pv);
            if (pd != smt.lit_true) {
                acc_def = try self.solver.mk_and(&.{ acc_def, try self.solver.mk_imp(qbit, pd) });
            }
            const bit = try self.solver.mk_and(&.{ qbit, self.vals.items[pv].bool_v });
            self.set_elems.appendAssumeCapacity(.{
                .key = self.quant_vals.items[qstart + i],
                .lit = bit,
            });
        }
        self.pop_quant_domain(qstart);
        self.vstack.items.len = base;
        const sv = try self.add_val(.{ .fin_set_v = .{ .start = start, .len = qlen } });
        self.set_val_def(sv, acc_def);
        try self.vstack.append(self.gpa, sv);
    }

    fn step_set_map(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(self.env.node(f.node) == .set_map);
        const sm = self.env.node(f.node).set_map;
        const b0 = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, sm.bounds)[0];
        const vname = self.env.str_ids(b0.names)[0];
        if (f.step == 0) {
            const set_id = self.vstack.pop().?;
            f.def_lit = self.get_val_def(set_id);
            const qstart = (try self.push_const_quant_domain(set_id)) orelse
                return error.Unsupported;
            self.enter_domain_frame(f, qstart, @intCast(self.quant_vals.items.len - qstart));
        }
        if (try self.push_next_domain_bind(f, vname, sm.elem)) return;
        const qstart = f.a;
        const qlen = f.b;
        const base = f.c;
        const set_def = f.def_lit;
        _ = self.frames.pop();
        const kids_def = try self.combine_defs(self.vstack.items[base..][0..qlen]);
        const full_def = try self.solver.mk_and(&.{ set_def, kids_def });
        const start: u32 = @intCast(self.val_ids.items.len);
        try self.val_ids.appendSlice(self.gpa, self.vstack.items[base..][0..qlen]);
        self.pop_quant_domain(qstart);
        self.vstack.items.len = base;
        const sv = try self.add_val(.{ .set_enum = .{ .start = start, .len = qlen } });
        self.set_val_def(sv, full_def);
        try self.vstack.append(self.gpa, sv);
    }

    fn step_choose(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(self.env.node(f.node) == .choose);
        const ch = self.env.node(f.node).choose;
        const vname = self.env.str_ids(ch.bound.names)[0];
        if (f.step == 0) {
            const set_id = self.vstack.pop().?;
            f.def_lit = self.get_val_def(set_id);
            const qstart: u32 = @intCast(self.quant_vals.items.len);
            if (!try self.extract_fin_domain(set_id, &self.quant_vals, &self.quant_bits)) {
                return error.Unsupported;
            }
            const qlen: u32 = @intCast(self.quant_vals.items.len - qstart);
            if (qlen == 0) return error.Unsupported;
            self.enter_domain_frame(f, qstart, qlen);
        }
        if (try self.push_next_domain_bind(f, vname, ch.body)) return;
        try self.finish_choose(f.*);
    }

    fn finish_choose(self: *Lowerer, fc: Frame) SymError!void {
        assert(fc.b > 0 and fc.c + fc.b <= self.vstack.items.len);
        assert(fc.a + fc.b <= self.quant_vals.items.len);
        _ = self.frames.pop();
        const first_sym = try self.sym_from_const_value(self.quant_vals.items[fc.a]);
        var acc = try self.alloc_fresh_like(first_sym);
        var acc_def: smt.Lit = smt.lit_false;
        var k: usize = fc.b;
        while (k > 0) {
            k -= 1;
            const pv = self.vstack.items[fc.c + k];
            if (self.vals.items[pv] != .bool_v) return error.Unsupported;
            const in_dom = self.quant_bits.items[fc.a + k];
            const cond = try self.solver.mk_and(&.{ in_dom, self.vals.items[pv].bool_v });
            const ksym = try self.sym_from_const_value(self.quant_vals.items[fc.a + k]);
            acc = try self.encode_ite(cond, ksym, acc);
            const pv_def = try self.solver.mk_imp(in_dom, self.get_val_def(pv));
            const disj = try self.solver.mk_or(&.{ cond, acc_def });
            acc_def = try self.solver.mk_and(&.{ pv_def, disj });
        }
        const out_sv = try self.add_val(self.vals.items[acc]);
        self.set_val_def(out_sv, try self.solver.mk_and(&.{ fc.def_lit, acc_def }));
        self.pop_quant_domain(fc.a);
        self.vstack.items.len = fc.c;
        try self.vstack.append(self.gpa, out_sv);
    }

    fn step_fcn_single(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        assert(self.vstack.items.len >= 1);
        const f = &self.frames.items[self.frames.items.len - 1];
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_eval(fc.node, fc.env, fc.bind, .both, fc.primed);
            return;
        }
        _ = self.frames.pop();
        const val_id = self.vstack.pop().?;
        const key_id = self.vstack.pop().?;
        const kv = self.try_const_value_of(key_id) orelse return error.Unsupported;
        const built = try self.mk_fcn_canon(&.{kv}, &.{val_id});
        self.set_val_def(built, try self.combine_defs(&.{ key_id, val_id }));
        try self.vstack.append(self.gpa, built);
    }

    fn step_fcn_combine(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        assert(self.vstack.items.len >= 1);
        const f = &self.frames.items[self.frames.items.len - 1];
        if (f.step == 0) {
            f.step = 1;
            const fc = f.*;
            try self.push_eval(fc.node, fc.env, fc.bind, .both, fc.primed);
            return;
        }
        _ = self.frames.pop();
        const rhs = self.vstack.pop().?;
        const lhs = self.vstack.pop().?;
        const comb_def = try self.combine_defs(&.{ lhs, rhs });
        var keys: std.ArrayList(ValueId) = .empty;
        defer keys.deinit(self.gpa);
        var vals: std.ArrayList(SymValId) = .empty;
        defer vals.deinit(self.gpa);
        try self.append_fcn_entries(lhs, &keys, &vals);
        var rkeys: std.ArrayList(ValueId) = .empty;
        defer rkeys.deinit(self.gpa);
        var rvals: std.ArrayList(SymValId) = .empty;
        defer rvals.deinit(self.gpa);
        try self.append_fcn_entries(rhs, &rkeys, &rvals);
        for (rkeys.items, rvals.items) |rk, rv| {
            if (self.find_in_sorted_keys(keys.items, rk) == null) {
                try keys.append(self.gpa, rk);
                try vals.append(self.gpa, rv);
            }
        }
        const sorted_set = self.env.pool.mk_set(keys.items) catch return error.EvalFailed;
        var skeys: std.ArrayList(ValueId) = .empty;
        defer skeys.deinit(self.gpa);
        if (!try collect_small_set(self.gpa, self.env, sorted_set, max_fcn_dom, &skeys)) {
            return error.Unsupported;
        }
        var svals: [max_fcn_dom]SymValId = undefined;
        for (skeys.items, 0..) |sk, i| {
            const idx = self.find_in_sorted_keys(keys.items, sk) orelse return error.Unsupported;
            svals[i] = vals.items[idx];
        }
        const combined = try self.mk_fcn_canon(skeys.items, svals[0..skeys.items.len]);
        self.set_val_def(combined, comb_def);
        try self.vstack.append(self.gpa, combined);
    }

    fn append_fcn_entries(
        self: *Lowerer,
        fid: SymValId,
        keys: *std.ArrayList(ValueId),
        vals: *std.ArrayList(SymValId),
    ) SymError!void {
        assert(fid < self.vals.items.len and keys.items.len == vals.items.len);
        assert(self.env.frozen);
        switch (self.vals.items[fid]) {
            .tuple_v => |t| for (0..t.len) |i| {
                const kv = self.env.pool.mk_int_in(.perm, @intCast(i + 1)) catch
                    return error.EvalFailed;
                try keys.append(self.gpa, kv);
                try vals.append(self.gpa, self.val_ids.items[t.start + i]);
            },
            .record_v => |r| for (0..r.len) |i| {
                const fl = self.fields.items[r.start + i];
                const sv = self.env.pool.mk_str(fl.name) catch return error.EvalFailed;
                const perm = self.env.pool.promote(sv) catch return error.EvalFailed;
                try keys.append(self.gpa, perm);
                try vals.append(self.gpa, fl.val);
            },
            .fcn_v => |fc| for (0..fc.len) |i| {
                const ent = self.fcn_entries.items[fc.start + i];
                try keys.append(self.gpa, ent.key);
                try vals.append(self.gpa, ent.val);
            },
            else => return error.Unsupported,
        }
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
        assert(self.frames.items.len > 0);
        const f = &self.frames.items[self.frames.items.len - 1];
        const fd = self.env.node(f.node).fcn_def;
        const b0 = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds)[0];
        const vname = self.env.str_ids(b0.names)[0];
        if (f.step == 0) {
            const dom_id = self.vstack.pop().?;
            f.def_lit = self.get_val_def(dom_id);
            const qstart = (try self.push_const_quant_domain(dom_id)) orelse
                return error.Unsupported;
            self.enter_domain_frame(f, qstart, @intCast(self.quant_vals.items.len - qstart));
        }
        if (try self.push_next_domain_bind(f, vname, fd.body)) return;
        const qstart = f.a;
        const qlen = f.b;
        const base = f.c;
        const dom_def = f.def_lit;
        _ = self.frames.pop();
        const dom = self.quant_vals.items[qstart..][0..qlen];
        const vals_slice = self.vstack.items[base..];
        assert(vals_slice.len == qlen);
        const vals_def = try self.combine_defs(vals_slice);
        const built = try self.mk_fcn_canon(dom, vals_slice);
        self.set_val_def(built, try self.solver.mk_and(&.{ dom_def, vals_def }));
        self.pop_quant_domain(qstart);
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
        assert(self.val_defs.items.len == self.vals.items.len);
        if (self.vals.items[rec_id] != .record_v) return error.Unsupported;
        const r = self.vals.items[rec_id].record_v;
        for (0..r.len) |i| {
            const fld = self.fields.items[r.start + i];
            if (fld.name == f.a) {
                const out = try self.with_extra_def(fld.val, self.get_val_def(rec_id));
                try self.vstack.append(self.gpa, out);
                return;
            }
        }
        return error.Unsupported;
    }

    fn step_fcn_apply(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(self.env.node(f.node) == .fcn_apply);
        const fa = self.env.node(f.node).fcn_apply;
        const args = self.env.node_ids(fa.args);
        if (f.step < args.len) {
            const nid = args[f.step];
            f.step += 1;
            const fc = f.*;
            try self.push_eval(nid, fc.env, fc.bind, .both, fc.primed);
            return;
        }
        const base = f.a;
        _ = self.frames.pop();
        const fcn_id = self.vstack.items[base];
        const key_id = if (args.len == 1)
            self.vstack.items[base + 1]
        else blk: {
            const kdef = try self.combine_defs(self.vstack.items[base + 1 ..]);
            const start: u32 = @intCast(self.val_ids.items.len);
            try self.val_ids.appendSlice(self.gpa, self.vstack.items[base + 1 ..]);
            const range: Range = .{ .start = start, .len = @intCast(args.len) };
            const kv = try self.add_val(.{ .tuple_v = range });
            self.set_val_def(kv, kdef);
            break :blk kv;
        };
        self.vstack.items.len = base;
        try self.vstack.append(self.gpa, try self.encode_fcn_apply(fcn_id, key_id));
    }

    fn encode_tuple_apply(
        self: *Lowerer,
        fcn_id: SymValId,
        t: Range,
        key_id: SymValId,
    ) SymError!SymValId {
        assert(fcn_id < self.vals.items.len and key_id < self.vals.items.len);
        assert(self.vals.items[fcn_id] == .tuple_v);
        if (t.len == 0 or self.vals.items[key_id] != .int_v) return error.Unsupported;
        const base_def = try self.combine_defs(&.{ fcn_id, key_id });
        const k = self.vals.items[key_id].int_v;
        if (k.len == 0) {
            if (k.offset < 1 or k.offset > t.len) {
                const dummy = try self.alloc_fresh_like(self.val_ids.items[t.start]);
                self.set_val_def(dummy, smt.lit_false);
                return dummy;
            }
            const elem = self.val_ids.items[t.start + @as(usize, @intCast(k.offset - 1))];
            return self.with_extra_def(elem, base_def);
        }
        var acc = try self.alloc_fresh_like(self.val_ids.items[t.start]);
        var acc_def: smt.Lit = smt.lit_false;
        var i: usize = t.len;
        while (i > 0) {
            i -= 1;
            const elem = self.val_ids.items[t.start + i];
            const cond = try self.solver.mk_eq(self.lin_slice(k), k.offset, &.{}, @intCast(i + 1));
            acc = try self.encode_ite(cond, elem, acc);
            acc_def = try self.solver.mk_ite_bool(cond, self.get_val_def(elem), acc_def);
        }
        const out = try self.add_val(self.vals.items[acc]);
        self.set_val_def(out, try self.solver.mk_and(&.{ base_def, acc_def }));
        return out;
    }

    fn encode_record_apply(
        self: *Lowerer,
        fcn_id: SymValId,
        r: Range,
        key_id: SymValId,
    ) SymError!SymValId {
        assert(fcn_id < self.vals.items.len and key_id < self.vals.items.len);
        assert(self.vals.items[fcn_id] == .record_v);
        if (r.len == 0 or self.vals.items[key_id] != .enum_v) return error.Unsupported;
        const base_def = try self.combine_defs(&.{ fcn_id, key_id });
        var acc = try self.alloc_fresh_like(self.fields.items[r.start].val);
        var acc_def: smt.Lit = smt.lit_false;
        var i: usize = r.len;
        while (i > 0) {
            i -= 1;
            const fld = self.fields.items[r.start + i];
            const sv = self.env.pool.mk_str(fld.name) catch return error.EvalFailed;
            const code = try self.enums.intern_val(self.gpa, self.env, sv);
            const ev = self.vals.items[key_id].enum_v;
            const cond = try self.encode_enum_eq(ev, .{ .constant = code });
            acc = try self.encode_ite(cond, fld.val, acc);
            acc_def = try self.solver.mk_ite_bool(cond, self.get_val_def(fld.val), acc_def);
        }
        const out = try self.add_val(self.vals.items[acc]);
        self.set_val_def(out, try self.solver.mk_and(&.{ base_def, acc_def }));
        return out;
    }

    fn encode_map_apply(
        self: *Lowerer,
        fcn_id: SymValId,
        f: Range,
        key_id: SymValId,
    ) SymError!SymValId {
        assert(fcn_id < self.vals.items.len and key_id < self.vals.items.len);
        assert(self.vals.items[fcn_id] == .fcn_v);
        if (f.len == 0) return error.Unsupported;
        const base_def = try self.combine_defs(&.{ fcn_id, key_id });
        var acc = try self.alloc_fresh_like(self.fcn_entries.items[f.start].val);
        var acc_def: smt.Lit = smt.lit_false;
        var i: usize = f.len;
        while (i > 0) {
            i -= 1;
            const ent = self.fcn_entries.items[f.start + i];
            const ksym = try self.sym_from_const_value(ent.key);
            const cond = try self.encode_eq(key_id, ksym);
            acc = try self.encode_ite(cond, ent.val, acc);
            acc_def = try self.solver.mk_ite_bool(cond, self.get_val_def(ent.val), acc_def);
        }
        const out = try self.add_val(self.vals.items[acc]);
        self.set_val_def(out, try self.solver.mk_and(&.{ base_def, acc_def }));
        return out;
    }

    fn encode_fcn_apply(self: *Lowerer, fcn_id: SymValId, key_id: SymValId) SymError!SymValId {
        assert(fcn_id < self.vals.items.len and key_id < self.vals.items.len);
        assert(self.val_defs.items.len == self.vals.items.len);
        return switch (self.vals.items[fcn_id]) {
            .tuple_v => |t| self.encode_tuple_apply(fcn_id, t, key_id),
            .record_v => |r| self.encode_record_apply(fcn_id, r, key_id),
            .fcn_v => |f| self.encode_map_apply(fcn_id, f, key_id),
            else => error.Unsupported,
        };
    }

    fn step_except(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(self.env.node(f.node) == .except);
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
        if (path.len == 0 or path.len > max_except_path) return error.Unsupported;
        if (f.step == 0) return self.step_except_keys(f, path, upd.value);
        try self.step_except_apply(f, path);
    }

    fn step_except_keys(
        self: *Lowerer,
        f: *Frame,
        path: []const ast.ExceptPathElem,
        val_node: NodeId,
    ) SymError!void {
        assert(f.step == 0 and path.len >= 1 and path.len <= max_except_path);
        if (f.c == 0) {
            f.b = @intCast(self.except_keys.items.len);
        } else if (!path[f.c - 1].is_field) {
            try self.except_keys.append(self.gpa, self.vstack.pop().?);
        }
        while (f.c < path.len) {
            const pe = path[f.c];
            f.c += 1;
            if (pe.is_field) {
                try self.except_keys.append(self.gpa, invalid);
            } else {
                const fc = f.*;
                try self.push_eval(pe.key_node, fc.env, fc.bind, .both, fc.primed);
                return;
            }
        }
        const keys = self.except_keys.items[f.b..][0..path.len];
        const base_id = self.vstack.items[self.vstack.items.len - 1];
        const old_at = (try self.read_except_path_leaf(base_id, path, keys)) orelse {
            self.except_keys.items.len = f.b;
            f.a += 1;
            f.c = 0;
            return;
        };
        const bhead = try self.push_bind(.{
            .kind = .val,
            .name = eval.at_name,
            .next = f.bind,
            .a = old_at,
        });
        f.step = 1;
        const fc = f.*;
        try self.push_eval(val_node, fc.env, bhead, .both, fc.primed);
    }

    fn read_except_path_leaf(
        self: *Lowerer,
        base_id: SymValId,
        path: []const ast.ExceptPathElem,
        keys: []const SymValId,
    ) SymError!?SymValId {
        assert(path.len == keys.len and path.len >= 1);
        assert(base_id < self.vals.items.len);
        var cur = base_id;
        for (path, keys) |pe, key_id| {
            if (pe.is_field) {
                cur = self.lookup_record_field(cur, pe.field_name) orelse return null;
            } else {
                cur = try self.encode_fcn_apply(cur, key_id);
            }
        }
        return cur;
    }

    fn step_except_apply(
        self: *Lowerer,
        f: *Frame,
        path: []const ast.ExceptPathElem,
    ) SymError!void {
        assert(f.step == 1);
        assert(path.len >= 1 and path.len <= max_except_path);
        const new_val = self.vstack.pop().?;
        const base_id = self.vstack.pop().?;
        const keys = self.except_keys.items[f.b..][0..path.len];
        var subs: [max_except_path]SymValId = undefined;
        subs[0] = base_id;
        for (0..path.len - 1) |i| {
            const pe = path[i];
            if (pe.is_field) {
                subs[i + 1] = self.lookup_record_field(subs[i], pe.field_name) orelse {
                    self.except_keys.items.len = f.b;
                    try self.vstack.append(self.gpa, base_id);
                    f.a += 1;
                    f.c = 0;
                    f.step = 0;
                    return;
                };
            } else {
                subs[i + 1] = try self.encode_fcn_apply(subs[i], keys[i]);
            }
        }
        var acc = new_val;
        var d: usize = path.len;
        while (d > 0) {
            d -= 1;
            const pe = path[d];
            acc = if (pe.is_field)
                try self.update_record_field(subs[d], pe.field_name, acc)
            else
                try self.update_fcn_key(subs[d], keys[d], acc);
        }
        self.except_keys.items.len = f.b;
        try self.vstack.append(self.gpa, acc);
        f.a += 1;
        f.c = 0;
        f.step = 0;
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
        assert(new_val < self.vals.items.len);
        if (self.vals.items[rec_id] != .record_v) return error.Unsupported;
        const r = self.vals.items[rec_id].record_v;
        const start: u32 = @intCast(self.fields.items.len);
        try self.fields.ensureUnusedCapacity(self.gpa, r.len);
        var has_fld = false;
        for (0..r.len) |i| {
            const fld = self.fields.items[r.start + i];
            const hit = fld.name == name;
            if (hit) has_fld = true;
            self.fields.appendAssumeCapacity(.{
                .name = fld.name,
                .val = if (hit) new_val else fld.val,
            });
        }
        const out = try self.add_val(.{ .record_v = .{ .start = start, .len = r.len } });
        const d = if (has_fld)
            try self.combine_defs(&.{ rec_id, new_val })
        else
            self.get_val_def(rec_id);
        self.set_val_def(out, d);
        return out;
    }

    fn update_fcn_key(
        self: *Lowerer,
        base_id: SymValId,
        key_id: SymValId,
        new_val: SymValId,
    ) SymError!SymValId {
        assert(base_id < self.vals.items.len and key_id < self.vals.items.len);
        assert(new_val < self.vals.items.len);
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
        assert(base_id < self.vals.items.len);
        if (t.len == 0) return self.with_extra_def(base_id, self.get_val_def(key_id));
        if (t.len > max_fcn_dom) return error.Unsupported;
        var kids: [max_fcn_dom]SymValId = undefined;
        var slots_def = try self.combine_defs(&.{ base_id, key_id });
        const new_def = self.get_val_def(new_val);
        for (0..t.len) |i| {
            const old = self.val_ids.items[t.start + i];
            if (self.vals.items[key_id] == .int_v) {
                const k = self.vals.items[key_id].int_v;
                const pos: i128 = @intCast(i + 1);
                const cond = try self.solver.mk_eq(self.lin_slice(k), k.offset, &.{}, pos);
                kids[i] = try self.encode_ite(cond, new_val, old);
                const sd = try self.solver.mk_ite_bool(cond, new_def, self.get_val_def(old));
                slots_def = try self.solver.mk_and(&.{ slots_def, sd });
            } else {
                kids[i] = old;
            }
        }
        const start: u32 = @intCast(self.val_ids.items.len);
        try self.val_ids.appendSlice(self.gpa, kids[0..t.len]);
        const out = try self.add_val(.{ .tuple_v = .{ .start = start, .len = t.len } });
        self.set_val_def(out, slots_def);
        return out;
    }

    fn update_record_key(
        self: *Lowerer,
        base_id: SymValId,
        r: Range,
        key_id: SymValId,
        new_val: SymValId,
    ) SymError!SymValId {
        assert(key_id < self.vals.items.len and new_val < self.vals.items.len);
        assert(base_id < self.vals.items.len);
        if (r.len == 0) return self.with_extra_def(base_id, self.get_val_def(key_id));
        if (r.len > max_fcn_dom) return error.Unsupported;
        var flds: [max_fcn_dom]SymField = undefined;
        var slots_def = try self.combine_defs(&.{ base_id, key_id });
        const new_def = self.get_val_def(new_val);
        for (0..r.len) |i| {
            const fld = self.fields.items[r.start + i];
            if (self.vals.items[key_id] == .enum_v) {
                const sv = self.env.pool.mk_str(fld.name) catch return error.EvalFailed;
                const code = try self.enums.intern_val(self.gpa, self.env, sv);
                const cond = try self.encode_enum_eq(
                    self.vals.items[key_id].enum_v,
                    .{ .constant = code },
                );
                flds[i] = .{ .name = fld.name, .val = try self.encode_ite(cond, new_val, fld.val) };
                const sd = try self.solver.mk_ite_bool(cond, new_def, self.get_val_def(fld.val));
                slots_def = try self.solver.mk_and(&.{ slots_def, sd });
            } else {
                flds[i] = fld;
            }
        }
        const start: u32 = @intCast(self.fields.items.len);
        try self.fields.appendSlice(self.gpa, flds[0..r.len]);
        const out = try self.add_val(.{ .record_v = .{ .start = start, .len = r.len } });
        self.set_val_def(out, slots_def);
        return out;
    }

    fn update_map_key(
        self: *Lowerer,
        base_id: SymValId,
        f: Range,
        key_id: SymValId,
        new_val: SymValId,
    ) SymError!SymValId {
        assert(key_id < self.vals.items.len and new_val < self.vals.items.len);
        assert(base_id < self.vals.items.len);
        if (f.len == 0) return self.with_extra_def(base_id, self.get_val_def(key_id));
        if (f.len > max_fcn_dom) return error.Unsupported;
        var ents: [max_fcn_dom]SymFcnEntry = undefined;
        var slots_def = try self.combine_defs(&.{ base_id, key_id });
        const new_def = self.get_val_def(new_val);
        for (0..f.len) |i| {
            const ent = self.fcn_entries.items[f.start + i];
            const ksym = try self.sym_from_const_value(ent.key);
            const cond = try self.encode_eq(key_id, ksym);
            ents[i] = .{ .key = ent.key, .val = try self.encode_ite(cond, new_val, ent.val) };
            const sd = try self.solver.mk_ite_bool(cond, new_def, self.get_val_def(ent.val));
            slots_def = try self.solver.mk_and(&.{ slots_def, sd });
        }
        const start: u32 = @intCast(self.fcn_entries.items.len);
        try self.fcn_entries.appendSlice(self.gpa, ents[0..f.len]);
        const out = try self.add_val(.{ .fcn_v = .{ .start = start, .len = f.len } });
        self.set_val_def(out, slots_def);
        return out;
    }

    fn step_domain(self: *Lowerer) SymError!void {
        _ = self.frames.pop();
        const v = self.vstack.pop().?;
        assert(v < self.vals.items.len);
        assert(self.val_defs.items.len == self.vals.items.len);
        const vdef = self.get_val_def(v);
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
        self.set_val_def(out, vdef);
        try self.vstack.append(self.gpa, out);
    }

    // -------------------------------------------------------------- Quantifiers (finite & Skolem)

    const QuantSlot = struct {
        bound: ast.Bound,
        name_idx: u32,
        total_slots: u32,
    };

    fn quant_slot_info(self: *const Lowerer, bounds_r: ast.RangeSlice, slot: u32) ?QuantSlot {
        assert(slot < 32);
        assert(self.env.frozen);
        const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
        var total: u32 = 0;
        var found_b: ?ast.Bound = null;
        var found_ni: u32 = 0;
        for (bs) |b| {
            if (b.set_node == invalid or b.names.len == 0) return null;
            const slots: u32 = if (b.is_tuple) 1 else b.names.len;
            if (slot >= total and slot < total + slots) {
                found_b = b;
                found_ni = slot - total;
            }
            total += slots;
        }
        if (total == 0 or total > 16) return null;
        const fb = found_b orelse return null;
        return .{ .bound = fb, .name_idx = found_ni, .total_slots = total };
    }

    fn eval_quant(self: *Lowerer, q: anytype, f: Frame) SymError!void {
        assert(f.env < self.env.cells.items.len);
        assert(f.node != invalid);
        try self.push_quant_slot(q.is_forall, q.bounds, f, 0);
    }

    fn push_quant_slot(
        self: *Lowerer,
        is_forall: bool,
        bounds_r: ast.RangeSlice,
        f: Frame,
        slot: u32,
    ) SymError!void {
        assert(f.node != invalid and f.env < self.env.cells.items.len);
        assert(self.quant_vals.items.len == self.quant_bits.items.len);
        const info = self.quant_slot_info(bounds_r, slot) orelse return error.Unsupported;
        const can_skolem = !info.bound.is_tuple and
            ((!is_forall and f.pol == .pos) or (is_forall and f.pol == .neg));
        try self.push_frame(.{
            .kind = if (can_skolem) .quant_skolem_step else .quant_finite_step,
            .node = f.node,
            .env = f.env,
            .bind = f.bind,
            .pol = f.pol,
            .primed = f.primed,
            .step = 0,
            .c = @intCast(self.vstack.items.len),
            .d = slot,
            .def_lit = f.def_lit,
        });
        try self.push_eval(info.bound.set_node, f.env, f.bind, .both, f.primed);
    }

    fn bind_quant_slot(
        self: *Lowerer,
        info: QuantSlot,
        val_id: SymValId,
        prev_bind: u32,
    ) SymError!u32 {
        assert(val_id < self.vals.items.len);
        assert(info.total_slots >= 1);
        const names = self.env.str_ids(info.bound.names);
        if (!info.bound.is_tuple) {
            return self.push_bind(.{
                .kind = .val,
                .name = names[info.name_idx],
                .next = prev_bind,
                .a = val_id,
            });
        }
        if (self.vals.items[val_id] != .tuple_v) return error.Unsupported;
        const tv = self.vals.items[val_id].tuple_v;
        if (tv.len != names.len) return error.Unsupported;
        var bhead = prev_bind;
        for (names, 0..) |nm, i| {
            bhead = try self.push_bind(.{
                .kind = .val,
                .name = nm,
                .next = bhead,
                .a = self.val_ids.items[tv.start + i],
            });
        }
        return bhead;
    }

    fn step_quant_finite(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(self.env.node(f.node) == .quant);
        const q = self.env.node(f.node).quant;
        const info = self.quant_slot_info(q.bounds, f.d) orelse return error.Unsupported;
        if (f.step == 0) {
            const set_id = self.vstack.pop().?;
            const sdef = self.get_val_def(set_id);
            f.def_lit = if (f.def_lit == smt.lit_true)
                sdef
            else
                try self.solver.mk_and(&.{ f.def_lit, sdef });
            const qstart: u32 = @intCast(self.quant_vals.items.len);
            if (!try self.extract_fin_domain(set_id, &self.quant_vals, &self.quant_bits)) {
                return error.Unsupported;
            }
            const qlen: u32 = @intCast(self.quant_vals.items.len - qstart);
            if (qlen > max_quant_expand) return error.Unsupported;
            f.a = qstart;
            f.b = qlen;
            f.step = 1;
            f.c = @intCast(self.vstack.items.len);
        }
        const idx = f.step - 1;
        if (idx < f.b) {
            const bit = self.quant_bits.items[f.a + idx];
            f.step += 1;
            if (bit == smt.lit_false) {
                const triv = if (q.is_forall) smt.lit_true else smt.lit_false;
                try self.vstack.append(self.gpa, try self.mk_bool_val(triv));
                return;
            }
            const ksym = try self.sym_from_const_value(self.quant_vals.items[f.a + idx]);
            const bhead = try self.bind_quant_slot(info, ksym, f.bind);
            var next_f = f.*;
            next_f.bind = bhead;
            next_f.def_lit = smt.lit_true;
            if (f.d + 1 < info.total_slots) {
                try self.push_quant_slot(q.is_forall, q.bounds, next_f, f.d + 1);
            } else {
                try self.push_eval(q.body, next_f.env, bhead, next_f.pol, next_f.primed);
            }
            return;
        }
        try self.finish_quant_finite(q.is_forall);
    }

    fn finish_quant_finite(self: *Lowerer, is_forall: bool) SymError!void {
        const f = self.frames.pop().?;
        assert(f.c <= self.vstack.items.len and f.a <= self.quant_vals.items.len);
        assert(self.quant_vals.items.len == self.quant_bits.items.len);
        self.lit_scratch.clearRetainingCapacity();
        var acc_def = f.def_lit;
        for (self.vstack.items[f.c..], 0..) |vid, i| {
            if (self.vals.items[vid] != .bool_v) return error.Unsupported;
            const body_lit = self.vals.items[vid].bool_v;
            const bit = self.quant_bits.items[f.a + i];
            const bdef = self.get_val_def(vid);
            if (bdef != smt.lit_true) {
                acc_def = try self.solver.mk_and(&.{ acc_def, try self.solver.mk_imp(bit, bdef) });
            }
            const eff = if (bit == smt.lit_true)
                body_lit
            else if (is_forall)
                try self.solver.mk_imp(bit, body_lit)
            else
                try self.solver.mk_and(&.{ bit, body_lit });
            try self.lit_scratch.append(self.gpa, eff);
        }
        self.pop_quant_domain(f.a);
        self.vstack.items.len = f.c;
        const out = if (is_forall)
            try self.solver.mk_and(self.lit_scratch.items)
        else
            try self.solver.mk_or(self.lit_scratch.items);
        try self.vstack.append(self.gpa, try self.mk_bool_val_def(out, acc_def));
    }

    fn step_quant_skolem(self: *Lowerer) SymError!void {
        assert(self.frames.items.len > 0);
        const f = &self.frames.items[self.frames.items.len - 1];
        assert(self.env.node(f.node) == .quant);
        const q = self.env.node(f.node).quant;
        const info = self.quant_slot_info(q.bounds, f.d) orelse return error.Unsupported;
        const vname = self.env.str_ids(info.bound.names)[info.name_idx];
        if (f.step == 0) {
            const set_id = self.vstack.pop().?;
            const sdef = self.get_val_def(set_id);
            f.def_lit = if (f.def_lit == smt.lit_true)
                sdef
            else
                try self.solver.mk_and(&.{ f.def_lit, sdef });
            const qstart: u32 = @intCast(self.quant_vals.items.len);
            if (try self.extract_fin_domain(set_id, &self.quant_vals, &self.quant_bits)) {
                const qlen: u32 = @intCast(self.quant_vals.items.len - qstart);
                if (self.vals.items[set_id] == .fin_set_v or qlen <= 16) {
                    f.kind = .quant_finite_step;
                    f.a = qstart;
                    f.b = qlen;
                    f.step = 1;
                    f.c = @intCast(self.vstack.items.len);
                    return;
                }
                self.pop_quant_domain(qstart);
            }
            const sk = try self.alloc_skolem_for_set(set_id);
            const dom_lit = try self.encode_in_set(sk, set_id);
            const bhead = try self.bind_quant_slot(info, sk, f.bind);
            f.a = sk;
            f.lit = dom_lit;
            f.step = 1;
            var next_f = f.*;
            next_f.bind = bhead;
            next_f.def_lit = smt.lit_true;
            if (f.d + 1 < info.total_slots) {
                try self.push_quant_slot(q.is_forall, q.bounds, next_f, f.d + 1);
            } else {
                try self.push_eval(q.body, next_f.env, bhead, next_f.pol, next_f.primed);
            }
            return;
        }
        try self.finish_quant_skolem(q.is_forall, vname);
    }

    fn finish_quant_skolem(self: *Lowerer, is_forall: bool, vname: StrId) SymError!void {
        const f = self.frames.pop().?;
        assert(f.a < self.vals.items.len and vname != invalid);
        assert(self.quant_vals.items.len == self.quant_bits.items.len);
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
        const bdef = self.get_val_def(body_v);
        const eff_def = if (bdef == smt.lit_true)
            f.def_lit
        else
            try self.solver.mk_and(&.{ f.def_lit, try self.solver.mk_imp(guard, bdef) });
        try self.vstack.append(self.gpa, try self.mk_bool_val_def(arm, eff_def));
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
        assert(it.node != invalid);
        assert(cur.len == self.env.var_count());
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
                if (self.last_def != smt.lit_true) return error.Unsupported;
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
        assert(it.node != invalid);
        assert(cur.len == self.env.var_count());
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
                    if (self.last_def != smt.lit_true) return error.Unsupported;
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
        assert(it.node != invalid);
        assert(cur.len == self.env.var_count());
        if (q.is_forall) return error.Unsupported;
        const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds);
        if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1 or bs[0].set_node == invalid) {
            return error.Unsupported;
        }
        const set_v = try self.lower_expr_with_bind(bs[0].set_node, it.env, it.bind, cur, .both);
        var dom: std.ArrayList(ValueId) = .empty;
        defer dom.deinit(self.gpa);
        if (try self.extract_const_domain(set_v, &dom) and dom.items.len <= max_quant_expand) {
            if (self.last_def != smt.lit_true) return error.Unsupported;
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

    fn consume_huge_exists_conj(
        self: *Lowerer,
        ci_node: NodeId,
        ci_env: u32,
        ci_bind: u32,
        cur: []const SymValId,
        assigned: []bool,
        dvar: smt.ArithVar,
        lbs: *std.ArrayList(SymValId),
        ubs: *std.ArrayList(SymValId),
        guards: *std.ArrayList(smt.Lit),
    ) SymError!void {
        assert(ci_node != invalid);
        assert(assigned.len == cur.len);
        const did_asgn = try self.try_consume_primed_assign(
            ci_node,
            ci_env,
            ci_bind,
            cur,
            assigned,
            guards,
            dvar,
            lbs,
            ubs,
        );
        if (did_asgn) return;
        if (self.node_has_prime(ci_node, ci_env, ci_bind)) return error.Unsupported;
        const ok = try self.try_extract_unit_bound(
            ci_node,
            ci_env,
            ci_bind,
            cur,
            dvar,
            lbs,
            ubs,
            guards,
        );
        if (!ok) return error.Unsupported;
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
        assert(set_v < self.vals.items.len);
        if (self.last_def != smt.lit_true) return error.Unsupported;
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
            try self.consume_huge_exists_conj(
                ci.node,
                ci.env,
                ci.bind,
                cur,
                assigned,
                dvar,
                &lbs,
                &ubs,
                &guards,
            );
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
        assert(self.vals.items.len < invalid);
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

    fn solver_vars_unchanged(self: *const Lowerer, na: usize, nb: usize, nc: usize) bool {
        assert(na <= self.solver.orig_vars.items.len);
        assert(nb <= self.solver.vals.items.len);
        return self.solver.orig_vars.items.len == na and
            self.solver.vals.items.len == nb and
            self.solver.clauses.items.len == nc;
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
        assert(cur.len == self.env.var_count());
        const na = self.solver.orig_vars.items.len;
        const nb = self.solver.vals.items.len;
        const nc = self.solver.clauses.items.len;
        const uses_d = self.expr_uses_var(n, env_id, bind_id, dvar);
        const e = self.env.node(n);
        if (e != .op) {
            if (uses_d) return false;
            const glit = try self.lower_pred_with_bind(n, env_id, bind_id, cur, .both);
            if (self.last_def != smt.lit_true) return false;
            try guards.append(self.gpa, glit);
            return true;
        }
        const k = e.op.kind;
        const args = self.env.node_ids(e.op.args);
        if (args.len == 2 and (k == .lt or k == .le or k == .gt or k == .ge or k == .eq)) {
            const lv = try self.lower_expr_with_bind(args[0], env_id, bind_id, cur, .both);
            const ldef = self.last_def;
            const rv = try self.lower_expr_with_bind(args[1], env_id, bind_id, cur, .both);
            if (ldef != smt.lit_true or self.last_def != smt.lit_true) return false;
            if (uses_d and !self.solver_vars_unchanged(na, nb, nc)) return false;
            if (self.vals.items[lv] != .int_v or self.vals.items[rv] != .int_v) {
                if (k != .eq or uses_d) return false;
                try guards.append(self.gpa, try self.encode_eq(lv, rv));
                return true;
            }
            const lv_i = self.vals.items[lv].int_v;
            const rv_i = self.vals.items[rv].int_v;
            const diff_id = try self.lin_add_sub(lv_i, rv_i, true);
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
        if (uses_d) return false;
        const glit = try self.lower_pred_with_bind(n, env_id, bind_id, cur, .both);
        if (self.last_def != smt.lit_true) return false;
        try guards.append(self.gpa, glit);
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
        assert(self.binds.items.len < invalid);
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
                .int_lit, .bool_lit, .str_lit => {},
                .ident => |id| if (id.module_alias == invalid) {
                    if (id.name == vname) return true;
                    if (bind_id != invalid) {
                        if (self.lookup_bind(bind_id, id.name)) |lb| {
                            if (lb.kind != .val) return true;
                        }
                    }
                },
                .op => |o| for (self.env.node_ids(o.args)) |a| {
                    if (sp >= stack.len) return true;
                    stack[sp] = a;
                    sp += 1;
                },
                .apply => |ap| {
                    if (ap.module_alias == invalid and bind_id != invalid and
                        self.lookup_bind(bind_id, ap.op_name) != null) return true;
                    for (self.env.node_ids(ap.args)) |a| {
                        if (sp >= stack.len) return true;
                        stack[sp] = a;
                        sp += 1;
                    }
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
        assert(root != invalid);
        assert(cur.len == self.env.var_count());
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
                null,
                null,
                null,
            );
            if (did_asgn) continue;
            if (self.node_has_prime(it.node, it.env, it.bind)) return error.Unsupported;
            const glit = try self.lower_pred_with_bind(it.node, it.env, it.bind, cur, .both);
            if (self.last_def != smt.lit_true) return error.Unsupported;
            try guards.append(self.gpa, glit);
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
        dvar_opt: ?smt.ArithVar,
        lbs_opt: ?*std.ArrayList(SymValId),
        ubs_opt: ?*std.ArrayList(SymValId),
    ) SymError!bool {
        assert(n != invalid and assigned.len == self.env.var_count());
        assert((dvar_opt == null) == (lbs_opt == null));
        const e = self.env.node(n);
        if (e != .op) return false;
        const args = self.env.node_ids(e.op.args);
        if (e.op.kind == .unchanged and args.len == 1) {
            var vars_buf: [64]u8 = undefined;
            const len = (self.env.resolve_unchanged_vars(args[0], env_id, &vars_buf) catch
                return error.Unsupported) orelse return error.Unsupported;
            for (vars_buf[0..len]) |vi| {
                if (assigned[vi]) return error.Unsupported;
                assigned[vi] = true;
            }
            return true;
        }
        if (e.op.kind == .eq and args.len == 2) {
            return self.try_consume_primed_eq(args, env_id, bind_id, cur, assigned, dvar_opt);
        }
        if (e.op.kind == .in_set and args.len == 2) {
            if (self.primed_var_index(args[0], env_id)) |vi| {
                if (self.node_has_prime(args[1], env_id, bind_id)) return error.Unsupported;
                if (assigned[vi]) return error.Unsupported;
                assigned[vi] = true;
                return try self.consume_primed_in_set(
                    args[1],
                    env_id,
                    bind_id,
                    cur,
                    guards,
                    dvar_opt,
                    lbs_opt,
                    ubs_opt,
                );
            }
        }
        return false;
    }

    fn try_consume_primed_eq(
        self: *Lowerer,
        args: []const NodeId,
        env_id: u32,
        bind_id: u32,
        cur: []const SymValId,
        assigned: []bool,
        dvar_opt: ?smt.ArithVar,
    ) SymError!bool {
        assert(args.len == 2);
        assert(assigned.len == self.env.var_count());
        const side: ?struct { vi: u32, rhs: NodeId } =
            if (self.primed_var_index(args[0], env_id)) |vi|
                .{ .vi = vi, .rhs = args[1] }
            else if (self.primed_var_index(args[1], env_id)) |vi|
                .{ .vi = vi, .rhs = args[0] }
            else
                null;
        const s = side orelse return false;
        if (self.node_has_prime(s.rhs, env_id, bind_id)) return error.Unsupported;
        if (assigned[s.vi]) return error.Unsupported;
        assigned[s.vi] = true;
        if (dvar_opt) |dvar| {
            if (self.expr_uses_var(s.rhs, env_id, bind_id, dvar)) {
                const na = self.solver.orig_vars.items.len;
                const nb = self.solver.vals.items.len;
                const nc = self.solver.clauses.items.len;
                _ = try self.lower_expr_with_bind(s.rhs, env_id, bind_id, cur, .both);
                if (self.last_def != smt.lit_true or !self.solver_vars_unchanged(na, nb, nc)) {
                    return error.Unsupported;
                }
            }
        }
        return true;
    }

    fn consume_primed_in_set(
        self: *Lowerer,
        set_node: NodeId,
        env_id: u32,
        bind_id: u32,
        cur: []const SymValId,
        guards: *std.ArrayList(smt.Lit),
        dvar_opt: ?smt.ArithVar,
        lbs_opt: ?*std.ArrayList(SymValId),
        ubs_opt: ?*std.ArrayList(SymValId),
    ) SymError!bool {
        assert(set_node != invalid and env_id < self.env.cells.items.len);
        assert((dvar_opt == null) == (ubs_opt == null));
        const na = self.solver.orig_vars.items.len;
        const nb = self.solver.vals.items.len;
        const nc = self.solver.clauses.items.len;
        const set_v = try self.lower_expr_with_bind(set_node, env_id, bind_id, cur, .both);
        if (self.last_def != smt.lit_true) return error.Unsupported;
        const dvar = dvar_opt orelse {
            try guards.append(self.gpa, try self.encode_set_nonempty(set_v));
            return true;
        };
        if (!self.expr_uses_var(set_node, env_id, bind_id, dvar)) {
            if (!self.solver_vars_unchanged(na, nb, nc)) return error.Unsupported;
            try guards.append(self.gpa, try self.encode_set_nonempty(set_v));
            return true;
        }
        if (!self.solver_vars_unchanged(na, nb, nc)) return error.Unsupported;
        if (self.vals.items[set_v] != .set_interval) return error.Unsupported;
        const iv = self.vals.items[set_v].set_interval;
        if (self.vals.items[iv.lo] != .int_v or self.vals.items[iv.hi] != .int_v) {
            return error.Unsupported;
        }
        const lo_i = self.vals.items[iv.lo].int_v;
        const hi_i = self.vals.items[iv.hi].int_v;
        const diff_id = try self.lin_add_sub(lo_i, hi_i, true);
        const diff = self.vals.items[diff_id].int_v;
        const dc = find_lin_coeff(self.lin_slice(diff), dvar);
        if (dc == 0) {
            const le = try self.solver.mk_le(self.lin_slice(diff), diff.offset, &.{}, 0);
            try guards.append(self.gpa, le);
            return true;
        }
        if (!try self.push_unit_bound(diff, dc, .le, dvar, lbs_opt.?, ubs_opt.?)) {
            return error.Unsupported;
        }
        return true;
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
        assert(node != invalid and env_id < self.env.cells.items.len);
        assert(self.val_defs.items.len == self.vals.items.len);
        const sv = try self.lower_expr_with_bind(node, env_id, bind_id, cur, pol);
        if (self.vals.items[sv] != .bool_v) return error.Unsupported;
        self.last_def = self.get_val_def(sv);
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
        assert(self.val_defs.items.len == self.vals.items.len);
        self.frames.clearRetainingCapacity();
        self.vstack.clearRetainingCapacity();
        self.active_defs.clearRetainingCapacity();
        self.quant_vals.clearRetainingCapacity();
        self.quant_bits.clearRetainingCapacity();
        self.cur_state = cur;
        self.nxt_state = null;
        self.record_skolems = false;
        self.last_def = smt.lit_true;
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
        assert(self.quant_vals.items.len == self.quant_bits.items.len);
        const out = self.vstack.pop().?;
        self.last_def = self.get_val_def(out);
        return out;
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
            .fin_set_v => |r| {
                var elems: std.ArrayList(ValueId) = .empty;
                defer elems.deinit(self.gpa);
                for (0..r.len) |i| {
                    const el = self.set_elems.items[r.start + i];
                    if (self.solver.model_bool(el.lit)) try elems.append(self.gpa, el.key);
                }
                const raw = self.env.pool.mk_set(elems.items) catch return error.EvalFailed;
                const perm = self.env.pool.promote(raw) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return error.EvalFailed,
                };
                try res.append(self.gpa, perm);
                return true;
            },
            .set_const => |sc| {
                try res.append(self.gpa, sc);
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
    var benv = g.env;
    for (bs) |b| {
        if (b.is_tuple or b.set_node == invalid) return null;
        for (env.str_ids(b.names)) |vname| {
            const wval = find_witness(witnesses, g.node, vname) orelse return null;
            const in_dom = try verify_witness_domain(env, b.set_node, benv, cur, nxt, wval);
            if (!in_dom) return .fail;
            benv = env.bind_const(benv, vname, wval) catch return .fail;
        }
    }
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
        assert(!self.solvers_ready);
        assert(self.env.frozen);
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
        defer inf.deinit();
        try inf.run();
        self.bmc = try Lowerer.init(self.gpa, self.env, &self.enums, &self.schemas);
        errdefer self.bmc.deinit();
        self.ind = try Lowerer.init(self.gpa, self.env, &self.enums, &self.schemas);
        self.solvers_ready = true;
    }

    const LitDef = struct { lit: smt.Lit, def: smt.Lit };

    fn conj_def_pair(low: *Lowerer, a: smt.Lit, b: smt.Lit) SymError!smt.Lit {
        assert(a < (1 << 31));
        assert(b < (1 << 31));
        if (a == smt.lit_false or b == smt.lit_false) return smt.lit_false;
        if (a == smt.lit_true) return b;
        if (b == smt.lit_true) return a;
        return low.solver.mk_and(&.{ a, b });
    }

    fn encode_init_pair(self: *Driver, low: *Lowerer, st: []const SymValId) SymError!LitDef {
        assert(st.len == self.env.var_count());
        assert(self.env.frozen);
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        var def_acc: smt.Lit = smt.lit_true;
        for (self.env.init_preds.items) |p| {
            const lit = try low.lower_pred(p.node, p.env, st, null, .pos, 0, true);
            def_acc = try conj_def_pair(low, def_acc, low.last_def);
            try conj.append(self.gpa, lit);
        }
        return .{ .lit = try low.solver.mk_and(conj.items), .def = def_acc };
    }

    fn encode_next_pair(
        self: *Driver,
        low: *Lowerer,
        cur: []const SymValId,
        nxt: []const SymValId,
        step: u32,
        record_skolems: bool,
    ) SymError!LitDef {
        assert(cur.len == self.env.var_count() and nxt.len == self.env.var_count());
        assert(self.env.frozen);
        if (self.env.actions.items.len == 0) return .{ .lit = smt.lit_false, .def = smt.lit_true };
        var disj: std.ArrayList(smt.Lit) = .empty;
        defer disj.deinit(self.gpa);
        var def_acc: smt.Lit = smt.lit_true;
        for (self.env.actions.items) |a| {
            const lit = try low.lower_pred(a.node, a.env, cur, nxt, .pos, step, record_skolems);
            def_acc = try conj_def_pair(low, def_acc, low.last_def);
            try disj.append(self.gpa, lit);
        }
        return .{ .lit = try low.solver.mk_or(disj.items), .def = def_acc };
    }

    /// Lowers each of `preds` over (`cur`, `nxt`) and returns (conjunction, conjoined defs).
    fn conj_pred_pair(
        gpa: Allocator,
        low: *Lowerer,
        preds: []const eval.Pred,
        cur: []const SymValId,
        nxt: ?[]const SymValId,
    ) SymError!LitDef {
        assert(cur.len == low.env.var_count());
        assert(nxt == null or nxt.?.len == low.env.var_count());
        if (preds.len == 0) return .{ .lit = smt.lit_true, .def = smt.lit_true };
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(gpa);
        var def_acc: smt.Lit = smt.lit_true;
        for (preds) |p| {
            const lit = try low.lower_pred(p.node, p.env, cur, nxt, .pos, 0, false);
            def_acc = try conj_def_pair(low, def_acc, low.last_def);
            try conj.append(gpa, lit);
        }
        return .{ .lit = try low.solver.mk_and(conj.items), .def = def_acc };
    }

    fn encode_constraints_pair(
        self: *Driver,
        low: *Lowerer,
        st: []const SymValId,
    ) SymError!LitDef {
        assert(st.len == self.env.var_count());
        assert(self.env.frozen);
        return conj_pred_pair(self.gpa, low, self.env.constraints.items, st, null);
    }

    fn encode_action_constraints_pair(
        self: *Driver,
        low: *Lowerer,
        cur: []const SymValId,
        nxt: []const SymValId,
    ) SymError!LitDef {
        assert(cur.len == self.env.var_count() and nxt.len == self.env.var_count());
        assert(self.env.frozen);
        return conj_pred_pair(self.gpa, low, self.env.action_constraints.items, cur, nxt);
    }

    fn encode_all_invs_pos(self: *Driver, low: *Lowerer, st: []const SymValId) SymError!smt.Lit {
        assert(st.len == self.env.var_count());
        assert(self.env.frozen);
        if (self.env.invariants.items.len == 0) return smt.lit_true;
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (self.env.invariants.items) |p| {
            const lit = try low.lower_pred(p.node, p.env, st, null, .pos, 0, false);
            try conj.append(self.gpa, try low.solver.mk_and(&.{ lit, low.last_def }));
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
        assert(self.env.frozen);
        used_skolem_out.* = false;
        if (self.env.invariants.items.len == 0) return smt.lit_false;
        var disj: std.ArrayList(smt.Lit) = .empty;
        defer disj.deinit(self.gpa);
        for (self.env.invariants.items) |p| {
            const lit = try low.lower_pred(p.node, p.env, st, null, .neg, 0, false);
            const eff = try low.solver.mk_and(&.{ lit, low.last_def });
            if (low.used_skolem) used_skolem_out.* = true;
            try disj.append(self.gpa, smt.neg(eff));
        }
        return low.solver.mk_or(disj.items);
    }

    fn check_bmc_def(
        self: *Driver,
        def_lit: smt.Lit,
        phase: []const u8,
        k: u32,
    ) SymError!?types.CheckResult {
        assert(def_lit < (1 << 31));
        assert(phase.len > 0);
        if (def_lit == smt.lit_true) return null;
        return switch (try self.bmc.solver.solve(&.{smt.neg(def_lit)})) {
            .unsat => null,
            .sat => error.EvalFailed,
            .unknown => try self.unknown_result(phase, k),
        };
    }

    fn run(self: *Driver) SymError!types.CheckResult {
        assert(self.solvers_ready);
        assert(self.env.frozen);
        const s0_bmc = try self.bmc.alloc_state(self.var_schemas);
        try self.bmc_states.append(self.gpa, s0_bmc);
        const init_p = try self.encode_init_pair(&self.bmc, s0_bmc);
        if (try self.check_bmc_def(init_p.def, "initial predicate definedness", 0)) |res| {
            return res;
        }
        try self.bmc.solver.assert_lit(init_p.lit);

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
        assert(self.solvers_ready);
        if (k > 0) {
            const prev = self.bmc_states.items[k - 1];
            const cp = try self.encode_constraints_pair(&self.bmc, prev);
            if (try self.check_bmc_def(cp.def, "CONSTRAINT definedness", k)) |res| return res;
            try self.bmc.solver.assert_lit(cp.lit);
            if (k > 1) {
                const acp = try self.encode_action_constraints_pair(
                    &self.bmc,
                    self.bmc_states.items[k - 2],
                    prev,
                );
                if (try self.check_bmc_def(acp.def, "ACTION_CONSTRAINT definedness", k)) |r| {
                    return r;
                }
                try self.bmc.solver.assert_lit(acp.lit);
            }
            const sk = try self.bmc.alloc_state(self.var_schemas);
            try self.bmc_states.append(self.gpa, sk);
            const np = try self.encode_next_pair(&self.bmc, prev, sk, k, true);
            if (try self.check_bmc_def(np.def, "next-state definedness", k)) |res| return res;
            try self.bmc.solver.assert_lit(np.lit);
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
            const c_ok = try self.encode_constraints_pair(&self.bmc, cur);
            if (try self.check_bmc_def(c_ok.def, "CONSTRAINT definedness", k)) |res| return res;
            const ac_ok: LitDef = if (k > 0) blk: {
                const prev_s = self.bmc_states.items[k - 1];
                break :blk try self.encode_action_constraints_pair(&self.bmc, prev_s, cur);
            } else .{ .lit = smt.lit_true, .def = smt.lit_true };
            if (try self.check_bmc_def(ac_ok.def, "ACTION_CONSTRAINT definedness", k)) |res| {
                return res;
            }
            const dead_k = try self.bmc.solver.mk_and(&.{ c_ok.lit, ac_ok.lit, smt.neg(en) });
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
        assert(self.solvers_ready);
        const sk = self.ind_states.items[k];
        try self.ind.solver.assert_lit(try self.encode_all_invs_pos(&self.ind, sk));
        const cp_sk = try self.encode_constraints_pair(&self.ind, sk);
        try self.ind.solver.assert_lit(try conj_def_pair(&self.ind, cp_sk.lit, cp_sk.def));
        if (self.check_deadlock) {
            try self.ind.solver.assert_lit(try self.ind.encode_next_enabled(sk));
        }
        var pre_def: smt.Lit = smt.lit_true;
        if (k > 0) {
            const ac_sk = try self.encode_action_constraints_pair(
                &self.ind,
                self.ind_states.items[k - 1],
                sk,
            );
            pre_def = ac_sk.def;
            try self.ind.solver.assert_lit(ac_sk.lit);
            // Simple-path distinctness: s_i != s_k for all 0 <= i < k.
            for (0..k) |i| {
                const eq = try self.ind.encode_state_eq(self.ind_states.items[i], sk);
                try self.ind.solver.assert_lit(smt.neg(eq));
            }
        }
        const sn = try self.ind.alloc_state(self.var_schemas);
        try self.ind_states.append(self.gpa, sn);
        const np = try self.encode_next_pair(&self.ind, sk, sn, k, false);
        var used_sk = false;
        const bad_inv = try self.encode_any_inv_viol(&self.ind, sn, &used_sk);
        const c_sn = try self.encode_constraints_pair(&self.ind, sn);
        const ac_sn = try self.encode_action_constraints_pair(&self.ind, sk, sn);
        const pre_step_def = try conj_def_pair(&self.ind, pre_def, np.def);
        const post_def = try conj_def_pair(&self.ind, c_sn.def, ac_sn.def);
        const bad_after = if (self.check_deadlock) blk: {
            const en = try self.ind.encode_next_enabled(sn);
            const bad_dl = try self.ind.solver.mk_and(&.{ c_sn.lit, ac_sn.lit, smt.neg(en) });
            break :blk try self.ind.solver.mk_or(&.{ bad_inv, bad_dl, smt.neg(post_def) });
        } else try self.ind.solver.mk_or(&.{ bad_inv, smt.neg(post_def) });
        const step_bad = try self.ind.solver.mk_and(&.{ np.lit, bad_after });
        const bad_next = try self.ind.solver.mk_or(&.{ smt.neg(pre_step_def), step_bad });

        switch (try self.ind.solver.solve(&.{bad_next})) {
            .unsat => return try self.proved_result(k),
            .sat => {
                try self.ind.solver.assert_lit(np.lit);
                return null;
            },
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
        assert(self.solvers_ready);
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
            return self.replay_mismatch(
                k,
                "deadlock verification failed concrete next-state replay",
            );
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

// ==================================================================== Inductive Invariant Prover

/// Classification of an explicit inductive invariant proof attempt (`--prove`).
pub const CtiTriage = enum(u8) {
    /// Both Initiation (`Init => Inv`) and Consecution (`Inv /\ Next => Inv'`) hold.
    proved,
    /// Initiation fails: a concrete initial state `s0` already violates an invariant.
    init_violated,
    /// Consecution fails with CTI `s0 -> s1` and `s0` is reachable from `Init` (real bug).
    reachable_bug,
    /// Consecution fails with CTI `s0 -> s1`, and `s0` is unreachable within explored radius
    /// (inductive invariant needs strengthening to exclude `s0`).
    unreachable_strengthen_inv,
    /// Solver budget, overflow, unsupported construct, or replay mismatch; never claims proof.
    unknown,

    pub fn label(self: CtiTriage) []const u8 {
        comptime assert(@typeInfo(CtiTriage).@"enum".field_names.len == 5);
        assert(@backingInt(self) < 5);
        return switch (self) {
            .proved => "proved",
            .init_violated => "init_violated",
            .reachable_bug => "reachable_bug",
            .unreachable_strengthen_inv => "unreachable_strengthen_inv",
            .unknown => "unknown",
        };
    }
};

/// Options controlling explicit inductive invariant proving (`prove_model`).
pub const ProveOptions = struct {
    /// Bounded reachability depth for automatic CTI triage (`Init ->* s0` up to `triage_depth`).
    triage_depth: u32 = 8,
    /// Format CTI post-state as diff against pre-state (`--diff-trace` compatible).
    diff_trace: bool = false,
    /// Optional SMT solver budget override (null uses default `smt.Budget{}`).
    smt_budget: ?smt.Budget = null,
    /// Optional list of root-module CONSTANT names treated as unbounded symbolic integer
    /// parameters constrained by root-module ASSUMEs instead of their concrete `.cfg` value.
    symbolic_int_consts: []const []const u8 = &.{},
    /// When true and triage classifies `.reachable_bug`, format the full trace `Init ->* s0 -> s1`.
    include_reach_trace: bool = true,
};

/// Concrete variable or symbolic parameter assignment (owned strings).
pub const VarBinding = struct {
    name: []u8,
    value: []u8,

    pub fn deinit(self: *VarBinding, gpa: Allocator) void {
        assert(self.name.len > 0);
        assert(self.value.len > 0);
        gpa.free(self.name);
        gpa.free(self.value);
        self.* = .{ .name = &.{}, .value = &.{} };
    }
};

/// Variable whose value changed between CTI pre-state `s0` and post-state `s1`.
pub const VarDiff = struct {
    name: []u8,
    before: []u8,
    after: []u8,

    pub fn deinit(self: *VarDiff, gpa: Allocator) void {
        assert(self.name.len > 0);
        assert(self.before.len > 0 and self.after.len > 0);
        gpa.free(self.name);
        gpa.free(self.before);
        gpa.free(self.after);
        self.* = .{ .name = &.{}, .before = &.{}, .after = &.{} };
    }
};

/// Concrete Counterexample-to-Induction (1-state for `.init_violated`, 2-state `s0 -> s1` for
/// Consecution failure), with structured state bindings, diff variables, and triage details.
pub const CtiResult = struct {
    violated_invariant: []u8,
    action_name: ?[]u8 = null,
    pre_state: []VarBinding = &.{},
    post_state: []VarBinding = &.{},
    diff_vars: []VarDiff = &.{},
    param_bindings: []VarBinding = &.{},
    reach_depth: ?u32 = null,
    triage_depth_explored: u32 = 0,
    unreachable_exact: bool = false,
    reach_trace_text: ?[]u8 = null,

    pub fn deinit(self: *CtiResult, gpa: Allocator) void {
        assert(self.violated_invariant.len > 0);
        assert(self.post_state.len == 0 or self.post_state.len == self.pre_state.len);
        gpa.free(self.violated_invariant);
        if (self.action_name) |a| gpa.free(a);
        free_bindings(gpa, self.pre_state);
        free_bindings(gpa, self.post_state);
        free_diffs(gpa, self.diff_vars);
        free_bindings(gpa, self.param_bindings);
        if (self.reach_trace_text) |t| gpa.free(t);
        self.* = .{ .violated_invariant = &.{} };
    }
};

fn free_bindings(gpa: Allocator, list: []VarBinding) void {
    assert(list.len < invalid);
    assert(@sizeOf(VarBinding) > 0);
    for (list) |*b| b.deinit(gpa);
    if (list.len > 0) gpa.free(list);
}

fn free_diffs(gpa: Allocator, list: []VarDiff) void {
    assert(list.len < invalid);
    assert(@sizeOf(VarDiff) > 0);
    for (list) |*d| d.deinit(gpa);
    if (list.len > 0) gpa.free(list);
}

/// Full structured outcome of `prove_model`.
pub const ProveResult = struct {
    triage: CtiTriage = .unknown,
    initiation_proved: bool = false,
    consecution_proved: bool = false,
    invariants_checked: u32 = 0,
    message: ?[]u8 = null,
    cti: ?CtiResult = null,
    trace_text: ?[]u8 = null,

    pub fn deinit(self: *ProveResult, gpa: Allocator) void {
        assert(!self.consecution_proved or self.initiation_proved);
        assert(self.triage != .proved or (self.initiation_proved and self.consecution_proved));
        if (self.message) |m| gpa.free(m);
        if (self.cti) |*c| c.deinit(gpa);
        if (self.trace_text) |t| gpa.free(t);
        self.* = .{};
    }

    /// Formats the inductive proof outcome and concrete CTI as human-readable text.
    pub fn format_text(
        self: *const ProveResult,
        gpa: Allocator,
        diff_trace: bool,
    ) error{OutOfMemory}![]u8 {
        assert(self.triage != .proved or (self.initiation_proved and self.consecution_proved));
        assert(!self.consecution_proved or self.initiation_proved);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try append_prove_text(gpa, &out, self, diff_trace);
        return out.toOwnedSlice(gpa);
    }

    /// Formats the inductive proof outcome as a single JSON object ready for `-json` output.
    pub fn format_json(self: *const ProveResult, gpa: Allocator) error{OutOfMemory}![]u8 {
        assert(self.triage != .proved or (self.initiation_proved and self.consecution_proved));
        assert(!self.consecution_proved or self.initiation_proved);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try append_prove_json(gpa, &out, self);
        return out.toOwnedSlice(gpa);
    }
};

fn append_prove_text(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    res: *const ProveResult,
    diff_trace: bool,
) error{OutOfMemory}!void {
    assert(out.items.len < invalid);
    assert(@backingInt(res.triage) < 5);
    const header = switch (res.triage) {
        .proved => "Inductive Proof (--prove): PROVED",
        .init_violated => "Inductive Proof (--prove): INITIATION VIOLATED",
        .reachable_bug => "Inductive Proof (--prove): REACHABLE BUG (CTI confirmed reachable)",
        .unreachable_strengthen_inv => "Inductive Proof (--prove): UNREACHABLE CTI",
        .unknown => "Inductive Proof (--prove): UNKNOWN",
    };
    try out.print(gpa, "{s}\n", .{header});
    if (res.message) |m| try out.print(gpa, "{s}\n", .{m});
    const cti = res.cti orelse return;
    try append_cti_text(gpa, out, &cti, res.triage, diff_trace);
}

fn append_cti_text(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    cti: *const CtiResult,
    triage: CtiTriage,
    diff_trace: bool,
) error{OutOfMemory}!void {
    assert(cti.violated_invariant.len > 0);
    assert(cti.post_state.len == 0 or cti.post_state.len == cti.pre_state.len);
    try out.print(gpa, "Violated invariant: {s}\n", .{cti.violated_invariant});
    if (cti.param_bindings.len > 0) {
        try out.appendSlice(gpa, "Parameters:\n");
        try append_bindings_text(gpa, out, cti.param_bindings);
    }
    if (triage == .init_violated) {
        try out.appendSlice(gpa, "State 1: <Initial predicate>\n");
        try append_bindings_text(gpa, out, cti.pre_state);
        return;
    }
    try out.appendSlice(gpa, "CTI Pre-State (s0):\n");
    try append_bindings_text(gpa, out, cti.pre_state);
    if (cti.action_name) |an| {
        try out.print(gpa, "CTI Post-State (s1) via <{s}>:\n", .{an});
    } else {
        try out.appendSlice(gpa, "CTI Post-State (s1):\n");
    }
    if (diff_trace) {
        try append_diffs_text(gpa, out, cti.diff_vars);
    } else {
        try append_bindings_text(gpa, out, cti.post_state);
    }
    try append_triage_footer(gpa, out, cti, triage);
}

fn append_triage_footer(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    cti: *const CtiResult,
    triage: CtiTriage,
) error{OutOfMemory}!void {
    assert(cti.violated_invariant.len > 0);
    assert(@backingInt(triage) < 5);
    if (triage == .reachable_bug) {
        if (cti.reach_depth) |rd| {
            try out.print(gpa, "Triage: REACHABLE from Init in {d} step(s).\n", .{rd});
        }
        if (cti.reach_trace_text) |rt| {
            try out.print(gpa, "Reachability Trace:\n{s}", .{rt});
        }
    } else if (triage == .unreachable_strengthen_inv) {
        if (cti.unreachable_exact) {
            try out.appendSlice(
                gpa,
                "Triage: PROVEN UNREACHABLE (exact); strengthen invariant to exclude s0.\n",
            );
        } else {
            try out.print(
                gpa,
                "Triage: UNREACHABLE within depth {d}; strengthen invariant to exclude s0.\n",
                .{cti.triage_depth_explored},
            );
        }
    }
}

fn append_bindings_text(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    list: []const VarBinding,
) error{OutOfMemory}!void {
    assert(list.len < invalid);
    assert(out.items.len < invalid);
    for (list) |b| {
        if (list.len > 1) try out.appendSlice(gpa, "/\\ ");
        try out.print(gpa, "{s} = {s}\n", .{ b.name, b.value });
    }
}

fn append_diffs_text(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    diffs: []const VarDiff,
) error{OutOfMemory}!void {
    assert(diffs.len < invalid);
    assert(out.items.len < invalid);
    if (diffs.len == 0) {
        try out.appendSlice(gpa, "(unchanged)\n");
        return;
    }
    for (diffs) |d| {
        if (diffs.len > 1) try out.appendSlice(gpa, "/\\ ");
        try out.print(gpa, "{s} = {s}  (was: {s})\n", .{ d.name, d.after, d.before });
    }
}

fn append_json_str(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) error{OutOfMemory}!void {
    assert(s.len < invalid);
    assert(out.items.len < invalid);
    try out.append(gpa, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            0x08 => try out.appendSlice(gpa, "\\b"),
            0x0c => try out.appendSlice(gpa, "\\f"),
            else => if (c < 0x20) {
                try out.print(gpa, "\\u{x:0>4}", .{c});
            } else {
                try out.append(gpa, c);
            },
        }
    }
    try out.append(gpa, '"');
}

fn append_bindings_json(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    list: []const VarBinding,
) error{OutOfMemory}!void {
    assert(list.len < invalid);
    assert(out.items.len < invalid);
    try out.append(gpa, '{');
    for (list, 0..) |b, i| {
        if (i > 0) try out.append(gpa, ',');
        try append_json_str(gpa, out, b.name);
        try out.append(gpa, ':');
        try append_json_str(gpa, out, b.value);
    }
    try out.append(gpa, '}');
}

fn append_prove_json(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    res: *const ProveResult,
) error{OutOfMemory}!void {
    assert(out.items.len < invalid);
    assert(@backingInt(res.triage) < 5);
    try out.appendSlice(gpa, "{\"triage\":");
    try append_json_str(gpa, out, res.triage.label());
    try out.print(
        gpa,
        ",\"proved\":{s},\"initiation_proved\":{s},\"consecution_proved\":{s}",
        .{
            if (res.triage == .proved) "true" else "false",
            if (res.initiation_proved) "true" else "false",
            if (res.consecution_proved) "true" else "false",
        },
    );
    try out.print(gpa, ",\"invariants_checked\":{d}", .{res.invariants_checked});
    if (res.message) |m| {
        try out.appendSlice(gpa, ",\"message\":");
        try append_json_str(gpa, out, m);
    }
    if (res.cti) |*cti| {
        try out.appendSlice(gpa, ",\"cti\":");
        try append_cti_json(gpa, out, cti);
    }
    try out.append(gpa, '}');
}

fn append_cti_json(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    cti: *const CtiResult,
) error{OutOfMemory}!void {
    assert(cti.violated_invariant.len > 0);
    assert(out.items.len < invalid);
    try out.appendSlice(gpa, "{\"violated_invariant\":");
    try append_json_str(gpa, out, cti.violated_invariant);
    if (cti.action_name) |an| {
        try out.appendSlice(gpa, ",\"action\":");
        try append_json_str(gpa, out, an);
    }
    try out.appendSlice(gpa, ",\"pre_state\":");
    try append_bindings_json(gpa, out, cti.pre_state);
    try out.appendSlice(gpa, ",\"post_state\":");
    try append_bindings_json(gpa, out, cti.post_state);
    try out.appendSlice(gpa, ",\"diff_vars\":[");
    for (cti.diff_vars, 0..) |d, i| {
        if (i > 0) try out.append(gpa, ',');
        try out.appendSlice(gpa, "{\"name\":");
        try append_json_str(gpa, out, d.name);
        try out.appendSlice(gpa, ",\"before\":");
        try append_json_str(gpa, out, d.before);
        try out.appendSlice(gpa, ",\"after\":");
        try append_json_str(gpa, out, d.after);
        try out.append(gpa, '}');
    }
    try out.appendSlice(gpa, "],\"params\":");
    try append_bindings_json(gpa, out, cti.param_bindings);
    if (cti.reach_depth) |rd| {
        try out.print(gpa, ",\"reach_depth\":{d}", .{rd});
    } else {
        try out.appendSlice(gpa, ",\"reach_depth\":null");
    }
    try out.print(
        gpa,
        ",\"triage_depth_explored\":{d},\"unreachable_exact\":{s}",
        .{ cti.triage_depth_explored, if (cti.unreachable_exact) "true" else "false" },
    );
    if (cti.reach_trace_text) |rt| {
        try out.appendSlice(gpa, ",\"reach_trace\":");
        try append_json_str(gpa, out, rt);
    }
    try out.append(gpa, '}');
}

// ==================================================================== Prover engine

const Prover = struct {
    gpa: Allocator,
    env: *ModelEnv,
    opts: ProveOptions,
    enums: EnumTable = .{},
    schemas: SchemaPool = .{},
    var_schemas: []u32 = &.{},
    sym_const_ids: std.ArrayList(StrId) = .empty,

    fn deinit(self: *Prover) void {
        assert(self.var_schemas.len == 0 or self.var_schemas.len == self.env.var_count());
        assert(self.sym_const_ids.items.len <= self.opts.symbolic_int_consts.len);
        self.sym_const_ids.deinit(self.gpa);
        if (self.var_schemas.len > 0) self.gpa.free(self.var_schemas);
        self.schemas.deinit(self.gpa);
        self.enums.deinit(self.gpa);
    }

    fn setup(self: *Prover) SymError!void {
        assert(self.env.frozen);
        assert(self.var_schemas.len == 0);
        try self.resolve_sym_consts();
        const n = self.env.var_count();
        self.var_schemas = try self.gpa.alloc(u32, n);
        @memset(self.var_schemas, invalid);
        var inf: SchemaInfer = .{
            .gpa = self.gpa,
            .env = self.env,
            .enums = &self.enums,
            .schemas = &self.schemas,
            .var_schemas = self.var_schemas,
            .sym_int_consts = self.sym_const_ids.items,
        };
        defer inf.deinit();
        try inf.run();
    }

    fn resolve_sym_consts(self: *Prover) SymError!void {
        assert(self.sym_const_ids.items.len == 0);
        assert(self.env.root_module < self.env.mod_syms.items.len);
        const table = &self.env.mod_syms.items[self.env.root_module];
        for (self.opts.symbolic_int_consts) |name_txt| {
            const sid = self.env.strings.lookup(name_txt) orelse return error.Unsupported;
            const sym = table.get(sid) orelse return error.Unsupported;
            if (sym.kind != .constant) return error.Unsupported;
            try self.sym_const_ids.append(self.gpa, sid);
        }
    }

    fn make_lowerer(self: *Prover) SymError!Lowerer {
        assert(self.var_schemas.len == self.env.var_count());
        assert(self.schemas.nodes.items.len > 0);
        var low = try Lowerer.init(self.gpa, self.env, &self.enums, &self.schemas);
        errdefer low.deinit();
        if (self.opts.smt_budget) |b| low.solver.budget = b;
        try low.init_sym_consts(self.sym_const_ids.items);
        return low;
    }

    fn run(self: *Prover) SymError!ProveResult {
        assert(self.var_schemas.len == self.env.var_count());
        assert(self.env.invariants.items.len > 0);
        if (try self.check_initiation()) |init_res| return init_res;
        return self.check_consecution();
    }

    fn encode_init_def(self: *Prover, low: *Lowerer, st: []const SymValId) SymError!Driver.LitDef {
        assert(st.len == self.env.var_count());
        assert(self.env.frozen);
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        var def_acc: smt.Lit = smt.lit_true;
        for (self.env.init_preds.items) |p| {
            const lit = try low.lower_pred(p.node, p.env, st, null, .pos, 0, true);
            def_acc = try Driver.conj_def_pair(low, def_acc, low.last_def);
            try conj.append(self.gpa, lit);
        }
        return .{ .lit = try low.solver.mk_and(conj.items), .def = def_acc };
    }

    fn encode_constraints(self: *Prover, low: *Lowerer, st: []const SymValId) SymError!smt.Lit {
        assert(st.len == self.env.var_count());
        assert(self.env.frozen);
        if (self.env.constraints.items.len == 0) return smt.lit_true;
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (self.env.constraints.items) |p| {
            const lit = try low.lower_pred(p.node, p.env, st, null, .pos, 0, false);
            try conj.append(self.gpa, try low.solver.mk_and(&.{ lit, low.last_def }));
        }
        return low.solver.mk_and(conj.items);
    }

    fn encode_action_constraints(
        self: *Prover,
        low: *Lowerer,
        cur: []const SymValId,
        nxt: []const SymValId,
    ) SymError!smt.Lit {
        assert(cur.len == self.env.var_count() and nxt.len == self.env.var_count());
        assert(self.env.frozen);
        if (self.env.action_constraints.items.len == 0) return smt.lit_true;
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (self.env.action_constraints.items) |p| {
            const lit = try low.lower_pred(p.node, p.env, cur, nxt, .pos, 0, false);
            try conj.append(self.gpa, try low.solver.mk_and(&.{ lit, low.last_def }));
        }
        return low.solver.mk_and(conj.items);
    }

    fn encode_constraints_pair(
        self: *Prover,
        low: *Lowerer,
        st: []const SymValId,
    ) SymError!Driver.LitDef {
        assert(st.len == self.env.var_count());
        assert(self.env.frozen);
        return Driver.conj_pred_pair(self.gpa, low, self.env.constraints.items, st, null);
    }

    fn encode_action_constraints_pair(
        self: *Prover,
        low: *Lowerer,
        cur: []const SymValId,
        nxt: []const SymValId,
    ) SymError!Driver.LitDef {
        assert(cur.len == self.env.var_count() and nxt.len == self.env.var_count());
        assert(self.env.frozen);
        return Driver.conj_pred_pair(self.gpa, low, self.env.action_constraints.items, cur, nxt);
    }

    fn encode_all_invs_pos(self: *Prover, low: *Lowerer, st: []const SymValId) SymError!smt.Lit {
        assert(st.len == self.env.var_count());
        assert(self.env.invariants.items.len > 0);
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (self.env.invariants.items) |p| {
            const lit = try low.lower_pred(p.node, p.env, st, null, .pos, 0, false);
            try conj.append(self.gpa, try low.solver.mk_and(&.{ lit, low.last_def }));
        }
        return low.solver.mk_and(conj.items);
    }

    fn encode_state_eq_concrete(
        self: *Prover,
        low: *Lowerer,
        st: []const SymValId,
        vals: []const ValueId,
    ) SymError!smt.Lit {
        assert(st.len == self.env.var_count() and vals.len == st.len);
        assert(st.len > 0);
        var conj: std.ArrayList(smt.Lit) = .empty;
        defer conj.deinit(self.gpa);
        for (st, vals) |sym_v, cv| {
            const csym = try low.sym_from_const_value(cv);
            try conj.append(self.gpa, try low.encode_eq(sym_v, csym));
        }
        return low.solver.mk_and(conj.items);
    }

    fn check_initiation(self: *Prover) SymError!?ProveResult {
        assert(self.env.invariants.items.len > 0);
        assert(self.var_schemas.len == self.env.var_count());
        var low = try self.make_lowerer();
        defer low.deinit();
        const s0 = try low.alloc_state(self.var_schemas);
        defer self.gpa.free(s0);
        const init_p = try self.encode_init_def(&low, s0);
        if (init_p.def != smt.lit_true) {
            if (try low.solver.solve(&.{smt.neg(init_p.def)}) != .unsat) {
                return try self.make_unknown(
                    false,
                    "Initial predicate may evaluate an undefined expression.",
                    .{},
                );
            }
        }
        try low.solver.assert_lit(init_p.lit);

        const inv_count = self.env.invariants.items.len;
        const inv_lits = try self.gpa.alloc(smt.Lit, inv_count);
        defer self.gpa.free(inv_lits);
        var bad_disj: std.ArrayList(smt.Lit) = .empty;
        defer bad_disj.deinit(self.gpa);
        for (self.env.invariants.items, 0..) |inv, i| {
            const lit = try low.lower_pred(inv.node, inv.env, s0, null, .neg, 0, false);
            const eff = try low.solver.mk_and(&.{ lit, low.last_def });
            inv_lits[i] = eff;
            try bad_disj.append(self.gpa, smt.neg(eff));
        }
        const bad0 = try low.solver.mk_or(bad_disj.items);
        return switch (try low.solver.solve(&.{bad0})) {
            .unsat => null,
            .unknown => try self.make_unknown(
                false,
                "Initiation check returned unknown ({s}).",
                .{@tagName(low.solver.last_unknown)},
            ),
            .sat => try self.finish_init_violation(&low, s0, inv_lits),
        };
    }

    fn finish_init_violation(
        self: *Prover,
        low: *Lowerer,
        s0: []const SymValId,
        inv_lits: []const smt.Lit,
    ) SymError!ProveResult {
        assert(low.solver.has_model and s0.len == self.env.var_count());
        assert(inv_lits.len == self.env.invariants.items.len);
        const s0_vals = try self.decode_state(low, s0);
        defer self.gpa.free(s0_vals);

        const vname = try self.verify_init_violation(low, s0_vals, inv_lits) orelse {
            return self.make_unknown(
                false,
                "Initiation counterexample rejected during concrete replay.",
                .{},
            );
        };
        var cti = try self.build_cti_init(low, vname, s0_vals);
        errdefer cti.deinit(self.gpa);
        const msg = try std.fmt.allocPrint(
            self.gpa,
            "Initiation (Init => Inv) failed: invariant {s} is violated in an initial state.",
            .{cti.violated_invariant},
        );
        errdefer self.gpa.free(msg);
        var res: ProveResult = .{
            .triage = .init_violated,
            .initiation_proved = false,
            .consecution_proved = false,
            .invariants_checked = @intCast(self.env.invariants.items.len),
            .message = msg,
            .cti = cti,
        };
        errdefer res.deinit(self.gpa);
        res.trace_text = try res.format_text(self.gpa, self.opts.diff_trace);
        return res;
    }

    fn verify_init_violation(
        self: *Prover,
        low: *Lowerer,
        s0_vals: []const ValueId,
        inv_lits: []const smt.Lit,
    ) SymError!?StrId {
        assert(low.solver.has_model and s0_vals.len == self.env.var_count());
        assert(inv_lits.len == self.env.invariants.items.len);
        if (self.sym_const_ids.items.len > 0) {
            for (self.env.invariants.items, inv_lits) |inv, lit| {
                if (!low.solver.model_bool(lit)) return inv.name;
            }
            return null;
        }
        var step_ws: std.ArrayList(ConcreteWitness) = .empty;
        defer step_ws.deinit(self.gpa);
        try collect_lowerer_witnesses(self.gpa, low, 0, &step_ws);
        for (self.env.init_preds.items) |p| {
            const ok = try verify_pred_concrete(
                self.gpa,
                self.env,
                p.node,
                p.env,
                s0_vals,
                null,
                step_ws.items,
            );
            if (!ok) return null;
        }
        for (self.env.invariants.items) |inv| {
            const holds = try verify_pred_concrete(
                self.gpa,
                self.env,
                inv.node,
                inv.env,
                s0_vals,
                null,
                &.{},
            );
            if (!holds) return inv.name;
        }
        return null;
    }

    fn check_consecution(self: *Prover) SymError!ProveResult {
        assert(self.env.invariants.items.len > 0);
        assert(self.var_schemas.len == self.env.var_count());
        if (self.env.actions.items.len == 0) {
            return self.make_proved();
        }
        var low = try self.make_lowerer();
        defer low.deinit();
        const s0 = try low.alloc_state(self.var_schemas);
        defer self.gpa.free(s0);
        const s1 = try low.alloc_state(self.var_schemas);
        defer self.gpa.free(s1);

        try low.solver.assert_lit(try self.encode_all_invs_pos(&low, s0));
        try low.solver.assert_lit(try self.encode_constraints(&low, s0));

        const act_lits = try self.gpa.alloc(smt.Lit, self.env.actions.items.len);
        defer self.gpa.free(act_lits);
        var act_def: smt.Lit = smt.lit_true;
        for (self.env.actions.items, 0..) |a, ai| {
            act_lits[ai] = try low.lower_pred(a.node, a.env, s0, s1, .pos, 1, true);
            act_def = try Driver.conj_def_pair(&low, act_def, low.last_def);
        }
        const act_disj = try low.solver.mk_or(act_lits);
        const c_s1 = try self.encode_constraints_pair(&low, s1);
        const ac_s1 = try self.encode_action_constraints_pair(&low, s0, s1);
        const post_def = try Driver.conj_def_pair(&low, c_s1.def, ac_s1.def);

        const inv_lits = try self.gpa.alloc(smt.Lit, self.env.invariants.items.len);
        defer self.gpa.free(inv_lits);
        var post_bad_disj: std.ArrayList(smt.Lit) = .empty;
        defer post_bad_disj.deinit(self.gpa);
        if (post_def != smt.lit_true) try post_bad_disj.append(self.gpa, smt.neg(post_def));
        for (self.env.invariants.items, 0..) |inv, ii| {
            const lit = try low.lower_pred(inv.node, inv.env, s1, null, .neg, 0, false);
            const eff = try low.solver.mk_and(&.{ lit, low.last_def });
            inv_lits[ii] = eff;
            try post_bad_disj.append(self.gpa, smt.neg(eff));
        }
        const bad_post = try low.solver.mk_or(post_bad_disj.items);
        const step_bad = try low.solver.mk_and(&.{ act_disj, bad_post });
        const bad1 = if (act_def != smt.lit_true)
            try low.solver.mk_or(&.{ smt.neg(act_def), step_bad })
        else
            step_bad;

        return switch (try low.solver.solve(&.{bad1})) {
            .unsat => try self.make_proved(),
            .unknown => try self.make_unknown(
                true,
                "Consecution check returned unknown ({s}).",
                .{@tagName(low.solver.last_unknown)},
            ),
            .sat => try self.finish_consecution_sat(
                &low,
                s0,
                s1,
                act_def,
                post_def,
                act_lits,
                inv_lits,
            ),
        };
    }

    fn finish_consecution_sat(
        self: *Prover,
        low: *Lowerer,
        s0: []const SymValId,
        s1: []const SymValId,
        act_def: smt.Lit,
        post_def: smt.Lit,
        act_lits: []const smt.Lit,
        inv_lits: []const smt.Lit,
    ) SymError!ProveResult {
        assert(low.solver.has_model and s0.len == self.env.var_count());
        assert(s1.len == s0.len and inv_lits.len == self.env.invariants.items.len);
        if (act_def != smt.lit_true and !low.solver.model_bool(act_def)) {
            return self.make_unknown(
                true,
                "Consecution encountered an undefined partial expression in Next.",
                .{},
            );
        }
        if (post_def != smt.lit_true and !low.solver.model_bool(post_def)) {
            return self.make_unknown(
                true,
                "Consecution encountered an undefined partial expression in constraints.",
                .{},
            );
        }
        return self.handle_cti(low, s0, s1, act_lits, inv_lits);
    }

    const VerifiedCti = struct {
        violated_inv: StrId,
        act_idx: i32,
    };

    fn handle_cti(
        self: *Prover,
        low: *Lowerer,
        s0: []const SymValId,
        s1: []const SymValId,
        act_lits: []const smt.Lit,
        inv_lits: []const smt.Lit,
    ) SymError!ProveResult {
        assert(low.solver.has_model and s0.len == self.env.var_count());
        assert(s1.len == s0.len);
        const s0_vals = try self.decode_state(low, s0);
        defer self.gpa.free(s0_vals);
        const s1_vals = try self.decode_state(low, s1);
        defer self.gpa.free(s1_vals);
        const param_ints = try self.decode_param_ints(low);
        defer self.gpa.free(param_ints);

        const vc = (try self.verify_cti(low, s0_vals, s1_vals, act_lits, inv_lits)) orelse {
            return self.make_unknown(
                true,
                "Consecution CTI rejected during concrete replay.",
                .{},
            );
        };
        var cti = try self.build_cti_two_state(low, vc, s0_vals, s1_vals);
        errdefer cti.deinit(self.gpa);
        return self.triage_cti(&cti, vc.act_idx, s0_vals, s1_vals, param_ints);
    }

    fn verify_cti(
        self: *Prover,
        low: *Lowerer,
        s0_vals: []const ValueId,
        s1_vals: []const ValueId,
        act_lits: []const smt.Lit,
        inv_lits: []const smt.Lit,
    ) SymError!?VerifiedCti {
        assert(low.solver.has_model and s0_vals.len == s1_vals.len);
        assert(inv_lits.len == self.env.invariants.items.len);
        if (self.sym_const_ids.items.len > 0) {
            var act_idx: i32 = -1;
            for (act_lits, 0..) |al, ai| {
                if (low.solver.model_bool(al)) {
                    act_idx = @intCast(ai);
                    break;
                }
            }
            for (self.env.invariants.items, inv_lits) |inv, il| {
                if (!low.solver.model_bool(il)) {
                    return .{ .violated_inv = inv.name, .act_idx = act_idx };
                }
            }
            return null;
        }
        return self.verify_cti_concrete(low, s0_vals, s1_vals);
    }

    fn verify_cti_concrete(
        self: *Prover,
        low: *Lowerer,
        s0_vals: []const ValueId,
        s1_vals: []const ValueId,
    ) SymError!?VerifiedCti {
        assert(s0_vals.len == self.env.var_count() and s1_vals.len == s0_vals.len);
        assert(low.solver.has_model);
        for (self.env.invariants.items) |inv| {
            const holds = try verify_pred_concrete(
                self.gpa,
                self.env,
                inv.node,
                inv.env,
                s0_vals,
                null,
                &.{},
            );
            if (!holds) return null;
        }
        for (self.env.constraints.items) |c| {
            const ok = try verify_pred_concrete(
                self.gpa,
                self.env,
                c.node,
                c.env,
                s0_vals,
                null,
                &.{},
            );
            if (!ok) return null;
        }
        const act_idx = try self.find_concrete_action(low, s0_vals, s1_vals, 1);
        if (act_idx < 0) return null;
        for (self.env.invariants.items) |inv| {
            const holds = try verify_pred_concrete(
                self.gpa,
                self.env,
                inv.node,
                inv.env,
                s1_vals,
                null,
                &.{},
            );
            if (!holds) return .{ .violated_inv = inv.name, .act_idx = act_idx };
        }
        return null;
    }

    fn find_concrete_action(
        self: *Prover,
        low: *Lowerer,
        cur: []const ValueId,
        nxt: []const ValueId,
        step: u32,
    ) SymError!i32 {
        assert(cur.len == self.env.var_count() and nxt.len == cur.len);
        assert(low.solver.has_model);
        var step_ws: std.ArrayList(ConcreteWitness) = .empty;
        defer step_ws.deinit(self.gpa);
        try collect_lowerer_witnesses(self.gpa, low, step, &step_ws);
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
            if (ok) return @intCast(ai);
        }
        return -1;
    }

    fn triage_cti(
        self: *Prover,
        cti: *CtiResult,
        cti_act: i32,
        s0_vals: []const ValueId,
        s1_vals: []const ValueId,
        param_ints: []const i128,
    ) SymError!ProveResult {
        assert(s0_vals.len == self.env.var_count() and s1_vals.len == s0_vals.len);
        assert(cti.violated_invariant.len > 0);
        var tlow = try self.make_lowerer();
        defer tlow.deinit();
        try self.pin_sym_consts(&tlow, param_ints);

        var states: std.ArrayList([]SymValId) = .empty;
        defer {
            for (states.items) |st| self.gpa.free(st);
            states.deinit(self.gpa);
        }
        const t0 = try tlow.alloc_state(self.var_schemas);
        try states.append(self.gpa, t0);
        const init_p = try self.encode_init_def(&tlow, t0);
        try tlow.solver.assert_lit(init_p.lit);

        switch (try tlow.solver.solve(&.{})) {
            .unknown => return self.finish_triage_unknown(cti, 0, tlow.solver.last_unknown),
            .unsat => {
                cti.triage_depth_explored = 0;
                cti.unreachable_exact = true;
                return self.finish_unreachable(cti);
            },
            .sat => {},
        }

        var d: u32 = 0;
        while (d <= self.opts.triage_depth) : (d += 1) {
            if (d > 0) try self.unroll_triage_step(&tlow, &states, d);
            const cur = states.items[d];
            const at_s0 = try self.encode_state_eq_concrete(&tlow, cur, s0_vals);
            const ac_ok = if (d > 0)
                try self.encode_action_constraints(&tlow, states.items[d - 1], cur)
            else
                smt.lit_true;
            const goal = try tlow.solver.mk_and(&.{ at_s0, ac_ok });
            switch (try tlow.solver.solve(&.{goal})) {
                .sat => return self.finish_reachable(cti, &tlow, states.items, d, cti_act, s1_vals),
                .unknown => return self.finish_triage_unknown(cti, d, tlow.solver.last_unknown),
                .unsat => {},
            }
            if (d > 0) {
                if (try self.check_triage_bmc_bug(cti, &tlow, states.items, d)) |bug_res| {
                    return bug_res;
                }
            }
            cti.triage_depth_explored = d;
            if (d > 0 and try tlow.solver.solve(&.{}) == .unsat) {
                cti.unreachable_exact = true;
                return self.finish_unreachable(cti);
            }
            try tlow.solver.assert_lit(smt.neg(at_s0));
        }
        cti.unreachable_exact = try self.check_garden_of_eden(s0_vals, param_ints);
        return self.finish_unreachable(cti);
    }

    fn unroll_triage_step(
        self: *Prover,
        tlow: *Lowerer,
        states: *std.ArrayList([]SymValId),
        d: u32,
    ) SymError!void {
        assert(d >= 1 and states.items.len == d);
        assert(self.env.actions.items.len > 0);
        const prev = states.items[d - 1];
        try tlow.solver.assert_lit(try self.encode_constraints(tlow, prev));
        if (d > 1) {
            const ac = try self.encode_action_constraints(tlow, states.items[d - 2], prev);
            try tlow.solver.assert_lit(ac);
        }
        const td = try tlow.alloc_state(self.var_schemas);
        errdefer self.gpa.free(td);
        var disj: std.ArrayList(smt.Lit) = .empty;
        defer disj.deinit(self.gpa);
        for (self.env.actions.items) |a| {
            try disj.append(self.gpa, try tlow.lower_pred(a.node, a.env, prev, td, .pos, d, true));
        }
        try tlow.solver.assert_lit(try tlow.solver.mk_or(disj.items));
        try states.append(self.gpa, td);
    }

    fn check_triage_bmc_bug(
        self: *Prover,
        cti: *CtiResult,
        tlow: *Lowerer,
        states: []const []SymValId,
        d: u32,
    ) SymError!?ProveResult {
        assert(d >= 1 and states.len == d + 1);
        assert(self.env.invariants.items.len > 0);
        const cur = states[d];
        const inv_lits = try self.gpa.alloc(smt.Lit, self.env.invariants.items.len);
        defer self.gpa.free(inv_lits);
        var bad_disj: std.ArrayList(smt.Lit) = .empty;
        defer bad_disj.deinit(self.gpa);
        var used_sk = false;
        for (self.env.invariants.items, 0..) |inv, ii| {
            const lit = try tlow.lower_pred(inv.node, inv.env, cur, null, .neg, 0, false);
            if (tlow.used_skolem) used_sk = true;
            inv_lits[ii] = lit;
            try bad_disj.append(self.gpa, smt.neg(lit));
        }
        const bad_d = try tlow.solver.mk_or(bad_disj.items);
        return switch (try tlow.solver.solve(&.{bad_d})) {
            .sat => try self.finish_bmc_reachable(cti, tlow, states, d, inv_lits),
            .unknown => try self.finish_triage_unknown(cti, d, tlow.solver.last_unknown),
            .unsat => blk: {
                if (!used_sk) try tlow.solver.assert_lit(smt.neg(bad_d));
                break :blk null;
            },
        };
    }

    fn find_bmc_viol_inv(
        self: *Prover,
        tlow: *Lowerer,
        s1_vals: []const ValueId,
        inv_lits: []const smt.Lit,
    ) SymError!?StrId {
        assert(tlow.solver.has_model and s1_vals.len == self.env.var_count());
        assert(inv_lits.len == self.env.invariants.items.len);
        if (self.sym_const_ids.items.len > 0) {
            for (self.env.invariants.items, inv_lits) |inv, il| {
                if (!tlow.solver.model_bool(il)) return inv.name;
            }
            return null;
        }
        for (self.env.invariants.items) |inv| {
            const ok = try verify_pred_concrete(
                self.gpa,
                self.env,
                inv.node,
                inv.env,
                s1_vals,
                null,
                &.{},
            );
            if (!ok) return inv.name;
        }
        return null;
    }

    fn finish_bmc_reachable(
        self: *Prover,
        old_cti: *CtiResult,
        tlow: *Lowerer,
        states: []const []SymValId,
        d: u32,
        inv_lits: []const smt.Lit,
    ) SymError!ProveResult {
        assert(tlow.solver.has_model and d >= 1 and states.len == d + 1);
        assert(inv_lits.len == self.env.invariants.items.len);
        const n = self.env.var_count();
        const trace_len: usize = d + 1;
        const rows = try self.gpa.alloc(ValueId, trace_len * n);
        defer self.gpa.free(rows);
        for (0..trace_len) |t| {
            for (0..n) |v| rows[t * n + v] = try tlow.decode_sym_val(states[t][v]);
        }
        const acts = try self.gpa.alloc(i32, trace_len);
        defer self.gpa.free(acts);
        acts[0] = -1;
        if (self.sym_const_ids.items.len == 0) {
            if (!try self.verify_reach_prefix(tlow, d, rows, acts)) {
                return self.finish_triage_unknown(old_cti, d, .verify_failed);
            }
        } else {
            for (1..trace_len) |t| acts[t] = 0;
        }
        const s0_vals = rows[(d - 1) * n .. d * n];
        const s1_vals = rows[d * n .. (d + 1) * n];
        const vname = (try self.find_bmc_viol_inv(tlow, s1_vals, inv_lits)) orelse
            return self.finish_triage_unknown(old_cti, d, .verify_failed);
        const vc: VerifiedCti = .{ .violated_inv = vname, .act_idx = acts[d] };
        var new_cti = try self.build_cti_two_state(tlow, vc, s0_vals, s1_vals);
        errdefer new_cti.deinit(self.gpa);
        new_cti.reach_depth = d - 1;
        new_cti.triage_depth_explored = d;
        if (self.opts.include_reach_trace) {
            new_cti.reach_trace_text = try format_trace(
                self.gpa,
                self.env,
                rows,
                acts,
                self.opts.diff_trace,
            );
        }
        old_cti.deinit(self.gpa);
        old_cti.* = .{ .violated_invariant = &.{} };
        return self.wrap_reachable_result(&new_cti, d - 1);
    }

    fn wrap_reachable_result(
        self: *Prover,
        cti: *CtiResult,
        reach_d: u32,
    ) SymError!ProveResult {
        assert(cti.violated_invariant.len > 0);
        assert(self.env.invariants.items.len > 0);
        const msg = try std.fmt.allocPrint(
            self.gpa,
            "Consecution failed on {s} and CTI pre-state s0 is REACHABLE in {d} step(s).",
            .{ cti.violated_invariant, reach_d },
        );
        errdefer self.gpa.free(msg);
        var res: ProveResult = .{
            .triage = .reachable_bug,
            .initiation_proved = true,
            .consecution_proved = false,
            .invariants_checked = @intCast(self.env.invariants.items.len),
            .message = msg,
            .cti = cti.*,
        };
        cti.* = .{ .violated_invariant = &.{} };
        errdefer res.deinit(self.gpa);
        res.trace_text = try res.format_text(self.gpa, self.opts.diff_trace);
        return res;
    }

    /// Checks whether `s0_vals` has no predecessor `prev` via `Constraints /\ Next`.
    fn check_garden_of_eden(
        self: *Prover,
        s0_vals: []const ValueId,
        param_ints: []const i128,
    ) SymError!bool {
        assert(s0_vals.len == self.env.var_count());
        assert(param_ints.len == self.sym_const_ids.items.len);
        var plow = try self.make_lowerer();
        defer plow.deinit();
        try self.pin_sym_consts(&plow, param_ints);
        const prev = try plow.alloc_state(self.var_schemas);
        defer self.gpa.free(prev);
        const tgt = try self.gpa.alloc(SymValId, s0_vals.len);
        defer self.gpa.free(tgt);
        for (s0_vals, 0..) |cv, i| tgt[i] = try plow.sym_from_const_value(cv);
        try plow.solver.assert_lit(try self.encode_constraints(&plow, prev));
        var disj: std.ArrayList(smt.Lit) = .empty;
        defer disj.deinit(self.gpa);
        for (self.env.actions.items) |a| {
            const al = try plow.lower_pred(a.node, a.env, prev, tgt, .pos, 1, false);
            try disj.append(self.gpa, al);
        }
        try plow.solver.assert_lit(try plow.solver.mk_or(disj.items));
        try plow.solver.assert_lit(try self.encode_action_constraints(&plow, prev, tgt));
        return (try plow.solver.solve(&.{})) == .unsat;
    }

    fn finish_reachable(
        self: *Prover,
        cti: *CtiResult,
        tlow: *Lowerer,
        states: []const []SymValId,
        d: u32,
        cti_act: i32,
        s1_vals: []const ValueId,
    ) SymError!ProveResult {
        assert(tlow.solver.has_model and states.len == d + 1);
        assert(s1_vals.len == self.env.var_count());
        const n = self.env.var_count();
        const trace_len: usize = d + 2;
        const rows = try self.gpa.alloc(ValueId, trace_len * n);
        defer self.gpa.free(rows);
        for (0..d + 1) |t| {
            for (0..n) |v| rows[t * n + v] = try tlow.decode_sym_val(states[t][v]);
        }
        @memcpy(rows[(d + 1) * n .. (d + 2) * n], s1_vals);
        const acts = try self.gpa.alloc(i32, trace_len);
        defer self.gpa.free(acts);
        acts[0] = -1;
        acts[d + 1] = cti_act;

        if (self.sym_const_ids.items.len == 0) {
            if (!try self.verify_reach_prefix(tlow, d, rows, acts)) {
                return self.finish_triage_unknown(cti, d, .verify_failed);
            }
        } else {
            for (1..d + 1) |t| acts[t] = 0;
        }
        cti.reach_depth = d;
        cti.triage_depth_explored = d;
        if (self.opts.include_reach_trace) {
            cti.reach_trace_text = try format_trace(
                self.gpa,
                self.env,
                rows,
                acts,
                self.opts.diff_trace,
            );
        }
        const msg = try std.fmt.allocPrint(
            self.gpa,
            "Consecution failed on {s} and CTI pre-state s0 is REACHABLE in {d} step(s).",
            .{ cti.violated_invariant, d },
        );
        errdefer self.gpa.free(msg);
        var res: ProveResult = .{
            .triage = .reachable_bug,
            .initiation_proved = true,
            .consecution_proved = false,
            .invariants_checked = @intCast(self.env.invariants.items.len),
            .message = msg,
            .cti = cti.*,
        };
        cti.* = .{ .violated_invariant = &.{} };
        errdefer res.deinit(self.gpa);
        res.trace_text = try res.format_text(self.gpa, self.opts.diff_trace);
        return res;
    }

    fn verify_reach_prefix(
        self: *Prover,
        tlow: *Lowerer,
        d: u32,
        rows: []const ValueId,
        acts: []i32,
    ) SymError!bool {
        const n = self.env.var_count();
        assert(rows.len >= (d + 1) * n and acts.len >= d + 1);
        assert(tlow.solver.has_model);
        var step_ws: std.ArrayList(ConcreteWitness) = .empty;
        defer step_ws.deinit(self.gpa);
        try collect_lowerer_witnesses(self.gpa, tlow, 0, &step_ws);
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
            if (!ok) return false;
        }
        for (0..d) |t| {
            const cur = rows[t * n .. (t + 1) * n];
            const nxt = rows[(t + 1) * n .. (t + 2) * n];
            const matched = try self.find_concrete_action(tlow, cur, nxt, @intCast(t + 1));
            if (matched < 0) return false;
            acts[t + 1] = matched;
        }
        return true;
    }

    fn finish_unreachable(self: *Prover, cti: *CtiResult) SymError!ProveResult {
        assert(cti.violated_invariant.len > 0);
        assert(self.env.invariants.items.len > 0);
        const msg = if (cti.unreachable_exact)
            try std.fmt.allocPrint(
                self.gpa,
                "Consecution failed on {s}, but s0 is PROVEN UNREACHABLE (strengthen invariant).",
                .{cti.violated_invariant},
            )
        else
            try std.fmt.allocPrint(
                self.gpa,
                "Consecution failed on {s}; s0 unreachable within depth {d} (strengthen inv).",
                .{ cti.violated_invariant, cti.triage_depth_explored },
            );
        errdefer self.gpa.free(msg);
        var res: ProveResult = .{
            .triage = .unreachable_strengthen_inv,
            .initiation_proved = true,
            .consecution_proved = false,
            .invariants_checked = @intCast(self.env.invariants.items.len),
            .message = msg,
            .cti = cti.*,
        };
        cti.* = .{ .violated_invariant = &.{} };
        errdefer res.deinit(self.gpa);
        res.trace_text = try res.format_text(self.gpa, self.opts.diff_trace);
        return res;
    }

    fn finish_triage_unknown(
        self: *Prover,
        cti: *CtiResult,
        d: u32,
        why: smt.UnknownReason,
    ) SymError!ProveResult {
        assert(cti.violated_invariant.len > 0);
        assert(self.env.invariants.items.len > 0);
        const msg = try std.fmt.allocPrint(
            self.gpa,
            "Consecution failed on {s}, but triage returned unknown ({s}) at depth {d}.",
            .{ cti.violated_invariant, @tagName(why), d },
        );
        errdefer self.gpa.free(msg);
        var res: ProveResult = .{
            .triage = .unknown,
            .initiation_proved = true,
            .consecution_proved = false,
            .invariants_checked = @intCast(self.env.invariants.items.len),
            .message = msg,
            .cti = cti.*,
        };
        cti.* = .{ .violated_invariant = &.{} };
        errdefer res.deinit(self.gpa);
        res.trace_text = try res.format_text(self.gpa, self.opts.diff_trace);
        return res;
    }

    fn make_proved(self: *Prover) SymError!ProveResult {
        assert(self.env.invariants.items.len > 0);
        assert(self.var_schemas.len == self.env.var_count());
        const msg = try std.fmt.allocPrint(
            self.gpa,
            "Proved inductive invariant ({d} invariant(s)): Initiation and Consecution both hold.",
            .{self.env.invariants.items.len},
        );
        errdefer self.gpa.free(msg);
        var res: ProveResult = .{
            .triage = .proved,
            .initiation_proved = true,
            .consecution_proved = true,
            .invariants_checked = @intCast(self.env.invariants.items.len),
            .message = msg,
        };
        errdefer res.deinit(self.gpa);
        res.trace_text = try res.format_text(self.gpa, self.opts.diff_trace);
        return res;
    }

    fn make_unknown(
        self: *Prover,
        init_proved: bool,
        comptime fmt: []const u8,
        args: anytype,
    ) SymError!ProveResult {
        assert(fmt.len > 0);
        assert(self.env.frozen);
        const msg = try std.fmt.allocPrint(self.gpa, fmt, args);
        return .{
            .triage = .unknown,
            .initiation_proved = init_proved,
            .consecution_proved = false,
            .invariants_checked = @intCast(self.env.invariants.items.len),
            .message = msg,
        };
    }

    fn decode_state(self: *Prover, low: *Lowerer, st: []const SymValId) SymError![]ValueId {
        assert(low.solver.has_model and st.len == self.env.var_count());
        assert(st.len > 0);
        const out = try self.gpa.alloc(ValueId, st.len);
        errdefer self.gpa.free(out);
        for (st, 0..) |sv, i| out[i] = try low.decode_sym_val(sv);
        return out;
    }

    fn decode_param_ints(self: *Prover, low: *Lowerer) SymError![]i128 {
        assert(low.solver.has_model);
        assert(low.sym_consts.count() == self.sym_const_ids.items.len);
        const n = self.sym_const_ids.items.len;
        const out = try self.gpa.alloc(i128, n);
        errdefer self.gpa.free(out);
        for (self.sym_const_ids.items, 0..) |sid, i| {
            const sv = low.sym_consts.get(sid) orelse return error.Unsupported;
            out[i] = try low.eval_lin_model(low.vals.items[sv].int_v);
        }
        return out;
    }

    fn pin_sym_consts(self: *Prover, low: *Lowerer, vals: []const i128) SymError!void {
        assert(vals.len == self.sym_const_ids.items.len);
        assert(low.sym_consts.count() == vals.len);
        for (self.sym_const_ids.items, vals) |sid, iv| {
            const sv = low.sym_consts.get(sid) orelse return error.Unsupported;
            const le = low.vals.items[sv].int_v;
            const eq = try low.solver.mk_eq(low.lin_slice(le), le.offset, &.{}, iv);
            try low.solver.assert_lit(eq);
        }
    }

    fn build_cti_init(
        self: *Prover,
        low: *Lowerer,
        vname: StrId,
        s0_vals: []const ValueId,
    ) SymError!CtiResult {
        assert(vname != invalid and s0_vals.len == self.env.var_count());
        assert(low.solver.has_model);
        const inv_copy = try self.gpa.dupe(u8, self.env.name_text(vname));
        errdefer self.gpa.free(inv_copy);
        const pre = try self.format_state_bindings(s0_vals);
        errdefer free_bindings(self.gpa, pre);
        const params = try self.format_param_bindings(low);
        return .{
            .violated_invariant = inv_copy,
            .pre_state = pre,
            .param_bindings = params,
        };
    }

    fn build_cti_two_state(
        self: *Prover,
        low: *Lowerer,
        vc: VerifiedCti,
        s0_vals: []const ValueId,
        s1_vals: []const ValueId,
    ) SymError!CtiResult {
        assert(vc.violated_inv != invalid and s0_vals.len == s1_vals.len);
        assert(low.solver.has_model);
        const inv_copy = try self.gpa.dupe(u8, self.env.name_text(vc.violated_inv));
        errdefer self.gpa.free(inv_copy);
        const act_copy: ?[]u8 = if (vc.act_idx >= 0) blk: {
            const a = self.env.actions.items[@intCast(vc.act_idx)];
            break :blk try self.gpa.dupe(u8, self.env.name_text(a.name));
        } else null;
        errdefer if (act_copy) |a| self.gpa.free(a);
        const pre = try self.format_state_bindings(s0_vals);
        errdefer free_bindings(self.gpa, pre);
        const post = try self.format_state_bindings(s1_vals);
        errdefer free_bindings(self.gpa, post);
        const diffs = try self.build_diff_vars(s0_vals, s1_vals, pre, post);
        errdefer free_diffs(self.gpa, diffs);
        const params = try self.format_param_bindings(low);
        return .{
            .violated_invariant = inv_copy,
            .action_name = act_copy,
            .pre_state = pre,
            .post_state = post,
            .diff_vars = diffs,
            .param_bindings = params,
        };
    }

    fn format_state_bindings(self: *Prover, vals: []const ValueId) SymError![]VarBinding {
        assert(vals.len == self.env.var_count());
        assert(vals.len > 0);
        var list = try self.gpa.alloc(VarBinding, vals.len);
        var built: usize = 0;
        errdefer {
            for (list[0..built]) |*b| b.deinit(self.gpa);
            self.gpa.free(list);
        }
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        for (self.env.vars.items, vals, 0..) |v, val, i| {
            buf.clearRetainingCapacity();
            self.env.pool.format_value(val, &buf) catch return error.EvalFailed;
            const nm = try self.gpa.dupe(u8, self.env.name_text(v));
            errdefer self.gpa.free(nm);
            const vs = try self.gpa.dupe(u8, buf.items);
            list[i] = .{ .name = nm, .value = vs };
            built += 1;
        }
        return list;
    }

    fn build_diff_vars(
        self: *Prover,
        s0_vals: []const ValueId,
        s1_vals: []const ValueId,
        pre: []const VarBinding,
        post: []const VarBinding,
    ) SymError![]VarDiff {
        assert(s0_vals.len == s1_vals.len and pre.len == post.len);
        assert(s0_vals.len == pre.len);
        var list: std.ArrayList(VarDiff) = .empty;
        errdefer {
            for (list.items) |*d| d.deinit(self.gpa);
            list.deinit(self.gpa);
        }
        for (s0_vals, s1_vals, 0..) |v0, v1, i| {
            const same = v0 == v1 or (self.env.pool.value_eq(v0, v1) catch false);
            if (same) continue;
            const nm = try self.gpa.dupe(u8, pre[i].name);
            errdefer self.gpa.free(nm);
            const bf = try self.gpa.dupe(u8, pre[i].value);
            errdefer self.gpa.free(bf);
            const af = try self.gpa.dupe(u8, post[i].value);
            try list.append(self.gpa, .{ .name = nm, .before = bf, .after = af });
        }
        return list.toOwnedSlice(self.gpa);
    }

    fn format_param_bindings(self: *Prover, low: *Lowerer) SymError![]VarBinding {
        assert(low.solver.has_model);
        assert(low.sym_consts.count() == self.sym_const_ids.items.len);
        const n = self.sym_const_ids.items.len;
        if (n == 0) return &.{};
        var list = try self.gpa.alloc(VarBinding, n);
        var built: usize = 0;
        errdefer {
            for (list[0..built]) |*b| b.deinit(self.gpa);
            self.gpa.free(list);
        }
        for (self.sym_const_ids.items, 0..) |sid, i| {
            const sv = low.sym_consts.get(sid) orelse return error.Unsupported;
            const iv = try low.eval_lin_model(low.vals.items[sv].int_v);
            const nm = try self.gpa.dupe(u8, self.env.name_text(sid));
            errdefer self.gpa.free(nm);
            const vs = try std.fmt.allocPrint(self.gpa, "{d}", .{iv});
            list[i] = .{ .name = nm, .value = vs };
            built += 1;
        }
        return list;
    }
};

fn collect_lowerer_witnesses(
    gpa: Allocator,
    low: *Lowerer,
    step: u32,
    out: *std.ArrayList(ConcreteWitness),
) SymError!void {
    assert(low.solver.has_model);
    assert(step < invalid);
    for (low.skolems.items) |sk| {
        if (sk.step != step) continue;
        if (!low.solver.model_bool(sk.guard_lit)) continue;
        const val = low.decode_sym_val(sk.sym_val) catch continue;
        try out.append(gpa, .{
            .quant_node = sk.quant_node,
            .var_name = sk.var_name,
            .val = val,
        });
    }
}

fn prove_unknown_msg(gpa: Allocator, msg: []const u8) error{OutOfMemory}!ProveResult {
    assert(msg.len > 0);
    assert(msg.len < invalid);
    return .{
        .triage = .unknown,
        .message = try gpa.dupe(u8, msg),
    };
}

fn check_prove_preconditions(
    gpa: Allocator,
    env: *ModelEnv,
    opts: ProveOptions,
) error{OutOfMemory}!?ProveResult {
    assert(env.frozen);
    assert(opts.triage_depth <= 1024);
    if (opts.symbolic_int_consts.len == 0) {
        if (try check_assumptions_sym(gpa, env)) |r| {
            var tmp = r;
            defer tmp.deinit(gpa);
            return try prove_unknown_msg(
                gpa,
                tmp.message orelse "Inductive prover (--prove): assumption failed.",
            );
        }
    }
    if (env.live_props.items.len > 0 or env.fairness.items.len > 0 or
        env.implied_inits.items.len > 0 or env.implied_actions.items.len > 0)
    {
        return try prove_unknown_msg(
            gpa,
            "Inductive prover (--prove) does not support temporal/liveness PROPERTIES or fairness.",
        );
    }
    if (env.postconditions.items.len > 0 or env.possible.items.len > 0 or
        env.symmetry != null or env.view != null)
    {
        return try prove_unknown_msg(
            gpa,
            "Inductive prover (--prove) does not support POSTCONDITION, POSSIBLE, SYMMETRY, VIEW.",
        );
    }
    if (env.var_count() == 0) {
        return try prove_unknown_msg(
            gpa,
            "Inductive prover (--prove) requires at least one VARIABLE.",
        );
    }
    if (env.invariants.items.len == 0) {
        return try prove_unknown_msg(
            gpa,
            "Inductive prover (--prove) requires at least one INVARIANT.",
        );
    }
    return null;
}

/// Runs explicit inductive invariant proving (`Init => Inv` and `Inv /\ Next => Inv'`) with
/// concrete 2-state CTI extraction and automatic bounded reachability triage (`--prove`).
pub fn prove_model(
    gpa: Allocator,
    env: *ModelEnv,
    opts: ProveOptions,
) error{OutOfMemory}!ProveResult {
    assert(env.frozen);
    assert(opts.triage_depth <= 1024);
    if (try check_prove_preconditions(gpa, env, opts)) |early| return early;
    var prover: Prover = .{ .gpa = gpa, .env = env, .opts = opts };
    defer prover.deinit();
    prover.setup() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported => return prove_unknown_msg(
            gpa,
            "Inductive prover (--prove): unsupported variable type or symbolic constant setup.",
        ),
        error.ArithmeticOverflow => return prove_unknown_msg(
            gpa,
            "Inductive prover (--prove): arithmetic overflow during setup.",
        ),
        error.EvalFailed => return prove_unknown_msg(
            gpa,
            "Inductive prover (--prove): constant evaluation failed during setup.",
        ),
    };
    return prover.run() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported => prove_unknown_msg(
            gpa,
            "Inductive prover (--prove): unsupported expression or quantifier; refusing proof.",
        ),
        error.ArithmeticOverflow => prove_unknown_msg(
            gpa,
            "Inductive prover (--prove): integer arithmetic overflow; refusing proof.",
        ),
        error.EvalFailed => prove_unknown_msg(
            gpa,
            "Inductive prover (--prove): concrete replay/evaluation error.",
        ),
    };
}

// ==================================================================== Unit & Differential Tests

const testing = std.testing;

const TestHarness = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: ModelEnv,

    fn init_in_place(
        self: *TestHarness,
        gpa: Allocator,
        tla_src: []const u8,
        cfg_src: []const u8,
    ) !void {
        const mod_loader = @import("module_loader.zig");
        const parser_mod = @import("parser.zig");
        const cfg_mod = @import("cfg_parser.zig");
        assert(tla_src.len > 0 and cfg_src.len > 0);
        assert(@sizeOf(TestHarness) > 0);
        try intern.StringPool.init_in_place(&self.strings, gpa);
        errdefer self.strings.deinit(gpa);
        ast.AstStore.init_in_place(&self.store);
        errdefer self.store.deinit(gpa);
        var loaded: mod_loader.Loaded = undefined;
        var diag: parser_mod.Diagnostic = .{};
        try mod_loader.load_source(
            gpa,
            testing.io,
            &self.strings,
            &self.store,
            tla_src,
            &loaded,
            &diag,
        );
        const root = loaded.root;
        loaded.deinit(gpa);
        try cfg_mod.parse(gpa, &self.strings, cfg_src, &self.cfg);
        errdefer self.cfg.deinit(gpa);
        try ModelEnv.init_in_place_symbolic(
            &self.env,
            gpa,
            &self.strings,
            &self.store,
            root,
            &self.cfg,
            null,
            testing.io,
            null,
        );
    }

    fn deinit(self: *TestHarness, gpa: Allocator) void {
        assert(self.env.frozen);
        assert(self.store.modules.items.len > 0);
        self.env.deinit();
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
    }
};

fn test_prove(tla: []const u8, cfg: []const u8, opts: ProveOptions) !ProveResult {
    assert(tla.len > 0 and cfg.len > 0);
    assert(opts.triage_depth <= 1024);
    var h: TestHarness = undefined;
    try h.init_in_place(testing.allocator, tla, cfg);
    defer h.deinit(testing.allocator);
    return prove_model(testing.allocator, &h.env, opts);
}

fn test_symbolic(tla: []const u8, cfg: []const u8, opts: types.CheckOptions) !types.CheckResult {
    assert(tla.len > 0 and cfg.len > 0);
    assert(opts.symbolic);
    var h: TestHarness = undefined;
    try h.init_in_place(testing.allocator, tla, cfg);
    defer h.deinit(testing.allocator);
    return run_symbolic(testing.allocator, &h.env, opts);
}

const ExplicitOracle = struct {
    init_violated: bool = false,
    any_violated: bool = false,
    exhausted: bool = false,
    states: std.ArrayList(ValueId) = .empty,
    depths: std.ArrayList(u32) = .empty,
    var_count: usize = 0,

    fn deinit(self: *ExplicitOracle, gpa: Allocator) void {
        assert(self.states.items.len == self.depths.items.len * self.var_count);
        assert(self.depths.items.len <= 4096);
        self.states.deinit(gpa);
        self.depths.deinit(gpa);
    }

    fn find_state_depth(self: *const ExplicitOracle, env: *ModelEnv, row: []const ValueId) ?u32 {
        assert(row.len == self.var_count);
        assert(self.var_count > 0);
        const n = self.var_count;
        for (self.depths.items, 0..) |dp, si| {
            const st = self.states.items[si * n .. (si + 1) * n];
            var eq = true;
            for (st, row) |a, b| {
                if (a != b and !(env.pool.value_eq(a, b) catch false)) {
                    eq = false;
                    break;
                }
            }
            if (eq) return dp;
        }
        return null;
    }

    fn match_formatted_depth(
        self: *const ExplicitOracle,
        gpa: Allocator,
        env: *ModelEnv,
        bindings: []const VarBinding,
    ) !?u32 {
        assert(bindings.len == self.var_count);
        assert(self.var_count > 0);
        const n = self.var_count;
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(gpa);
        for (self.depths.items, 0..) |dp, si| {
            const st = self.states.items[si * n .. (si + 1) * n];
            var all_eq = true;
            for (st, bindings) |v, b| {
                buf.clearRetainingCapacity();
                try env.pool.format_value(v, &buf);
                if (!std.mem.eql(u8, buf.items, b.value)) {
                    all_eq = false;
                    break;
                }
            }
            if (all_eq) return dp;
        }
        return null;
    }
};

fn run_explicit_oracle(
    gpa: Allocator,
    env: *ModelEnv,
    max_states: usize,
) !ExplicitOracle {
    assert(env.frozen and env.var_count() > 0);
    assert(max_states <= 4096);
    var out: ExplicitOracle = .{ .var_count = env.var_count() };
    errdefer out.deinit(gpa);
    const n = env.var_count();
    var init_rows: std.ArrayList(ValueId) = .empty;
    defer init_rows.deinit(gpa);
    try env.eval_init(&init_rows);
    const init_cnt = init_rows.items.len / n;
    for (0..init_cnt) |i| {
        const row = try promote_row(gpa, env, init_rows.items[i * n .. (i + 1) * n]);
        defer gpa.free(row);
        if (out.find_state_depth(env, row) != null) continue;
        try out.states.appendSlice(gpa, row);
        try out.depths.append(gpa, 0);
        if (!try oracle_invs_hold(env, row)) {
            out.init_violated = true;
            out.any_violated = true;
        }
    }
    env.reset_scratch();

    var succ_rows: std.ArrayList(ValueId) = .empty;
    defer succ_rows.deinit(gpa);
    var succ_acts: std.ArrayList(u32) = .empty;
    defer succ_acts.deinit(gpa);
    var head: usize = 0;
    while (head < out.depths.items.len) : (head += 1) {
        if (out.depths.items.len >= max_states) return out;
        const cur = try gpa.dupe(ValueId, out.states.items[head * n .. (head + 1) * n]);
        defer gpa.free(cur);
        const cur_d = out.depths.items[head];
        succ_rows.clearRetainingCapacity();
        succ_acts.clearRetainingCapacity();
        try env.eval_next(cur, &succ_rows, &succ_acts);
        const scnt = succ_rows.items.len / n;
        for (0..scnt) |i| {
            const row = try promote_row(gpa, env, succ_rows.items[i * n .. (i + 1) * n]);
            defer gpa.free(row);
            if (!try oracle_invs_hold(env, row)) out.any_violated = true;
            if (out.find_state_depth(env, row) != null) continue;
            if (out.depths.items.len >= max_states) {
                env.reset_scratch();
                return out;
            }
            try out.states.appendSlice(gpa, row);
            try out.depths.append(gpa, cur_d + 1);
        }
        env.reset_scratch();
    }
    out.exhausted = true;
    return out;
}

fn promote_row(gpa: Allocator, env: *ModelEnv, raw: []const ValueId) ![]ValueId {
    assert(raw.len == env.var_count());
    assert(raw.len > 0);
    const out = try gpa.alloc(ValueId, raw.len);
    errdefer gpa.free(out);
    for (raw, 0..) |v, i| out[i] = try env.pool.promote(v);
    return out;
}

fn oracle_invs_hold(env: *ModelEnv, row: []const ValueId) !bool {
    assert(row.len == env.var_count());
    assert(env.invariants.items.len > 0);
    for (env.invariants.items) |inv| {
        const ok = try env.eval_pred(inv, row, null);
        if (!ok) return false;
    }
    return true;
}

test "prove: unbounded integer counter and symbolic parameter N proved inductive" {
    const gpa = testing.allocator;
    const tla_unbounded =
        \\---- MODULE UnboundedCounter ----
        \\EXTENDS Naturals
        \\VARIABLES x, limit
        \\Init == limit \in Nat /\ limit >= 1 /\ x = 0
        \\Inc == x < limit /\ x' = x + 1 /\ UNCHANGED limit
        \\Reset == x = limit /\ x' = 0 /\ UNCHANGED limit
        \\Next == Inc \/ Reset
        \\Inv == x >= 0 /\ x <= limit /\ limit >= 1
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var r1 = try test_prove(tla_unbounded, cfg, .{});
    defer r1.deinit(gpa);
    try testing.expectEqual(CtiTriage.proved, r1.triage);
    try testing.expect(r1.initiation_proved);
    try testing.expect(r1.consecution_proved);
    try testing.expectEqual(@as(u32, 1), r1.invariants_checked);
    try testing.expect(r1.cti == null);
    const j1 = try r1.format_json(gpa);
    defer gpa.free(j1);
    const p1 = try std.json.parseFromSlice(std.json.Value, gpa, j1, .{});
    defer p1.deinit();
    try testing.expectEqualStrings("proved", p1.value.object.get("triage").?.string);
    try testing.expect(p1.value.object.get("proved").?.bool);

    // Symbolic CONSTANT parameter N constrained by ASSUME (proved for ALL N >= 1!).
    const tla_param =
        \\---- MODULE SymParamN ----
        \\EXTENDS Naturals
        \\CONSTANT N
        \\ASSUME N \in Nat /\ N >= 1
        \\VARIABLE x
        \\Init == x = 0
        \\Step == (x < N /\ x' = x + 1) \/ (x = N /\ x' = 0)
        \\Inv == x >= 0 /\ x <= N
        \\BadInv == x < N
        \\====
    ;
    var r2 = try test_prove(
        tla_param,
        "CONSTANT N = 3\nINIT Init\nNEXT Step\nINVARIANT Inv\n",
        .{ .symbolic_int_consts = &.{"N"} },
    );
    defer r2.deinit(gpa);
    try testing.expectEqual(CtiTriage.proved, r2.triage);
    try testing.expect(r2.initiation_proved and r2.consecution_proved);

    // Broken invariant x < N with symbolic parameter N yields concrete CTI with N binding.
    var r3 = try test_prove(
        tla_param,
        "CONSTANT N = 3\nINIT Init\nNEXT Step\nINVARIANT BadInv\n",
        .{ .symbolic_int_consts = &.{"N"}, .triage_depth = 4 },
    );
    defer r3.deinit(gpa);
    try testing.expect(r3.triage == .reachable_bug or r3.triage == .unreachable_strengthen_inv);
    try testing.expect(r3.cti != null);
    try testing.expectEqual(@as(usize, 1), r3.cti.?.param_bindings.len);
    try testing.expectEqualStrings("N", r3.cti.?.param_bindings[0].name);
}

test "prove: initiation violation yields concrete initial-state CTI and valid JSON" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE InitViol ----
        \\EXTENDS Integers
        \\VARIABLES a, b
        \\Init == a = 10 /\ b = -2
        \\Next == a' = a /\ b' = b
        \\InvA == a >= 0
        \\InvB == b >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT InvA\nINVARIANT InvB\n";
    var r = try test_prove(tla, cfg, .{});
    defer r.deinit(gpa);
    try testing.expectEqual(CtiTriage.init_violated, r.triage);
    try testing.expect(!r.initiation_proved);
    try testing.expect(!r.consecution_proved);
    try testing.expectEqual(@as(u32, 2), r.invariants_checked);
    const cti = r.cti.?;
    try testing.expectEqualStrings("InvB", cti.violated_invariant);
    try testing.expectEqual(@as(usize, 2), cti.pre_state.len);
    try testing.expectEqual(@as(usize, 0), cti.post_state.len);
    try testing.expectEqualStrings("10", cti.pre_state[0].value);
    try testing.expectEqualStrings("-2", cti.pre_state[1].value);

    const txt = try r.format_text(gpa, true);
    defer gpa.free(txt);
    try testing.expect(std.mem.indexOf(u8, txt, "INITIATION VIOLATED") != null);
    try testing.expect(std.mem.indexOf(u8, txt, "InvB") != null);

    const js = try r.format_json(gpa);
    defer gpa.free(js);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, js, .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("init_violated", parsed.value.object.get("triage").?.string);
    const cti_obj = parsed.value.object.get("cti").?.object;
    try testing.expectEqualStrings("InvB", cti_obj.get("violated_invariant").?.string);
    try testing.expectEqualStrings("-2", cti_obj.get("pre_state").?.object.get("b").?.string);
}

test "prove: two-state CTI triage (reachable_bug vs unreachable_strengthen_inv) + diff/JSON" {
    const gpa = testing.allocator;
    // 1. Reachable bug: s0=(x=2, tag=0) -> s1=(x=3, tag=0) reachable in 2 steps from Init!
    const tla_bug =
        \\---- MODULE ReachBug ----
        \\EXTENDS Naturals
        \\VARIABLES x, tag
        \\Init == x = 0 /\ tag = 7
        \\Bump == x < 4 /\ x' = x + 1 /\ UNCHANGED tag
        \\Inv == x < 3
        \\====
    ;
    var rb = try test_prove(
        tla_bug,
        "INIT Init\nNEXT Bump\nINVARIANT Inv\n",
        .{ .triage_depth = 6, .diff_trace = true },
    );
    defer rb.deinit(gpa);
    try testing.expectEqual(CtiTriage.reachable_bug, rb.triage);
    try testing.expect(rb.initiation_proved and !rb.consecution_proved);
    const cb = rb.cti.?;
    try testing.expectEqualStrings("Inv", cb.violated_invariant);
    try testing.expectEqual(@as(?u32, 2), cb.reach_depth);
    try testing.expectEqual(@as(usize, 1), cb.diff_vars.len);
    try testing.expectEqualStrings("x", cb.diff_vars[0].name);
    try testing.expectEqualStrings("2", cb.diff_vars[0].before);
    try testing.expectEqualStrings("3", cb.diff_vars[0].after);
    try testing.expect(cb.reach_trace_text != null);
    try testing.expect(std.mem.indexOf(u8, rb.trace_text.?, "(was: 2)") != null);
    try testing.expect(std.mem.indexOf(u8, rb.trace_text.?, "REACHABLE from Init in 2") != null);

    const jb = try rb.format_json(gpa);
    defer gpa.free(jb);
    const pb = try std.json.parseFromSlice(std.json.Value, gpa, jb, .{});
    defer pb.deinit();
    try testing.expectEqualStrings("reachable_bug", pb.value.object.get("triage").?.string);
    const cb_obj = pb.value.object.get("cti").?.object;
    try testing.expectEqual(@as(i64, 2), cb_obj.get("reach_depth").?.integer);
    try testing.expectEqual(@as(usize, 1), cb_obj.get("diff_vars").?.array.items.len);

    // 2. Unreachable CTI (weak invariant needs auxiliary y >= 0), then strengthened -> PROVED!
    const tla_weak =
        \\---- MODULE WeakInv ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == x' = x + y /\ y' = y + 1
        \\Weak == x >= 0
        \\Strong == x >= 0 /\ y >= 0
        \\====
    ;
    var rw = try test_prove(
        tla_weak,
        "INIT Init\nNEXT Next\nINVARIANT Weak\n",
        .{ .triage_depth = 6, .diff_trace = true },
    );
    defer rw.deinit(gpa);
    try testing.expectEqual(CtiTriage.unreachable_strengthen_inv, rw.triage);
    try testing.expect(rw.initiation_proved and !rw.consecution_proved);
    try testing.expectEqual(@as(u32, 6), rw.cti.?.triage_depth_explored);
    try testing.expectEqual(@as(?u32, null), rw.cti.?.reach_depth);
    const jw = try rw.format_json(gpa);
    defer gpa.free(jw);
    const pw = try std.json.parseFromSlice(std.json.Value, gpa, jw, .{});
    defer pw.deinit();
    try testing.expectEqualStrings(
        "unreachable_strengthen_inv",
        pw.value.object.get("triage").?.string,
    );

    var rs = try test_prove(tla_weak, "INIT Init\nNEXT Next\nINVARIANT Strong\n", .{});
    defer rs.deinit(gpa);
    try testing.expectEqual(CtiTriage.proved, rs.triage);

    // 3. Garden-of-Eden exact unreachability check (`mode = 1` has zero predecessors!).
    const tla_goe =
        \\---- MODULE GardenOfEden ----
        \\EXTENDS Naturals
        \\VARIABLES mode, x
        \\Init == mode = 0 /\ x = 0
        \\Next == (mode = 0 /\ mode' = 0 /\ x' = x + 1)
        \\     \/ (mode = 1 /\ mode' = 2 /\ x' = x)
        \\Inv == mode # 2
        \\====
    ;
    var rg = try test_prove(
        tla_goe,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        .{ .triage_depth = 3 },
    );
    defer rg.deinit(gpa);
    try testing.expectEqual(CtiTriage.unreachable_strengthen_inv, rg.triage);
    try testing.expect(rg.cti.?.unreachable_exact);
}

test "prove: mutual exclusion with finite sets, Cardinality, uninterpreted constants & EXCEPT" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE MutexInductive ----
        \\EXTENDS FiniteSets, Naturals
        \\CONSTANTS Procs, Null
        \\VARIABLES owner, critical, pc
        \\TypeOK ==
        \\    /\ owner \in Procs \cup {Null}
        \\    /\ critical \in SUBSET Procs
        \\    /\ pc \in [Procs -> {"idle", "cs"}]
        \\Init ==
        \\    /\ owner = Null
        \\    /\ critical = {}
        \\    /\ pc = [p \in Procs |-> "idle"]
        \\Enter(p) ==
        \\    /\ pc[p] = "idle"
        \\    /\ owner = Null
        \\    /\ owner' = p
        \\    /\ pc' = [pc EXCEPT ![p] = "cs"]
        \\    /\ critical' = critical \cup {p}
        \\Exit(p) ==
        \\    /\ pc[p] = "cs"
        \\    /\ owner = p
        \\    /\ owner' = Null
        \\    /\ pc' = [pc EXCEPT ![p] = "idle"]
        \\    /\ critical' = critical \ {p}
        \\Next == \E p \in Procs : Enter(p) \/ Exit(p)
        \\Mutex ==
        \\    /\ Cardinality(critical) <= 1
        \\    /\ \A p, q \in Procs : p # q => ~(pc[p] = "cs" /\ pc[q] = "cs")
        \\AuxInv ==
        \\    \A p \in Procs : (p \in critical <=> pc[p] = "cs") /\ (pc[p] = "cs" => owner = p)
        \\====
    ;
    const cfg_weak =
        "CONSTANT Procs = {p1, p2, p3}\nCONSTANT Null = Null\n" ++
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Mutex\n";
    var r_weak = try test_prove(tla, cfg_weak, .{ .triage_depth = 4 });
    defer r_weak.deinit(gpa);
    try testing.expectEqual(CtiTriage.unreachable_strengthen_inv, r_weak.triage);
    try testing.expect(r_weak.initiation_proved and !r_weak.consecution_proved);

    const cfg_strong = cfg_weak ++ "INVARIANT AuxInv\n";
    var r_strong = try test_prove(tla, cfg_strong, .{ .triage_depth = 4 });
    defer r_strong.deinit(gpa);
    try testing.expectEqual(CtiTriage.proved, r_strong.triage);
    try testing.expect(r_strong.initiation_proved and r_strong.consecution_proved);
    try testing.expectEqual(@as(u32, 3), r_strong.invariants_checked);
}

test "symbolic & prove: nested records, multi-segment EXCEPT, set_filter, CHOOSE, op tables" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE NestedWide ----
        \\EXTENDS Naturals, FiniteSets
        \\CONSTANTS Procs, Weight(_)
        \\VARIABLES st, active
        \\TypeOK ==
        \\    /\ st \in [Procs -> [flag: BOOLEAN, cnt: Nat]]
        \\    /\ active \in SUBSET Procs
        \\Init ==
        \\    /\ st = [p \in Procs |-> [flag |-> FALSE, cnt |-> Weight(p)]]
        \\    /\ active = {}
        \\Activate(p) ==
        \\    /\ ~st[p].flag
        \\    /\ st' = [st EXCEPT ![p].flag = TRUE, ![p].cnt = @ + 1]
        \\    /\ active' = active \cup {p}
        \\Deactivate(p) ==
        \\    /\ st[p].flag
        \\    /\ st' = [st EXCEPT ![p].flag = FALSE]
        \\    /\ active' = active \ {p}
        \\Next == \E p \in Procs : Activate(p) \/ Deactivate(p)
        \\Inv ==
        \\    /\ TypeOK
        \\    /\ active \subseteq Procs
        \\    /\ active = {p \in Procs : st[p].flag}
        \\    /\ \A p \in Procs : st[p].cnt >= Weight(p)
        \\    /\ LET chosen == CHOOSE p \in Procs : TRUE IN st[chosen].cnt >= 10
        \\====
    ;
    const cfg =
        "CONSTANT Procs = {p1, p2}\n" ++
        "CONSTANT Weight(p1) = 10 Weight(p2) = 20\n" ++
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";

    var rp = try test_prove(tla, cfg, .{});
    defer rp.deinit(gpa);
    try testing.expectEqual(CtiTriage.proved, rp.triage);
    try testing.expect(rp.initiation_proved and rp.consecution_proved);

    var rs = try test_symbolic(tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 4,
        .check_deadlock = false,
    });
    defer rs.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, rs.status);
    try testing.expect(rs.symbolic_proved);
}

test "prove: solver budget exhaustion and unsupported constructs return unknown (no false proof)" {
    const gpa = testing.allocator;
    const nl_tla =
        \\---- MODULE NonLinProve ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 2 /\ y = 3
        \\Next == x' = x * y /\ y' = y
        \\Inv == x >= 0
        \\====
    ;
    var r1 = try test_prove(nl_tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{});
    defer r1.deinit(gpa);
    try testing.expectEqual(CtiTriage.unknown, r1.triage);
    try testing.expect(!r1.consecution_proved);

    // Zero conflict / pivot budget on a multi-step proof must return unknown, never proved!
    const tight_tla =
        \\---- MODULE TightBudget ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x >= 5 /\ y >= 5
        \\Next == x' = x + 1 /\ y' = y + 1
        \\Inv == x + y >= 10
        \\====
    ;
    var r2 = try test_prove(tight_tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{
        .smt_budget = .{ .max_conflicts = 0, .max_pivots = 0 },
    });
    defer r2.deinit(gpa);
    try testing.expectEqual(CtiTriage.unknown, r2.triage);

    // Missing INVARIANT returns unknown, never proved.
    var r3 = try test_prove(tight_tla, "INIT Init\nNEXT Next\n", .{});
    defer r3.deinit(gpa);
    try testing.expectEqual(CtiTriage.unknown, r3.triage);
}

fn gen_fuzz_int_spec(gpa: Allocator, rng: std.Random) ![]u8 {
    assert(@sizeOf(std.Random) > 0);
    const x0 = rng.intRangeAtMost(i32, 0, 3);
    const y0 = rng.intRangeAtMost(i32, 0, 3);
    const lim = rng.intRangeAtMost(i32, 2, 5);
    const dx = rng.intRangeAtMost(i32, 0, 2);
    const dy = rng.intRangeAtMost(i32, -1, 1);
    const inv_kind = rng.intRangeAtMost(u8, 0, 3);
    const inv_bound = rng.intRangeAtMost(i32, 1, 6);
    const inv_expr = switch (inv_kind) {
        0 => try std.fmt.allocPrint(gpa, "x >= 0 /\\ x <= {d}", .{inv_bound}),
        1 => try std.fmt.allocPrint(gpa, "x >= 0 /\\ y >= 0 /\\ x <= {d}", .{inv_bound}),
        2 => try std.fmt.allocPrint(gpa, "x + y <= {d}", .{inv_bound + 3}),
        else => try std.fmt.allocPrint(gpa, "x >= 0 /\\ x <= {d} /\\ y >= 0 /\\ y <= {d}", .{
            lim,
            lim,
        }),
    };
    defer gpa.free(inv_expr);
    assert(inv_expr.len > 0);
    const tmpl =
        \\---- MODULE FuzzInt ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = {d} /\ y = {d}
        \\Next == (x < {d} /\ y >= 0 /\ y < {d} /\ x' = x + {d} /\ y' = y + ({d}))
        \\     \/ (x = {d} /\ x' = 0 /\ y' = y)
        \\Inv == {s}
        \\====
        \\
    ;
    return std.fmt.allocPrint(gpa, tmpl, .{ x0, y0, lim, lim, dx, dy, lim, inv_expr });
}

fn gen_fuzz_fcn_set_spec(gpa: Allocator, rng: std.Random) ![]u8 {
    assert(@sizeOf(std.Random) > 0);
    const init_a: []const u8 = if (rng.boolean()) "\"idle\"" else "\"busy\"";
    const init_s: []const u8 = if (rng.boolean()) "{}" else "{CHOOSE q \\in Procs : TRUE}";
    const guard_card = rng.intRangeAtMost(u8, 1, 2);
    const inv_card = rng.intRangeAtMost(u8, 0, 2);
    const strengthen = rng.boolean();
    const inv_tail: []const u8 = if (strengthen)
        " /\\ \\A p \\in Procs : (p \\in s <=> f[p] = \"busy\")"
    else
        "";
    assert(init_a.len > 0);
    const tmpl =
        \\---- MODULE FuzzFcnSet ----
        \\EXTENDS Naturals, FiniteSets
        \\CONSTANT Procs
        \\VARIABLES f, s
        \\TypeOK == f \in [Procs -> {{"idle", "busy"}}] /\ s \in SUBSET Procs
        \\Init == f = [p \in Procs |-> {s}] /\ s = {s}
        \\Next == \E p \in Procs :
        \\  \/ (f[p] = "idle" /\ Cardinality(s) < {d} /\ f' = [f EXCEPT ![p] = "busy"]
        \\      /\ s' = s \cup {{p}})
        \\  \/ (f[p] = "busy" /\ f' = [f EXCEPT ![p] = "idle"] /\ s' = s \ {{p}})
        \\Inv == TypeOK /\ Cardinality(s) <= {d}{s}
        \\====
        \\
    ;
    return std.fmt.allocPrint(gpa, tmpl, .{ init_a, init_s, guard_card, inv_card, inv_tail });
}

fn check_fuzz_instance(
    gpa: Allocator,
    tla: []const u8,
    cfg: []const u8,
    counts: *[5]u32,
) !void {
    assert(tla.len > 0 and cfg.len > 0);
    assert(@sizeOf(ExplicitOracle) > 0);
    var h: TestHarness = undefined;
    try h.init_in_place(gpa, tla, cfg);
    defer h.deinit(gpa);

    var pr = try prove_model(gpa, &h.env, .{ .triage_depth = 8, .diff_trace = true });
    defer pr.deinit(gpa);
    var oracle = try run_explicit_oracle(gpa, &h.env, 1024);
    defer oracle.deinit(gpa);

    // Every result must produce valid text & JSON without leaking!
    const txt = try pr.format_text(gpa, true);
    defer gpa.free(txt);
    const js = try pr.format_json(gpa);
    defer gpa.free(js);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, js, .{});
    defer parsed.deinit();

    counts[@backingInt(pr.triage)] += 1;
    switch (pr.triage) {
        .proved => {
            // ZERO FALSE PROOFS: explicit BFS must NEVER find a violation!
            try testing.expect(!oracle.any_violated);
            try testing.expect(pr.initiation_proved and pr.consecution_proved);
        },
        .init_violated => {
            try testing.expect(oracle.init_violated);
            try testing.expect(!pr.initiation_proved);
        },
        .reachable_bug => {
            try testing.expect(oracle.any_violated);
            try testing.expect(pr.cti != null);
            const s0_depth = try oracle.match_formatted_depth(gpa, &h.env, pr.cti.?.pre_state);
            try testing.expect(s0_depth != null);
            try testing.expectEqual(s0_depth.?, pr.cti.?.reach_depth.?);
        },
        .unreachable_strengthen_inv => {
            try testing.expect(!oracle.init_violated);
            try testing.expect(pr.initiation_proved and !pr.consecution_proved);
            const cti = pr.cti.?;
            const s0_depth = try oracle.match_formatted_depth(gpa, &h.env, cti.pre_state);
            if (cti.unreachable_exact) {
                try testing.expect(s0_depth == null);
            } else if (s0_depth) |sd| {
                try testing.expect(sd > cti.triage_depth_explored);
            }
        },
        .unknown => {},
    }
}

test "prove: differential randomized fuzz test vs explicit BFS (0 false proofs, 0 leaks)" {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5A17_F002_CAFE_BEEF);
    const rng = prng.random();
    var counts = [5]u32{ 0, 0, 0, 0, 0 };

    // 24 randomized affine integer transition systems
    const int_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    for (0..24) |_| {
        const tla = try gen_fuzz_int_spec(gpa, rng);
        defer gpa.free(tla);
        try check_fuzz_instance(gpa, tla, int_cfg, &counts);
    }

    // 16 randomized finite-domain function/EXCEPT + finite-set transition systems
    const fs_cfg =
        "CONSTANT Procs = {p1, p2}\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    for (0..16) |_| {
        const tla = try gen_fuzz_fcn_set_spec(gpa, rng);
        defer gpa.free(tla);
        try check_fuzz_instance(gpa, tla, fs_cfg, &counts);
    }

    // 12 randomized record + tuple + enum transition systems
    for (0..12) |_| {
        const tla = try gen_fuzz_rec_spec(gpa, rng);
        defer gpa.free(tla);
        try check_fuzz_instance(gpa, tla, int_cfg, &counts);
    }

    // Verify all four substantive verdicts were exercised by the randomized suite!
    try testing.expect(counts[@backingInt(CtiTriage.proved)] > 0);
    try testing.expect(counts[@backingInt(CtiTriage.init_violated)] > 0);
    try testing.expect(counts[@backingInt(CtiTriage.reachable_bug)] > 0);
    try testing.expect(counts[@backingInt(CtiTriage.unreachable_strengthen_inv)] > 0);
}

fn gen_fuzz_rec_spec(gpa: Allocator, rng: std.Random) ![]u8 {
    assert(@sizeOf(std.Random) > 0);
    const a0 = rng.intRangeAtMost(i32, 0, 2);
    const b0 = rng.intRangeAtMost(i32, 0, 2);
    const lim = rng.intRangeAtMost(i32, 2, 4);
    const inv_lim = rng.intRangeAtMost(i32, 1, 5);
    const tag0: []const u8 = if (rng.boolean()) "\"lo\"" else "\"hi\"";
    const strong = rng.boolean();
    const extra: []const u8 = if (strong)
        " /\\ r.a >= 0 /\\ r.b >= 0 /\\ r.b <= t[1] + 2"
    else
        "";
    assert(tag0.len > 0);
    const tmpl =
        \\---- MODULE FuzzRec ----
        \\EXTENDS Integers
        \\VARIABLES r, t
        \\TypeOK == r \in [a: Int, b: Int, tag: {{"lo", "hi"}}] /\ t \in (Int \X Int)
        \\Init == r = [a |-> {d}, b |-> {d}, tag |-> {s}] /\ t = <<{d}, {d}>>
        \\Next ==
        \\  \/ (r.a < {d} /\ r' = [r EXCEPT !.a = @ + 1, !.tag = "hi"]
        \\      /\ t' = <<t[1] + 1, t[2]>>)
        \\  \/ (r.a >= {d} /\ r' = [r EXCEPT !.a = 0, !.tag = "lo"] /\ t' = <<0, t[2]>>)
        \\Inv == TypeOK /\ r.a <= {d}{s}
        \\====
        \\
    ;
    return std.fmt.allocPrint(gpa, tmpl, .{ a0, b0, tag0, a0, b0, lim, lim, inv_lim, extra });
}

test "prove: triage_depth sensitivity (depth 0 catches 1-step bug; shallow vs deep radius)" {
    const gpa = testing.allocator;
    const tla1 =
        \\---- MODULE OneStepBug ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x + 1
        \\Inv == x < 1
        \\====
    ;
    var r0 = try test_prove(tla1, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{
        .triage_depth = 0,
    });
    defer r0.deinit(gpa);
    try testing.expectEqual(CtiTriage.reachable_bug, r0.triage);
    try testing.expectEqual(@as(?u32, 0), r0.cti.?.reach_depth);

    const tla5 =
        \\---- MODULE FiveStepBug ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 6 /\ x' = x + 1
        \\Inv == x < 5
        \\====
    ;
    var r_shallow = try test_prove(tla5, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{
        .triage_depth = 2,
    });
    defer r_shallow.deinit(gpa);
    try testing.expectEqual(CtiTriage.unreachable_strengthen_inv, r_shallow.triage);
    try testing.expectEqual(@as(u32, 2), r_shallow.cti.?.triage_depth_explored);
    try testing.expect(!r_shallow.cti.?.unreachable_exact);

    var r_deep = try test_prove(tla5, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{
        .triage_depth = 5,
    });
    defer r_deep.deinit(gpa);
    try testing.expectEqual(CtiTriage.reachable_bug, r_deep.triage);
    try testing.expectEqual(@as(?u32, 4), r_deep.cti.?.reach_depth);
}

test "symbolic & prove: tuples, records, UNION, set_map, fcn_single (:>), fcn_combine (@@)" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE WideOps ----
        \\EXTENDS Naturals, FiniteSets, TLC
        \\VARIABLES r, pair, bag
        \\TypeOK ==
        \\    /\ r \in [a: Nat, b: Nat]
        \\    /\ pair \in (Nat \X BOOLEAN)
        \\    /\ bag \in SUBSET {1, 2, 3}
        \\Init ==
        \\    /\ r = [a |-> 1, b |-> 1]
        \\    /\ pair = <<1, TRUE>>
        \\    /\ bag = UNION {{1}, {2}}
        \\Step ==
        \\    /\ r' = [a |-> r.a + 1, b |-> r.b + 1]
        \\    /\ pair' = <<pair[1] + 1, ~pair[2]>>
        \\    /\ bag' = (bag \cup {3}) \cap {1, 2, 3}
        \\Inv ==
        \\    /\ TypeOK
        \\    /\ r.a = r.b
        \\    /\ pair[1] = r.a
        \\    /\ 1 \in bag
        \\    /\ LET m == (1 :> r.a) @@ (2 :> r.b) IN m[1] = m[2]
        \\    /\ 2 \in {k + 1 : k \in {1, 2}}
        \\====
    ;
    const cfg = "INIT Init\nNEXT Step\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rp = try test_prove(tla, cfg, .{});
    defer rp.deinit(gpa);
    try testing.expectEqual(CtiTriage.proved, rp.triage);

    var rs = try test_symbolic(tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 4,
        .check_deadlock = false,
    });
    defer rs.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, rs.status);
    try testing.expect(rs.symbolic_proved);
}

test "soundness P0: domain closure rejects or widens growing sets and sequence length changes" {
    const gpa = testing.allocator;
    const grow_set_tla =
        \\---- MODULE GrowSet ----
        \\VARIABLE S
        \\Init == S = {1}
        \\Next == S' = S \cup {2}
        \\Inv == 2 \notin S
        \\====
    ;
    const grow_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rs_grow = try test_symbolic(grow_set_tla, grow_cfg, .{
        .symbolic = true,
        .symbolic_depth = 4,
        .check_deadlock = false,
    });
    defer rs_grow.deinit(gpa);
    try testing.expect(!rs_grow.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.invariant, rs_grow.status);

    var rp_grow = try test_prove(grow_set_tla, grow_cfg, .{ .triage_depth = 3 });
    defer rp_grow.deinit(gpa);
    try testing.expectEqual(CtiTriage.reachable_bug, rp_grow.triage);

    const unbounded_set_tla =
        \\---- MODULE UnboundedSet ----
        \\EXTENDS Naturals
        \\VARIABLE S
        \\Init == S = {1}
        \\Next == \E y \in Nat : S' = S \cup {y}
        \\Inv == 2 \notin S
        \\====
    ;
    var rs_unb = try test_symbolic(unbounded_set_tla, grow_cfg, .{
        .symbolic = true,
        .symbolic_depth = 4,
        .check_deadlock = false,
    });
    defer rs_unb.deinit(gpa);
    try testing.expect(!rs_unb.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.runtime_error, rs_unb.status);

    const tail_tla =
        \\---- MODULE TailSeq ----
        \\EXTENDS Sequences
        \\VARIABLE s
        \\Init == s = <<1, 2>>
        \\Next == s' = Tail(s)
        \\Inv == Len(s) = 2
        \\====
    ;
    var rs_tail = try test_symbolic(tail_tla, grow_cfg, .{
        .symbolic = true,
        .symbolic_depth = 4,
        .check_deadlock = false,
    });
    defer rs_tail.deinit(gpa);
    try testing.expect(!rs_tail.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.runtime_error, rs_tail.status);

    var rp_tail = try test_prove(tail_tla, grow_cfg, .{});
    defer rp_tail.deinit(gpa);
    try testing.expectEqual(CtiTriage.unknown, rp_tail.triage);

    const concat_tla =
        \\---- MODULE ConcatSeq ----
        \\EXTENDS Sequences
        \\VARIABLE s
        \\Init == s = <<1>>
        \\Next == s' = s \o <<2>>
        \\Inv == Len(s) = 1
        \\====
    ;
    var rs_cat = try test_symbolic(concat_tla, grow_cfg, .{
        .symbolic = true,
        .symbolic_depth = 3,
        .check_deadlock = false,
    });
    defer rs_cat.deinit(gpa);
    try testing.expect(!rs_cat.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.runtime_error, rs_cat.status);
}

test "soundness P0: symbolic set equality and set difference preserve extensionality" {
    const gpa = testing.allocator;
    const ext_tla =
        \\---- MODULE SetExt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 1
        \\Next == UNCHANGED x
        \\Inv == {x} # {x + 0}
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rs = try test_symbolic(ext_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs.deinit(gpa);
    try testing.expect(!rs.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.invariant, rs.status);

    var rp = try test_prove(ext_tla, cfg, .{});
    defer rp.deinit(gpa);
    try testing.expectEqual(CtiTriage.init_violated, rp.triage);

    const diff_tla =
        \\---- MODULE SetDiffExt ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x \in {1, 3}
        \\Next == UNCHANGED x
        \\Inv == ({x} \ {1}) # ({x} \ {2})
        \\====
    ;
    var rs_diff = try test_symbolic(diff_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs_diff.deinit(gpa);
    try testing.expect(!rs_diff.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.invariant, rs_diff.status);

    const ok_tla =
        \\---- MODULE SetExtSafe ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 1
        \\Next == UNCHANGED x
        \\Inv == {x} = {x + 0} /\ ({x} \ {2}) = ({x} \ {3})
        \\====
    ;
    var rs_ok = try test_symbolic(ok_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs_ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, rs_ok.status);
    try testing.expect(rs_ok.symbolic_proved);
}

test "soundness P0: record field names pre-scanned and EnumTable frozen rejects late strings" {
    const gpa = testing.allocator;
    const domain_tla =
        \\---- MODULE DomainRecField ----
        \\VARIABLE x
        \\Init == x = "a"
        \\Next == x' \in DOMAIN [b |-> x]
        \\Inv == x = "a"
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rs = try test_symbolic(domain_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 3,
        .check_deadlock = false,
    });
    defer rs.deinit(gpa);
    try testing.expect(!rs.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.invariant, rs.status);

    var rp = try test_prove(domain_tla, cfg, .{ .triage_depth = 2 });
    defer rp.deinit(gpa);
    try testing.expectEqual(CtiTriage.reachable_bug, rp.triage);

    var h: TestHarness = undefined;
    try h.init_in_place(gpa, domain_tla, cfg);
    defer h.deinit(gpa);
    var enums: EnumTable = .{};
    defer enums.deinit(gpa);
    const a_id = h.env.pool.mk_str(try h.env.strings.intern(gpa, "a")) catch unreachable;
    _ = try enums.intern_val(gpa, &h.env, a_id);
    enums.freeze();
    const late_id = h.env.pool.mk_str(try h.env.strings.intern(gpa, "late_str")) catch unreachable;
    try testing.expectError(error.Unsupported, enums.intern_val(gpa, &h.env, late_id));
}

test "soundness P1: deadlock enabledness eliminates witness vars and fails loud on replay errors" {
    const gpa = testing.allocator;
    const huge_live_tla =
        \\---- MODULE HugeWitnessLive ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == \E i \in 1..1000000000 : x' \in 1..i
        \\====
    ;
    var rs_live = try test_symbolic(huge_live_tla, "INIT Init\nNEXT Next\n", .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = true,
    });
    defer rs_live.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, rs_live.status);
    try testing.expect(rs_live.symbolic_proved);

    const huge_empty_tla =
        \\---- MODULE HugeWitnessDeadlock ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == \E i \in -5..0 : x' \in 1..i
        \\====
    ;
    var rs_dl = try test_symbolic(huge_empty_tla, "INIT Init\nNEXT Next\n", .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = true,
    });
    defer rs_dl.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.deadlock, rs_dl.status);

    const huge_div_tla =
        \\---- MODULE HugeNonElim ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == \E i \in 1..1000000000 : (i \div 2 = 3) /\ x' = i
        \\====
    ;
    var rs_non = try test_symbolic(huge_div_tla, "INIT Init\nNEXT Next\n", .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = true,
    });
    defer rs_non.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, rs_non.status);
    try testing.expect(!rs_non.symbolic_proved);
}

test "soundness P1: out-of-domain, missing CASE, and empty CHOOSE fail unless guarded" {
    const gpa = testing.allocator;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";

    const oob_tla =
        \\---- MODULE OutOfDomainSeq ----
        \\EXTENDS Integers
        \\VARIABLE i
        \\Init == i = 0
        \\Next == UNCHANGED i
        \\Inv == <<1>>[i] \in Int
        \\====
    ;
    var rs_oob = try test_symbolic(oob_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs_oob.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, rs_oob.status);
    try testing.expect(!rs_oob.symbolic_proved);

    var rp_oob = try test_prove(oob_tla, cfg, .{});
    defer rp_oob.deinit(gpa);
    try testing.expect(rp_oob.triage != .proved);

    const guarded_tla =
        \\---- MODULE GuardedOutOfDomain ----
        \\EXTENDS Integers
        \\VARIABLE i
        \\Init == i = 0
        \\Next == UNCHANGED i
        \\Inv == (i > 0) => (<<1>>[i] \in Int)
        \\====
    ;
    var rs_ok = try test_symbolic(guarded_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs_ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, rs_ok.status);
    try testing.expect(rs_ok.symbolic_proved);

    const case_tla =
        \\---- MODULE MissingCase ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Inv == (CASE x = 1 -> 1) \in Int
        \\====
    ;
    var rs_case = try test_symbolic(case_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs_case.deinit(gpa);
    try testing.expect(!rs_case.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.runtime_error, rs_case.status);

    const choose_tla =
        \\---- MODULE WitnesslessChoose ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Inv == (CHOOSE y \in {1, 2} : y > 5) \in Int
        \\====
    ;
    var rs_ch = try test_symbolic(choose_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs_ch.deinit(gpa);
    try testing.expect(!rs_ch.symbolic_proved);
    try testing.expectEqual(types.CheckStatus.runtime_error, rs_ch.status);
}

test "soundness P1: nested quantifier inside function definition keeps domain stacks in lockstep" {
    const gpa = testing.allocator;
    const nested_tla =
        \\---- MODULE FcnNestedQuant ----
        \\EXTENDS Integers
        \\VARIABLE f
        \\Init == f = [i \in 1..2 |-> \A j \in 1..2 : i + j > 0]
        \\Next == UNCHANGED f
        \\Inv == f[1] /\ f[2]
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rs = try test_symbolic(nested_tla, cfg, .{
        .symbolic = true,
        .symbolic_depth = 2,
        .check_deadlock = false,
    });
    defer rs.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, rs.status);
    try testing.expect(rs.symbolic_proved);

    var rp = try test_prove(nested_tla, cfg, .{});
    defer rp.deinit(gpa);
    try testing.expectEqual(CtiTriage.proved, rp.triage);
}

test "soundness P0: prove consecution catches partial fault on disabled branch and constraint" {
    const gpa = testing.allocator;
    const trap_tla =
        \\---- MODULE ProvePartialTrap ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x = 0 /\ x' = 1) \/ (x = 1 /\ <<1>>[x + 1] = 0 /\ FALSE /\ x' = x)
        \\Inv == x \in {0, 1}
        \\====
    ;
    const trap_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rp_trap = try test_prove(trap_tla, trap_cfg, .{});
    defer rp_trap.deinit(gpa);
    try testing.expectEqual(CtiTriage.unknown, rp_trap.triage);
    try testing.expect(!rp_trap.consecution_proved);

    const cons_tla =
        \\---- MODULE ProveConsTrap ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x = 0 /\ x' = 1
        \\Inv == x \in {0, 1}
        \\Cons == x = 0 \/ <<1>>[x + 1] = 1
        \\====
    ;
    const cons_cfg =
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTRAINT Cons\nCHECK_DEADLOCK FALSE\n";
    var rp_cons = try test_prove(cons_tla, cons_cfg, .{});
    defer rp_cons.deinit(gpa);
    try testing.expectEqual(CtiTriage.unknown, rp_cons.triage);
    try testing.expect(!rp_cons.consecution_proved);
}
