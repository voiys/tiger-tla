//! Binding-scope and EXCEPT-walk primitives shared by the POR `Analyzer` and `general_ir`.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const invalid = intern.invalid_id;
const none = value.none;

/// Binding-scope, variable-resolution and EXCEPT-walk primitives shared by the POR `Analyzer`
/// and `general_ir.MaskAnalyzer`. `Self` provides `env`, `work`/`wsp`, `bound`/`bound_is_thunk`/
/// `bsp`, and `mark_opaque`; a `bound_dom` field opts into per-name domain tracking
/// (`bound_dom_for_node`, `push_bound_names_doms`).
pub const ScopeOps = struct {
    pub fn bound_thunk(self: anytype, name: StrId) ?bool {
        assert(name != invalid);
        assert(self.bsp <= self.bound.len);
        var k = self.bsp;
        while (k > 0) {
            k -= 1;
            if (self.bound[k] == name) return self.bound_is_thunk[k];
        }
        return null;
    }

    pub fn is_bound(self: anytype, name: StrId) bool {
        assert(name != invalid);
        assert(self.bsp <= self.bound.len);
        return self.bound_thunk(name) != null;
    }

    pub fn resolve_var(
        self: anytype,
        name: StrId,
        alias: StrId,
        env: u32,
    ) error{OutOfMemory}!?u32 {
        assert(name != invalid);
        assert(env < self.env.cells.items.len);
        var cur_name = name;
        var cur_alias = alias;
        var cur_env = env;
        var hop: u32 = 0;
        while (hop < 16) : (hop += 1) {
            if (cur_alias == invalid and self.is_bound(cur_name)) return null;
            const res = self.env.resolve_ref(cur_name, cur_alias, cur_env, &.{}) catch |err|
                switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return null,
                };
            if (res.kind == .sym and res.sym.kind == .variable) {
                return self.env.var_index.get(res.name);
            }
            if (res.kind == .expr) {
                const e = self.env.node(res.node);
                if (e == .ident) {
                    cur_name = e.ident.name;
                    cur_alias = e.ident.module_alias;
                    cur_env = res.env;
                    continue;
                }
            }
            return null;
        }
        return null;
    }

    pub fn as_primed_var(self: anytype, n: NodeId, env: u32) error{OutOfMemory}!?u32 {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        const e = self.env.node(n);
        if (e != .op or e.op.kind != .prime) return null;
        const inner = self.env.node_ids(e.op.args)[0];
        const ie = self.env.node(inner);
        if (ie != .ident) return null;
        return try self.resolve_var(ie.ident.name, ie.ident.module_alias, env);
    }

    pub fn step_except(
        self: anytype,
        base: NodeId,
        updates_r: ast.RangeSlice,
        env: u32,
        primed: bool,
    ) void {
        assert(base != invalid);
        assert(env < self.env.cells.items.len);
        self.push(.{ .kind = .expr, .node = base, .env = env, .primed = primed });
        const ups_store = &self.env.store.except_updates;
        const ups = AstStore.get_slice(ast.ExceptUpdate, ups_store, updates_r);
        for (ups) |up| {
            self.push(.{ .kind = .expr, .node = up.value, .env = env, .primed = primed });
            const path = AstStore.get_slice(
                ast.ExceptPathElem,
                &self.env.store.except_paths,
                up.path,
            );
            for (path) |pe| {
                if (!pe.is_field) {
                    self.push(
                        .{ .kind = .expr, .node = pe.key_node, .env = env, .primed = primed },
                    );
                }
            }
        }
    }

    pub fn push_bound_names(self: anytype, names: []const StrId, is_thunk: bool) bool {
        const Self = @typeInfo(@TypeOf(self)).pointer.child;
        const has_doms = @hasField(Self, "bound_dom");
        assert(self.bsp <= self.bound.len);
        assert(names.len <= std.math.maxInt(u16));
        if (self.bsp + names.len > self.bound.len or self.wsp + 1 >= self.work.len) {
            self.mark_opaque();
            return false;
        }
        for (names) |nm| {
            self.bound[self.bsp] = nm;
            self.bound_is_thunk[self.bsp] = is_thunk;
            if (comptime has_doms) self.bound_dom[self.bsp] = none;
            self.bsp += 1;
        }
        self.push(.{ .kind = .pop_bound, .count = @intCast(names.len) });
        return true;
    }

    pub fn step_quant(
        self: anytype,
        bounds_r: ast.RangeSlice,
        body: NodeId,
        env: u32,
        is_action: bool,
        primed: bool,
    ) void {
        const Self = @typeInfo(@TypeOf(self)).pointer.child;
        const has_doms = @hasField(Self, "bound_dom");
        assert(body != invalid);
        assert(env < self.env.cells.items.len);
        const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
        var names_buf: [32]StrId = undefined;
        var doms_buf: [32]ValueId = undefined;
        var nc: usize = 0;
        for (bs) |b| {
            const nms = self.env.str_ids(b.names);
            if (nc + nms.len > names_buf.len) {
                self.mark_opaque();
                return;
            }
            if (comptime has_doms) {
                const bdom = self.bound_dom_for_node(b, env, names_buf[0..nc]);
                @memset(doms_buf[nc .. nc + nms.len], bdom);
            }
            @memcpy(names_buf[nc .. nc + nms.len], nms);
            nc += nms.len;
        }
        const pushed = if (comptime has_doms)
            self.push_bound_names_doms(names_buf[0..nc], doms_buf[0..nc])
        else
            self.push_bound_names(names_buf[0..nc], false);
        if (pushed) {
            self.push(.{
                .kind = if (is_action) .action else .expr,
                .node = body,
                .env = env,
                .primed = primed,
            });
        }
        for (bs) |b| {
            if (b.set_node != invalid) {
                self.push(.{ .kind = .expr, .node = b.set_node, .env = env, .primed = primed });
            }
        }
    }

    pub fn step_single_bound(
        self: anytype,
        b: ast.Bound,
        body: NodeId,
        env: u32,
        primed: bool,
    ) void {
        const Self = @typeInfo(@TypeOf(self)).pointer.child;
        const has_doms = @hasField(Self, "bound_dom");
        assert(body != invalid);
        assert(env < self.env.cells.items.len);
        const nms = self.env.str_ids(b.names);
        var doms_buf: [32]ValueId = undefined;
        const pushed = if (comptime has_doms) blk: {
            if (nms.len > doms_buf.len) break :blk self.push_bound_names(nms, false);
            @memset(doms_buf[0..nms.len], self.bound_dom_for_node(b, env, &.{}));
            break :blk self.push_bound_names_doms(nms, doms_buf[0..nms.len]);
        } else self.push_bound_names(nms, false);
        if (pushed) self.push(.{ .kind = .expr, .node = body, .env = env, .primed = primed });
        if (b.set_node != invalid) {
            self.push(.{ .kind = .expr, .node = b.set_node, .env = env, .primed = primed });
        }
    }
};
