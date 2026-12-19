//! Parsed module/cfg bundle and state-space AST closure hashing for `cache.zig`.

const std = @import("std");
const assert = std.debug.assert;
const Blake3 = std.crypto.hash.Blake3;
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const ast_kids = @import("ast_kids.zig");
const parser = @import("parser.zig");
const cfg_parser = @import("cfg_parser.zig");
const cache_types = @import("cache_types.zig");
const cache_hash = @import("cache_hash.zig");

const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const invalid = intern.invalid_id;
const Error = cache_types.Error;
const ast_walk_cap = cache_types.ast_walk_cap;
const ModuleSlice = cache_types.ModuleSlice;
const hash_u8 = cache_hash.hash_u8;
const hash_u32 = cache_hash.hash_u32;
const hash_i64 = cache_hash.hash_i64;
const hash_bytes = cache_hash.hash_bytes;
const less_bytes = cache_hash.less_bytes;

// ==================================================================== State-Space AST Closure

pub const ParsedBundle = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    mod_ids: std.ArrayList(ast.ModuleId) = .empty,
    has_cfg: bool = false,
    usable: bool = false,

    pub fn parse(
        gpa: Allocator,
        mods: []const ModuleSlice,
        cfg_opt: ?[]const u8,
    ) Error!ParsedBundle {
        assert(mods.len <= std.math.maxInt(u32));
        var b: ParsedBundle = undefined;
        try b.strings.init_in_place(gpa);
        errdefer b.strings.deinit(gpa);
        ast.AstStore.init_in_place(&b.store);
        errdefer b.store.deinit(gpa);
        ast.CfgSpec.init_in_place(&b.cfg);
        errdefer b.cfg.deinit(gpa);
        b.mod_ids = .empty;
        errdefer b.mod_ids.deinit(gpa);
        b.has_cfg = false;
        b.usable = false;
        if (mods.len == 0) return b;
        var imports: parser.Imports = .{ .allocator = gpa };
        defer imports.deinit();
        for (mods) |m| {
            var diag: parser.Diagnostic = .{};
            const first_mod: u32 = @intCast(b.store.modules.items.len);
            _ = parser.parse_module_imports(
                gpa,
                &b.strings,
                &b.store,
                m.bytes,
                &diag,
                &imports,
            ) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return b;
            };
            var idx = first_mod;
            while (idx < b.store.modules.items.len) : (idx += 1) {
                try b.mod_ids.append(gpa, idx);
            }
        }
        if (cfg_opt) |cfg_src| {
            cfg_parser.parse(gpa, &b.strings, cfg_src, &b.cfg) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return b;
            };
            b.has_cfg = true;
        }
        const has_roots = b.has_cfg and
            (b.cfg.spec_name != invalid or
                (b.cfg.init_name != invalid and b.cfg.next_name != invalid));
        b.usable = has_roots;
        assert(b.mod_ids.items.len >= mods.len);
        return b;
    }

    pub fn deinit(self: *ParsedBundle, gpa: Allocator) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        assert(!self.usable or self.has_cfg);
        self.mod_ids.deinit(gpa);
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
    }

    pub fn text_of(self: *const ParsedBundle, sid: StrId) []const u8 {
        assert(sid != invalid);
        const t = self.strings.get(sid);
        assert(t.len <= std.math.maxInt(u32));
        return t;
    }

    fn hash_opt_sid(self: *const ParsedBundle, h: *Blake3, sid: StrId) void {
        assert(self.usable);
        if (sid == invalid) {
            hash_u8(h, 0);
        } else {
            hash_u8(h, 1);
            hash_bytes(h, self.text_of(sid));
        }
        assert(self.has_cfg);
    }

    fn hash_sorted_sids(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        sids: []const StrId,
    ) Error!void {
        assert(sids.len <= std.math.maxInt(u32));
        var names = try gpa.alloc([]const u8, sids.len);
        defer gpa.free(names);
        for (sids, 0..) |sid, i| names[i] = self.text_of(sid);
        std.mem.sort([]const u8, names, {}, less_bytes);
        hash_u32(h, @intCast(names.len));
        for (names) |nm| hash_bytes(h, nm);
        assert(names.len == sids.len);
    }

    pub fn hash_state_space_cfg(self: *const ParsedBundle, gpa: Allocator, h: *Blake3) Error!void {
        assert(self.usable);
        assert(self.has_cfg);
        self.hash_opt_sid(h, self.cfg.spec_name);
        self.hash_opt_sid(h, self.cfg.init_name);
        self.hash_opt_sid(h, self.cfg.next_name);
        self.hash_opt_sid(h, self.cfg.symmetry);
        self.hash_opt_sid(h, self.cfg.view);
        try self.hash_sorted_sids(gpa, h, self.cfg.constraints.items);
        try self.hash_sorted_sids(gpa, h, self.cfg.action_constraints.items);
        try self.hash_cfg_constants(gpa, h);
    }

    fn hash_cfg_constants(self: *const ParsedBundle, gpa: Allocator, h: *Blake3) Error!void {
        assert(self.has_cfg);
        const cs = self.cfg.constants.items;
        const order = try gpa.alloc(usize, cs.len);
        defer gpa.free(order);
        for (order, 0..) |*slot, i| slot.* = i;
        const Ctx = struct {
            b: *const ParsedBundle,
            fn less(ctx: @This(), ia: usize, ib: usize) bool {
                const a = ctx.b.cfg.constants.items[ia];
                const bb = ctx.b.cfg.constants.items[ib];
                const o1 = std.mem.order(u8, ctx.b.text_of(a.name), ctx.b.text_of(bb.name));
                if (o1 != .eq) return o1 == .lt;
                return ia < ib;
            }
        };
        std.mem.sort(usize, order, Ctx{ .b = self }, Ctx.less);
        hash_u32(h, @intCast(cs.len));
        var stack: std.ArrayList(ast.RangeSlice) = .empty;
        defer stack.deinit(gpa);
        for (order) |idx| {
            const c = cs[idx];
            hash_bytes(h, self.text_of(c.name));
            self.hash_opt_sid(h, c.module_name);
            hash_u8(h, @backingInt(c.kind));
            hash_i64(h, c.int_val);
            hash_u8(h, @intFromBool(c.bool_val));
            self.hash_opt_sid(h, c.str_val);
            self.hash_opt_sid(h, c.override_name);
            try self.hash_const_items(gpa, h, c.items, &stack);
        }
        assert(order.len == cs.len);
    }

    fn hash_const_items(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        root: ast.RangeSlice,
        stack: *std.ArrayList(ast.RangeSlice),
    ) Error!void {
        assert(stack.items.len == 0);
        if (root.len == 0) {
            hash_u32(h, 0);
            return;
        }
        try stack.append(gpa, root);
        var guard: usize = 0;
        while (stack.pop()) |range| : (guard += 1) {
            assert(guard < ast_walk_cap);
            const slice = ast.AstStore.get_slice(ast.CfgConstVal, &self.cfg.const_items, range);
            hash_u32(h, @intCast(slice.len));
            for (slice) |item| {
                hash_u8(h, @backingInt(item));
                switch (item) {
                    .int_val => |iv| hash_i64(h, iv),
                    .bool_val => |bv| hash_u8(h, @intFromBool(bv)),
                    .str_val => |sv| hash_bytes(h, self.text_of(sv)),
                    .model_val => |mv| hash_bytes(h, self.text_of(mv)),
                    .set_vals => |sub| try stack.append(gpa, sub),
                }
            }
        }
        assert(stack.items.len == 0);
    }

    /// Hashes the by-name reachable definition closure across every module. When `inv_name` is
    /// non-null, seeds from that invariant name (and hashes its text); otherwise seeds from the
    /// cfg state-space roots.
    pub fn hash_reachable_closure(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        inv_name: ?StrId,
    ) Error!void {
        assert(self.usable);
        assert(inv_name == null or inv_name.? != invalid);
        var reachable: std.AutoHashMapUnmanaged(StrId, void) = .empty;
        defer reachable.deinit(gpa);
        var queue: std.ArrayList(StrId) = .empty;
        defer queue.deinit(gpa);
        if (inv_name) |name| {
            try mark_name(gpa, &reachable, &queue, name);
        } else {
            try self.seed_state_space_roots(gpa, &reachable, &queue);
        }
        try self.close_reachable_defs(gpa, &reachable, &queue);
        if (inv_name) |name| hash_bytes(h, self.text_of(name));
        hash_u32(h, @intCast(self.mod_ids.items.len));
        var expr_stack: std.ArrayList(NodeId) = .empty;
        defer expr_stack.deinit(gpa);
        for (self.mod_ids.items) |mid| {
            try self.hash_module_closure(gpa, h, mid, &reachable, &expr_stack);
        }
        assert(expr_stack.items.len == 0);
    }

    fn seed_state_space_roots(
        self: *const ParsedBundle,
        gpa: Allocator,
        reachable: *std.AutoHashMapUnmanaged(StrId, void),
        queue: *std.ArrayList(StrId),
    ) Error!void {
        assert(self.has_cfg);
        const singles = [_]StrId{
            self.cfg.spec_name,
            self.cfg.init_name,
            self.cfg.next_name,
            self.cfg.symmetry,
            self.cfg.view,
        };
        for (singles) |sid| try mark_name(gpa, reachable, queue, sid);
        for (self.cfg.constraints.items) |sid| try mark_name(gpa, reachable, queue, sid);
        for (self.cfg.action_constraints.items) |sid| try mark_name(gpa, reachable, queue, sid);
        for (self.cfg.constants.items) |c| {
            try mark_name(gpa, reachable, queue, c.override_name);
        }
        var expr_stack: std.ArrayList(NodeId) = .empty;
        defer expr_stack.deinit(gpa);
        for (self.store.modules.items) |mod| {
            for (ast.AstStore.get_slice(ast.AssumeDecl, &self.store.assumes, mod.assumes)) |a| {
                try self.collect_expr_refs(gpa, a.body, reachable, queue, &expr_stack);
            }
            for (ast.AstStore.get_slice(ast.InstId, &self.store.inst_ids, mod.insts)) |iid| {
                const inst = self.store.insts.items[iid];
                for (ast.AstStore.get_slice(ast.Subst, &self.store.substs, inst.substs)) |sub| {
                    try self.collect_expr_refs(gpa, sub.expr, reachable, queue, &expr_stack);
                }
            }
            for (ast.AstStore.get_slice(ast.DefId, &self.store.def_ids, mod.defs)) |did| {
                const d = self.store.defs.items[did];
                if (d.inst_id != invalid) try mark_name(gpa, reachable, queue, d.name);
            }
        }
        assert(expr_stack.items.len == 0);
    }

    fn close_reachable_defs(
        self: *const ParsedBundle,
        gpa: Allocator,
        reachable: *std.AutoHashMapUnmanaged(StrId, void),
        queue: *std.ArrayList(StrId),
    ) Error!void {
        assert(reachable.count() >= queue.items.len);
        var expr_stack: std.ArrayList(NodeId) = .empty;
        defer expr_stack.deinit(gpa);
        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            assert(head < ast_walk_cap);
            const target = queue.items[head];
            for (self.store.defs.items) |d| {
                if (d.name != target) continue;
                if (d.body != invalid) {
                    try self.collect_expr_refs(gpa, d.body, reachable, queue, &expr_stack);
                }
                if (d.inst_id != invalid) {
                    const inst = self.store.insts.items[d.inst_id];
                    for (ast.AstStore.get_slice(ast.Subst, &self.store.substs, inst.substs)) |sub| {
                        try self.collect_expr_refs(gpa, sub.expr, reachable, queue, &expr_stack);
                    }
                }
            }
        }
        assert(expr_stack.items.len == 0);
    }

    fn hash_module_closure(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        mid: ast.ModuleId,
        reachable: *const std.AutoHashMapUnmanaged(StrId, void),
        expr_stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(mid < self.store.modules.items.len);
        assert(expr_stack.items.len == 0);
        const mod = self.store.modules.items[mid];
        hash_bytes(h, self.text_of(mod.name));
        try self.hash_str_range(h, mod.extends);
        try self.hash_str_range(h, mod.variables);
        self.hash_params(h, mod.constants);
        const assumes = ast.AstStore.get_slice(ast.AssumeDecl, &self.store.assumes, mod.assumes);
        hash_u32(h, @intCast(assumes.len));
        for (assumes) |a| {
            hash_u8(h, @intFromBool(a.is_axiom));
            try self.hash_expr(gpa, h, a.body, expr_stack);
        }
        const insts = ast.AstStore.get_slice(ast.InstId, &self.store.inst_ids, mod.insts);
        hash_u32(h, @intCast(insts.len));
        for (insts) |iid| try self.hash_inst(gpa, h, iid, expr_stack);
        const defs = ast.AstStore.get_slice(ast.DefId, &self.store.def_ids, mod.defs);
        var kept: u32 = 0;
        for (defs) |did| {
            const d = self.store.defs.items[did];
            if (!reachable.contains(d.name)) continue;
            kept += 1;
            try self.hash_def(gpa, h, d, expr_stack);
        }
        hash_u32(h, kept);
    }

    fn hash_str_range(self: *const ParsedBundle, h: *Blake3, r: ast.RangeSlice) Error!void {
        assert(@as(u64, r.start) + r.len <= self.store.str_ids.items.len);
        const sids = ast.AstStore.get_slice(StrId, &self.store.str_ids, r);
        hash_u32(h, @intCast(sids.len));
        for (sids) |sid| hash_bytes(h, self.text_of(sid));
        assert(sids.len == r.len);
    }

    fn hash_inst(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        iid: ast.InstId,
        expr_stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(iid < self.store.insts.items.len);
        const inst = self.store.insts.items[iid];
        self.hash_opt_sid(h, inst.alias);
        hash_bytes(h, self.text_of(inst.module_name));
        hash_u8(h, @intFromBool(inst.is_local));
        const ps = ast.AstStore.get_slice(ast.Param, &self.store.params, inst.params);
        hash_u32(h, @intCast(ps.len));
        for (ps) |p| {
            hash_bytes(h, self.text_of(p.name));
            hash_u8(h, p.arity);
        }
        const subs = ast.AstStore.get_slice(ast.Subst, &self.store.substs, inst.substs);
        hash_u32(h, @intCast(subs.len));
        for (subs) |sub| {
            hash_bytes(h, self.text_of(sub.target));
            try self.hash_expr(gpa, h, sub.expr, expr_stack);
        }
        assert(expr_stack.items.len == 0);
    }

    fn hash_def(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        d: ast.DefNode,
        expr_stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(d.name != invalid);
        hash_bytes(h, self.text_of(d.name));
        hash_u8(h, @intFromBool(d.is_local));
        hash_u8(h, @intFromBool(d.is_recursive));
        const ps = ast.AstStore.get_slice(ast.Param, &self.store.params, d.params);
        hash_u32(h, @intCast(ps.len));
        for (ps) |p| {
            hash_bytes(h, self.text_of(p.name));
            hash_u8(h, p.arity);
        }
        if (d.body != invalid) {
            hash_u8(h, 1);
            try self.hash_expr(gpa, h, d.body, expr_stack);
        } else {
            hash_u8(h, 0);
        }
        if (d.inst_id != invalid) {
            hash_u8(h, 1);
            try self.hash_inst(gpa, h, d.inst_id, expr_stack);
        } else {
            hash_u8(h, 0);
        }
        assert(expr_stack.items.len == 0);
    }

    pub fn hash_invariant_clauses(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
    ) Error!void {
        assert(self.usable);
        var expr_stack: std.ArrayList(NodeId) = .empty;
        defer expr_stack.deinit(gpa);
        try self.hash_named_pred_list(gpa, h, self.cfg.invariants.items, &expr_stack);
        try self.hash_named_pred_list(gpa, h, self.cfg.properties.items, &expr_stack);
        assert(expr_stack.items.len == 0);
    }

    fn hash_named_pred_list(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        sids: []const StrId,
        expr_stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(sids.len <= std.math.maxInt(u32));
        const order = try gpa.alloc(StrId, sids.len);
        defer gpa.free(order);
        @memcpy(order, sids);
        const Ctx = struct {
            b: *const ParsedBundle,
            fn less(ctx: @This(), a: StrId, bb: StrId) bool {
                return std.mem.order(u8, ctx.b.text_of(a), ctx.b.text_of(bb)) == .lt;
            }
        };
        std.mem.sort(StrId, order, Ctx{ .b = self }, Ctx.less);
        hash_u32(h, @intCast(order.len));
        for (order) |sid| {
            hash_bytes(h, self.text_of(sid));
            for (self.store.defs.items) |d| {
                if (d.name == sid) try self.hash_def(gpa, h, d, expr_stack);
            }
        }
        assert(expr_stack.items.len == 0);
    }

    fn collect_expr_refs(
        self: *const ParsedBundle,
        gpa: Allocator,
        root: NodeId,
        reachable: *std.AutoHashMapUnmanaged(StrId, void),
        queue: *std.ArrayList(StrId),
        stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(stack.items.len == 0);
        if (root == invalid) return;
        assert(root < self.store.nodes.items.len);
        try stack.append(gpa, root);
        var guard: usize = 0;
        while (stack.pop()) |nid| : (guard += 1) {
            assert(guard < ast_walk_cap);
            assert(nid < self.store.nodes.items.len);
            const e = self.store.nodes.items[nid];
            switch (e) {
                .ident => |id| {
                    try mark_name(gpa, reachable, queue, id.name);
                    try mark_name(gpa, reachable, queue, id.module_alias);
                },
                .apply => |ap| {
                    try mark_name(gpa, reachable, queue, ap.op_name);
                    try mark_name(gpa, reachable, queue, ap.module_alias);
                },
                else => {},
            }
            try ast_kids.push_children_list(&self.store, gpa, stack, nid, .{ .reverse = true });
        }
        assert(stack.items.len == 0);
    }

    fn hash_expr(
        self: *const ParsedBundle,
        gpa: Allocator,
        h: *Blake3,
        root: NodeId,
        stack: *std.ArrayList(NodeId),
    ) Error!void {
        assert(stack.items.len == 0);
        if (root == invalid) {
            hash_u8(h, 0xff);
            return;
        }
        assert(root < self.store.nodes.items.len);
        try stack.append(gpa, root);
        var guard: usize = 0;
        while (stack.pop()) |nid| : (guard += 1) {
            assert(guard < ast_walk_cap);
            assert(nid < self.store.nodes.items.len);
            const e = self.store.nodes.items[nid];
            hash_u8(h, @backingInt(e));
            self.hash_expr_meta(h, e);
            try ast_kids.push_children_list(&self.store, gpa, stack, nid, .{ .reverse = true });
        }
        assert(stack.items.len == 0);
    }

    fn hash_str_ids(self: *const ParsedBundle, h: *Blake3, r: ast.RangeSlice) void {
        assert(self.usable);
        assert(@as(u64, r.start) + r.len <= self.store.str_ids.items.len);
        hash_u32(h, r.len);
        for (ast.AstStore.get_slice(StrId, &self.store.str_ids, r)) |sid| {
            hash_bytes(h, self.text_of(sid));
        }
    }

    fn hash_params(self: *const ParsedBundle, h: *Blake3, r: ast.RangeSlice) void {
        assert(self.usable);
        assert(@as(u64, r.start) + r.len <= self.store.params.items.len);
        hash_u32(h, r.len);
        for (ast.AstStore.get_slice(ast.Param, &self.store.params, r)) |p| {
            hash_bytes(h, self.text_of(p.name));
            hash_u8(h, p.arity);
        }
    }

    fn hash_bound(self: *const ParsedBundle, h: *Blake3, b: ast.Bound) void {
        assert(self.usable);
        assert(@as(u64, b.names.start) + b.names.len <= self.store.str_ids.items.len);
        hash_u8(h, @intFromBool(b.is_tuple));
        hash_u8(h, @intFromBool(b.set_node != invalid));
        self.hash_str_ids(h, b.names);
    }

    fn hash_bounds(self: *const ParsedBundle, h: *Blake3, r: ast.RangeSlice) void {
        assert(self.usable);
        assert(@as(u64, r.start) + r.len <= self.store.bounds.items.len);
        hash_u32(h, r.len);
        for (ast.AstStore.get_slice(ast.Bound, &self.store.bounds, r)) |b| {
            self.hash_bound(h, b);
        }
    }

    fn hash_except_meta(self: *const ParsedBundle, h: *Blake3, updates_r: ast.RangeSlice) void {
        assert(self.usable);
        assert(@as(u64, updates_r.start) + updates_r.len <= self.store.except_updates.items.len);
        const ups = ast.AstStore.get_slice(ast.ExceptUpdate, &self.store.except_updates, updates_r);
        hash_u32(h, @intCast(ups.len));
        for (ups) |up| {
            const ps = ast.AstStore.get_slice(
                ast.ExceptPathElem,
                &self.store.except_paths,
                up.path,
            );
            hash_u32(h, @intCast(ps.len));
            for (ps) |pe| {
                hash_u8(h, @intFromBool(pe.is_field));
                if (pe.is_field) hash_bytes(h, self.text_of(pe.field_name));
            }
        }
    }

    fn hash_let_meta(
        self: *const ParsedBundle,
        h: *Blake3,
        defs_r: ast.RangeSlice,
        insts_r: ast.RangeSlice,
    ) void {
        assert(self.usable);
        assert(@as(u64, defs_r.start) + defs_r.len <= self.store.def_ids.items.len);
        const ds = ast.AstStore.get_slice(ast.DefId, &self.store.def_ids, defs_r);
        hash_u32(h, @intCast(ds.len));
        for (ds) |did| {
            const d = self.store.defs.items[did];
            assert(d.body == invalid or d.body < self.store.nodes.items.len);
            hash_bytes(h, self.text_of(d.name));
            self.hash_params(h, d.params);
            hash_u8(h, @intFromBool(d.is_local));
            hash_u8(h, @intFromBool(d.is_recursive));
            hash_u8(h, @intFromBool(d.body != invalid));
            hash_u8(h, @intFromBool(d.inst_id != invalid));
        }
        const is = ast.AstStore.get_slice(ast.InstId, &self.store.inst_ids, insts_r);
        hash_u32(h, @intCast(is.len));
        for (is) |iid| {
            const inst = self.store.insts.items[iid];
            self.hash_opt_sid(h, inst.alias);
            hash_bytes(h, self.text_of(inst.module_name));
            self.hash_params(h, inst.params);
            hash_u8(h, @intFromBool(inst.is_local));
            const subs = ast.AstStore.get_slice(ast.Subst, &self.store.substs, inst.substs);
            hash_u32(h, @intCast(subs.len));
            for (subs) |sub| hash_bytes(h, self.text_of(sub.target));
        }
    }

    fn hash_subexpr_part(self: *const ParsedBundle, h: *Blake3, part: ast.SubexprPart) void {
        assert(self.usable);
        assert(self.has_cfg);
        hash_u8(h, @backingInt(part));
        switch (part) {
            .index => |idx| hash_u32(h, idx),
            .name => |sid| hash_bytes(h, self.text_of(sid)),
            .bind_args => |args| hash_u32(h, args.len),
            .left, .right, .body, .at => {},
        }
    }

    fn hash_expr_meta(self: *const ParsedBundle, h: *Blake3, e: ast.Expr) void {
        assert(self.usable);
        switch (e) {
            .bool_lit => |v| hash_u8(h, @intFromBool(v)),
            .int_lit => |v| hash_i64(h, v),
            .str_lit => |s| hash_bytes(h, self.text_of(s)),
            .ident => |id| {
                hash_bytes(h, self.text_of(id.name));
                self.hash_opt_sid(h, id.module_alias);
            },
            .op => |o| {
                hash_u8(h, @backingInt(o.kind));
                hash_u32(h, o.args.len);
            },
            .apply => |ap| {
                hash_bytes(h, self.text_of(ap.op_name));
                self.hash_opt_sid(h, ap.module_alias);
                hash_u32(h, ap.args.len);
            },
            .apply_expr => |ae| hash_u32(h, ae.args.len),
            .fcn_apply => |fa| hash_u32(h, fa.args.len),
            .field_access => |fa| hash_bytes(h, self.text_of(fa.field)),
            .case_expr => |ce| {
                hash_u32(h, ce.arms.len);
                hash_u8(h, @intFromBool(ce.other != ast.invalid_id));
            },
            .let_in => |li| self.hash_let_meta(h, li.defs, li.insts),
            .quant => |q| {
                hash_u8(h, @intFromBool(q.is_forall));
                self.hash_bounds(h, q.bounds);
            },
            .choose => |ch| self.hash_bound(h, ch.bound),
            .set_filter => |sf| self.hash_bound(h, sf.bound),
            .set_map => |sm| self.hash_bounds(h, sm.bounds),
            .fcn_def => |fd| {
                self.hash_opt_sid(h, fd.rec_name);
                self.hash_bounds(h, fd.bounds);
            },
            .record, .record_set => |r| {
                const fs = ast.AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, r);
                hash_u32(h, @intCast(fs.len));
                for (fs) |f| hash_bytes(h, self.text_of(f.name));
            },
            .except => |ex| self.hash_except_meta(h, ex.updates),
            .lambda => |lm| self.hash_params(h, lm.params),
            .temporal_quant => |tq| {
                hash_u8(h, @intFromBool(tq.is_forall));
                self.hash_str_ids(h, tq.names);
            },
            .label => |lb| {
                hash_bytes(h, self.text_of(lb.name));
                self.hash_str_ids(h, lb.params);
            },
            .subexpr => |se| self.hash_subexpr_part(h, se.part),
            .at_val, .if_expr => {},
        }
        assert(self.has_cfg);
    }
};

fn mark_name(
    gpa: Allocator,
    reachable: *std.AutoHashMapUnmanaged(StrId, void),
    queue: *std.ArrayList(StrId),
    sid: StrId,
) Error!void {
    assert(reachable.count() <= ast_walk_cap);
    if (sid == invalid) return;
    if (reachable.contains(sid)) return;
    try reachable.put(gpa, sid, {});
    try queue.append(gpa, sid);
    assert(reachable.contains(sid));
}
