//! Hand-built `AstStore` module builder used by evaluator and BFS unit tests.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");

const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const InstId = ast.InstId;
const ModuleId = ast.ModuleId;
const RangeSlice = ast.RangeSlice;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;

/// Builds `AstStore` modules by hand (tests here and in general_bfs.zig).
pub const TestBuilder = struct {
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
    store: *AstStore,

    pub fn s(b: TestBuilder, text: []const u8) StrId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(text.len <= std.math.maxInt(u32));
        return b.strings.intern(b.gpa, text) catch unreachable;
    }

    pub fn n(b: TestBuilder, e: ast.Expr) NodeId {
        assert(b.store.nodes.items.len < invalid);
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        return b.store.add_node(b.gpa, e, .{}) catch unreachable;
    }

    pub fn int(b: TestBuilder, x: i64) NodeId {
        assert(b.store.nodes.items.len < invalid);
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        return b.n(.{ .int_lit = x });
    }

    pub fn str(b: TestBuilder, text: []const u8) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(text.len <= std.math.maxInt(u32));
        return b.n(.{ .str_lit = b.s(text) });
    }

    pub fn boolean(b: TestBuilder, v: bool) NodeId {
        assert(b.store.nodes.items.len < invalid);
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        return b.n(.{ .bool_lit = v });
    }

    pub fn id(b: TestBuilder, name: []const u8) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(name.len <= std.math.maxInt(u32));
        return b.n(.{ .ident = .{ .name = b.s(name), .module_alias = invalid } });
    }

    pub fn qid(b: TestBuilder, alias: []const u8, name: []const u8) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(alias.len <= std.math.maxInt(u32));
        return b.n(.{ .ident = .{ .name = b.s(name), .module_alias = b.s(alias) } });
    }

    pub fn nodes(b: TestBuilder, xs: []const NodeId) RangeSlice {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(xs.len <= std.math.maxInt(u32));
        return AstStore.add_slice(NodeId, &b.store.node_ids, b.gpa, xs) catch unreachable;
    }

    pub fn op(b: TestBuilder, kind: ast.OpKind, args: []const NodeId) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(args.len <= std.math.maxInt(u32));
        return b.n(.{ .op = .{ .kind = kind, .args = b.nodes(args) } });
    }

    pub fn app(b: TestBuilder, name: []const u8, args: []const NodeId) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(name.len <= std.math.maxInt(u32));
        return b.n(
            .{ .apply = .{ .op_name = b.s(name), .module_alias = invalid, .args = b.nodes(args) } },
        );
    }

    pub fn primed(b: TestBuilder, name: []const u8) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(name.len <= std.math.maxInt(u32));
        return b.op(.prime, &.{b.id(name)});
    }

    pub fn names(b: TestBuilder, xs: []const []const u8) RangeSlice {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(xs.len <= std.math.maxInt(u32));
        const start: u32 = @intCast(b.store.str_ids.items.len);
        for (xs) |x| b.store.str_ids.append(b.gpa, b.s(x)) catch unreachable;
        return .{ .start = start, .len = @intCast(xs.len) };
    }

    pub fn bound(b: TestBuilder, xs: []const []const u8, set: NodeId) ast.Bound {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(xs.len <= std.math.maxInt(u32));
        return .{ .names = b.names(xs), .is_tuple = false, .set_node = set };
    }

    pub fn bounds(b: TestBuilder, bs: []const ast.Bound) RangeSlice {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(bs.len <= std.math.maxInt(u32));
        return AstStore.add_slice(ast.Bound, &b.store.bounds, b.gpa, bs) catch unreachable;
    }

    pub fn quant(
        b: TestBuilder,
        forall: bool,
        var_name: []const u8,
        set: NodeId,
        body: NodeId,
    ) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(var_name.len <= std.math.maxInt(u32));
        const bs = b.bounds(&.{b.bound(&.{var_name}, set)});
        return b.n(.{ .quant = .{ .is_forall = forall, .bounds = bs, .body = body } });
    }

    pub fn fcn(b: TestBuilder, var_name: []const u8, set: NodeId, body: NodeId) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(var_name.len <= std.math.maxInt(u32));
        const bs = b.bounds(&.{b.bound(&.{var_name}, set)});
        return b.n(.{ .fcn_def = .{ .bounds = bs, .body = body, .rec_name = invalid } });
    }

    pub fn except1(b: TestBuilder, base: NodeId, keys: []const NodeId, val: NodeId) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(base != invalid);
        const start: u32 = @intCast(b.store.except_paths.items.len);
        for (keys) |k| b.store.except_paths.append(
            b.gpa,
            .{ .is_field = false, .key_node = k, .field_name = invalid },
        ) catch unreachable;
        const path: RangeSlice = .{ .start = start, .len = @intCast(keys.len) };
        const ups = AstStore.add_slice(
            ast.ExceptUpdate,
            &b.store.except_updates,
            b.gpa,
            &.{.{ .path = path, .value = val }},
        ) catch unreachable;
        return b.n(.{ .except = .{ .base = base, .updates = ups } });
    }

    pub fn params(b: TestBuilder, xs: []const []const u8) RangeSlice {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(xs.len <= std.math.maxInt(u32));
        const start: u32 = @intCast(b.store.params.items.len);
        for (xs) |x| b.store.params.append(
            b.gpa,
            .{ .name = b.s(x), .arity = 0 },
        ) catch unreachable;
        return .{ .start = start, .len = @intCast(xs.len) };
    }

    pub fn def(b: TestBuilder, name: []const u8, ps: []const []const u8, body: NodeId) DefId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(name.len <= std.math.maxInt(u32));
        return b.store.add_def(b.gpa, .{
            .name = b.s(name),
            .params = b.params(ps),
            .body = body,
            .is_local = false,
            .is_recursive = false,
            .inst_id = invalid,
            .loc = .{},
        }) catch unreachable;
    }

    pub fn defs(b: TestBuilder, ds: []const DefId) RangeSlice {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(ds.len <= std.math.maxInt(u32));
        return AstStore.add_slice(DefId, &b.store.def_ids, b.gpa, ds) catch unreachable;
    }

    pub fn let_in(b: TestBuilder, ds: []const DefId, body: NodeId) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(ds.len <= std.math.maxInt(u32));
        return b.n(.{ .let_in = .{ .defs = b.defs(ds), .insts = .{}, .body = body } });
    }

    pub fn module(
        b: TestBuilder,
        name: []const u8,
        extends: []const []const u8,
        vars: []const []const u8,
        consts: []const []const u8,
        ds: []const DefId,
    ) ModuleId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(name.len <= std.math.maxInt(u32));
        return b.module_with(
            name,
            .{ .extends = extends, .vars = vars, .consts = consts, .defs = ds },
        );
    }

    pub const Parts = struct {
        extends: []const []const u8 = &.{},
        vars: []const []const u8 = &.{},
        consts: []const []const u8 = &.{},
        /// arity of each constant (all zero when empty)
        arities: []const u8 = &.{},
        defs: []const DefId = &.{},
        insts: []const InstId = &.{},
        assumes: []const ast.AssumeDecl = &.{},
    };

    pub fn module_with(b: TestBuilder, name: []const u8, parts: Parts) ModuleId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(parts.arities.len == 0 or parts.arities.len == parts.consts.len);
        const consts = b.params(parts.consts);
        for (parts.arities, 0..) |a, k| b.store.params.items[consts.start + k].arity = a;
        const st = b.store;
        return st.add_module(b.gpa, .{
            .name = b.s(name),
            .extends = b.names(parts.extends),
            .variables = b.names(parts.vars),
            .constants = consts,
            .defs = b.defs(parts.defs),
            .insts = AstStore.add_slice(InstId, &st.inst_ids, b.gpa, parts.insts) catch unreachable,
            .assumes = AstStore.add_slice(
                ast.AssumeDecl,
                &st.assumes,
                b.gpa,
                parts.assumes,
            ) catch unreachable,
            .submodules = .{},
        }) catch unreachable;
    }

    /// `alias(ps) == INSTANCE module WITH substs` (`alias` empty: an unnamed instance).
    pub fn inst(
        b: TestBuilder,
        alias: []const u8,
        module_name: []const u8,
        ps: []const []const u8,
        substs: []const ast.Subst,
        is_local: bool,
    ) InstId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(module_name.len > 0);
        const sl = AstStore.add_slice(ast.Subst, &b.store.substs, b.gpa, substs) catch unreachable;
        return b.store.add_inst(b.gpa, .{
            .alias = if (alias.len == 0) invalid else b.s(alias),
            .module_name = b.s(module_name),
            .params = b.params(ps),
            .substs = sl,
            .is_local = is_local,
            .loc = .{},
        }) catch unreachable;
    }

    /// The definition node of a named instance (with the instance's parameters).
    pub fn inst_def(b: TestBuilder, i: InstId) DefId {
        assert(i < b.store.insts.items.len);
        const in = b.store.insts.items[i];
        assert(in.alias != invalid);
        return b.store.add_def(b.gpa, .{
            .name = in.alias,
            .params = in.params,
            .body = invalid,
            .is_local = in.is_local,
            .is_recursive = false,
            .inst_id = i,
            .loc = .{},
        }) catch unreachable;
    }

    pub fn local_def(b: TestBuilder, name: []const u8, ps: []const []const u8, body: NodeId) DefId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(body != invalid);
        const d = b.def(name, ps, body);
        b.store.defs.items[d].is_local = true;
        return d;
    }

    pub fn subst(b: TestBuilder, target: []const u8, expr: NodeId) ast.Subst {
        assert(expr < b.store.nodes.items.len);
        assert(target.len > 0);
        return .{ .target = b.s(target), .expr = expr };
    }

    /// `alias(args)!name(more)` as the parser builds it (all arguments in one list).
    pub fn qapp(b: TestBuilder, alias: []const u8, name: []const u8, args: []const NodeId) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(alias.len > 0);
        return b.n(.{ .apply = .{
            .op_name = b.s(name),
            .module_alias = b.s(alias),
            .args = b.nodes(args),
        } });
    }

    pub fn lambda(b: TestBuilder, ps: []const []const u8, body: NodeId) NodeId {
        assert(b.store.nodes.items.len == b.store.locs.items.len);
        assert(body != invalid);
        return b.n(.{ .lambda = .{ .params = b.params(ps), .body = body } });
    }
};
