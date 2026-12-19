//! Loaded specification and AST role analysis for mutation testing.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const ast_kids = @import("ast_kids.zig");
const bundled = @import("bundled.zig");
const cfg_parser = @import("cfg_parser.zig");
const intern = @import("intern.zig");
const lexer = @import("lexer.zig");
const mem_util = @import("mem_util.zig");
const module_loader = @import("module_loader.zig");
const parser = @import("parser.zig");
const mt = @import("mutate_types.zig");
const source = @import("mutate_source.zig");

const Allocator = std.mem.Allocator;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const StrId = intern.StrId;
const invalid_id = ast.invalid_id;
const cfg_size_max = mt.cfg_size_max;
const walk_steps_max = mt.walk_steps_max;
const walk_opts = mt.walk_opts;
const resolve_spec_paths = source.resolve_spec_paths;
const LineIndex = source.LineIndex;

pub const LoadedSpec = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    root: ast.ModuleId = invalid_id,
    sources: std.ArrayList(module_loader.SourceSlice) = .empty,
    indices: std.ArrayList(LineIndex) = .empty,
    token_lists: std.ArrayList([]lexer.Token) = .empty,
    cfg_text: []u8 = &.{},

    pub fn load_buffers(
        gpa: Allocator,
        io: std.Io,
        tla_src: []const u8,
        cfg_src: []const u8,
    ) !*LoadedSpec {
        assert(tla_src.len > 0);
        assert(cfg_src.len <= cfg_size_max);
        const s = try create_empty(gpa);
        errdefer s.destroy(gpa);
        var loaded: module_loader.Loaded = undefined;
        var diag: parser.Diagnostic = .{};
        try module_loader.load_source(gpa, io, &s.strings, &s.store, tla_src, &loaded, &diag);
        defer loaded.deinit(gpa);
        s.root = loaded.root;
        try cfg_parser.parse(gpa, &s.strings, cfg_src, &s.cfg);
        s.cfg_text = try gpa.dupe(u8, cfg_src);
        const root_name = s.strings.get(s.store.modules.items[s.root].name);
        try s.append_source_slice(gpa, root_name, tla_src);
        return s;
    }

    pub fn load_file(
        gpa: Allocator,
        io: std.Io,
        spec_path: []const u8,
        cfg_path_opt: ?[]const u8,
        library_dirs: []const []const u8,
    ) !*LoadedSpec {
        assert(spec_path.len > 0);
        assert(library_dirs.len <= 256);
        const s = try create_empty(gpa);
        errdefer s.destroy(gpa);
        var raw_sources: std.ArrayList(module_loader.SourceSlice) = .empty;
        defer module_loader.free_sources(gpa, &raw_sources);
        var loaded: module_loader.Loaded = undefined;
        var diag: module_loader.LoadDiagnostic = .{};
        defer diag.deinit(gpa);
        try module_loader.load_diag_opts(
            gpa,
            io,
            &s.strings,
            &s.store,
            spec_path,
            &loaded,
            &diag,
            .{ .library_dirs = library_dirs, .record_sources = &raw_sources },
        );
        defer loaded.deinit(gpa);
        s.root = loaded.root;
        var paths = try resolve_spec_paths(gpa, spec_path, cfg_path_opt);
        defer paths.deinit(gpa);
        s.cfg_text = try mem_util.read_file_capped(gpa, io, paths.config_path, cfg_size_max);
        try cfg_parser.parse(gpa, &s.strings, s.cfg_text, &s.cfg);
        for (raw_sources.items, 0..) |slice, i| {
            if (i > 0 and bundled.get(slice.name) != null) continue;
            try s.append_source_slice(gpa, slice.name, slice.bytes);
        }
        assert(s.sources.items.len >= 1);
        return s;
    }

    fn create_empty(gpa: Allocator) !*LoadedSpec {
        const s = try gpa.create(LoadedSpec);
        errdefer gpa.destroy(s);
        try s.strings.init_in_place(gpa);
        ast.AstStore.init_in_place(&s.store);
        ast.CfgSpec.init_in_place(&s.cfg);
        s.root = invalid_id;
        s.sources = .empty;
        s.indices = .empty;
        s.token_lists = .empty;
        s.cfg_text = &.{};
        assert(s.store.nodes.items.len == 0);
        assert(s.sources.items.len == 0);
        return s;
    }

    fn append_source_slice(
        self: *LoadedSpec,
        gpa: Allocator,
        name: []const u8,
        bytes: []const u8,
    ) !void {
        assert(name.len > 0);
        assert(bytes.len > 0);
        const name_copy = try gpa.dupe(u8, name);
        errdefer gpa.free(name_copy);
        const bytes_copy = try gpa.dupe(u8, bytes);
        errdefer gpa.free(bytes_copy);
        var idx = try LineIndex.init(gpa, bytes_copy);
        errdefer idx.deinit(gpa);
        const toks = try lexer.lex(gpa, bytes_copy, .module);
        errdefer gpa.free(toks);
        try self.sources.append(gpa, .{ .name = name_copy, .bytes = bytes_copy });
        errdefer _ = self.sources.pop();
        try self.indices.append(gpa, idx);
        errdefer _ = self.indices.pop();
        try self.token_lists.append(gpa, toks);
    }

    pub fn destroy(self: *LoadedSpec, gpa: Allocator) void {
        assert(self.sources.items.len == self.indices.items.len);
        assert(self.sources.items.len == self.token_lists.items.len);
        for (self.indices.items) |*idx| idx.deinit(gpa);
        self.indices.deinit(gpa);
        for (self.token_lists.items) |toks| gpa.free(toks);
        self.token_lists.deinit(gpa);
        module_loader.free_sources(gpa, &self.sources);
        if (self.cfg_text.len > 0) gpa.free(self.cfg_text);
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
        gpa.destroy(self);
    }

    pub fn module_index_for_loc(self: *const LoadedSpec, loc: ast.SrcLoc) ?u32 {
        assert(self.sources.items.len >= 1);
        if (loc.module_name == invalid_id) return null;
        const name = self.strings.get(loc.module_name);
        for (self.sources.items, 0..) |src, i| {
            if (std.mem.eql(u8, src.name, name)) return @intCast(i);
        }
        return null;
    }

    /// Combines all loaded user modules with `mod_idx` replaced by `mod_bytes` (root always first).
    pub fn build_combined(
        self: *const LoadedSpec,
        gpa: Allocator,
        mod_idx: u32,
        mod_bytes: []const u8,
    ) ![]u8 {
        assert(mod_idx < self.sources.items.len);
        assert(mod_bytes.len > 0);
        if (self.sources.items.len == 1) return gpa.dupe(u8, mod_bytes);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        for (self.sources.items, 0..) |src, i| {
            if (i > 0) try out.append(gpa, '\n');
            const slice = if (i == mod_idx) mod_bytes else src.bytes;
            try out.appendSlice(gpa, slice);
        }
        return out.toOwnedSlice(gpa);
    }

    pub fn find_def_by_name(self: *const LoadedSpec, name_id: StrId) ?DefId {
        assert(self.root < self.store.modules.items.len);
        assert(name_id < self.strings.count());
        var i: usize = self.store.modules.items.len;
        while (i > 0) {
            i -= 1;
            const mod = self.store.modules.items[i];
            const defs = ast.AstStore.get_slice(DefId, &self.store.def_ids, mod.defs);
            for (defs) |did| {
                const d = self.store.defs.items[did];
                if (d.name == name_id and d.body != invalid_id) return did;
            }
        }
        return null;
    }
};

/// Iterative classification of spec definitions: oracles vs Init vs Next actions & fairness.
pub const SpecRoles = struct {
    oracle_defs: std.AutoHashMapUnmanaged(StrId, void) = .empty,
    init_defs: std.AutoHashMapUnmanaged(StrId, void) = .empty,
    mod_vars: std.AutoHashMapUnmanaged(StrId, void) = .empty,
    action_ops: std.AutoHashMapUnmanaged(StrId, void) = .empty,
    action_defs: std.ArrayList(DefId) = .empty,
    next_node: NodeId = invalid_id,
    next_disjuncts: std.ArrayList(NodeId) = .empty,
    fairness_nodes: std.ArrayList(NodeId) = .empty,

    pub fn deinit(self: *SpecRoles, gpa: Allocator) void {
        assert(self.action_defs.items.len <= walk_steps_max);
        assert(self.next_disjuncts.items.len <= walk_steps_max);
        mem_util.deinit_fields(self, gpa);
        self.* = .{};
    }

    pub fn analyze(gpa: Allocator, spec: *const LoadedSpec) !SpecRoles {
        assert(spec.root < spec.store.modules.items.len);
        assert(spec.sources.items.len >= 1);
        var roles: SpecRoles = .{};
        errdefer roles.deinit(gpa);
        try collect_vars_and_oracles(gpa, spec, &roles);
        try compute_action_op_names(gpa, spec, &roles);
        try extract_spec_roots(gpa, spec, &roles);
        if (roles.next_node != invalid_id) {
            try collect_next_disjuncts(gpa, spec, roles.next_node, &roles.next_disjuncts);
            try collect_reachable_action_defs(gpa, spec, roles.next_node, &roles);
        }
        return roles;
    }
};

fn collect_vars_and_oracles(gpa: Allocator, spec: *const LoadedSpec, roles: *SpecRoles) !void {
    assert(spec.root < spec.store.modules.items.len);
    assert(roles.mod_vars.count() == 0);
    for (spec.store.modules.items) |mod| {
        const vars = ast.AstStore.get_slice(StrId, &spec.store.str_ids, mod.variables);
        for (vars) |v| try roles.mod_vars.put(gpa, v, {});
        const defs = ast.AstStore.get_slice(DefId, &spec.store.def_ids, mod.defs);
        for (defs) |did| {
            const d = spec.store.defs.items[did];
            if (d.is_statement) try roles.oracle_defs.put(gpa, d.name, {});
        }
    }
    const cfg = &spec.cfg;
    for (cfg.invariants.items) |id| try roles.oracle_defs.put(gpa, id, {});
    for (cfg.properties.items) |id| try roles.oracle_defs.put(gpa, id, {});
    for (cfg.constraints.items) |id| try roles.oracle_defs.put(gpa, id, {});
    for (cfg.action_constraints.items) |id| try roles.oracle_defs.put(gpa, id, {});
    for (cfg.postconditions.items) |id| try roles.oracle_defs.put(gpa, id, {});
    for (cfg.possible.items) |id| try roles.oracle_defs.put(gpa, id, {});
    const single_oracles = [_]StrId{
        cfg.symmetry, cfg.view, cfg.alias, cfg.rl_reward,
    };
    for (single_oracles) |id| {
        if (id != invalid_id) try roles.oracle_defs.put(gpa, id, {});
    }
    for ([_][]const u8{ "TypeOK", "TypeInvariant", "TypeInv" }) |ty| {
        if (spec.strings.lookup(ty)) |sid| try roles.oracle_defs.put(gpa, sid, {});
    }
}

/// Fixed-point over all defs: marks every def containing primes or UNCHANGED transitively.
fn compute_action_op_names(gpa: Allocator, spec: *const LoadedSpec, roles: *SpecRoles) !void {
    assert(spec.store.defs.items.len < invalid_id);
    assert(roles.action_ops.count() == 0);
    var work: std.ArrayList(NodeId) = .empty;
    defer work.deinit(gpa);
    var pass: u32 = 0;
    while (pass < 16) : (pass += 1) {
        var changed = false;
        for (spec.store.defs.items) |def| {
            if (def.body == invalid_id or roles.action_ops.contains(def.name)) continue;
            if (try expr_is_action(gpa, &spec.store, def.body, &roles.action_ops, &work)) {
                try roles.action_ops.put(gpa, def.name, {});
                changed = true;
            }
        }
        if (!changed) break;
    }
}

pub fn expr_is_action(
    gpa: Allocator,
    store: *const ast.AstStore,
    root: NodeId,
    action_ops: *const std.AutoHashMapUnmanaged(StrId, void),
    work: *std.ArrayList(NodeId),
) !bool {
    assert(root < store.nodes.items.len);
    assert(store.nodes.items.len == store.locs.items.len);
    work.clearRetainingCapacity();
    try work.append(gpa, root);
    var steps: u32 = 0;
    while (work.pop()) |nid| {
        if (steps >= walk_steps_max) break;
        steps += 1;
        switch (store.node(nid)) {
            .op => |op| {
                if (op.kind == .prime or op.kind == .unchanged or op.kind == .box_act or
                    op.kind == .angle_act or op.kind == .wf or op.kind == .sf) return true;
            },
            .ident => |id| if (action_ops.contains(id.name)) return true,
            .apply => |ap| if (action_ops.contains(ap.op_name)) return true,
            else => {},
        }
        try ast_kids.push_children_list(store, gpa, work, nid, walk_opts);
    }
    return false;
}

fn extract_spec_roots(gpa: Allocator, spec: *const LoadedSpec, roles: *SpecRoles) !void {
    assert(spec.root < spec.store.modules.items.len);
    assert(roles.next_node == invalid_id);
    const cfg = &spec.cfg;
    if (cfg.init_name != invalid_id) try roles.init_defs.put(gpa, cfg.init_name, {});
    if (cfg.next_name != invalid_id) {
        if (spec.find_def_by_name(cfg.next_name)) |did| {
            roles.next_node = spec.store.defs.items[did].body;
            try roles.action_defs.append(gpa, did);
        }
        return;
    }
    if (cfg.spec_name == invalid_id) return;
    const spec_did = spec.find_def_by_name(cfg.spec_name) orelse return;
    var work: std.ArrayList(NodeId) = .empty;
    defer work.deinit(gpa);
    try work.append(gpa, spec.store.defs.items[spec_did].body);
    var seen_defs: std.AutoHashMapUnmanaged(DefId, void) = .empty;
    defer seen_defs.deinit(gpa);
    try seen_defs.put(gpa, spec_did, {});
    var steps: u32 = 0;
    while (work.pop()) |nid| {
        if (steps >= 4096) break;
        steps += 1;
        try classify_spec_conjunct(gpa, spec, nid, roles, &work, &seen_defs);
    }
}

fn classify_spec_conjunct(
    gpa: Allocator,
    spec: *const LoadedSpec,
    nid: NodeId,
    roles: *SpecRoles,
    work: *std.ArrayList(NodeId),
    seen_defs: *std.AutoHashMapUnmanaged(DefId, void),
) !void {
    assert(nid < spec.store.nodes.items.len);
    assert(spec.root < spec.store.modules.items.len);
    switch (spec.store.node(nid)) {
        .op => |op| switch (op.kind) {
            .and_op, .conj_list => {
                const args = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, op.args);
                for (args) |arg| try work.append(gpa, arg);
            },
            .always => {
                const args = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, op.args);
                if (args.len == 1) {
                    const inner = spec.store.node(args[0]);
                    if (inner == .op and inner.op.kind == .box_act) {
                        const ba = ast.AstStore.get_slice(
                            NodeId,
                            &spec.store.node_ids,
                            inner.op.args,
                        );
                        if (ba.len >= 1) roles.next_node = ba[0];
                    }
                }
            },
            .wf, .sf => try roles.fairness_nodes.append(gpa, nid),
            else => {},
        },
        .quant => |q| if (q.is_forall) try work.append(gpa, q.body),
        .ident => |id| {
            if (spec.find_def_by_name(id.name)) |did| {
                const d = spec.store.defs.items[did];
                if (d.params.len == 0 and !seen_defs.contains(did)) {
                    try seen_defs.put(gpa, did, {});
                    const body = spec.store.node(d.body);
                    if (body == .op and (body.op.kind == .and_op or body.op.kind == .conj_list or
                        body.op.kind == .wf or body.op.kind == .sf or body.op.kind == .always))
                    {
                        try work.append(gpa, d.body);
                    } else {
                        try roles.init_defs.put(gpa, id.name, {});
                    }
                }
            }
        },
        else => {},
    }
}

/// Unwraps top-level `Next` definition reference, disjunctions (`\/`), and `\E` quantifiers.
pub fn collect_next_disjuncts(
    gpa: Allocator,
    spec: *const LoadedSpec,
    next_root: NodeId,
    out: *std.ArrayList(NodeId),
) !void {
    assert(next_root < spec.store.nodes.items.len);
    assert(out.items.len == 0);
    var start = next_root;
    var follow: u32 = 0;
    while (follow < 8) : (follow += 1) {
        const expr = spec.store.node(start);
        if (expr != .ident or expr.ident.module_alias != invalid_id) break;
        const did = spec.find_def_by_name(expr.ident.name) orelse break;
        const d = spec.store.defs.items[did];
        if (d.params.len != 0 or d.body == invalid_id) break;
        start = d.body;
    }
    var stack: std.ArrayList(NodeId) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, start);
    var steps: u32 = 0;
    while (stack.pop()) |nid| {
        if (steps >= 4096) break;
        steps += 1;
        switch (spec.store.node(nid)) {
            .op => |op| if (op.kind == .disj_list or op.kind == .or_op) {
                const args = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, op.args);
                var i: usize = args.len;
                while (i > 0) {
                    i -= 1;
                    try stack.append(gpa, args[i]);
                }
            } else {
                try out.append(gpa, nid);
            },
            .quant => |q| if (!q.is_forall) {
                try stack.append(gpa, q.body);
            } else {
                try out.append(gpa, nid);
            },
            else => try out.append(gpa, nid),
        }
    }
}

fn collect_reachable_action_defs(
    gpa: Allocator,
    spec: *const LoadedSpec,
    next_root: NodeId,
    roles: *SpecRoles,
) !void {
    assert(next_root < spec.store.nodes.items.len);
    assert(spec.root < spec.store.modules.items.len);
    var seen: std.AutoHashMapUnmanaged(DefId, void) = .empty;
    defer seen.deinit(gpa);
    for (roles.action_defs.items) |did| try seen.put(gpa, did, {});
    var work: std.ArrayList(NodeId) = .empty;
    defer work.deinit(gpa);
    try work.append(gpa, next_root);
    var steps: u32 = 0;
    while (work.pop()) |nid| {
        if (steps >= walk_steps_max) break;
        steps += 1;
        const ref_name: ?StrId = switch (spec.store.node(nid)) {
            .ident => |id| if (id.module_alias == invalid_id) id.name else null,
            .apply => |ap| if (ap.module_alias == invalid_id) ap.op_name else null,
            else => null,
        };
        if (ref_name) |rname| {
            if (!roles.oracle_defs.contains(rname) and !roles.init_defs.contains(rname)) {
                if (spec.find_def_by_name(rname)) |did| {
                    const d = spec.store.defs.items[did];
                    if (!seen.contains(did) and spec.module_index_for_loc(d.loc) != null) {
                        try seen.put(gpa, did, {});
                        try roles.action_defs.append(gpa, did);
                        try work.append(gpa, d.body);
                    }
                }
            }
        }
        try ast_kids.push_children_list(&spec.store, gpa, &work, nid, walk_opts);
    }
}
