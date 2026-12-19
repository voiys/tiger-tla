//! Cells, scopes and the first half of model setup (modules, owners, builtins, imports).
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const SetupError = ev_core.SetupError;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const InstId = ast.InstId;
const ModuleId = ast.ModuleId;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;
const CellKind = et.CellKind;
const Cell = et.Cell;
const ModelEnv = ev_core.ModelEnv;

// ================================================================ cells and scopes

pub fn new_cell(self: *ModelEnv, c: Cell) Error!u32 {
    assert(c.scope < self.scopes.items.len);
    if (self.cells.items.len >= invalid - 8) return self.fail(
        "Too many environment bindings.",
        .{},
    );
    const id: u32 = @intCast(self.cells.items.len);
    try self.cells.append(self.gpa, c);
    assert(self.cells.items[id].name == c.name);
    return id;
}

pub fn bind(self: *ModelEnv, env: u32, kind: CellKind, name: StrId, a: u32, b: u32) Error!u32 {
    assert(env < self.cells.items.len);
    assert(name != invalid);
    const scope = self.cells.items[env].scope;
    return self.new_cell(
        .{ .kind = kind, .name = name, .next = env, .scope = scope, .a = a, .b = b },
    );
}

pub fn bind_val(self: *ModelEnv, env: u32, name: StrId, v: ValueId) Error!u32 {
    assert(v != none);
    assert(name != invalid);
    return self.bind(env, .val, name, v, 0);
}

pub fn new_scope(self: *ModelEnv, module: ModuleId, inst: InstId, subst_env: u32) Error!u32 {
    assert(module < self.store.modules.items.len);
    const sid: u32 = @intCast(self.scopes.items.len);
    try self.scopes.append(self.gpa, .{
        .module = module,
        .inst = inst,
        .subst_env = subst_env,
        .root = invalid,
        .base = sid,
    });
    const root = try self.new_cell(
        .{ .kind = .root, .name = invalid - 2, .next = invalid, .scope = sid },
    );
    self.scopes.items[sid].root = root;
    assert(self.cells.items[root].scope == sid);
    return sid;
}

pub fn scope_of(self: *const ModelEnv, env: u32) u32 {
    assert(env < self.cells.items.len);
    const s = self.cells.items[env].scope;
    assert(s < self.scopes.items.len);
    return s;
}

pub fn root_env(self: *const ModelEnv) u32 {
    assert(self.root_scope != invalid);
    const r = self.scopes.items[self.root_scope].root;
    assert(self.cells.items[r].kind == .root);
    return r;
}

/// The innermost cell of `env` that binds `name` (an unnamed LET instance binds every name
/// its module exports), or null.
pub fn lookup_local(self: *const ModelEnv, env: u32, name: StrId) ?u32 {
    assert(env < self.cells.items.len);
    var c = env;
    var guard: u32 = 0;
    while (c != invalid) : (guard += 1) {
        assert(guard <= self.cells.items.len);
        const cell = self.cells.items[c];
        if (cell.kind == .root) return null;
        if (cell.kind == .inst_open) {
            if (self.inst_exports(cell.a, name)) return c;
        } else if (cell.name == name) return c;
        c = cell.next;
    }
    return null;
}

/// The plain module-level def `name` in `scope_id`'s module when no `def_over` override
/// (CONSTANT substitution) replaces it; null if absent, instance-imported, or overridden.
pub fn lookup_unoverridden_def(self: *const ModelEnv, scope_id: u32, name: StrId) ?DefId {
    const sym = self.scope_sym(scope_id, name) orelse return null;
    if (sym.kind != .def or sym.scope != invalid) return null;
    if (self.def_over.contains(sym.id)) return null;
    assert(sym.id < self.store.defs.items.len);
    assert(self.store.defs.items[sym.id].name == name);
    return sym.id;
}

// ================================================================ setup

pub fn setup(self: *ModelEnv) SetupError!void {
    assert(!self.frozen);
    try self.setup_modules();
    self.root_scope = try self.new_scope(self.root_module, invalid, invalid);
    try self.setup_builtins();
    try self.build_all_syms();
    try self.setup_inst_scopes();
    try self.setup_levels();
    try self.validate_static_semantics();
    try self.check_int_literals();
    try self.setup_vars();
    try self.state_mem.resize(self.gpa, 2 * @as(usize, self.var_count()));
    @memset(self.state_mem.items, none);
    self.cur = 0;
    try self.setup_constants();
    self.consts_ready = true;
    try self.setup_spec();
    try self.setup_named_preds();
    try self.setup_properties();
    try self.freeze();
    assert(self.frozen);
}

/// TLC's SpecProcessor turns every numeral of every module into a value before checking and
/// fails on one it cannot represent (EC.TLC_INTEGER_TOO_BIG): magnitudes of 2^31 or more as
/// written, so also `-2147483648` and literals in branches that are never evaluated.
pub fn check_int_literals(self: *ModelEnv) SetupError!void {
    assert(self.store.nodes.items.len == self.store.locs.items.len);
    assert(self.store.nodes.items.len < invalid);
    for (self.store.nodes.items, 0..) |e, k| {
        if (e != .int_lit or @abs(e.int_lit) <= value.tlc_int_max) continue;
        const loc = self.store.locs.items[k];
        if (loc.line_start == 0 or loc.module_name == invalid) {
            return self.fail("TLC can't handle a number this big.", .{});
        }
        return self.fail(
            "TLC can't handle a number this big.\nline {d}, col {d} to line {d}, col {d} " ++
                "of module {s}",
            .{
                loc.line_start,                    loc.col_start, loc.line_end, loc.col_end,
                self.strings.get(loc.module_name),
            },
        );
    }
}

pub fn setup_modules(self: *ModelEnv) SetupError!void {
    const n = self.store.modules.items.len;
    assert(n > 0);
    try self.mod_syms.resize(self.gpa, n);
    for (self.mod_syms.items) |*t| t.* = .empty;
    try self.mod_ready.resize(self.gpa, n);
    @memset(self.mod_ready.items, false);
    try self.mod_reachable.resize(self.gpa, n);
    @memset(self.mod_reachable.items, false);
    try self.mod_std_mask.resize(self.gpa, n);
    @memset(self.mod_std_mask.items, 0);
    try self.mod_shadowed_ops.resize(self.gpa, n);
    @memset(self.mod_shadowed_ops.items, 0);
    for (self.store.modules.items, 0..) |m, k| {
        if (m.name == invalid) continue;
        const gop = try self.mod_by_name.getOrPut(self.gpa, m.name);
        if (!gop.found_existing) gop.value_ptr.* = @intCast(k);
    }
    try self.def_module.resize(self.gpa, self.store.defs.items.len);
    @memset(self.def_module.items, invalid);
    for (self.store.modules.items, 0..) |m, k| {
        for (AstStore.get_slice(DefId, &self.store.def_ids, m.defs)) |d| {
            if (self.def_module.items[d] == invalid) self.def_module.items[d] = @intCast(k);
        }
    }
    try self.setup_owners();
    assert(self.def_module.items.len == self.store.defs.items.len);
}

/// The module that declares each top-level instance (named ones may be definitions too), and
/// which modules have LOCAL members.
pub fn setup_owners(self: *ModelEnv) SetupError!void {
    assert(self.def_module.items.len == self.store.defs.items.len);
    try self.inst_module.resize(self.gpa, self.store.insts.items.len);
    @memset(self.inst_module.items, invalid);
    try self.mod_local.resize(self.gpa, self.store.modules.items.len);
    @memset(self.mod_local.items, false);
    const owners = self.inst_module.items;
    for (self.store.modules.items, 0..) |m, k| {
        for (AstStore.get_slice(DefId, &self.store.def_ids, m.defs)) |d| {
            const def = self.def_of(d);
            if (def.is_local) self.mod_local.items[k] = true;
            if (def.inst_id != invalid and owners[def.inst_id] == invalid) {
                owners[def.inst_id] = @intCast(k);
            }
        }
        for (AstStore.get_slice(InstId, &self.store.inst_ids, m.insts)) |i| {
            if (self.store.insts.items[i].is_local) self.mod_local.items[k] = true;
            if (owners[i] == invalid) owners[i] = @intCast(k);
        }
    }
    assert(self.mod_local.items.len == self.store.modules.items.len);
}

pub fn setup_builtins(self: *ModelEnv) SetupError!void {
    assert(self.builtin_names.count() == 0);
    for (stdlib.table, 0..) |entry, k| {
        const sid = self.strings.lookup(entry.name) orelse continue;
        const gop = try self.builtin_names.getOrPut(self.gpa, sid);
        if (!gop.found_existing) gop.value_ptr.* = @intCast(k);
    }
    assert(self.builtin_names.count() <= stdlib.table.len);
}

pub fn module_by_name(self: *const ModelEnv, name: StrId) ?ModuleId {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(name != invalid);
    return self.mod_by_name.get(name);
}

pub fn shadowable_op_bit(kind: ast.OpKind) ?u6 {
    return switch (kind) {
        .add => 0,
        .sub => 1,
        .mul => 2,
        .div_floor => 3,
        .div_real => 4,
        .mod_op => 5,
        .pow_op => 6,
        .lt => 7,
        .le => 8,
        .gt => 9,
        .ge => 10,
        .dot_dot => 11,
        .neg => 12,
        .cup => 13,
        .cap => 14,
        .set_diff => 15,
        .subseteq => 16,
        .seq_cat => 17,
        .fcn_single => 18,
        .fcn_combine => 19,
        .cdot => 20,
        else => null,
    };
}

pub fn shadowable_op_name(kind: ast.OpKind) []const u8 {
    assert(shadowable_op_bit(kind) != null);
    const name: []const u8 = switch (kind) {
        .add => "+",
        .sub => "-",
        .mul => "*",
        .div_floor => "\\div",
        .div_real => "/",
        .mod_op => "%",
        .pow_op => "^",
        .lt => "<",
        .le => "<=",
        .gt => ">",
        .ge => ">=",
        .dot_dot => "..",
        .neg => "-.",
        .cup => "\\cup",
        .cap => "\\cap",
        .set_diff => "\\",
        .subseteq => "\\subseteq",
        .seq_cat => "\\o",
        .fcn_single => ":>",
        .fcn_combine => "@@",
        .cdot => "\\cdot",
        else => unreachable,
    };
    assert(name.len > 0);
    return name;
}

fn shadowable_name_bit(name: []const u8) ?u6 {
    assert(name.len <= std.math.maxInt(u32));
    if (name.len == 0) return null;
    const map = std.StaticStringMap(u6).initComptime(.{
        .{ "+", 0 },      .{ "-", 1 },           .{ "*", 2 },       .{ "\\div", 3 },
        .{ "/", 4 },      .{ "%", 5 },           .{ "^", 6 },       .{ "<", 7 },
        .{ "<=", 8 },     .{ "=<", 8 },          .{ "\\leq", 8 },   .{ ">", 9 },
        .{ ">=", 10 },    .{ "\\geq", 10 },      .{ "..", 11 },     .{ "-.", 12 },
        .{ "\\cup", 13 }, .{ "\\union", 13 },    .{ "\\cap", 14 },  .{ "\\intersect", 14 },
        .{ "\\", 15 },    .{ "\\subseteq", 16 }, .{ "\\o", 17 },    .{ "\\circ", 17 },
        .{ ":>", 18 },    .{ "@@", 19 },         .{ "\\cdot", 20 },
    });
    return map.get(name);
}

pub fn op_required_std_mask(kind: ast.OpKind) u32 {
    return switch (kind) {
        .add, .sub, .mul, .div_floor, .mod_op, .pow_op => stdlib.std_mask_naturals,
        .lt, .le, .gt, .ge, .dot_dot => stdlib.std_mask_naturals,
        .neg => stdlib.std_mask_integers,
        .div_real => stdlib.std_mask_reals,
        .seq_cat => stdlib.std_mask_sequences,
        .fcn_single, .fcn_combine => stdlib.std_mask_tlc,
        else => 0,
    };
}

pub fn note_shadowed(self: *ModelEnv, mid: ModuleId, name: StrId) void {
    assert(mid < self.mod_shadowed_ops.items.len);
    assert(name != invalid);
    if (shadowable_name_bit(self.strings.get(name))) |bit| {
        const m: u64 = @as(u64, 1) << bit;
        self.mod_shadowed_ops.items[mid] |= m;
        self.any_shadowed_ops |= m;
    }
}

pub fn mark_reachable_modules(self: *ModelEnv) SetupError!u32 {
    assert(self.root_module < self.store.modules.items.len);
    var queue: std.ArrayList(ModuleId) = .empty;
    defer queue.deinit(self.gpa);
    self.mod_reachable.items[self.root_module] = true;
    try queue.append(self.gpa, self.root_module);
    for (self.cfg.constants.items) |c| {
        if (c.module_name == invalid) continue;
        if (self.module_by_name(c.module_name)) |cm| {
            if (!self.mod_reachable.items[cm]) {
                self.mod_reachable.items[cm] = true;
                try queue.append(self.gpa, cm);
            }
        }
    }
    var qi: usize = 0;
    while (qi < queue.items.len) : (qi += 1) {
        try self.enqueue_mod_deps(queue.items[qi], &queue);
    }
    assert(queue.items.len >= 1);
    return @intCast(queue.items.len);
}

pub fn enqueue_mod_deps(
    self: *ModelEnv,
    m: ModuleId,
    queue: *std.ArrayList(ModuleId),
) SetupError!void {
    assert(m < self.store.modules.items.len);
    const mod = self.store.modules.items[m];
    for (self.str_ids(mod.extends)) |ext| try self.enqueue_mod_name(ext, queue);
    for (AstStore.get_slice(ModuleId, &self.store.module_ids, mod.submodules)) |sub| {
        if (!self.mod_reachable.items[sub]) {
            self.mod_reachable.items[sub] = true;
            try queue.append(self.gpa, sub);
        }
    }
    for (AstStore.get_slice(InstId, &self.store.inst_ids, mod.insts)) |i| {
        try self.enqueue_mod_name(self.store.insts.items[i].module_name, queue);
    }
    var walk: std.ArrayList(NodeId) = .empty;
    defer walk.deinit(self.gpa);
    for (AstStore.get_slice(DefId, &self.store.def_ids, mod.defs)) |d| {
        const def = self.def_of(d);
        if (def.inst_id != invalid) {
            try self.enqueue_mod_name(self.store.insts.items[def.inst_id].module_name, queue);
        }
        if (def.body != invalid) try walk.append(self.gpa, def.body);
    }
    for (AstStore.get_slice(ast.AssumeDecl, &self.store.assumes, mod.assumes)) |a| {
        if (a.body != invalid) try walk.append(self.gpa, a.body);
    }
    try self.scan_let_insts(m, &walk, queue);
    assert(queue.items.len <= self.store.modules.items.len);
}

pub fn scan_let_insts(
    self: *ModelEnv,
    m: ModuleId,
    walk: *std.ArrayList(NodeId),
    queue: *std.ArrayList(ModuleId),
) SetupError!void {
    assert(m < self.store.modules.items.len);
    var visits: u64 = 0;
    while (walk.pop()) |nid| : (visits += 1) {
        assert(visits <= 1 << 30);
        try self.node_children(nid, walk);
        const e = self.node(nid);
        if (e != .let_in) continue;
        const l = e.let_in;
        for (AstStore.get_slice(DefId, &self.store.def_ids, l.defs)) |ld| {
            const def = self.def_of(ld);
            self.note_shadowed(m, def.name);
            for (self.def_params(ld)) |prm| self.note_shadowed(m, prm.name);
            if (def.inst_id == invalid) continue;
            try self.enqueue_mod_name(self.store.insts.items[def.inst_id].module_name, queue);
        }
        for (AstStore.get_slice(InstId, &self.store.inst_ids, l.insts)) |li| {
            try self.enqueue_mod_name(self.store.insts.items[li].module_name, queue);
        }
    }
}

pub fn enqueue_mod_name(
    self: *ModelEnv,
    name: StrId,
    queue: *std.ArrayList(ModuleId),
) SetupError!void {
    assert(name != invalid);
    const m = self.module_by_name(name) orelse return;
    assert(m < self.mod_reachable.items.len);
    if (!self.mod_reachable.items[m]) {
        self.mod_reachable.items[m] = true;
        try queue.append(self.gpa, m);
    }
}

/// Every reachable module's symbol table, each one after its parent module and the modules it
/// instances without a name (whose definitions it imports).
pub fn build_all_syms(self: *ModelEnv) SetupError!void {
    const n: u32 = @intCast(self.store.modules.items.len);
    assert(n > 0);
    var left = try self.mark_reachable_modules();
    var round: u32 = 0;
    while (left > 0) : (round += 1) {
        assert(round < n);
        var progress = false;
        var stuck: ModuleId = invalid;
        var m: u32 = 0;
        while (m < n) : (m += 1) {
            if (!self.mod_reachable.items[m] or self.mod_ready.items[m]) continue;
            if (!try self.imports_ready(m)) {
                stuck = m;
                continue;
            }
            try self.build_syms(m);
            progress = true;
            left -= 1;
        }
        if (!progress) return self.config_fail(
            "Circular dependency among the modules that module {s} instances.",
            .{self.mod_name(stuck)},
        );
    }
    assert(self.mod_ready.items[self.root_module]);
}

/// `mid` and the user modules it extends (transitively) in `work`, `mid` first; the standard
/// modules among the extended ones in `stds`. Local user modules shadow stdlib names.
pub fn ext_closure(
    self: *ModelEnv,
    mid: ModuleId,
    work: *std.ArrayList(ModuleId),
    stds: *std.ArrayList(StrId),
) SetupError!void {
    assert(work.items.len == 0);
    assert(mid < self.store.modules.items.len);
    try work.append(self.gpa, mid);
    var k: usize = 0;
    while (k < work.items.len) : (k += 1) {
        for (self.str_ids(self.store.modules.items[work.items[k]].extends)) |ext| {
            const text = self.strings.get(ext);
            if (self.module_by_name(ext)) |em| {
                if (std.mem.indexOfScalar(ModuleId, work.items, em) == null) {
                    try work.append(self.gpa, em);
                }
                continue;
            }
            if (stdlib.is_std_module(text)) {
                if (mid == self.root_module) try self.note_std(ext);
                if (std.mem.indexOfScalar(StrId, stds.items, ext) == null) {
                    try stds.append(self.gpa, ext);
                }
                continue;
            }
            if (stdlib.is_community_module(text)) continue;
            return self.config_fail("Cannot find source file for module {s}.", .{text});
        }
    }
    assert(work.items[0] == mid);
}

/// The module an instance instantiates; null for a standard module (its operators are
/// builtins).
pub fn inst_target(self: *ModelEnv, inst: InstId) SetupError!?ModuleId {
    assert(inst < self.store.insts.items.len);
    const name = self.store.insts.items[inst].module_name;
    assert(name != invalid);
    if (self.module_by_name(name)) |m| return m;
    const text = self.strings.get(name);
    if (stdlib.is_std_module(text) or stdlib.is_community_module(text)) return null;
    return self.config_fail("Cannot find source file for module {s}.", .{text});
}

/// Whether every module that `m` (or a module it extends) instances without a name already
/// has its symbol table (and any enclosing parent module is ready first).
pub fn module_instances_child(self: *const ModelEnv, parent: ModuleId, child: ModuleId) bool {
    assert(parent < self.store.modules.items.len);
    assert(child < self.store.modules.items.len);
    const cname = self.store.modules.items[child].name;
    const insts = self.store.modules.items[parent].insts;
    for (AstStore.get_slice(InstId, &self.store.inst_ids, insts)) |i| {
        const in = self.store.insts.items[i];
        if (in.alias == invalid and in.module_name == cname) return true;
    }
    return false;
}

pub fn imports_ready(self: *ModelEnv, m: ModuleId) SetupError!bool {
    assert(m < self.store.modules.items.len);
    assert(!self.mod_ready.items[m]);
    const parent = self.store.modules.items[m].parent_module;
    if (parent != invalid and
        self.mod_reachable.items[parent] and
        !self.mod_ready.items[parent] and
        !self.module_instances_child(parent, m))
    {
        return false;
    }
    var work: std.ArrayList(ModuleId) = .empty;
    defer work.deinit(self.gpa);
    var stds: std.ArrayList(StrId) = .empty;
    defer stds.deinit(self.gpa);
    try self.ext_closure(m, &work, &stds);
    for (work.items) |c| {
        const insts = self.store.modules.items[c].insts;
        for (AstStore.get_slice(InstId, &self.store.inst_ids, insts)) |i| {
            const in = self.store.insts.items[i];
            if (in.alias != invalid) continue;
            const t = try self.inst_target(i) orelse continue;
            if (t == m) return self.config_fail(
                "Module {s} instances itself.",
                .{self.mod_name(m)},
            );
            if (!self.mod_ready.items[t]) return false;
        }
    }
    return true;
}
