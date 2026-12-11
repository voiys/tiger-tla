const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");

pub const invalid_id: u32 = intern.invalid_id;
pub const StrId = intern.StrId;
pub const NodeId = u32;
pub const DefId = u32;
pub const InstId = u32;
pub const ModuleId = u32;

pub const RangeSlice = struct {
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

pub const OpKind = enum(u8) {
    not_op,
    and_op,
    or_op,
    imp,
    eqv,
    conj_list,
    disj_list,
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
    prime,
    enabled,
    unchanged,
    box_act,
    angle_act,
    always,
    eventually,
    leads_to,
    wf,
    sf,
    cdot,
    guarantee,
};

pub const Bound = struct {
    names: RangeSlice,
    is_tuple: bool,
    set_node: NodeId,
};

pub const Param = struct {
    name: StrId,
    arity: u8,
};

pub const FieldNode = struct {
    name: StrId,
    node: NodeId,
};

pub const CaseArm = struct {
    guard: NodeId,
    body: NodeId,
};

pub const ExceptPathElem = struct {
    is_field: bool,
    key_node: NodeId,
    field_name: StrId,
};

pub const ExceptUpdate = struct {
    path: RangeSlice,
    value: NodeId,
};

pub const Subst = struct {
    target: StrId,
    expr: NodeId,
};

pub const SubexprPart = union(enum) {
    index: u32,
    left: void,
    right: void,
    body: void,
    at: void,
    name: StrId,
    bind_args: RangeSlice,
};

pub const Expr = union(enum) {
    bool_lit: bool,
    int_lit: i64,
    str_lit: StrId,
    ident: struct {
        name: StrId,
        module_alias: StrId,
    },
    at_val: void,
    op: struct {
        kind: OpKind,
        args: RangeSlice,
    },
    apply: struct {
        op_name: StrId,
        module_alias: StrId,
        args: RangeSlice,
    },
    apply_expr: struct {
        callee: NodeId,
        args: RangeSlice,
    },
    fcn_apply: struct {
        fcn: NodeId,
        args: RangeSlice,
    },
    field_access: struct {
        rec: NodeId,
        field: StrId,
    },
    if_expr: struct {
        cond: NodeId,
        then_br: NodeId,
        else_br: NodeId,
    },
    case_expr: struct {
        arms: RangeSlice,
        other: NodeId,
    },
    let_in: struct {
        defs: RangeSlice,
        insts: RangeSlice,
        body: NodeId,
    },
    quant: struct {
        is_forall: bool,
        bounds: RangeSlice,
        body: NodeId,
    },
    choose: struct {
        bound: Bound,
        body: NodeId,
    },
    set_filter: struct {
        bound: Bound,
        pred: NodeId,
    },
    set_map: struct {
        elem: NodeId,
        bounds: RangeSlice,
    },
    fcn_def: struct {
        bounds: RangeSlice,
        body: NodeId,
        rec_name: StrId,
    },
    record: RangeSlice,
    record_set: RangeSlice,
    except: struct {
        base: NodeId,
        updates: RangeSlice,
    },
    lambda: struct {
        params: RangeSlice,
        body: NodeId,
    },
    temporal_quant: struct {
        is_forall: bool,
        names: RangeSlice,
        body: NodeId,
    },
    label: struct {
        name: StrId,
        params: RangeSlice,
        body: NodeId,
    },
    subexpr: struct {
        base: NodeId,
        part: SubexprPart,
    },
};

pub const DefNode = struct {
    name: StrId,
    params: RangeSlice,
    body: NodeId,
    is_local: bool,
    is_recursive: bool,
    is_statement: bool = false,
    is_theorem: bool = false,
    is_sequent: bool = false,
    inst_id: InstId,
    loc: SrcLoc,
};

pub const InstNode = struct {
    alias: StrId,
    module_name: StrId,
    params: RangeSlice,
    substs: RangeSlice,
    is_local: bool,
    loc: SrcLoc,
};

pub const AssumeDecl = struct {
    name: StrId,
    body: NodeId,
    is_axiom: bool,
    loc: SrcLoc,
};

pub const ModuleAst = struct {
    name: StrId,
    parent_module: ModuleId = invalid_id,
    start_pos: u64 = 0,
    extends: RangeSlice,
    variables: RangeSlice,
    var_pos: RangeSlice = .{},
    constants: RangeSlice,
    defs: RangeSlice,
    insts: RangeSlice,
    assumes: RangeSlice,
    submodules: RangeSlice,
    use_defs: RangeSlice = .{},
};

/// Flat Structure-of-Arrays AST store indexed by 32-bit IDs.
pub const AstStore = struct {
    nodes: std.ArrayList(Expr),
    locs: std.ArrayList(SrcLoc),
    node_ids: std.ArrayList(NodeId),
    str_ids: std.ArrayList(StrId),
    bounds: std.ArrayList(Bound),
    params: std.ArrayList(Param),
    field_nodes: std.ArrayList(FieldNode),
    case_arms: std.ArrayList(CaseArm),
    except_paths: std.ArrayList(ExceptPathElem),
    except_updates: std.ArrayList(ExceptUpdate),
    substs: std.ArrayList(Subst),
    defs: std.ArrayList(DefNode),
    def_ids: std.ArrayList(DefId),
    insts: std.ArrayList(InstNode),
    inst_ids: std.ArrayList(InstId),
    assumes: std.ArrayList(AssumeDecl),
    modules: std.ArrayList(ModuleAst),
    module_ids: std.ArrayList(ModuleId),
    var_pos: std.ArrayList(u64),

    pub fn init_in_place(target: *AstStore) void {
        target.* = .{
            .nodes = .empty,
            .locs = .empty,
            .node_ids = .empty,
            .str_ids = .empty,
            .bounds = .empty,
            .params = .empty,
            .field_nodes = .empty,
            .case_arms = .empty,
            .except_paths = .empty,
            .except_updates = .empty,
            .substs = .empty,
            .defs = .empty,
            .def_ids = .empty,
            .insts = .empty,
            .inst_ids = .empty,
            .assumes = .empty,
            .modules = .empty,
            .module_ids = .empty,
            .var_pos = .empty,
        };
        assert(target.nodes.items.len == 0);
        assert(target.nodes.items.len == target.locs.items.len);
    }

    pub fn deinit(self: *AstStore, gpa: std.mem.Allocator) void {
        assert(self.nodes.items.len == self.locs.items.len);
        assert(self.nodes.items.len < invalid_id);
        self.nodes.deinit(gpa);
        self.locs.deinit(gpa);
        self.node_ids.deinit(gpa);
        self.str_ids.deinit(gpa);
        self.bounds.deinit(gpa);
        self.params.deinit(gpa);
        self.field_nodes.deinit(gpa);
        self.case_arms.deinit(gpa);
        self.except_paths.deinit(gpa);
        self.except_updates.deinit(gpa);
        self.substs.deinit(gpa);
        self.defs.deinit(gpa);
        self.def_ids.deinit(gpa);
        self.insts.deinit(gpa);
        self.inst_ids.deinit(gpa);
        self.assumes.deinit(gpa);
        self.modules.deinit(gpa);
        self.module_ids.deinit(gpa);
        self.var_pos.deinit(gpa);
    }

    pub fn add_node(self: *AstStore, gpa: std.mem.Allocator, expr: Expr, loc: SrcLoc) !NodeId {
        assert(self.nodes.items.len == self.locs.items.len);
        const id: u32 = @intCast(self.nodes.items.len);
        assert(id < invalid_id);
        try self.nodes.append(gpa, expr);
        try self.locs.append(gpa, loc);
        assert(self.nodes.items.len == self.locs.items.len);
        return id;
    }

    pub fn node(self: *const AstStore, id: NodeId) Expr {
        assert(id < self.nodes.items.len);
        assert(self.nodes.items.len == self.locs.items.len);
        return self.nodes.items[@intCast(id)];
    }

    pub fn loc_of(self: *const AstStore, id: NodeId) SrcLoc {
        assert(id < self.locs.items.len);
        assert(self.nodes.items.len == self.locs.items.len);
        return self.locs.items[@intCast(id)];
    }

    pub fn add_slice(
        comptime T: type,
        list: *std.ArrayList(T),
        gpa: std.mem.Allocator,
        items: []const T,
    ) !RangeSlice {
        assert(items.len <= std.math.maxInt(u32));
        const start: u32 = @intCast(list.items.len);
        assert(start < invalid_id);
        try list.appendSlice(gpa, items);
        return .{ .start = start, .len = @intCast(items.len) };
    }

    pub fn get_slice(comptime T: type, list: *const std.ArrayList(T), r: RangeSlice) []const T {
        const end: usize = @as(usize, r.start) + @as(usize, r.len);
        assert(r.start <= list.items.len);
        assert(end <= list.items.len);
        return list.items[@intCast(r.start)..end];
    }

    pub fn add_def(self: *AstStore, gpa: std.mem.Allocator, d: DefNode) !DefId {
        assert(self.defs.items.len < invalid_id);
        const id: u32 = @intCast(self.defs.items.len);
        try self.defs.append(gpa, d);
        assert(self.defs.items.len == @as(usize, id) + 1);
        return id;
    }

    pub fn add_inst(self: *AstStore, gpa: std.mem.Allocator, inst: InstNode) !InstId {
        assert(self.insts.items.len < invalid_id);
        const id: u32 = @intCast(self.insts.items.len);
        try self.insts.append(gpa, inst);
        assert(self.insts.items.len == @as(usize, id) + 1);
        return id;
    }

    pub fn add_module(self: *AstStore, gpa: std.mem.Allocator, mod: ModuleAst) !ModuleId {
        assert(self.modules.items.len < invalid_id);
        const id: u32 = @intCast(self.modules.items.len);
        try self.modules.append(gpa, mod);
        assert(self.modules.items.len == @as(usize, id) + 1);
        return id;
    }
};

pub const CfgConstKind = enum(u8) {
    int_val,
    bool_val,
    str_val,
    model_val,
    set_vals,
    override_op,
    model_set_typed,
    op_table,
};

pub const CfgConstVal = union(enum) {
    int_val: i64,
    bool_val: bool,
    str_val: StrId,
    model_val: StrId,
    set_vals: RangeSlice,
};

pub const CfgConst = struct {
    name: StrId,
    module_name: StrId,
    kind: CfgConstKind,
    int_val: i64 = 0,
    bool_val: bool = false,
    str_val: StrId = invalid_id,
    override_name: StrId = invalid_id,
    items: RangeSlice = .{},
};

pub const CfgSpec = struct {
    spec_name: StrId,
    init_name: StrId,
    next_name: StrId,
    symmetry: StrId,
    view: StrId,
    alias: StrId,
    rl_reward: StrId,
    check_deadlock: ?bool,
    constants: std.ArrayList(CfgConst),
    const_items: std.ArrayList(CfgConstVal),
    invariants: std.ArrayList(StrId),
    properties: std.ArrayList(StrId),
    constraints: std.ArrayList(StrId),
    action_constraints: std.ArrayList(StrId),
    postconditions: std.ArrayList(StrId),
    possible: std.ArrayList(StrId),

    pub fn init_in_place(target: *CfgSpec) void {
        target.* = .{
            .spec_name = invalid_id,
            .init_name = invalid_id,
            .next_name = invalid_id,
            .symmetry = invalid_id,
            .view = invalid_id,
            .alias = invalid_id,
            .rl_reward = invalid_id,
            .check_deadlock = null,
            .constants = .empty,
            .const_items = .empty,
            .invariants = .empty,
            .properties = .empty,
            .constraints = .empty,
            .action_constraints = .empty,
            .postconditions = .empty,
            .possible = .empty,
        };
        assert(target.constants.items.len == 0);
        assert(target.spec_name == invalid_id and target.init_name == invalid_id);
    }

    pub fn deinit(self: *CfgSpec, gpa: std.mem.Allocator) void {
        assert(self.constants.items.len < invalid_id);
        assert(self.const_items.items.len == 0 or self.constants.items.len > 0);
        self.constants.deinit(gpa);
        self.const_items.deinit(gpa);
        self.invariants.deinit(gpa);
        self.properties.deinit(gpa);
        self.constraints.deinit(gpa);
        self.action_constraints.deinit(gpa);
        self.postconditions.deinit(gpa);
        self.possible.deinit(gpa);
    }
};

test "AstStore stores and slices nodes cleanly" {
    const gpa = std.testing.allocator;
    var ast: AstStore = undefined;
    AstStore.init_in_place(&ast);
    defer ast.deinit(gpa);

    const a = try ast.add_node(gpa, .{ .int_lit = 1 }, .{});
    const b = try ast.add_node(gpa, .{ .int_lit = 2 }, .{});
    const slice = try AstStore.add_slice(NodeId, &ast.node_ids, gpa, &.{ a, b });
    const expr_id = try ast.add_node(gpa, .{
        .op = .{ .kind = .add, .args = slice },
    }, .{});
    const nodes = AstStore.get_slice(NodeId, &ast.node_ids, slice);
    try std.testing.expectEqual(@as(NodeId, 2), expr_id);
    try std.testing.expectEqual(@as(usize, 2), nodes.len);
}
