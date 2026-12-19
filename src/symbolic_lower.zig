//! The iterative symbolic `Lowerer` core: state, nested types and method table.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const smt = @import("smt.zig");
const mem_util = @import("mem_util.zig");
const schema_mod = @import("symbolic_schema.zig");

const Frame = @import("symbolic_types.zig").Frame;
const LinExpr = @import("symbolic_types.zig").LinExpr;
const SetBinKind = @import("symbolic_types.zig").SetBinKind;
const SkolemEntry = @import("symbolic_types.zig").SkolemEntry;
const SymBind = @import("symbolic_types.zig").SymBind;
const SymFcnEntry = @import("symbolic_types.zig").SymFcnEntry;
const SymField = @import("symbolic_types.zig").SymField;
const SymSetElem = @import("symbolic_types.zig").SymSetElem;
const SymVal = @import("symbolic_types.zig").SymVal;
const SymValId = @import("symbolic_types.zig").SymValId;
const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = schema_mod.invalid;
const max_lower_frames = schema_mod.max_lower_frames;
const max_call_depth = schema_mod.max_call_depth;
const SymError = schema_mod.SymError;
const Walk = schema_mod.Walk;
const EnumTable = schema_mod.EnumTable;
const SchemaNode = schema_mod.SchemaNode;
const SchemaPool = schema_mod.SchemaPool;

const lower_encode = @import("symbolic_lower_encode.zig");
const lower_sets = @import("symbolic_lower_sets.zig");
const lower_rel = @import("symbolic_lower_rel.zig");
const lower_frame = @import("symbolic_lower_frame.zig");
const lower_ops = @import("symbolic_lower_ops.zig");
const lower_struct = @import("symbolic_lower_struct.zig");
const lower_fcn = @import("symbolic_lower_fcn.zig");
const lower_quant = @import("symbolic_lower_quant.zig");
const lower_enabled = @import("symbolic_lower_enabled.zig");
const lower_decode = @import("symbolic_lower_decode.zig");

pub const Lowerer = struct {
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

    pub const DivModEntry = struct {
        a: LinExpr,
        divisor: i128,
        q: smt.ArithVar,
        r: smt.ArithVar,
    };

    pub fn init(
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

    pub fn deinit(self: *Lowerer) void {
        assert(self.frames.items.len <= max_lower_frames);
        assert(self.active_defs.items.len <= max_call_depth);
        self.solver.deinit();
        mem_util.deinit_fields(self, self.gpa);
    }

    // ---------------------------------------------------------------- SymVal constructors

    pub fn add_val(self: *Lowerer, v: SymVal) SymError!SymValId {
        assert(self.vals.items.len < invalid);
        assert(self.val_defs.items.len == self.vals.items.len);
        const id: SymValId = @intCast(self.vals.items.len);
        try self.vals.append(self.gpa, v);
        try self.val_defs.append(self.gpa, smt.lit_true);
        assert(self.vals.items.len == @as(usize, id) + 1);
        return id;
    }

    pub fn set_val_def(self: *Lowerer, id: SymValId, def_lit: smt.Lit) void {
        assert(id < self.vals.items.len);
        assert(self.val_defs.items.len == self.vals.items.len);
        self.val_defs.items[id] = def_lit;
    }

    pub fn get_val_def(self: *const Lowerer, id: SymValId) smt.Lit {
        assert(id < self.vals.items.len);
        assert(self.val_defs.items.len == self.vals.items.len);
        return self.val_defs.items[id];
    }

    pub fn mk_bool_val_def(self: *Lowerer, lit: smt.Lit, def_lit: smt.Lit) SymError!SymValId {
        assert(lit < (1 << 31));
        assert(def_lit < (1 << 31));
        const sv = try self.mk_bool_val(lit);
        self.set_val_def(sv, def_lit);
        return sv;
    }

    pub fn with_extra_def(self: *Lowerer, sv: SymValId, extra_def: smt.Lit) SymError!SymValId {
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

    pub fn combine_defs(self: *Lowerer, ids: []const SymValId) SymError!smt.Lit {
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

    pub fn seq_definedness(self: *Lowerer, items: []const SymValId, is_and: bool) SymError!smt.Lit {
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

    pub fn push_const_quant_domain(self: *Lowerer, dom_id: SymValId) SymError!?u32 {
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

    pub fn pop_quant_domain(self: *Lowerer, qstart: u32) void {
        assert(qstart <= self.quant_vals.items.len);
        assert(self.quant_vals.items.len == self.quant_bits.items.len);
        self.quant_vals.items.len = qstart;
        self.quant_bits.items.len = qstart;
    }

    pub fn mk_bool_val(self: *Lowerer, lit: smt.Lit) SymError!SymValId {
        assert(lit < (1 << 31));
        return self.add_val(.{ .bool_v = lit });
    }

    pub fn mk_int_const(self: *Lowerer, c: i128) SymError!SymValId {
        assert(self.vals.items.len < invalid);
        return self.add_val(.{ .int_v = .{ .offset = c, .start = 0, .len = 0 } });
    }

    pub fn mk_int_var(self: *Lowerer, v: smt.ArithVar) SymError!SymValId {
        assert(v < self.solver.orig_vars.items.len);
        const start: u32 = @intCast(self.lin_terms.items.len);
        try self.lin_terms.append(self.gpa, .{ .var_id = v, .coeff = 1 });
        return self.add_val(.{ .int_v = .{ .offset = 0, .start = start, .len = 1 } });
    }

    pub fn mk_enum_sym(self: *Lowerer) SymError!SymValId {
        if (self.enums.vals.items.len == 0) return error.Unsupported;
        const av = try self.solver.new_int();
        const hi: i128 = @intCast(self.enums.vals.items.len - 1);
        const term = [1]smt.LinTerm{.{ .var_id = av, .coeff = 1 }};
        try self.solver.assert_lit(try self.solver.mk_ge(&term, 0, &.{}, 0));
        try self.solver.assert_lit(try self.solver.mk_le(&term, 0, &.{}, hi));
        return self.add_val(.{ .enum_v = .{ .sym = av } });
    }

    pub fn lin_slice(self: *const Lowerer, e: LinExpr) []const smt.LinTerm {
        assert(@as(usize, e.start) + e.len <= self.lin_terms.items.len);
        return self.lin_terms.items[e.start..][0..e.len];
    }

    pub const AllocItem = struct { sid: u32, stage: u8 = 0, base: u32 = 0 };

    pub const AllocWalk = Walk(AllocItem, 128, SymValId);

    pub const CompositeMeta = union(enum) {
        schema: SchemaNode,
        const_val: ValueId,
        sym: SymVal,
    };

    // ---------------------------------------------------------------- ValueId <-> SymVal

    pub const ConstItem = struct { val: ValueId, stage: u8 = 0, base: u32 = 0 };

    pub const ConstWalk = Walk(ConstItem, 128, SymValId);

    pub const IteItem = struct { t: SymValId, e: SymValId, stage: u8 = 0, base: u32 = 0 };

    pub const IteWalk = Walk(IteItem, 128, SymValId);

    pub const FreshItem = struct { tmpl: SymValId, stage: u8 = 0, base: u32 = 0 };

    pub const FreshWalk = Walk(FreshItem, 128, SymValId);

    pub const MatFrame = struct { id: SymValId, stage: u8, kind: SetBinKind = .cup };

    pub const CandCkpt = struct { sp: usize, out_len: usize, alt: SymValId };

    pub const RelKind = enum(u8) { eq, subseteq, in_set, imp_in };

    pub const RelComb = enum(u8) { none, and_all, or_all, diff_pair, imp_pair };

    pub const RelTask = struct {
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

    pub const RelStepRes = enum(u8) { pushed, resolved };

    /// Explicit walk state of `eval_rel`: task stack and the literal results.
    pub const RelWalk = struct {
        gpa: Allocator,
        stack: [256]RelTask = undefined,
        sp: usize = 0,
        res: std.ArrayList(smt.Lit) = .empty,

        pub fn deinit(w: *RelWalk) void {
            assert(w.sp <= w.stack.len);
            assert(w.res.items.len < invalid);
            mem_util.deinit_fields(w, w.gpa);
        }

        pub fn push(w: *RelWalk, t: RelTask) void {
            assert(w.sp < w.stack.len);
            w.stack[w.sp] = t;
            w.sp += 1;
        }

        pub fn push_rel(w: *RelWalk, kind: RelKind, a: SymValId, b: SymValId) void {
            assert(a != invalid);
            assert(b != invalid);
            assert(w.sp < w.stack.len);
            w.push(.{ .kind = kind, .a = a, .b = b });
        }

        /// Settles the open task as `lit` without pushing children.
        pub fn resolve(w: *RelWalk, lit: smt.Lit) SymError!RelStepRes {
            assert(w.sp > 0);
            assert(w.sp <= w.stack.len);
            assert(w.res.items.len < invalid);
            try w.res.append(w.gpa, lit);
            return .resolved;
        }

        /// Moves `top` to its combine stage over the children pushed after the results so far.
        pub fn open(w: *const RelWalk, top: *RelTask, comb: RelComb) void {
            assert(top.stage == 0);
            assert(w.sp > 0);
            assert(w.sp <= w.stack.len);
            top.stage = 1;
            top.base = @intCast(w.res.items.len);
            top.comb = comb;
        }
    };

    // -------------------------------------------------------------- Quantifiers (finite & Skolem)

    pub const QuantSlot = struct {
        bound: ast.Bound,
        name_idx: u32,
        total_slots: u32,
    };

    pub const EnabledItem = struct {
        node: NodeId,
        env: u32,
        bind: u32,
        guard: smt.Lit,
        depth: u16,
    };

    pub const Expanded = struct { node: NodeId, env: u32, bind: u32 };

    pub const PrimeScanItem = struct { node: NodeId, env: u32, bind: u32, depth: u16 };

    pub const DecodeItem = struct { id: SymValId, stage: u8, base: u32 };

    pub const run_sym_walk = lower_encode.run_sym_walk;
    pub const open_schema_item = lower_encode.open_schema_item;
    pub const close_schema_item = lower_encode.close_schema_item;
    pub const alloc_for_schema = lower_encode.alloc_for_schema;
    pub const alloc_fresh_fin_set = lower_encode.alloc_fresh_fin_set;
    pub const alloc_schema_open = lower_encode.alloc_schema_open;
    pub const append_composite = lower_encode.append_composite;
    pub const alloc_schema_close = lower_encode.alloc_schema_close;
    pub const alloc_state = lower_encode.alloc_state;
    pub const close_const_item = lower_encode.close_const_item;
    pub const sym_from_const_value = lower_encode.sym_from_const_value;
    pub const open_const_val = lower_encode.open_const_val;
    pub const close_const_val = lower_encode.close_const_val;
    pub const lin_add_sub = lower_encode.lin_add_sub;
    pub const lin_scale = lower_encode.lin_scale;
    pub const lin_expr_eql = lower_encode.lin_expr_eql;
    pub const lin_div_mod = lower_encode.lin_div_mod;
    pub const encode_enum_eq = lower_encode.encode_enum_eq;
    pub const encode_eq = lower_encode.encode_eq;
    pub const encode_subseteq = lower_encode.encode_subseteq;
    pub const encode_in_set = lower_encode.encode_in_set;
    pub const encode_state_eq = lower_encode.encode_state_eq;
    pub const encode_ite = lower_encode.encode_ite;
    pub const step_ite_leaf = lower_encode.step_ite_leaf;
    pub const push_ite_children = lower_encode.push_ite_children;
    pub const composite_len = lower_encode.composite_len;
    pub const composite_child = lower_encode.composite_child;
    pub const composite_key_cond = lower_encode.composite_key_cond;
    pub const finish_ite_composite = lower_encode.finish_ite_composite;
    pub const bind_ite_clauses = lower_encode.bind_ite_clauses;
    pub const encode_ite_int = lower_encode.encode_ite_int;
    pub const encode_ite_enum = lower_encode.encode_ite_enum;

    pub const open_fresh_item = lower_sets.open_fresh_item;
    pub const close_fresh_item = lower_sets.close_fresh_item;
    pub const alloc_fresh_like = lower_sets.alloc_fresh_like;
    pub const open_fresh_like = lower_sets.open_fresh_like;
    pub const push_fresh_children = lower_sets.push_fresh_children;
    pub const is_set_sym = lower_sets.is_set_sym;
    pub const collect_fin_universe = lower_sets.collect_fin_universe;
    pub const collect_enum_set_universe = lower_sets.collect_enum_set_universe;
    pub const canonicalize_universe = lower_sets.canonicalize_universe;
    pub const find_in_sorted_keys = lower_sets.find_in_sorted_keys;
    pub const materialize_over_universe = lower_sets.materialize_over_universe;
    pub const combine_materialized_bin = lower_sets.combine_materialized_bin;
    pub const materialize_leaf = lower_sets.materialize_leaf;
    pub const encode_scalar_const_eq = lower_sets.encode_scalar_const_eq;
    pub const materialize_enum_set = lower_sets.materialize_enum_set;
    pub const materialize_set_bits = lower_sets.materialize_set_bits;
    pub const materialize_pair_bits = lower_sets.materialize_pair_bits;
    pub const try_encode_concrete_set_eq = lower_sets.try_encode_concrete_set_eq;
    pub const encode_ite_fin_set = lower_sets.encode_ite_fin_set;
    pub const collect_cand_sym_elems = lower_sets.collect_cand_sym_elems;
    pub const step_cand_item = lower_sets.step_cand_item;
    pub const step_cand_const = lower_sets.step_cand_const;
    pub const step_cand_bin = lower_sets.step_cand_bin;

    pub const eval_rel = lower_rel.eval_rel;
    pub const apply_rel_guard = lower_rel.apply_rel_guard;
    pub const combine_rel_slice = lower_rel.combine_rel_slice;
    pub const open_rel_imp_in = lower_rel.open_rel_imp_in;
    pub const open_rel_eq = lower_rel.open_rel_eq;
    pub const open_rel_set_eq = lower_rel.open_rel_set_eq;
    pub const rel_eq_match_len = lower_rel.rel_eq_match_len;
    pub const push_rel_eq_children = lower_rel.push_rel_eq_children;
    pub const open_rel_subseteq = lower_rel.open_rel_subseteq;
    pub const open_rel_subset_const = lower_rel.open_rel_subset_const;
    pub const open_rel_subset_bin = lower_rel.open_rel_subset_bin;
    pub const open_rel_in_set = lower_rel.open_rel_in_set;
    pub const open_rel_in_fin_set = lower_rel.open_rel_in_fin_set;
    pub const open_rel_in_const_compound = lower_rel.open_rel_in_const_compound;
    pub const open_rel_in_const = lower_rel.open_rel_in_const;
    pub const encode_in_sym_interval = lower_rel.encode_in_sym_interval;
    pub const push_in_sym_compound = lower_rel.push_in_sym_compound;
    pub const push_in_sym_fcn_set = lower_rel.push_in_sym_fcn_set;
    pub const push_in_fcn_members = lower_rel.push_in_fcn_members;
    pub const fcn_dom_matches = lower_rel.fcn_dom_matches;
    pub const push_in_const_compound = lower_rel.push_in_const_compound;

    pub const extract_const_domain = lower_frame.extract_const_domain;
    pub const extract_const_leaf = lower_frame.extract_const_leaf;
    pub const try_const_value_of = lower_frame.try_const_value_of;
    pub const encode_in_const_scalar = lower_frame.encode_in_const_scalar;
    pub const push_bind = lower_frame.push_bind;
    pub const lookup_bind = lower_frame.lookup_bind;
    pub const top_frame = lower_frame.top_frame;
    pub const push_frame = lower_frame.push_frame;
    pub const expect_bool_lit = lower_frame.expect_bool_lit;
    pub const lower_pred = lower_frame.lower_pred;
    pub const lower_expr = lower_frame.lower_expr;
    pub const run_lowering = lower_frame.run_lowering;
    pub const step_frame = lower_frame.step_frame;
    pub const eval_node = lower_frame.eval_node;
    pub const defer_eval = lower_frame.defer_eval;
    pub const push_eval = lower_frame.push_eval;
    pub const eval_node_compound = lower_frame.eval_node_compound;
    pub const eval_node_set_comp = lower_frame.eval_node_set_comp;
    pub const eval_const_fallback = lower_frame.eval_const_fallback;
    pub const eval_let = lower_frame.eval_let;
    pub const push_let_binds = lower_frame.push_let_binds;
    pub const eval_call = lower_frame.eval_call;
    pub const eval_local_bind = lower_frame.eval_local_bind;
    pub const eval_env_cell = lower_frame.eval_env_cell;
    pub const eval_sym = lower_frame.eval_sym;

    pub const inline_def = lower_ops.inline_def;
    pub const eval_builtin = lower_ops.eval_builtin;
    pub const step_builtin = lower_ops.step_builtin;
    pub const encode_cardinality = lower_ops.encode_cardinality;
    pub const encode_enum_set_card = lower_ops.encode_enum_set_card;
    pub const push_const_op_table = lower_ops.push_const_op_table;
    pub const step_const_op_table = lower_ops.step_const_op_table;
    pub const init_sym_consts = lower_ops.init_sym_consts;
    pub const push_unary_op = lower_ops.push_unary_op;
    pub const push_bin_op = lower_ops.push_bin_op;
    pub const push_seq_op = lower_ops.push_seq_op;
    pub const eval_op = lower_ops.eval_op;
    pub const step_not = lower_ops.step_not;
    pub const step_bool_seq = lower_ops.step_bool_seq;
    pub const step_bool_bin = lower_ops.step_bool_bin;
    pub const pop_bin_operands = lower_ops.pop_bin_operands;
    pub const step_cmp = lower_ops.step_cmp;
    pub const step_neg = lower_ops.step_neg;
    pub const step_arith = lower_ops.step_arith;
    pub const const_pow = lower_ops.const_pow;
    pub const eval_next = lower_ops.eval_next;
    pub const begin_operand = lower_ops.begin_operand;
    pub const step_bin_bool_rel = lower_ops.step_bin_bool_rel;
    pub const step_box_angle = lower_ops.step_box_angle;

    pub const step_if = lower_struct.step_if;
    pub const step_case = lower_struct.step_case;
    pub const step_list_build = lower_struct.step_list_build;
    pub const step_record_build = lower_struct.step_record_build;
    pub const step_set_bin = lower_struct.step_set_bin;
    pub const step_fcn_set = lower_struct.step_fcn_set;
    pub const step_powerset = lower_struct.step_powerset;
    pub const step_big_union = lower_struct.step_big_union;
    pub const extract_fin_domain = lower_struct.extract_fin_domain;
    pub const enter_domain_frame = lower_struct.enter_domain_frame;
    pub const push_next_domain_bind = lower_struct.push_next_domain_bind;
    pub const begin_domain_step = lower_struct.begin_domain_step;
    pub const step_set_filter = lower_struct.step_set_filter;
    pub const step_set_map = lower_struct.step_set_map;
    pub const step_choose = lower_struct.step_choose;
    pub const finish_choose = lower_struct.finish_choose;
    pub const step_fcn_single = lower_struct.step_fcn_single;
    pub const step_fcn_combine = lower_struct.step_fcn_combine;
    pub const append_fcn_entries = lower_struct.append_fcn_entries;

    pub const eval_fcn_def = lower_fcn.eval_fcn_def;
    pub const step_fcn_def = lower_fcn.step_fcn_def;
    pub const mk_fcn_canon = lower_fcn.mk_fcn_canon;
    pub const step_field_access = lower_fcn.step_field_access;
    pub const step_fcn_apply = lower_fcn.step_fcn_apply;
    pub const encode_fcn_apply = lower_fcn.encode_fcn_apply;
    pub const step_except = lower_fcn.step_except;
    pub const step_except_keys = lower_fcn.step_except_keys;
    pub const read_except_path_leaf = lower_fcn.read_except_path_leaf;
    pub const step_except_apply = lower_fcn.step_except_apply;
    pub const lookup_record_field = lower_fcn.lookup_record_field;
    pub const update_record_field = lower_fcn.update_record_field;
    pub const update_fcn_key = lower_fcn.update_fcn_key;
    pub const mk_const_set_sym = lower_fcn.mk_const_set_sym;
    pub const step_domain = lower_fcn.step_domain;

    pub const quant_slot_info = lower_quant.quant_slot_info;
    pub const eval_quant = lower_quant.eval_quant;
    pub const push_quant_slot = lower_quant.push_quant_slot;
    pub const bind_quant_slot = lower_quant.bind_quant_slot;
    pub const push_quant_body = lower_quant.push_quant_body;
    pub const enter_quant_domain = lower_quant.enter_quant_domain;
    pub const begin_quant_finite_iter = lower_quant.begin_quant_finite_iter;
    pub const step_quant_finite = lower_quant.step_quant_finite;
    pub const finish_quant_finite = lower_quant.finish_quant_finite;
    pub const step_quant_skolem = lower_quant.step_quant_skolem;
    pub const finish_quant_skolem = lower_quant.finish_quant_skolem;
    pub const alloc_skolem_for_set = lower_quant.alloc_skolem_for_set;
    pub const encode_next_enabled = lower_quant.encode_next_enabled;
    pub const encode_action_enabled = lower_quant.encode_action_enabled;
    pub const step_enabled_item = lower_quant.step_enabled_item;
    pub const push_enabled_let = lower_quant.push_enabled_let;
    pub const step_enabled_op = lower_quant.step_enabled_op;
    pub const push_param_thunks = lower_quant.push_param_thunks;
    pub const expand_enabled_def = lower_quant.expand_enabled_def;

    pub const step_enabled_exists = lower_enabled.step_enabled_exists;
    pub const init_huge_exists_bounds = lower_enabled.init_huge_exists_bounds;
    pub const consume_huge_exists_conj = lower_enabled.consume_huge_exists_conj;
    pub const encode_huge_exists_enabled = lower_enabled.encode_huge_exists_enabled;
    pub const finish_fm_bounds = lower_enabled.finish_fm_bounds;
    pub const solver_vars_unchanged = lower_enabled.solver_vars_unchanged;
    pub const try_extract_unit_bound = lower_enabled.try_extract_unit_bound;
    pub const push_unit_bound = lower_enabled.push_unit_bound;
    pub const find_lin_coeff = lower_enabled.find_lin_coeff;
    pub const lin_without_var = lower_enabled.lin_without_var;
    pub const expr_uses_var = lower_enabled.expr_uses_var;
    pub const encode_conj_enabled = lower_enabled.encode_conj_enabled;
    pub const try_consume_primed_assign = lower_enabled.try_consume_primed_assign;
    pub const try_consume_primed_eq = lower_enabled.try_consume_primed_eq;
    pub const consume_primed_in_set = lower_enabled.consume_primed_in_set;
    pub const encode_set_nonempty = lower_enabled.encode_set_nonempty;

    pub const primed_var_index = lower_decode.primed_var_index;
    pub const node_has_prime = lower_decode.node_has_prime;
    pub const push_prime_item = lower_decode.push_prime_item;
    pub const step_prime_scan = lower_decode.step_prime_scan;
    pub const lower_pred_with_bind = lower_decode.lower_pred_with_bind;
    pub const lower_expr_with_bind = lower_decode.lower_expr_with_bind;
    pub const eval_lin_model = lower_decode.eval_lin_model;
    pub const decode_sym_val = lower_decode.decode_sym_val;
    pub const decode_sym_leaf = lower_decode.decode_sym_leaf;
    pub const push_decode_children = lower_decode.push_decode_children;
    pub const finish_decode_composite = lower_decode.finish_decode_composite;
};
