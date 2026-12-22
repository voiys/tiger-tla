//! `ModelCompiler` state allocation, init emission, domain coercion and transitions over CoreIR.
const std = @import("std");
const assert = std.debug.assert;
const btor2_builder = @import("btor2_builder.zig");
const btor2_compiler = @import("btor2_compiler.zig");
const btor2_lowerer = @import("btor2_lowerer.zig");
const btor2_types = @import("btor2_types.zig");
const core_ir_const = @import("core_ir_const.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const BtorError = btor2_types.BtorError;
const Bv256 = btor2_types.Bv256;
const ExprLowerer = btor2_lowerer.ExprLowerer;
const ModelCompiler = btor2_compiler.ModelCompiler;
const RecFieldVal = btor2_types.RecFieldVal;
const ScalarDomain = btor2_types.ScalarDomain;
const SymVal = btor2_types.SymVal;
const ValueId = value.ValueId;
const VarMeta = btor2_types.VarMeta;
const bit_width_u64 = btor2_builder.bit_width_u64;
const find_rec_field = btor2_lowerer.find_rec_field;
const find_val_index = btor2_lowerer.find_val_index;
const invalid = intern.invalid_id;
const mask_bits64 = btor2_types.mask_bits64;
const max_bv_bits = btor2_types.max_bv_bits;
const none_val = value.none;
const SymPair = ModelCompiler.SymPair;

pub fn compile(self: *ModelCompiler) BtorError!void {
    assert(self.schema.vars.len == self.model.var_count);
    assert(self.schema.vars.len > 0);
    const init_probe = try self.probe_singleton_init();
    self.use_init_done = (init_probe == null);
    if (self.use_init_done) {
        self.init_done_idx = try self.b.add_state(1, 1, "__init_done");
        self.init_done_nid = self.b.states.items[self.init_done_idx].nid;
        try self.b.add_init(self.init_done_nid, self.b.zero1);
        try self.b.add_next(self.init_done_nid, self.b.one1);
    }
    try self.allocate_states(init_probe);
    if (self.use_init_done) try self.emit_symbolic_init();
    try self.emit_domain_constraints();
    try self.compile_actions();
    try self.emit_expand_gate();
    try self.emit_transitions();
    try self.emit_bad_properties();
}

/// An `ExprLowerer` over this compiler's builder with the given current/next-state vars.
pub fn new_lowerer(
    self: *ModelCompiler,
    cur_vars: []const SymVal,
    nxt_vars: ?[]const SymVal,
) ExprLowerer {
    assert(self.schema.int_width >= 16);
    assert(self.pool.consistent());
    return .{
        .arena = self.arena,
        .model = self.model,
        .pool = self.pool,
        .std_ctx = self.std_ctx,
        .const_cache = self.const_cache,
        .b = &self.b,
        .int_width = self.schema.int_width,
        .max_quant = self.opts.max_quant_expand,
        .cur_vars = cur_vars,
        .nxt_vars = nxt_vars,
    };
}

/// Builds `expand_nid` = CONSTRAINT(current) /\ `__ac_ok`. TLC checks invariants on every
/// generated successor and only refuses to *explore* states outside CONSTRAINT or reached
/// through a step violating ACTION_CONSTRAINT, so constraints gate the source of a step,
/// never the successor itself (folding them into the successor guard hid violations).
pub fn emit_expand_gate(self: *ModelCompiler) BtorError!void {
    assert(self.cur_vars.len == self.schema.vars.len);
    assert(self.branches.items.len > 0);
    var lowerer = self.new_lowerer(self.cur_vars, null);
    var gate = self.b.one1;
    var has_ac = false;
    for (self.model.groups) |g| {
        if (g.kind == .action_constraint) has_ac = true;
        if (g.kind != .constraint) continue;
        const ok = try lowerer.lower_bool(g.root);
        gate = try self.b.bin_same(.and_op, gate, ok);
    }
    if (has_ac) {
        self.ac_ok_idx = try self.b.add_state(1, 1, "__ac_ok");
        self.ac_ok_nid = self.b.states.items[self.ac_ok_idx].nid;
        try self.b.add_init(self.ac_ok_nid, self.b.one1);
        gate = try self.b.bin_same(.and_op, gate, self.ac_ok_nid);
    }
    self.expand_nid = gate;
}

pub fn probe_singleton_init(self: *ModelCompiler) BtorError!?[]ValueId {
    assert(self.env.frozen);
    var has_init = false;
    for (self.model.groups) |g| {
        if (g.kind == .init) has_init = true;
    }
    if (!has_init) return error.Unsupported;
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(self.gpa);
    self.env.eval_init(&rows) catch {
        self.env.reset_scratch();
        return null;
    };
    defer self.env.reset_scratch();
    const n = self.model.var_count;
    assert(rows.items.len % n == 0);
    const total = rows.items.len / n;
    if (total != 1) return null;
    const out = try self.arena.alloc(ValueId, n);
    const row = rows.items[0..n];
    for (row, 0..) |v, i| {
        out[i] = core_ir_const.copy_value_into(
            self.gpa,
            self.pool,
            &self.env.pool,
            v,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Unsupported, error.EvalFailed => return null,
        };
    }
    return out;
}

pub fn allocate_states(self: *ModelCompiler, init_row: ?[]const ValueId) BtorError!void {
    const n = self.schema.vars.len;
    assert(n == self.model.var_count);
    self.cur_vars = try self.arena.alloc(SymVal, n);
    self.init_vars = try self.arena.alloc(SymVal, n);
    for (self.schema.vars, 0..) |*vm, vi| {
        const init_v: ?ValueId = if (init_row) |r| r[vi] else null;
        vm.first_state = @intCast(self.b.states.items.len);
        try self.alloc_var_states(vm, vi, init_v);
        vm.state_count = @as(u32, @intCast(self.b.states.items.len)) - vm.first_state;
        assert(vm.state_count > 0);
    }
}

pub fn alloc_var_states(
    self: *ModelCompiler,
    vm: *VarMeta,
    vi: usize,
    init_v: ?ValueId,
) BtorError!void {
    assert(vm.name != invalid);
    assert(vi < self.schema.vars.len);
    const vtxt = self.env.name_text(vm.name);
    switch (vm.kind) {
        .scalar => {
            const pair = try self.alloc_scalar_state(vm.scalar, vtxt, init_v);
            self.cur_vars[vi] = pair.cur;
            self.init_vars[vi] = pair.init;
        },
        .function => try self.alloc_fcn_states(vm, vi, vtxt, init_v),
        .record => try self.alloc_rec_states(vm, vi, vtxt, init_v),
        .sequence => try self.alloc_seq_states(vm, vi, vtxt, init_v),
    }
}

pub fn alloc_scalar_state(
    self: *ModelCompiler,
    dom: ScalarDomain,
    sym: []const u8,
    init_v: ?ValueId,
) BtorError!SymPair {
    assert(dom.width >= 1);
    assert(dom.width <= max_bv_bits);
    const init_cnid = if (init_v) |iv|
        try self.encode_const_scalar(dom, iv)
    else
        try self.b.zero(dom.width);
    const sidx = try self.b.add_state(dom.width, dom.max_code, sym);
    const snid = self.b.states.items[sidx].nid;
    try self.b.add_init(snid, init_cnid);
    var inid = snid;
    if (init_v == null) {
        const isym = try std.fmt.allocPrint(self.arena, "__init_{s}", .{sym});
        const iidx = try self.b.add_input(dom.width, isym);
        inid = self.b.inputs.items[iidx].nid;
        self.b.states.items[sidx].init_input_idx = iidx;
        self.b.states.items[sidx].init_input_nid = inid;
    }
    return .{
        .cur = try self.scalar_nid_to_sym(dom, snid),
        .init = try self.scalar_nid_to_sym(dom, inid),
    };
}

pub fn scalar_nid_to_sym(self: *ModelCompiler, dom: ScalarDomain, nid: u32) BtorError!SymVal {
    assert(self.b.width_of(nid) == dom.width);
    assert(self.schema.int_width >= 16);
    return switch (dom.kind) {
        .boolean => .{ .bv_bool = nid },
        .integer => blk: {
            const ext = try self.b.resize_u(nid, self.schema.int_width);
            const val = if (dom.lo == 0)
                ext
            else
                try self.b.bin_same(
                    .add,
                    ext,
                    try self.b.const_i64(self.schema.int_width, dom.lo),
                );
            break :blk .{ .bv_int = val };
        },
        .enumeration => .{ .bv_enum = .{ .nid = nid, .vals = dom.vals } },
        .subset => .{ .bv_set = .{ .nid = nid, .vals = dom.vals } },
    };
}

pub fn encode_const_scalar(self: *ModelCompiler, dom: ScalarDomain, v: ValueId) BtorError!u32 {
    assert(v != none_val);
    assert(dom.width >= 1);
    return switch (dom.kind) {
        .boolean => if (self.pool.tag(v) == .bool_v)
            (if (self.pool.bool_of(v)) self.b.one1 else self.b.zero1)
        else
            error.Unsupported,
        .integer => blk: {
            if (self.pool.tag(v) != .int_v) return error.Unsupported;
            const iv = self.pool.int_of(v);
            if (iv < dom.lo or iv > dom.hi) return error.Unsupported;
            break :blk self.b.const_u64(dom.width, @intCast(iv - dom.lo));
        },
        .enumeration => blk: {
            const idx = (try find_val_index(self.pool, dom.vals, v)) orelse
                return error.Unsupported;
            break :blk self.b.const_u64(dom.width, idx);
        },
        .subset => blk: {
            if (!self.pool.is_set(v)) return error.Unsupported;
            const en = self.pool.elems(v) catch return error.EvalFailed;
            const cnt = self.pool.elem_count(en);
            var bv: Bv256 = .{};
            var k: u32 = 0;
            while (k < cnt) : (k += 1) {
                const el = self.pool.elem_at(en, k);
                const idx = (try find_val_index(self.pool, dom.vals, el)) orelse
                    return error.Unsupported;
                bv.set_bit(idx);
            }
            break :blk self.b.const_bv256(dom.width, bv);
        },
    };
}

pub fn alloc_fcn_states(
    self: *ModelCompiler,
    vm: *VarMeta,
    vi: usize,
    vtxt: []const u8,
    init_v: ?ValueId,
) BtorError!void {
    assert(vm.fcn_keys.len > 0);
    assert(vi < self.cur_vars.len);
    const cvals = try self.arena.alloc(SymVal, vm.fcn_keys.len);
    const ivals = try self.arena.alloc(SymVal, vm.fcn_keys.len);
    for (vm.fcn_keys, 0..) |k, i| {
        var kbuf: std.ArrayList(u8) = .empty;
        defer kbuf.deinit(self.gpa);
        self.pool.format_value(k, &kbuf) catch return error.EvalFailed;
        const sym = try std.fmt.allocPrint(self.arena, "{s}[{s}]", .{ vtxt, kbuf.items });
        const kv: ?ValueId = if (init_v) |fv|
            (self.pool.fcn_apply(fv, k) catch return error.EvalFailed)
        else
            null;
        const pair = try self.alloc_scalar_state(vm.scalar, sym, kv);
        cvals[i] = pair.cur;
        ivals[i] = pair.init;
    }
    self.cur_vars[vi] = .{ .fcn = .{ .keys = vm.fcn_keys, .vals = cvals } };
    self.init_vars[vi] = .{ .fcn = .{ .keys = vm.fcn_keys, .vals = ivals } };
}

pub fn alloc_rec_states(
    self: *ModelCompiler,
    vm: *VarMeta,
    vi: usize,
    vtxt: []const u8,
    init_v: ?ValueId,
) BtorError!void {
    assert(vm.rec_fields.len > 0);
    assert(vi < self.cur_vars.len);
    const mut_fields = @constCast(vm.rec_fields);
    const cfields = try self.arena.alloc(RecFieldVal, mut_fields.len);
    const ifields = try self.arena.alloc(RecFieldVal, mut_fields.len);
    for (mut_fields, 0..) |*rf, i| {
        rf.state_idx = @intCast(self.b.states.items.len);
        const ftxt = self.env.name_text(rf.name);
        const sym = try std.fmt.allocPrint(self.arena, "{s}.{s}", .{ vtxt, ftxt });
        const fv: ?ValueId = if (init_v) |rv|
            (self.pool.record_field_fast(rv, rf.name) orelse return error.Unsupported)
        else
            null;
        const pair = try self.alloc_scalar_state(rf.dom, sym, fv);
        cfields[i] = .{ .name = rf.name, .val = pair.cur };
        ifields[i] = .{ .name = rf.name, .val = pair.init };
    }
    self.cur_vars[vi] = .{ .record = cfields };
    self.init_vars[vi] = .{ .record = ifields };
}

pub fn alloc_seq_states(
    self: *ModelCompiler,
    vm: *VarMeta,
    vi: usize,
    vtxt: []const u8,
    init_v: ?ValueId,
) BtorError!void {
    assert(vm.seq_cap > 0);
    assert(vi < self.cur_vars.len);
    const lw = bit_width_u64(vm.seq_cap);
    const len_dom: ScalarDomain = .{
        .kind = .integer,
        .lo = 0,
        .hi = vm.seq_cap,
        .width = lw,
        .max_code = vm.seq_cap,
    };
    const init_len: ?ValueId = if (init_v) |sv| blk: {
        if (self.pool.tag(sv) != .tuple) return error.Unsupported;
        break :blk self.pool.mk_int(self.pool.get(sv).n) catch return error.EvalFailed;
    } else null;
    const init_lcnid = if (init_len) |il|
        try self.encode_const_scalar(len_dom, il)
    else
        try self.b.zero(lw);
    const lsym = try std.fmt.allocPrint(self.arena, "{s}_len", .{vtxt});
    const lidx = try self.b.add_state(lw, vm.seq_cap, lsym);
    const lnid = self.b.states.items[lidx].nid;
    try self.b.add_init(lnid, init_lcnid);
    var linid = lnid;
    if (init_len == null) {
        const isym = try std.fmt.allocPrint(self.arena, "__init_{s}", .{lsym});
        const iidx = try self.b.add_input(lw, isym);
        linid = self.b.inputs.items[iidx].nid;
        self.b.states.items[lidx].init_input_idx = iidx;
        self.b.states.items[lidx].init_input_nid = linid;
    }
    const cvals = try self.arena.alloc(SymVal, vm.seq_cap);
    const ivals = try self.arena.alloc(SymVal, vm.seq_cap);
    for (0..vm.seq_cap) |i| {
        const esym = try std.fmt.allocPrint(self.arena, "{s}[{d}]", .{ vtxt, i + 1 });
        const ev: ?ValueId = if (init_v) |sv| blk: {
            const n = self.pool.get(sv).n;
            break :blk if (i < n) self.pool.kid(sv, @intCast(i)) else null;
        } else null;
        const zero_fallback = ev orelse if (init_v != null)
            try self.default_scalar_val(vm.scalar)
        else
            null;
        const pair = try self.alloc_scalar_state(vm.scalar, esym, zero_fallback);
        cvals[i] = pair.cur;
        ivals[i] = pair.init;
    }
    self.cur_vars[vi] = .{ .seq = .{ .len_nid = lnid, .vals = cvals } };
    self.init_vars[vi] = .{ .seq = .{ .len_nid = linid, .vals = ivals } };
}

pub fn default_scalar_val(self: *ModelCompiler, dom: ScalarDomain) BtorError!ValueId {
    assert(dom.width >= 1);
    assert(self.pool.consistent());
    return switch (dom.kind) {
        .boolean => self.pool.mk_bool(false),
        .integer => self.pool.mk_int(dom.lo) catch return error.EvalFailed,
        .enumeration => dom.vals[0],
        .subset => self.pool.empty_set,
    };
}

pub fn emit_symbolic_init(self: *ModelCompiler) BtorError!void {
    assert(self.use_init_done);
    assert(self.init_done_nid != 0);
    var lowerer = self.new_lowerer(self.init_vars, null);
    var init_cond = self.b.one1;
    for (self.model.groups) |g| {
        if (g.kind != .init) continue;
        const c = try lowerer.lower_bool(g.root);
        init_cond = try self.b.bin_same(.and_op, init_cond, c);
    }
    for (self.b.states.items) |st| {
        if (st.init_input_nid == 0) continue;
        if (st.width <= 64 and st.max_code < mask_bits64(st.width)) {
            const mc = try self.b.const_u64(st.width, st.max_code);
            const ok = try self.b.cmp_op(.ulte, st.init_input_nid, mc);
            init_cond = try self.b.bin_same(.and_op, init_cond, ok);
        }
    }
    const gated = try self.b.bin_same(.or_op, self.init_done_nid, init_cond);
    try self.b.add_constraint(gated);
}

pub fn emit_domain_constraints(self: *ModelCompiler) BtorError!void {
    assert(self.b.states.items.len > 0);
    assert(self.b.bv1 == 1);
    for (self.b.states.items) |st| {
        if (st.width <= 64 and st.max_code < mask_bits64(st.width)) {
            const mc = try self.b.const_u64(st.width, st.max_code);
            const ok = try self.b.cmp_op(.ulte, st.nid, mc);
            try self.b.add_constraint(ok);
        }
    }
}

pub fn emit_transitions(self: *ModelCompiler) BtorError!void {
    const m = self.branches.items.len;
    assert(m > 0);
    assert(self.b.states.items.len > 0);
    const sel_nids = try self.arena.alloc(u32, m);
    if (m == 1) {
        sel_nids[0] = self.b.one1;
    } else {
        const sel_w = bit_width_u64(m - 1);
        const iidx = try self.b.add_input(sel_w, "__act_sel");
        const sel_in = self.b.inputs.items[iidx].nid;
        for (0..m) |i| {
            sel_nids[i] = try self.b.cmp_op(.eq, sel_in, try self.b.const_u64(sel_w, i));
        }
    }
    var chosen_enabled = self.b.zero1;
    for (self.branches.items, 0..) |br, i| {
        const fire = try self.b.bin_same(.and_op, sel_nids[i], br.guard);
        chosen_enabled = try self.b.bin_same(.or_op, chosen_enabled, fire);
    }
    chosen_enabled = try self.b.bin_same(.and_op, chosen_enabled, self.expand_nid);
    try self.emit_ac_ok_next(sel_nids, chosen_enabled);
    const total_states = self.b.states.items.len;
    const branch_raw = try self.arena.alloc([]u32, m);
    for (self.branches.items, 0..) |br, bi| {
        branch_raw[bi] = try self.flatten_state_nids(br.next_vals, total_states);
    }
    for (self.b.states.items, 0..) |st, sidx| {
        if (self.use_init_done and sidx == self.init_done_idx) continue;
        if (sidx == self.ac_ok_idx) continue;
        var mux = st.nid;
        var bi = m;
        while (bi > 0) {
            bi -= 1;
            const val_nid = branch_raw[bi][sidx];
            if (val_nid == st.nid) continue;
            mux = try self.b.ite(sel_nids[bi], val_nid, mux);
        }
        var step_next = try self.b.ite(chosen_enabled, mux, st.nid);
        if (self.use_init_done) {
            step_next = try self.b.ite(self.init_done_nid, step_next, st.init_input_nid);
        }
        try self.b.add_next(st.nid, step_next);
    }
}

/// `__ac_ok` remembers whether the step into the current state satisfied every
/// ACTION_CONSTRAINT; a stutter (no enabled step) keeps it, initial states start at 1.
pub fn emit_ac_ok_next(self: *ModelCompiler, sel_nids: []const u32, fired: u32) BtorError!void {
    assert(sel_nids.len == self.branches.items.len);
    assert(self.b.width_of(fired) == 1);
    if (self.ac_ok_idx == invalid) return;
    var ac_sel = self.b.zero1;
    for (self.branches.items, 0..) |br, i| {
        const pick = try self.b.bin_same(.and_op, sel_nids[i], br.ac_ok);
        ac_sel = try self.b.bin_same(.or_op, ac_sel, pick);
    }
    var nxt = try self.b.ite(fired, ac_sel, self.ac_ok_nid);
    if (self.use_init_done) nxt = try self.b.ite(self.init_done_nid, nxt, self.b.one1);
    try self.b.add_next(self.ac_ok_nid, nxt);
}

pub fn flatten_state_nids(
    self: *ModelCompiler,
    vars: []const SymVal,
    total_states: usize,
) BtorError![]u32 {
    assert(vars.len == self.schema.vars.len);
    assert(total_states == self.b.states.items.len);
    const out = try self.arena.alloc(u32, total_states);
    for (self.b.states.items, 0..) |st, i| out[i] = st.nid;
    for (self.schema.vars, 0..) |vm, vi| {
        const sv = vars[vi];
        switch (vm.kind) {
            .scalar => {
                out[vm.first_state] = try self.sym_to_raw_nid(vm.scalar, sv);
            },
            .function => {
                for (sv.fcn.vals, 0..) |fv, j| {
                    out[vm.first_state + j] = try self.sym_to_raw_nid(vm.scalar, fv);
                }
            },
            .record => {
                for (vm.rec_fields) |rf| {
                    const fv = find_rec_field(sv.record, rf.name) orelse
                        return error.Unsupported;
                    out[rf.state_idx] = try self.sym_to_raw_nid(rf.dom, fv);
                }
            },
            .sequence => {
                out[vm.first_state] = sv.seq.len_nid;
                for (sv.seq.vals, 0..) |ev, j| {
                    out[vm.first_state + 1 + j] = try self.sym_to_raw_nid(vm.scalar, ev);
                }
            },
        }
    }
    return out;
}

pub fn sym_to_raw_nid(self: *ModelCompiler, dom: ScalarDomain, sv: SymVal) BtorError!u32 {
    assert(dom.width >= 1);
    assert(self.b.bv1 == 1);
    return switch (dom.kind) {
        .boolean => sv.bv_bool,
        .integer => blk: {
            const shifted = if (dom.lo == 0)
                sv.bv_int
            else
                try self.b.bin_same(
                    .sub,
                    sv.bv_int,
                    try self.b.const_i64(self.schema.int_width, dom.lo),
                );
            break :blk self.b.resize_u(shifted, dom.width);
        },
        .enumeration => sv.bv_enum.nid,
        .subset => sv.bv_set.nid,
    };
}

pub fn emit_bad_properties(self: *ModelCompiler) BtorError!void {
    assert(self.cur_vars.len == self.schema.vars.len);
    assert(self.branches.items.len > 0);
    var lowerer = self.new_lowerer(self.cur_vars, null);
    var inv_i: u32 = 0;
    for (self.model.groups) |g| {
        if (g.kind != .invariant) continue;
        const ok = try lowerer.lower_bool(g.root);
        var bad_c = try self.b.un_op(.not_op, ok);
        if (self.use_init_done) {
            bad_c = try self.b.bin_same(.and_op, self.init_done_nid, bad_c);
        }
        const name = self.env.name_text(g.name);
        try self.b.add_bad(bad_c, .invariant, inv_i, name);
        inv_i += 1;
    }
    if (self.opts.check_deadlock and self.model.check_deadlock and !self.has_nondet_input) {
        var any_en = self.b.zero1;
        for (self.branches.items) |br| {
            any_en = try self.b.bin_same(.or_op, any_en, br.guard);
        }
        // TLC: only in-model states are expanded, so only they can deadlock; successors
        // outside CONSTRAINT still count as successors.
        const no_succ = try self.b.un_op(.not_op, any_en);
        var dl = try self.b.bin_same(.and_op, self.expand_nid, no_succ);
        if (self.use_init_done) {
            dl = try self.b.bin_same(.and_op, self.init_done_nid, dl);
        }
        try self.b.add_bad(dl, .deadlock, invalid, "deadlock");
    }
}
