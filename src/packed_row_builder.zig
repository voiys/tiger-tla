//! Initial-state shape inference (`SchemaBuilder`) for `packed_row_schema.zig`.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const pr_types = @import("packed_row_types.zig");
const value = @import("value.zig");

const StrId = intern.StrId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Fp128 = value.Fp128;
const none = value.none;
const LeafId = pr_types.LeafId;
const max_flat_slots = pr_types.max_flat_slots;
const max_shape_nodes = pr_types.max_shape_nodes;
const max_shape_depth = pr_types.max_shape_depth;
const max_dom_len = pr_types.max_dom_len;
const max_rec_fields = pr_types.max_rec_fields;
const max_bitset_elems = pr_types.max_bitset_elems;
const max_bitset_words = pr_types.max_bitset_words;
const max_bitset_univs = pr_types.max_bitset_univs;
const BitsetUniv = pr_types.BitsetUniv;
const ShapeNode = pr_types.ShapeNode;
const header_matches_slices = pr_types.header_matches_slices;
const pack_bitset_words = pr_types.pack_bitset_words;

pub const SchemaBuilder = struct {
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    cur_max_depth: u8 = max_shape_depth,
    nodes: std.ArrayList(ShapeNode) = .empty,
    dom_keys: std.ArrayList(ValueId) = .empty,
    dom_fps: std.ArrayList(Fp128) = .empty,
    field_names: std.ArrayList(StrId) = .empty,
    bitset_univs: std.ArrayList(BitsetUniv) = .empty,

    pub fn deinit(self: *SchemaBuilder) void {
        assert(self.nodes.items.len <= max_shape_nodes);
        assert(self.dom_keys.items.len <= 2048);
        for (self.bitset_univs.items) |*bu| bu.deinit(self.gpa);
        mem_util.deinit_fields(self, self.gpa);
    }

    pub fn try_infer_bitset_var(
        self: *SchemaBuilder,
        init_rows: []const ValueId,
        n_inits: usize,
        n_vars: u32,
        v: u16,
        slot_start: u16,
        slot_cap: u16,
        univ_set: ValueId,
    ) value.Error!?u16 {
        assert(n_inits > 0);
        assert(v < n_vars);
        assert(slot_start < slot_cap);
        if (univ_set == none or ValuePool.is_scratch(univ_set)) return null;
        if (self.bitset_univs.items.len >= max_bitset_univs) return null;
        if (self.nodes.items.len + 1 >= max_shape_nodes) return null;
        if (!self.pool.is_sorted_set(univ_set)) return null;
        const n_elems = self.pool.get(univ_set).n;
        if (n_elems == 0 or n_elems > max_bitset_elems) return null;
        const n_words: u16 = @intCast((n_elems + 31) / 32);
        if (slot_start + n_words > slot_cap) return null;
        var bu = try BitsetUniv.init(self.gpa, self.pool, univ_set);
        errdefer bu.deinit(self.gpa);
        var tmp_words: [max_bitset_words]LeafId = undefined;
        var k: usize = 0;
        while (k < n_inits) : (k += 1) {
            const iv = init_rows[k * n_vars + v];
            pack_bitset_words(&bu, self.pool, iv, tmp_words[0..n_words]) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.ShapeMismatch, error.LeafTableFull, error.EvalFailed => {
                    bu.deinit(self.gpa);
                    return null;
                },
            };
        }
        const ui: u16 = @intCast(self.bitset_univs.items.len);
        try self.bitset_univs.append(self.gpa, bu);
        const ni: u16 = @intCast(self.nodes.items.len);
        try self.nodes.append(self.gpa, .{
            .kind = .bitset_set,
            .uniform = false,
            .len = @intCast(n_elems),
            .slot_offset = slot_start,
            .slot_count = n_words,
            .key_start = ui,
        });
        return ni;
    }

    fn rollback(self: *SchemaBuilder, nn: usize, nk: usize, nf: usize, ns: usize) void {
        assert(nn <= self.nodes.items.len);
        assert(nk <= self.dom_keys.items.len);
        assert(nf <= self.dom_fps.items.len);
        assert(ns <= self.field_names.items.len);
        self.nodes.shrinkRetainingCapacity(nn);
        self.dom_keys.shrinkRetainingCapacity(nk);
        self.dom_fps.shrinkRetainingCapacity(nf);
        self.field_names.shrinkRetainingCapacity(ns);
    }

    pub fn infer_and_verify_var(
        self: *SchemaBuilder,
        init_rows: []const ValueId,
        n_inits: usize,
        n_vars: u32,
        v: u16,
        slot_start: u16,
    ) value.Error!u16 {
        assert(n_inits > 0);
        assert(v < n_vars);
        assert(slot_start < max_flat_slots);
        const sn = self.nodes.items.len;
        const sk = self.dom_keys.items.len;
        const sf = self.dom_fps.items.len;
        const ss = self.field_names.items.len;
        const root_idx = try self.infer_var_tree(init_rows[v], slot_start, max_flat_slots);
        if (self.nodes.items[root_idx].kind != .leaf) {
            var k: usize = 1;
            while (k < n_inits) : (k += 1) {
                if (!self.matches_node(root_idx, init_rows[k * n_vars + v])) {
                    self.rollback(sn, sk, sf, ss);
                    return self.add_leaf(slot_start);
                }
            }
        }
        return root_idx;
    }

    pub fn add_leaf(self: *SchemaBuilder, slot_off: u16) error{OutOfMemory}!u16 {
        assert(self.nodes.items.len < max_shape_nodes);
        assert(slot_off < max_flat_slots);
        const idx: u16 = @intCast(self.nodes.items.len);
        try self.nodes.append(self.gpa, .{
            .kind = .leaf,
            .slot_offset = slot_off,
            .slot_count = 1,
        });
        return idx;
    }

    fn can_flatten_val(self: *const SchemaBuilder, v: ValueId, depth: u8) bool {
        assert(v != none);
        assert(depth <= max_shape_depth);
        if (depth >= self.cur_max_depth) return false;
        const e = self.pool.get(v);
        if (!e.deep or !e.fin) return false;
        return switch (e.tag) {
            .tuple => e.n > 0 and e.n <= max_dom_len,
            .record => e.n > 0 and e.n <= max_rec_fields,
            .fcn => e.n > 0 and e.n <= max_dom_len and self.all_scalar_dom(v, e.n),
            else => false,
        };
    }

    fn all_scalar_dom(self: *const SchemaBuilder, f: ValueId, n: u32) bool {
        assert(f != none);
        assert(n > 0);
        assert(n <= max_dom_len);
        const dom = self.pool.kids_slice(f)[0..n];
        for (dom) |k| {
            const ek = self.pool.get(k);
            switch (ek.tag) {
                .int_v, .bool_v, .str_v, .model_v => {},
                else => return false,
            }
        }
        return true;
    }

    fn infer_var_tree(
        self: *SchemaBuilder,
        root_val: ValueId,
        slot_start: u16,
        slot_cap: u16,
    ) value.Error!u16 {
        assert(root_val != none);
        assert(slot_start < slot_cap);
        const save_n = self.nodes.items.len;
        const save_k = self.dom_keys.items.len;
        const save_f = self.dom_fps.items.len;
        const save_s = self.field_names.items.len;
        const budget = slot_cap - slot_start;
        if (self.nodes.items.len + 16 >= max_shape_nodes or
            !self.can_flatten_val(root_val, 0))
        {
            return self.add_leaf(slot_start);
        }
        if (try self.build_node_iter(root_val, slot_start, budget)) |idx| return idx;
        self.rollback(save_n, save_k, save_f, save_s);
        return self.add_leaf(slot_start);
    }

    const BuildFrame = struct {
        node_idx: u16,
        val: ValueId,
        depth: u8,
        rel_off: u16,
        child_budget: u16,
        next_child: u16,
    };

    fn build_node_iter(
        self: *SchemaBuilder,
        root_val: ValueId,
        slot_start: u16,
        budget: u16,
    ) value.Error!?u16 {
        assert(root_val != none);
        assert(budget > 0);
        const root_idx = (try self.init_node_head(root_val, slot_start, 0, budget)) orelse {
            return null;
        };
        var stack: [max_shape_depth + 2]BuildFrame = undefined;
        var sp: usize = 1;
        stack[0] = .{
            .node_idx = root_idx,
            .val = root_val,
            .depth = 0,
            .rel_off = 0,
            .child_budget = budget,
            .next_child = 0,
        };
        while (sp > 0) {
            const fr = &stack[sp - 1];
            const nd = self.nodes.items[fr.node_idx];
            if (nd.kind == .leaf) {
                sp -= 1;
                continue;
            }
            if (nd.uniform) {
                if (!try self.step_uniform(&stack, &sp)) return null;
                continue;
            }
            if (!try self.step_nonuniform(&stack, &sp)) return null;
        }
        return root_idx;
    }

    fn step_uniform(
        self: *SchemaBuilder,
        stack: *[max_shape_depth + 2]BuildFrame,
        sp: *usize,
    ) value.Error!bool {
        assert(sp.* > 0);
        const fr = &stack[sp.* - 1];
        const nd = self.nodes.items[fr.node_idx];
        assert(nd.uniform);
        assert(nd.len > 0);
        if (fr.next_child == 0) {
            fr.next_child = 1;
            const c_val = self.pool.fcn_val_at(fr.val, 0);
            const c_budget = fr.child_budget / nd.len;
            if (c_budget == 0) return false;
            const c_idx = (try self.init_node_head(
                c_val,
                0,
                fr.depth + 1,
                c_budget,
            )) orelse return false;
            self.nodes.items[fr.node_idx].child_node = c_idx;
            stack[sp.*] = .{
                .node_idx = c_idx,
                .val = c_val,
                .depth = fr.depth + 1,
                .rel_off = 0,
                .child_budget = c_budget,
                .next_child = 0,
            };
            sp.* += 1;
            return true;
        }
        const c_idx = self.nodes.items[fr.node_idx].child_node;
        const c_cnt = self.nodes.items[c_idx].slot_count;
        if (!self.all_uniform_match(fr.val, nd.len, c_idx)) return false;
        const total = @as(u32, nd.len) * @as(u32, c_cnt);
        if (total > fr.child_budget) return false;
        self.nodes.items[fr.node_idx].slot_count = @intCast(total);
        sp.* -= 1;
        return true;
    }

    fn step_nonuniform(
        self: *SchemaBuilder,
        stack: *[max_shape_depth + 2]BuildFrame,
        sp: *usize,
    ) value.Error!bool {
        assert(sp.* > 0);
        const fr = &stack[sp.* - 1];
        const nd = self.nodes.items[fr.node_idx];
        assert(nd.kind == .fixed_record);
        assert(!nd.uniform);
        if (fr.next_child == 0) {
            if (self.nodes.items.len + nd.len >= max_shape_nodes) return false;
            const c_base: u16 = @intCast(self.nodes.items.len);
            self.nodes.items[fr.node_idx].child_node = c_base;
            var k: u16 = 0;
            while (k < nd.len) : (k += 1) {
                try self.nodes.append(self.gpa, .{ .kind = .leaf, .slot_count = 1 });
            }
        }
        const c_base = self.nodes.items[fr.node_idx].child_node;
        if (fr.next_child > 0) {
            fr.rel_off += self.nodes.items[c_base + fr.next_child - 1].slot_count;
            if (fr.rel_off > fr.child_budget) return false;
        }
        if (fr.next_child >= nd.len) {
            self.nodes.items[fr.node_idx].slot_count = fr.rel_off;
            sp.* -= 1;
            return true;
        }
        const ci = c_base + fr.next_child;
        const c_val = self.pool.fcn_val_at(fr.val, fr.next_child);
        const rem_slots = fr.child_budget - fr.rel_off;
        const rem_fields = nd.len - fr.next_child;
        if (rem_slots < rem_fields) return false;
        const c_budget = rem_slots - (rem_fields - 1);
        fr.next_child += 1;
        try self.fill_node_in_place(ci, c_val, fr.rel_off, fr.depth + 1, c_budget);
        if (self.nodes.items[ci].kind != .leaf) {
            stack[sp.*] = .{
                .node_idx = ci,
                .val = c_val,
                .depth = fr.depth + 1,
                .rel_off = 0,
                .child_budget = c_budget,
                .next_child = 0,
            };
            sp.* += 1;
        }
        return true;
    }

    fn init_node_head(
        self: *SchemaBuilder,
        v: ValueId,
        slot_off: u16,
        depth: u8,
        budget: u16,
    ) value.Error!?u16 {
        assert(v != none);
        assert(depth <= max_shape_depth);
        if (self.nodes.items.len >= max_shape_nodes) return null;
        const idx: u16 = @intCast(self.nodes.items.len);
        try self.nodes.append(self.gpa, .{ .kind = .leaf, .slot_offset = slot_off });
        try self.fill_node_in_place(idx, v, slot_off, depth, budget);
        return idx;
    }

    fn fill_node_in_place(
        self: *SchemaBuilder,
        idx: u16,
        v: ValueId,
        slot_off: u16,
        depth: u8,
        budget: u16,
    ) value.Error!void {
        assert(idx < self.nodes.items.len);
        assert(v != none);
        if (!self.can_flatten_val(v, depth) or self.pool.get(v).n > budget) {
            self.nodes.items[idx] = .{ .kind = .leaf, .slot_offset = slot_off, .slot_count = 1 };
            return;
        }
        const e = self.pool.get(v);
        switch (e.tag) {
            .tuple => {
                self.nodes.items[idx] = .{
                    .kind = .fixed_tuple,
                    .dom_kind = .tuple_idx,
                    .uniform = true,
                    .from_fcn = e.b != 0,
                    .len = @intCast(e.n),
                    .slot_offset = slot_off,
                    .slot_count = @intCast(e.n),
                    .int_lo = 1,
                };
            },
            .record => {
                const ks: u16 = @intCast(self.field_names.items.len);
                const fs: u16 = @intCast(self.dom_fps.items.len);
                const names = self.pool.kids_slice(v)[0..e.n];
                for (names) |nm| {
                    try self.field_names.append(self.gpa, nm);
                    try self.dom_fps.append(self.gpa, try self.pool.str_hash(nm));
                }
                self.nodes.items[idx] = .{
                    .kind = .fixed_record,
                    .dom_kind = .rec_fields,
                    .uniform = false,
                    .len = @intCast(e.n),
                    .slot_offset = slot_off,
                    .slot_count = @intCast(e.n),
                    .key_start = ks,
                    .fp_start = fs,
                };
            },
            .fcn => try self.fill_fcn_node(idx, v, e.n, slot_off),
            else => unreachable,
        }
    }

    fn fill_fcn_node(
        self: *SchemaBuilder,
        idx: u16,
        v: ValueId,
        n: u32,
        slot_off: u16,
    ) value.Error!void {
        assert(idx < self.nodes.items.len);
        assert(n > 0);
        assert(n <= max_dom_len);
        const ks: u16 = @intCast(self.dom_keys.items.len);
        const fs: u16 = @intCast(self.dom_fps.items.len);
        var is_range = true;
        var int_lo: i64 = 0;
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            const pdk = try self.pool.promote(self.pool.kid(v, k));
            const dfp = try self.pool.value_fp(pdk);
            try self.dom_keys.append(self.gpa, pdk);
            try self.dom_fps.append(self.gpa, dfp);
            const ed = self.pool.get(pdk);
            if (ed.tag != .int_v) {
                is_range = false;
            } else if (k == 0) {
                int_lo = ed.i;
            } else if (ed.i != int_lo + @as(i64, @intCast(k))) {
                is_range = false;
            }
        }
        self.nodes.items[idx] = .{
            .kind = .fixed_fcn,
            .dom_kind = if (is_range) .int_range else .perm_keys,
            .uniform = true,
            .len = @intCast(n),
            .slot_offset = slot_off,
            .slot_count = @intCast(n),
            .key_start = ks,
            .fp_start = fs,
            .int_lo = if (is_range) int_lo else 0,
        };
    }

    fn all_uniform_match(self: *const SchemaBuilder, parent_v: ValueId, len: u16, c_idx: u16) bool {
        assert(parent_v != none);
        assert(c_idx < self.nodes.items.len);
        var k: u16 = 1;
        while (k < len) : (k += 1) {
            if (!self.matches_node(c_idx, self.pool.fcn_val_at(parent_v, k))) return false;
        }
        return true;
    }

    fn matches_node(self: *const SchemaBuilder, root_idx: u16, root_val: ValueId) bool {
        assert(root_idx < self.nodes.items.len);
        assert(root_val != none);
        var stack: [max_shape_depth + 2]struct { ni: u16, val: ValueId, k: u16 } = undefined;
        var sp: usize = 1;
        stack[0] = .{ .ni = root_idx, .val = root_val, .k = 0 };
        while (sp > 0) {
            const fr = &stack[sp - 1];
            const nd = self.nodes.items[fr.ni];
            if (nd.kind == .leaf) {
                const ev = self.pool.get(fr.val);
                if (!ev.fin or ev.tag == .lazy_fcn or ev.tag == .filter_set or ev.tag == .undef) {
                    return false;
                }
                sp -= 1;
                continue;
            }
            if (fr.k == 0 and !self.node_header_matches(nd, fr.val)) return false;
            if (fr.k >= nd.len) {
                sp -= 1;
                continue;
            }
            const ci: u16 = if (nd.uniform) nd.child_node else nd.child_node + fr.k;
            const cv = self.pool.fcn_val_at(fr.val, fr.k);
            fr.k += 1;
            stack[sp] = .{ .ni = ci, .val = cv, .k = 0 };
            sp += 1;
        }
        return true;
    }

    fn node_header_matches(self: *const SchemaBuilder, nd: ShapeNode, v: ValueId) bool {
        assert(v != none);
        assert(nd.kind != .leaf);
        return header_matches_slices(
            self.pool,
            nd,
            v,
            self.dom_keys.items,
            self.field_names.items,
        );
    }
};
