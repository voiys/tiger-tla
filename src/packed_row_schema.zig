//! Immutable inferred variable shape layout (`PackedSchema`) for `packed_row.zig`.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const pr_builder = @import("packed_row_builder.zig");
const pr_types = @import("packed_row_types.zig");
const plan = @import("plan.zig");
const value = @import("value.zig");

const StrId = intern.StrId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Fp128 = value.Fp128;
const none = value.none;
const max_flat_slots = pr_types.max_flat_slots;
const max_shape_depth = pr_types.max_shape_depth;
const max_dom_len = pr_types.max_dom_len;
const max_vars = pr_types.max_vars;
const BitsetUniv = pr_types.BitsetUniv;
const ShapeNode = pr_types.ShapeNode;
const ChildStep = pr_types.ChildStep;
const SchemaBuilder = pr_builder.SchemaBuilder;

/// Immutable variable shape layout inferred from initial state(s).
pub const PackedSchema = struct {
    active: bool = false,
    n_vars: u16 = 0,
    total_slots: u16 = 0,
    var_roots: [max_vars]u16 = @splat(0),
    var_slot_start: [max_vars]u16 = @splat(0),
    var_slot_count: [max_vars]u16 = @splat(0),
    slot_var_idx: [max_flat_slots]u8 = @splat(0),
    slot_is_raw: [max_flat_slots]bool = @splat(false),
    has_raw_slots: bool = false,
    view_var_mask: u64 = std.math.maxInt(u64),
    nodes: []ShapeNode = &.{},
    dom_keys: []ValueId = &.{},
    dom_fps: []Fp128 = &.{},
    field_names: []StrId = &.{},
    bitset_univs: []BitsetUniv = &.{},

    pub const empty: PackedSchema = .{};

    pub fn layout_hash(self: *const PackedSchema) u64 {
        assert(self.n_vars <= max_vars);
        assert(self.total_slots <= max_flat_slots);
        if (!self.active) return 0;
        var h = std.hash.Wyhash.init(0x5061_636b_5363_686d);
        h.update(std.mem.asBytes(&self.active));
        h.update(std.mem.asBytes(&self.total_slots));
        h.update(std.mem.asBytes(&self.n_vars));
        h.update(std.mem.sliceAsBytes(self.var_slot_start[0..self.n_vars]));
        h.update(std.mem.sliceAsBytes(self.var_slot_count[0..self.n_vars]));
        h.update(std.mem.sliceAsBytes(self.var_roots[0..self.n_vars]));
        h.update(std.mem.sliceAsBytes(self.slot_is_raw[0..self.total_slots]));
        const nodes_len: u64 = self.nodes.len;
        const dom_keys_len: u64 = self.dom_keys.len;
        const dom_keys_ptr: u64 = @intFromPtr(self.dom_keys.ptr);
        const field_names_len: u64 = self.field_names.len;
        const bitset_univs_len: u64 = self.bitset_univs.len;
        h.update(std.mem.asBytes(&nodes_len));
        for (self.nodes) |nd| {
            h.update(std.mem.asBytes(&nd.kind));
            h.update(std.mem.asBytes(&nd.dom_kind));
            h.update(std.mem.asBytes(&nd.uniform));
            h.update(std.mem.asBytes(&nd.from_fcn));
            h.update(std.mem.asBytes(&nd.len));
            h.update(std.mem.asBytes(&nd.slot_offset));
            h.update(std.mem.asBytes(&nd.slot_count));
            h.update(std.mem.asBytes(&nd.child_node));
            h.update(std.mem.asBytes(&nd.key_start));
            h.update(std.mem.asBytes(&nd.int_lo));
        }
        h.update(std.mem.asBytes(&dom_keys_len));
        h.update(std.mem.asBytes(&dom_keys_ptr));
        h.update(std.mem.sliceAsBytes(self.dom_keys));
        h.update(std.mem.asBytes(&field_names_len));
        h.update(std.mem.sliceAsBytes(self.field_names));
        h.update(std.mem.asBytes(&bitset_univs_len));
        for (self.bitset_univs) |bu| {
            const elems_len: u64 = bu.elems.len;
            const elems_ptr: u64 = @intFromPtr(bu.elems.ptr);
            const p2b_ptr: u64 = @intFromPtr(bu.perm_to_bit.ptr);
            const rslots_ptr: u64 = @intFromPtr(bu.rec_slots.ptr);
            const rvals_ptr: u64 = @intFromPtr(bu.rec_vals.ptr);
            h.update(std.mem.asBytes(&bu.univ_set));
            h.update(std.mem.asBytes(&elems_len));
            h.update(std.mem.asBytes(&elems_ptr));
            h.update(std.mem.asBytes(&p2b_ptr));
            h.update(std.mem.asBytes(&rslots_ptr));
            h.update(std.mem.asBytes(&rvals_ptr));
            h.update(std.mem.sliceAsBytes(bu.elems));
        }
        return h.final() | 1;
    }

    pub fn deinit(self: *PackedSchema, gpa: std.mem.Allocator) void {
        assert(self.n_vars <= max_vars);
        assert(self.total_slots <= max_flat_slots);
        if (self.nodes.len > 0) gpa.free(self.nodes);
        if (self.dom_keys.len > 0) gpa.free(self.dom_keys);
        if (self.dom_fps.len > 0) gpa.free(self.dom_fps);
        if (self.field_names.len > 0) gpa.free(self.field_names);
        for (self.bitset_univs) |*bu| bu.deinit(gpa);
        if (self.bitset_univs.len > 0) gpa.free(self.bitset_univs);
        self.* = .empty;
    }

    pub inline fn bitset_univ_of_var(self: *const PackedSchema, vi: u16) ?*const BitsetUniv {
        assert(self.active);
        assert(vi < self.n_vars);
        const nd = self.nodes[self.var_roots[vi]];
        if (nd.kind != .bitset_set) return null;
        return &self.bitset_univs[nd.key_start];
    }

    /// Maps a schema variable root shape onto the shared L0 `plan.VarRepr` taxonomy.
    pub fn var_repr(self: *const PackedSchema, vi: u16) plan.VarRepr {
        assert(self.active);
        assert(vi < self.n_vars);
        return switch (self.nodes[self.var_roots[vi]].kind) {
            .bitset_set => .bitset_word,
            .fixed_tuple, .fixed_record, .fixed_fcn => .fixed_fcn,
            .leaf => .interned_leaf,
        };
    }

    pub inline fn child_at(self: *const PackedSchema, node_idx: u16, dom_idx: u16) ChildStep {
        assert(node_idx < self.nodes.len);
        const nd = self.nodes[node_idx];
        assert(dom_idx < nd.len);
        if (nd.uniform) {
            const c = self.nodes[nd.child_node];
            return .{ .child_node = nd.child_node, .rel_slot = dom_idx * c.slot_count };
        }
        const ci: u16 = nd.child_node + dom_idx;
        return .{ .child_node = ci, .rel_slot = self.nodes[ci].slot_offset };
    }

    /// Maps a key `ValueId` to domain index `0..nd.len-1`, or `null` if out-of-domain.
    pub inline fn lookup_key(
        self: *const PackedSchema,
        node_idx: u16,
        pool: *const ValuePool,
        key_vid: ValueId,
    ) ?u16 {
        assert(node_idx < self.nodes.len);
        assert(key_vid != none);
        const nd = self.nodes[node_idx];
        switch (nd.dom_kind) {
            .int_range, .tuple_idx => {
                const iv = if (ValuePool.is_small_int(key_vid))
                    ValuePool.small_int_of(key_vid)
                else blk: {
                    const e = pool.get(key_vid);
                    if (e.tag != .int_v) return null;
                    break :blk e.i;
                };
                const diff = iv - nd.int_lo;
                if (diff < 0 or diff >= nd.len) return null;
                return @intCast(diff);
            },
            .rec_fields => {
                const e = pool.get(key_vid);
                if (e.tag != .str_v) return null;
                return self.lookup_field(node_idx, e.a);
            },
            .perm_keys => {
                const keys = self.dom_keys[nd.key_start..][0..nd.len];
                if (!ValuePool.is_scratch(key_vid)) {
                    for (keys, 0..) |kv, idx| {
                        if (kv == key_vid) return @intCast(idx);
                    }
                }
                return lookup_key_scalar_slow(keys, pool, key_vid);
            },
        }
    }

    /// Moves `cur` into the child of its container node selected by `key`; false if `cur` is a
    /// leaf/bitset or the key is outside the domain.
    inline fn descend_key(
        self: *const PackedSchema,
        pool: *const ValuePool,
        cur: *ChildStep,
        key: ValueId,
    ) bool {
        assert(cur.child_node < self.nodes.len);
        assert(cur.rel_slot <= max_flat_slots);
        const kind = self.nodes[cur.child_node].kind;
        if (kind == .leaf or kind == .bitset_set) return false;
        const d = self.lookup_key(cur.child_node, pool, key) orelse return false;
        const st = self.child_at(cur.child_node, d);
        cur.child_node = st.child_node;
        cur.rel_slot += st.rel_slot;
        return true;
    }

    /// Moves `cur` into field `field` of its record node; false if it is not a record or lacks it.
    inline fn descend_field(self: *const PackedSchema, cur: *ChildStep, field: StrId) bool {
        assert(cur.child_node < self.nodes.len);
        assert(cur.rel_slot <= max_flat_slots);
        if (self.nodes[cur.child_node].kind != .fixed_record) return false;
        const d = self.lookup_field(cur.child_node, field) orelse return false;
        const st = self.child_at(cur.child_node, d);
        cur.child_node = st.child_node;
        cur.rel_slot += st.rel_slot;
        return true;
    }

    /// The variable's root as a walk cursor (node and flat slot of the whole variable).
    inline fn var_cursor(self: *const PackedSchema, var_idx: u16) ChildStep {
        assert(self.active);
        assert(var_idx < self.n_vars);
        return .{
            .child_node = self.var_roots[var_idx],
            .rel_slot = self.var_slot_start[var_idx],
        };
    }

    /// The flat slot `cur` points at when it is a leaf, else null.
    inline fn leaf_slot_of(self: *const PackedSchema, cur: ChildStep) ?u16 {
        assert(cur.child_node < self.nodes.len);
        assert(cur.rel_slot <= max_flat_slots);
        return if (self.nodes[cur.child_node].kind == .leaf) cur.rel_slot else null;
    }

    /// Resolves `(var_idx, key1, key2)` to a flat leaf slot index, or `null` if non-leaf/OOB.
    pub fn resolve_leaf_slot(
        self: *const PackedSchema,
        pool: *const ValuePool,
        var_idx: u16,
        key1: ValueId,
        key2: ValueId,
    ) ?u16 {
        assert(self.active);
        assert(var_idx < self.n_vars);
        var cur = self.var_cursor(var_idx);
        if (key1 != none) {
            if (!self.descend_key(pool, &cur, key1)) return null;
            if (key2 != none and !self.descend_key(pool, &cur, key2)) return null;
        }
        return self.leaf_slot_of(cur);
    }

    /// Resolves `(var_idx, opt_key1, field_str)` to a flat leaf slot, or `null` if non-leaf/OOB.
    pub fn resolve_field_leaf_slot(
        self: *const PackedSchema,
        pool: *const ValuePool,
        var_idx: u16,
        key1: ValueId,
        field: intern.StrId,
    ) ?u16 {
        assert(self.active);
        assert(var_idx < self.n_vars);
        var cur = self.var_cursor(var_idx);
        if (key1 != none and !self.descend_key(pool, &cur, key1)) return null;
        if (!self.descend_field(&cur, field)) return null;
        return self.leaf_slot_of(cur);
    }

    /// Resolves `(var_idx, key1, key2, field_str)` to a flat leaf slot, or `null` if non-leaf/OOB.
    pub fn resolve_idx2_field_leaf_slot(
        self: *const PackedSchema,
        pool: *const ValuePool,
        var_idx: u16,
        key1: ValueId,
        key2: ValueId,
        field: intern.StrId,
    ) ?u16 {
        assert(self.active);
        assert(var_idx < self.n_vars);
        var cur = self.var_cursor(var_idx);
        if (!self.descend_key(pool, &cur, key1)) return null;
        if (!self.descend_key(pool, &cur, key2)) return null;
        if (!self.descend_field(&cur, field)) return null;
        return self.leaf_slot_of(cur);
    }

    /// Returns the domain key `ValueId` for element `elem_idx` of a container node.
    pub fn slot_key_val(
        self: *const PackedSchema,
        pool: *ValuePool,
        node_idx: u16,
        elem_idx: u16,
    ) value.Error!ValueId {
        assert(node_idx < self.nodes.len);
        const nd = self.nodes[node_idx];
        assert(elem_idx < nd.len);
        return switch (nd.kind) {
            .fixed_tuple => pool.mk_int(@as(i64, elem_idx) + 1),
            .fixed_record => pool.mk_str(self.field_names[nd.key_start + elem_idx]),
            .fixed_fcn => switch (nd.dom_kind) {
                .int_range => pool.mk_int(nd.int_lo + @as(i64, elem_idx)),
                .perm_keys => self.dom_keys[nd.key_start + elem_idx],
                else => unreachable,
            },
            .leaf, .bitset_set => unreachable,
        };
    }

    pub inline fn lookup_field(
        self: *const PackedSchema,
        node_idx: u16,
        field: StrId,
    ) ?u16 {
        assert(node_idx < self.nodes.len);
        assert(field != intern.invalid_id);
        const nd = self.nodes[node_idx];
        if (nd.kind != .fixed_record) return null;
        const names = self.field_names[nd.key_start..][0..nd.len];
        for (names, 0..) |nm, idx| {
            if (nm == field) return @intCast(idx);
        }
        return null;
    }

    /// Maps a 2-tuple key `(k1, k2)` to domain index `0..nd.len-1` without allocating a tuple.
    pub fn lookup_key_pair(
        self: *const PackedSchema,
        node_idx: u16,
        pool: *const ValuePool,
        k1: ValueId,
        k2: ValueId,
    ) ?u16 {
        assert(node_idx < self.nodes.len);
        assert(k1 != none);
        assert(k2 != none);
        const nd = self.nodes[node_idx];
        if (nd.dom_kind != .perm_keys) return null;
        const keys = self.dom_keys[nd.key_start..][0..nd.len];
        for (keys, 0..) |kv, idx| {
            const ek = pool.get(kv);
            if (ek.tag != .tuple or ek.n != 2) continue;
            const ks = pool.kids_slice(kv);
            if (pool.try_cmp_scalar(ks[0], k1) == .eq and
                pool.try_cmp_scalar(ks[1], k2) == .eq)
            {
                return @intCast(idx);
            }
        }
        return null;
    }

    fn lookup_key_scalar_slow(
        keys: []const ValueId,
        pool: *const ValuePool,
        key_vid: ValueId,
    ) ?u16 {
        assert(keys.len <= max_dom_len);
        assert(key_vid != none);
        const ek = pool.get(key_vid);
        for (keys, 0..) |kv, idx| {
            if (kv == key_vid) return @intCast(idx);
            const ev = pool.get(kv);
            if (ev.tag != ek.tag) continue;
            switch (ev.tag) {
                .int_v, .bool_v => if (ev.i == ek.i) return @intCast(idx),
                .str_v => if (ev.a == ek.a) return @intCast(idx),
                .model_v => if (ev.a == ek.a and ev.b == ek.b) return @intCast(idx),
                .tuple => if (ev.n == ek.n) {
                    const ks1 = pool.kids_slice(kv)[0..ev.n];
                    const ks2 = pool.kids_slice(key_vid)[0..ek.n];
                    var same = true;
                    for (ks1, ks2) |a, b| {
                        if (pool.try_cmp_scalar(a, b) != .eq) {
                            same = false;
                            break;
                        }
                    }
                    if (same) return @intCast(idx);
                },
                else => {},
            }
        }
        return null;
    }

    pub fn var_tree_depth(self: *const PackedSchema, vi: u16) u8 {
        assert(self.active);
        assert(vi < self.n_vars);
        const root = self.var_roots[vi];
        const rnd = self.nodes[root];
        if (rnd.kind == .leaf) return 0;
        if (rnd.kind == .bitset_set) return 1;
        var stack: [max_shape_depth + 2]struct { ni: u16, d: u8 } = undefined;
        var sp: usize = 1;
        stack[0] = .{ .ni = root, .d = 0 };
        var max_d: u8 = 0;
        while (sp > 0) {
            sp -= 1;
            const cur = stack[sp];
            const nd = self.nodes[cur.ni];
            if (nd.kind == .leaf) {
                if (cur.d > max_d) max_d = cur.d;
                continue;
            }
            if (nd.kind == .bitset_set) {
                if (cur.d + 1 > max_d) max_d = cur.d + 1;
                continue;
            }
            if (nd.uniform) {
                assert(sp < stack.len);
                stack[sp] = .{ .ni = nd.child_node, .d = cur.d + 1 };
                sp += 1;
            } else {
                var k: u16 = 0;
                while (k < nd.len) : (k += 1) {
                    const ci = nd.child_node + k;
                    const cnd = self.nodes[ci];
                    if (cnd.kind == .leaf) {
                        if (cur.d + 1 > max_d) max_d = cur.d + 1;
                    } else if (cnd.kind == .bitset_set) {
                        if (cur.d + 2 > max_d) max_d = cur.d + 2;
                    } else {
                        assert(sp < stack.len);
                        stack[sp] = .{ .ni = ci, .d = cur.d + 1 };
                        sp += 1;
                    }
                }
            }
        }
        return max_d;
    }

    /// Infers a sound static schema from all initial state rows (row-major `n_vars` stride).
    pub fn infer_from_inits(
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        init_rows: []const ValueId,
        n_vars: u32,
    ) value.Error!PackedSchema {
        assert(pool.empty_set != none);
        assert(n_vars == 0 or init_rows.len % n_vars == 0);
        return infer_from_inits_ext(gpa, pool, init_rows, n_vars, &.{}, null);
    }

    pub fn infer_from_inits_with_univs(
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        init_rows: []const ValueId,
        n_vars: u32,
        subset_univs: []const ValueId,
    ) value.Error!PackedSchema {
        assert(pool.empty_set != none);
        assert(n_vars == 0 or init_rows.len % n_vars == 0);
        return infer_from_inits_ext(gpa, pool, init_rows, n_vars, subset_univs, null);
    }

    pub fn infer_from_inits_ext(
        gpa: std.mem.Allocator,
        pool: *ValuePool,
        init_rows: []const ValueId,
        n_vars: u32,
        subset_univs: []const ValueId,
        var_max_depth: ?*const [max_vars]u8,
    ) value.Error!PackedSchema {
        assert(pool.empty_set != none);
        assert(n_vars == 0 or init_rows.len % n_vars == 0);
        if (n_vars == 0 or n_vars > max_vars or init_rows.len == 0) return .empty;
        const n_inits = init_rows.len / n_vars;
        var b: SchemaBuilder = .{ .gpa = gpa, .pool = pool };
        defer b.deinit();
        var schema: PackedSchema = .{ .n_vars = @intCast(n_vars) };
        var has_compound = false;
        var any_demoted = false;
        var v: u16 = 0;
        while (v < schema.n_vars) : (v += 1) {
            const md: u8 = if (var_max_depth) |m| m[v] else max_shape_depth;
            if (md < max_shape_depth) any_demoted = true;
            b.cur_max_depth = md;
            const univ = if (v < subset_univs.len) subset_univs[v] else none;
            const rem_vars = schema.n_vars - 1 - v;
            const root_idx = if (md == 0)
                try b.add_leaf(schema.total_slots)
            else
                (try b.try_infer_bitset_var(
                    init_rows,
                    n_inits,
                    n_vars,
                    v,
                    schema.total_slots,
                    max_flat_slots - rem_vars,
                    univ,
                )) orelse try b.infer_and_verify_var(
                    init_rows,
                    n_inits,
                    n_vars,
                    v,
                    schema.total_slots,
                );
            const nd = b.nodes.items[root_idx];
            if (nd.kind != .leaf) has_compound = true;
            if (nd.kind == .bitset_set) {
                @memset(schema.slot_is_raw[schema.total_slots..][0..nd.slot_count], true);
                schema.has_raw_slots = true;
            }
            schema.var_roots[v] = root_idx;
            schema.var_slot_start[v] = schema.total_slots;
            schema.var_slot_count[v] = nd.slot_count;
            @memset(schema.slot_var_idx[schema.total_slots..][0..nd.slot_count], @intCast(v));
            schema.total_slots += nd.slot_count;
        }
        if (schema.total_slots == 0 or schema.total_slots > max_flat_slots) return .empty;
        if (!has_compound and any_demoted) return .empty;
        return finish_schema(gpa, &b, &schema);
    }

    fn finish_schema(
        gpa: std.mem.Allocator,
        b: *SchemaBuilder,
        schema: *PackedSchema,
    ) error{OutOfMemory}!PackedSchema {
        assert(schema.n_vars > 0);
        assert(schema.total_slots <= max_flat_slots);
        assert(b.nodes.items.len > 0);
        schema.nodes = try b.nodes.toOwnedSlice(gpa);
        errdefer gpa.free(schema.nodes);
        schema.dom_keys = try b.dom_keys.toOwnedSlice(gpa);
        errdefer gpa.free(schema.dom_keys);
        schema.dom_fps = try b.dom_fps.toOwnedSlice(gpa);
        errdefer gpa.free(schema.dom_fps);
        schema.field_names = try b.field_names.toOwnedSlice(gpa);
        errdefer gpa.free(schema.field_names);
        schema.bitset_univs = try b.bitset_univs.toOwnedSlice(gpa);
        schema.active = true;
        return schema.*;
    }
};
