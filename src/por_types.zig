//! Shared POR types: key slots, action masks, work items and variable domains.
//!
//! Operates purely on `core_ir.CoreIr` identifiers; zero imports of `ast.zig` or `eval.zig`.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const ValueId = value.ValueId;
const invalid = intern.invalid_id;
const none = value.none;

pub const max_por_actions: usize = 256;
pub const max_por_slots: usize = 128;
pub const max_por_vars: u32 = 64;

pub const max_inline_depth: u8 = 8;
pub const max_work_items: usize = 256;
pub const max_bound_names: usize = 64;
pub const max_branch_depth: usize = 32;
pub const max_walk_steps: u32 = 4096;
pub const const_eval_budget: u64 = 256;

comptime {
    assert(max_por_vars <= max_por_slots);
    assert(max_por_slots == @bitSizeOf(u128));
    assert(max_por_actions <= std.math.maxInt(u16));
}

pub const KeySlot = struct {
    var_idx: u8,
    key: ValueId,
};

pub const SlotTable = struct {
    n_vars: u32,
    total_slots: u16,
    extra_count: u16 = 0,
    extra_keys: [max_por_slots]KeySlot = undefined,
    var_all_mask: [max_por_vars]u128 = @splat(0),

    pub fn init(n_vars: u32) SlotTable {
        assert(n_vars >= 1);
        assert(n_vars <= max_por_vars);
        var st: SlotTable = .{
            .n_vars = n_vars,
            .total_slots = @intCast(n_vars),
        };
        for (0..n_vars) |v| {
            st.var_all_mask[v] = @as(u128, 1) << @intCast(v);
        }
        assert(st.total_slots == n_vars);
        return st;
    }

    fn slot_bit(slot: u16) u128 {
        assert(slot < max_por_slots);
        const bit = @as(u128, 1) << @intCast(slot);
        assert(bit != 0);
        return bit;
    }

    fn find_slot(self: *const SlotTable, pool: *value.ValuePool, vi: u32, key: ValueId) ?u16 {
        assert(vi < self.n_vars);
        assert(key != none);
        const err_len = pool.err_msg.items.len;
        var i: u16 = 0;
        while (i < self.extra_count) : (i += 1) {
            const ks = self.extra_keys[i];
            if (ks.var_idx != vi) continue;
            const eq = pool.value_eq(ks.key, key) catch {
                pool.restore_err_len(err_len);
                continue;
            };
            if (eq) return @as(u16, @intCast(self.n_vars)) + i;
        }
        return null;
    }

    pub fn register_key(self: *SlotTable, pool: *value.ValuePool, vi: u32, key: ValueId) void {
        assert(vi < self.n_vars);
        assert(key != none);
        if (self.find_slot(pool, vi, key) != null) return;
        if (self.total_slots >= max_por_slots) return;
        const slot = self.total_slots;
        self.extra_keys[self.extra_count] = .{ .var_idx = @intCast(vi), .key = key };
        self.extra_count += 1;
        self.total_slots += 1;
        self.var_all_mask[vi] |= slot_bit(slot);
    }

    pub fn key_mask(self: *const SlotTable, pool: *value.ValuePool, vi: u32, key: ValueId) u128 {
        assert(vi < self.n_vars);
        assert(key != none);
        if (self.find_slot(pool, vi, key)) |slot| return slot_bit(slot);
        return self.var_all_mask[vi];
    }
};

pub const ActionMask = struct {
    read: u128 = 0,
    write: u128 = 0,
    unchanged: u64 = 0,
    closed: bool = true,
    has_enabled: bool = false,
    pure_stutter: bool = false,
};

pub const WorkKind = enum(u8) {
    expr,
    action,
    pop_bound,
    pop_depth,
    branch_next,
    branch_end,
};

pub const WorkItem = struct {
    kind: WorkKind,
    expr: ExprId = invalid,
    count: u16 = 0,
};

pub const BoundEntry = struct {
    sym: SymId,
    dom: ValueId = none,
};

pub const BranchFrame = struct {
    base: u64,
    merged: u64,
    unch_base: u64,
    unch_inter: u64,
    unch_first: bool,
};

pub const ValKind = enum(u8) { unknown, bool_, int_, str_ };

pub const DomainKind = enum(u8) { none, fcn_set, rec_fields, scalar };

pub const VarDomain = struct {
    kind: DomainKind = .none,
    keys: ValueId = none,
    val_kind: ValKind = .unknown,
};

pub const empty_var_domains: [max_por_vars]VarDomain = @splat(VarDomain{});
