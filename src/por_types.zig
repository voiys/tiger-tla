//! Shared POR types: key slots, action masks, work items and variable domains.
//!
//! Operates purely on `core_ir.CoreIr` identifiers; zero imports of `ast.zig` or `eval.zig`.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const por_const = @import("por_const.zig");
const value = @import("value.zig");
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const ValueId = value.ValueId;
const invalid = intern.invalid_id;
const none = value.none;

pub const ActSet = por_const.ActSet;
pub const ConstArena = por_const.ConstArena;
pub const PorConst = por_const.PorConst;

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

pub const max_append_consts: usize = 4;

pub const AppendConst = struct {
    var_idx: u8,
    elem_set: ValueId,
};

pub const ActionMask = struct {
    read: u128 = 0,
    write: u128 = 0,
    append_write: u128 = 0,
    mono_read: u128 = 0,
    unchanged: u64 = 0,
    closed: bool = true,
    has_enabled: bool = false,
    pure_stutter: bool = false,
    append_const_count: u8 = 0,
    append_const_overflow: u64 = 0,
    append_consts: [max_append_consts]AppendConst = undefined,
};

pub const GuardOp = enum(u8) {
    var_eq,
    var_ne,
    var_in,
    const_in_var,
    var_lt,
    var_le,
    var_gt,
    var_ge,
    key_eq,
    key_ne,
    key_in,
    key_lt,
    key_le,
    key_gt,
    key_ge,
    key2_eq,
    key2_ne,
};

pub const PorGuardAtom = struct {
    op: GuardOp,
    var_idx: u8,
    key1_cid: u32 = invalid,
    key2_cid: u32 = invalid,
    val_cid: u32 = invalid,
    cmp_val: i64 = 0,
    nes_writers: ActSet = .empty,
};

pub const GuardBranch = struct {
    atom_start: u32,
    atom_len: u16,
};

pub const ActionGuards = struct {
    branch_start: u32 = 0,
    branch_len: u16 = 0,
    has_guards: bool = false,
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
    val: ValueId = none,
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

pub const ScalarBounds = struct {
    has_lt: bool = false,
    lt_val: i64 = 0,
    has_le: bool = false,
    le_val: i64 = 0,
    has_gt: bool = false,
    gt_val: i64 = 0,
    has_ge: bool = false,
    ge_val: i64 = 0,

    pub fn note_cmp(self: *ScalarBounds, op: core_ir.CoreOp, c: i64) void {
        assert(op == .lt or op == .le or op == .gt or op == .ge);
        assert(c >= value.tlc_int_min or c < 0);
        switch (op) {
            .lt => if (!self.has_lt or c < self.lt_val) {
                self.has_lt = true;
                self.lt_val = c;
            },
            .le => if (!self.has_le or c < self.le_val) {
                self.has_le = true;
                self.le_val = c;
            },
            .gt => if (!self.has_gt or c > self.gt_val) {
                self.has_gt = true;
                self.gt_val = c;
            },
            .ge => if (!self.has_ge or c > self.ge_val) {
                self.has_ge = true;
                self.ge_val = c;
            },
            else => unreachable,
        }
    }

    pub fn allows_add(self: ScalarBounds, delta: i64, lo: i64, hi: i64) bool {
        assert(lo <= hi);
        assert(delta != 0);
        if (delta > 0) {
            const sub = @subWithOverflow(hi, delta);
            if (sub[1] != 0) return false;
            const max_pre = sub[0];
            if (self.has_lt and self.lt_val > std.math.minInt(i64) and
                self.lt_val - 1 <= max_pre) return true;
            return self.has_le and self.le_val <= max_pre;
        }
        const sub = @subWithOverflow(lo, delta);
        if (sub[1] != 0) return false;
        const min_pre = sub[0];
        if (self.has_gt and self.gt_val < std.math.maxInt(i64) and
            self.gt_val + 1 >= min_pre) return true;
        return self.has_ge and self.ge_val >= min_pre;
    }
};

pub const GuardBounds = struct {
    scalar: ScalarBounds = .{},
    key_len: u8 = 0,
    keys: [4]ExprId = @splat(invalid),
    key_gb: [4]ScalarBounds = @splat(.{}),

    fn same_key(ir: *const core_ir.CoreIr, a: ExprId, b: ExprId) bool {
        assert(a < ir.tags.len);
        assert(b < ir.tags.len);
        if (a == b) return true;
        if (ir.tags[a] != ir.tags[b]) return false;
        return switch (ir.tags[a]) {
            .local_ref, .const_val => ir.a[a] == ir.a[b],
            else => false,
        };
    }

    pub fn note_key_cmp(
        self: *GuardBounds,
        ir: *const core_ir.CoreIr,
        key: ExprId,
        op: core_ir.CoreOp,
        c: i64,
    ) void {
        assert(key < ir.tags.len);
        assert(self.key_len <= self.keys.len);
        for (0..self.key_len) |i| {
            if (same_key(ir, self.keys[i], key)) {
                self.key_gb[i].note_cmp(op, c);
                return;
            }
        }
        if (self.key_len >= self.keys.len) return;
        const idx = self.key_len;
        self.keys[idx] = key;
        self.key_gb[idx].note_cmp(op, c);
        self.key_len += 1;
    }

    pub fn for_key(self: GuardBounds, ir: *const core_ir.CoreIr, key: ExprId) ?ScalarBounds {
        assert(key < ir.tags.len);
        assert(self.key_len <= self.keys.len);
        for (0..self.key_len) |i| {
            if (same_key(ir, self.keys[i], key)) return self.key_gb[i];
        }
        return null;
    }
};
