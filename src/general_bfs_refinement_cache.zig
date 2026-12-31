//! Exact endpoint keys for state-level zero-argument definitions. Priming swaps the
//! active row, so both calls use the same definition and key space. Reuse the VM's
//! existing worker-local result promotion, generation and scratch rollback protocol.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const vm = @import("general_ir_vm.zig");
const common = @import("general_ir_common.zig");
const ir = @import("general_ir.zig");
const ValueId = value.ValueId;
const row = @import("packed_row.zig");
const VmExec = vm.VmExec;
const RunCtx = VmExec.RunCtx;

const packed_tag = 0x8000;
const row_tag = 0x4000;

comptime {
    assert(common.max_rec_defs < row_tag);
    assert(common.rec_memo_size * @sizeOf(vm.RecMemoSlot) <= 2 * 1024 * 1024);
}

pub const Key = struct {
    words: [4]u32 = @splat(0),

    /// Lossless storage in the existing 16-byte field. No hash is used for equality.
    pub fn raw(self: Key) value.Fp128 {
        return .{
            .lo = self.words[0] | (@as(u64, self.words[1]) << 32),
            .hi = self.words[2] | (@as(u64, self.words[3]) << 32),
        };
    }

    pub fn index(self: Key, id: u16, len: usize) usize {
        assert(len > 1);
        assert(std.math.isPowerOfTwo(len));
        const w = self.words;
        const h = w[0] *% 0x85ebca6b +% w[1] *% 0xc2b2ae35 +%
            w[2] *% 0x9e3779b9 +% w[3] *% 0x165667b1 +% @as(u32, id) *% 0x27d4eb2d;
        return (h ^ (h >> 16)) & (len - 1);
    }
};

pub inline fn eligible(rc: *const RunCtx, def: ir.CompiledDef) bool {
    if (rc.model.implied_actions.len == 0) return false;
    if (def.arity != 0 or def.read_cur_mask == 0 or !def.is_pure) return false;
    if (rc.packed_ctx) |pc| {
        if (pc.nxt_slots == null) return false;
        // Single-variable definitions with <= 4 slots already hit VmExec's L1 rec0_mru.
        if (@popCount(def.read_cur_mask) == 1) {
            const vi: usize = @intCast(@ctz(def.read_cur_mask));
            if (vi < pc.schema.n_vars and pc.schema.var_slot_count[vi] <= 4) return false;
        }
        return true;
    }
    return rc.nxt != null;
}

/// Workers emit temporary leaves even when the value is already interned. Recover
/// that stable ID only after the shard index has checked structural equality.
fn stable_leaf(rc: *const RunCtx, pc: *const ir.PackedExecCtx, lid: u32) error{OutOfMemory}!?u32 {
    assert(!pc.leaves.is_shared_leaf(lid));
    const sh = pc.leaves.sharded orelse return null;
    const buf = pc.wbuf orelse return null;
    if (lid == row.leaf_none or !row.is_ephem_leaf(lid)) return null;
    const i = lid & row.leaf_idx_mask;
    const promoted = buf.ephem_promoted.items[i];
    if (promoted != row.leaf_none) return promoted;
    const v = buf.ephem_live_vals.items[i];
    const fp = buf.ephem_fps.items[i];
    assert(v != value.none);
    const saved = rc.pool.err_msg.items.len;
    return sh.lookup_existing(pc.leaves, rc.pool, v, fp) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            rc.pool.restore_err_len(saved);
            return null;
        },
    };
}

/// A fixed schema assigns each position one interpretation. In the compact key
/// reserve the top bit of a leaf for the shard tag. Never truncate an input.
pub fn narrow(v: u32, raw: bool) ?u16 {
    if (raw) return std.math.cast(u16, v);
    if (v < 0x8000) return @intCast(v);
    if (!row.is_shard_leaf(v) or row.leaf_shard_slot(v) >= 512) return null;
    const slot: u16 = @intCast(row.leaf_shard_slot(v));
    return 0x8000 | (@as(u16, row.leaf_shard_id(v)) << 9) | slot;
}

fn wide_key(
    rc: *const RunCtx,
    pc: *const ir.PackedExecCtx,
    slots: []const u32,
    mask: u64,
) error{OutOfMemory}!?Key {
    assert(mask != 0);
    assert(slots.len == pc.schema.total_slots);
    var words: [8]u16 = @splat(0);
    var n: usize = 0;
    var m = mask;
    while (m != 0) : (m &= m - 1) {
        const vi = @ctz(m);
        if (vi >= pc.schema.n_vars) return null;
        const start = pc.schema.var_slot_start[vi];
        const count = pc.schema.var_slot_count[vi];
        if (n + count > words.len) return null;
        for (start..start + count) |i| {
            const raw = pc.schema.slot_is_raw[i];
            const v = slots[i];
            const id = if (raw or pc.leaves.is_shared_leaf(v))
                v
            else
                try stable_leaf(rc, pc, v) orelse return null;
            words[n] = narrow(id, raw) orelse return null;
            n += 1;
        }
    }
    assert(n > 4);
    return .{ .words = @bitCast(words) };
}

fn key_for(rc: *const RunCtx, mask: u64, primed: bool) error{OutOfMemory}!?Key {
    assert(mask != 0);
    var key: Key = .{};
    var n: usize = 0;
    var m = mask;
    if (rc.packed_ctx) |pc| {
        const slots = if (primed) pc.nxt_slots.? else pc.cur_slots;
        while (m != 0) : (m &= m - 1) {
            const vi = @ctz(m);
            if (vi >= pc.schema.n_vars) return null;
            const start = pc.schema.var_slot_start[vi];
            const count = pc.schema.var_slot_count[vi];
            if (n + count > key.words.len) return wide_key(rc, pc, slots, mask);
            for (start..start + count) |i| {
                const v = slots[i];
                key.words[n] = if (pc.schema.slot_is_raw[i] or pc.leaves.is_shared_leaf(v))
                    v
                else
                    try stable_leaf(rc, pc, v) orelse return null;
                n += 1;
            }
        }
    } else {
        const vals = if (primed) rc.nxt.? else rc.cur;
        while (m != 0) : (m &= m - 1) {
            const vi = @ctz(m);
            if (vi >= vals.len or n == key.words.len) return null;
            const v = vals[vi];
            if (v == value.none or value.ValuePool.is_scratch(v) or
                rc.pool.has_lazy(v)) return null;
            key.words[n] = v;
            n += 1;
        }
    }
    assert(n <= key.words.len);
    return key;
}

pub fn probe(
    self: *VmExec,
    rc: *const RunCtx,
    id: u16,
    primed: bool,
    frame: ?*vm.CallFrame,
) error{OutOfMemory}!?ValueId {
    const def = rc.model.rec_defs[id];
    assert(eligible(rc, def));
    assert(!primed or frame == null);
    const key = try key_for(rc, def.read_cur_mask, primed) orelse return null;
    const tag: u16 = if (rc.packed_ctx != null) packed_tag else row_tag;
    const tagged = tag | id;
    const perm = rc.pool.shared_perm orelse &rc.pool.arenas[0];
    if (self.rec_memo.len == 0 or self.rec_memo_model != rc.model or self.rec_memo_perm != perm) {
        if (frame == null) return null;
        try self.ensure_rec_memo(rc);
    }
    const idx = key.index(id, self.rec_memo.len);
    const raw = key.raw();
    for ([_]usize{ idx, idx ^ 1 }) |i| {
        const slot = &self.rec_memo[i];
        if (slot.gen == self.rec_memo_gen and slot.def_id == tagged and slot.key_fp.eql(raw)) {
            return self.fetch_rec_memo_slot(rc.pool, slot);
        }
    }
    if (frame) |fr| {
        fr.memo_active = true;
        fr.memo_tag = tag;
        fr.memo_key = raw;
        const unused = self.rec_memo[idx ^ 1].gen != self.rec_memo_gen;
        fr.memo_slot = @intCast(if (unused) idx ^ 1 else idx);
    }
    return null;
}

pub fn jit(
    self: *VmExec,
    rc: *const RunCtx,
    id: u16,
    primed: bool,
    sp: *usize,
) error{OutOfMemory}!?ValueId {
    assert(sp.* <= ir.max_vm_stack);
    assert(id < rc.model.rec_defs.len);
    if (sp.* == ir.max_vm_stack) return null;
    const hit = try probe(self, rc, id, primed, null) orelse return null;
    self.stack[sp.*] = hit;
    sp.* += 1;
    return hit;
}

/// Ordered (source, target) keys. A wide projection or temporary leaf declines reuse.
pub const Pair = struct {
    words: [4]u64 = @splat(0),

    pub fn init(items: []const ir.ImpProjItem, pc: *const ir.PackedExecCtx) ?Pair {
        const t = pc.nxt_slots.?;
        assert(t.len == pc.cur_slots.len);
        var pair: Pair = .{};
        if (items.len > 8) return null;
        for (items, 0..) |it, i| {
            const a = pc.cur_slots[it.slot];
            const b = t[it.slot];
            if (!it.is_raw and (!pc.leaves.is_shared_leaf(a) or !pc.leaves.is_shared_leaf(b)))
                return null;
            const mask = if (it.is_raw) it.word_mask else std.math.maxInt(u32);
            if (items.len <= pair.words.len) {
                pair.words[i] = (a & mask) | (@as(u64, b & mask) << 32);
            } else {
                const x = narrow(a & mask, it.is_raw) orelse return null;
                const y = narrow(b & mask, it.is_raw) orelse return null;
                const xy = x | (@as(u64, y) << 16);
                pair.words[i / 2] |= xy << @intCast(32 * (i % 2));
            }
        }
        return pair;
    }

    pub fn eql(a: Pair, b: Pair) bool {
        return std.mem.eql(u64, &a.words, &b.words);
    }
};

const eval = @import("eval.zig");
const invalid = @import("intern.zig").invalid_id;
const Frame = @import("eval_types.zig").Frame;
const AstEntry = struct {
    def: u32 = invalid,
    env: u32 = invalid,
    words: [8]ValueId = undefined,
    result: ValueId = value.none,
    epoch: u64 = 0,
};

/// An AST miss keeps the original lazy call order. Without a narrower certified
/// read set use the entire active endpoint. No key ever outlives its owning VM.
pub const AstCache = struct {
    entries: []AstEntry = &.{},
    pure: ?bool = null,

    pub fn deinit(self: *AstCache, gpa: std.mem.Allocator) void {
        assert(self.entries.len == 0 or self.entries.len == 1024);
        gpa.free(self.entries);
        self.* = .{};
    }

    pub fn eval_pair(
        self: *AstCache,
        env: *eval.ModelEnv,
        pred: eval.Pred,
        cur: []const ValueId,
        nxt: []const ValueId,
    ) value.Error!bool {
        assert(cur.len == nxt.len);
        if (cur.len > 8 or env.step_budget != null or env.frames.items.len != 0 or
            env.implied_actions.items.len == 0 or env.def_over.count() != 0 or
            env.builtin_over.count() != 0 or env.any_shadowed_ops != 0)
            return env.eval_pred(pred, cur, nxt);
        if (self.pure == null) self.pure = @import("general_bfs_recovery.zig").pure(env);
        if (!self.pure.?) return env.eval_pred(pred, cur, nxt);
        if (self.entries.len == 0) {
            self.entries = try env.gpa.alloc(AstEntry, 1024);
            @memset(self.entries, .{});
        }
        assert(env.endpoint_cache == null);
        env.endpoint_cache = self;
        defer env.endpoint_cache = null;
        return env.eval_pred(pred, cur, nxt);
    }

    fn key(env: *eval.ModelEnv, d: u32, denv: u32) ?AstEntry {
        const n = env.var_count();
        assert(n <= 8);
        if (env.drivers.items.len != 0 or denv >= env.cells_frozen or
            env.def_level.items[d] != 1 or env.def_impure.items[d] or
            env.cur == invalid or env.prime_depth > 1) return null;
        const vals = env.state_mem.items[env.cur..][0..n];
        var k: AstEntry = .{ .def = d, .env = denv, .words = @splat(0) };
        for (vals, 0..) |v, i| {
            if (v == value.none or value.ValuePool.is_scratch(v) or env.pool.has_lazy(v))
                return null;
            k.words[i] = v;
        }
        return k;
    }

    fn slot(self: *AstCache, k: *const AstEntry) *AstEntry {
        assert(k.def != invalid);
        assert(k.env != invalid);
        const h = std.hash.Wyhash.hash(k.def ^ k.env, std.mem.asBytes(&k.words));
        return &self.entries[@intCast(h & 1023)];
    }

    pub fn begin(self: *AstCache, env: *eval.ModelEnv, f: Frame, d: u32, denv: u32) !bool {
        if (f.lazy or f.set_lazy) return false;
        const k = key(env, d, denv) orelse return false;
        const e = self.slot(&k);
        if (e.def == d and e.env == denv and std.mem.eql(u32, &e.words, &k.words) and
            (e.epoch == env.pool.scratch_epoch or !value.ValuePool.is_scratch(e.result)))
        {
            if (env.prime_depth > 0) env.reads_nxt += 1 else env.reads_cur += 1;
            try env.finish(e.result);
        } else try env.push_body(f, env.def_of(d).body, denv, 104, d, denv);
        return true;
    }

    pub fn finish(self: *AstCache, env: *eval.ModelEnv, f: Frame, v: ValueId) void {
        assert(f.step == 104);
        assert(v != value.none);
        if (f.c != @as(u32, @truncate(env.nonpure_calls)) or env.pool.has_lazy(v)) return;
        if (if (env.prime_depth == 0) f.x != env.reads_nxt else f.y != env.reads_cur) return;
        var k = key(env, f.a, f.b) orelse return;
        k.epoch = env.pool.scratch_epoch;
        k.result = v;
        self.slot(&k).* = k;
    }
};
