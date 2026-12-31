//! A raw Next witness precedes constraints, symmetry and visited-state filtering.
//! Publish only after the whole run succeeds. Periodic checks have no published evidence.
const std = @import("std");
const is_wasm = @import("builtin").target.cpu.arch.isWasm();
const assert = std.debug.assert;
const eval = @import("eval.zig");
const ir = @import("general_ir.zig");
const row = @import("packed_row.zig");
const value = @import("value.zig");
const types = @import("types.zig");
const Atom = @import("pipeline_live_lower.zig").Atom;
const invalid = @import("intern.zig").invalid_id;
const Allocator = std.mem.Allocator;

pub const Evidence = struct {
    atom: u32 = invalid,
    variables: u64 = 0,
    words: std.ArrayList(u64) = .empty,
    failed: std.atomic.Value(bool) = .init(false),
    published: bool = false,

    pub fn plan(self: *Evidence, run: anytype, low: anytype) error{OutOfMemory}!?*Evidence {
        const env = run.env;
        const opts = run.opts;
        assert(env.frozen);
        assert(!self.published);
        if (is_wasm) return null;
        if (env.any_shadowed_ops != 0 or !opts.record_graph or opts.por or
            opts.continue_on_error or opts.dfid_depth != 0 or
            opts.recover_dir != null or env.view != null or env.symmetry != null or
            env.loaded_trace_len != 0 or env.inst_module.items.len != 0 or
            env.def_over.count() != 0 or env.builtin_over.count() != 0 or
            !env.compiled.parallel_safe or env.compiled.actions.len != env.actions.items.len)
            return null;
        const next = env.next_root orelse return null;
        if (next.env != env.scopes.items[env.root_scope].root) return null;
        const body = env.node(next.node);
        if (body != .ident or body.ident.module_alias != invalid) return null;
        const sym = env.scope_sym(env.root_scope, body.ident.name) orelse return null;
        if (sym.kind != .def or env.def_params(sym.id).len != 0) return null;
        for (env.compiled.actions) |act| {
            if (!act.masks_closed or !act.is_pure_total or act.fast_body_entry == ir.invalid_pc)
                return null;
        }
        for (low.live_ir.atoms, 0..) |p, i| {
            if (!p.is_enabled or p.enabled_plain or !p.generator_closed or
                p.entry == ir.invalid_pc or p.changed_len == 0) continue;
            const a = low.lw.atoms.items[i];
            if (a.env != next.env or !try same_action(env, a, body.ident.name)) continue;
            if (!@import("general_bfs_recovery.zig").pure(env)) return null;
            self.atom = @intCast(i);
            for (p.changed_vars[0..p.changed_len]) |vi|
                self.variables |= @as(u64, 1) << @intCast(vi);
            return self;
        }
        return null;
    }

    fn same_action(env: *eval.ModelEnv, a: Atom, name: u32) error{OutOfMemory}!bool {
        assert(a.what == .enabled);
        const outer = env.node(a.node);
        if (outer != .op or outer.op.kind != .enabled) return false;
        const angle = env.node(env.node_ids(outer.op.args)[0]);
        if (angle != .op or angle.op.kind != .angle_act) return false;
        const args = env.node_ids(angle.op.args);
        assert(args.len == 2);
        var vars: [64]u8 = undefined;
        const len = env.resolve_unchanged_vars(args[1], a.env, &vars) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (len == null or len.? == 0) return false;
        const action = env.node(args[0]);
        return action == .ident and action.ident.module_alias == invalid and
            action.ident.name == name;
    }

    pub fn reserve(self: *Evidence, gpa: Allocator, end: u32) !void {
        assert(!self.published);
        assert(end > 0);
        const len = (@as(usize, end) + 63) / 64;
        const old = self.words.items.len;
        if (len <= old) return;
        try self.words.resize(gpa, len);
        @memset(self.words.items[old..], 0);
    }

    pub fn publish(self: *Evidence, r: *const types.CheckResult, count: u32) bool {
        assert(!self.published);
        self.published = self.atom != invalid and r.status == .ok and count > 0 and
            !r.cancelled and !r.hit_state_limit and r.completed_expands == count and
            r.perf.eval_fallbacks == 0 and !self.failed.load(.acquire) and
            self.words.items.len == (@as(usize, count) + 63) / 64;
        return self.published;
    }

    fn mark(self: *Evidence, sid: u32) void {
        assert(sid >> 6 < self.words.items.len);
        assert(!self.published);
        const ptr = &self.words.items[sid >> 6];
        const bit = @as(u64, 1) << @truncate(sid);
        if (comptime is_wasm) return;
        if (@atomicLoad(u64, ptr, .acquire) & bit == 0)
            _ = @atomicRmw(u64, ptr, .Or, bit, .release);
    }

    fn differs(pool: *const value.ValuePool, a: u32, b: u32) ?bool {
        const Pool = value.ValuePool;
        assert(a != value.none);
        assert(b != value.none);
        if (a == b) return false;
        if ((Pool.is_small_int(a) and Pool.is_small_int(b)) or
            (Pool.is_bool(a) and Pool.is_bool(b))) return true;
        if (pool.tag(a) == .int_v and pool.tag(b) == .int_v)
            return pool.int_of(a) != pool.int_of(b);
        return null;
    }

    pub fn observe(
        self: *Evidence,
        pool: *const value.ValuePool,
        sid: u32,
        s: []const u32,
        t: []const u32,
    ) void {
        assert(s.len == t.len);
        assert(self.variables != 0);
        var mask = self.variables;
        while (mask != 0) : (mask &= mask - 1) {
            const vi = @ctz(mask);
            if (s[vi] == t[vi]) continue;
            const changed = differs(pool, s[vi], t[vi]) orelse
                return self.failed.store(true, .release);
            if (changed) self.mark(sid);
        }
    }

    pub fn observe_packed(
        self: *Evidence,
        ck: anytype,
        pool: *const value.ValuePool,
        buf: ?*const row.WorkerLeafBuf,
        sid: u32,
        s: []const u32,
        t: []const u32,
    ) void {
        assert(s.len == t.len);
        assert(ck.packed_schema.total_slots == s.len);
        const schema = &ck.packed_schema;
        var mask = self.variables;
        var changed = false;
        while (mask != 0) : (mask &= mask - 1) {
            const vi = @ctz(mask);
            const start = schema.var_slot_start[vi];
            for (start..start + schema.var_slot_count[vi]) |k| {
                if (s[k] == t[k]) continue;
                if (schema.slot_is_raw[k]) {
                    changed = true;
                    continue;
                }
                const val = row.WorkerLeafBuf.val_of_opt;
                const a = val(&ck.packed_leaves, buf, s[k]) orelse
                    return self.failed.store(true, .release);
                const b = val(&ck.packed_leaves, buf, t[k]) orelse
                    return self.failed.store(true, .release);
                const delta = differs(pool, a, b) orelse return self.failed.store(true, .release);
                changed = changed or delta;
            }
        }
        if (changed) self.mark(sid);
    }
};

const max_slots = 16;
const min_capacity = 512;
const capacity = 16384;
const Entry = struct {
    atom: u32 = invalid,
    answer: bool = false,
    slots: [max_slots]u32 = undefined,
};

comptime {
    assert(@sizeOf(Entry) * capacity <= 2 * 1024 * 1024);
    assert(std.math.isPowerOfTwo(min_capacity));
    assert(std.math.isPowerOfTwo(capacity));
    assert(min_capacity <= capacity);
}

fn projection_capacity(state_count: u32) usize {
    assert(min_capacity <= capacity);
    assert(std.math.isPowerOfTwo(capacity));
    if (state_count <= min_capacity) return min_capacity;
    if (state_count >= capacity) return capacity;
    return @min(capacity, std.math.ceilPowerOfTwoPromote(usize, state_count));
}

pub const Probe = struct {
    slot: ?*Entry = null,
    key: Entry = .{},
    hit: ?bool = null,

    pub fn store(self: *Probe, result: bool) void {
        const slot = self.slot orelse return;
        assert(self.key.atom != invalid);
        assert(self.hit == null);
        self.key.answer = result;
        slot.* = self.key;
    }
};

/// One cache per evaluator and immutable graph snapshot. Atom identity includes
/// the bound environment. Leaf IDs here are permanent IDs of the final graph.
pub const Projection = struct {
    entries: []Entry = &.{},

    pub fn deinit(self: *Projection, gpa: Allocator) void {
        assert(self.entries.len == 0 or std.math.isPowerOfTwo(self.entries.len));
        assert(self.entries.len <= capacity);
        gpa.free(self.entries);
        self.* = .{};
    }

    pub fn probe(
        self: *Projection,
        gpa: Allocator,
        pg: anytype,
        id: u32,
        mask: u64,
        src: u32,
    ) !Probe {
        assert(id != invalid);
        assert(pg.active());
        if (mask == 0 or @popCount(mask) >= pg.schema.n_vars) return .{};
        var buf: [row.max_flat_slots]u32 = undefined;
        const slots = pg.read_row(src, &buf);
        var p: Probe = .{ .key = .{ .atom = id } };
        var h: u32 = id *% 0x9e3779b9;
        var len: usize = 0;
        var m = mask;
        while (m != 0) : (m &= m - 1) {
            const vi = @ctz(m);
            if (vi >= pg.schema.n_vars) return .{};
            const start = pg.schema.var_slot_start[vi];
            const count = pg.schema.var_slot_count[vi];
            if (len + count > max_slots) return .{};
            for (slots[start..][0..count]) |v| {
                p.key.slots[len] = v;
                len += 1;
                h = (h ^ v) *% 0x85ebca6b;
            }
        }
        if (len == 0 or len >= slots.len) return .{};
        if (self.entries.len == 0) {
            const cap = projection_capacity(pg.store.count);
            self.entries = try gpa.alloc(Entry, cap);
            @memset(self.entries, .{});
        }
        const cap_u32: u32 = @intCast(self.entries.len);
        const shift: u5 = @intCast(32 - @as(u6, std.math.log2_int(u32, cap_u32)));
        const e = &self.entries[h >> shift];
        if (e.atom == id and std.mem.eql(u32, e.slots[0..len], p.key.slots[0..len])) {
            p.hit = e.answer;
        } else p.slot = e;
        return p;
    }
};

/// An implicit instance with direct, distinct host variables has the same source
/// bindings across the ENABLED cutoff. Explicit substitutions need a separate proof.
pub fn direct_scope(env: *const eval.ModelEnv, denv: u32) bool {
    assert(env.frozen);
    assert(denv < env.cells.items.len);
    const sc = env.scope_of(denv);
    if (sc == env.root_scope) return true;
    const scope = env.scopes.items[sc];
    if (scope.inst == invalid or scope.subst_env != env.scopes.items[env.root_scope].root)
        return false;
    const inst = env.store.insts.items[scope.inst];
    if (inst.params.len != 0 or inst.substs.len != 0) return false;
    var mods: [64]u32 = undefined;
    mods[0] = scope.module;
    var len: usize = 1;
    var k: usize = 0;
    while (k < len) : (k += 1) {
        const module = env.store.modules.items[mods[k]];
        for (env.str_ids(module.variables)) |name| {
            const sym = env.scope_sym(env.root_scope, name) orelse return false;
            if (sym.kind != .variable or !env.var_index.contains(name)) return false;
        }
        for (env.str_ids(module.extends)) |ext| {
            const em = env.module_by_name(ext) orelse continue;
            if (std.mem.indexOfScalar(u32, mods[0..len], em) != null) continue;
            if (len >= mods.len) return false;
            mods[len] = em;
            len += 1;
        }
    }
    return true;
}
