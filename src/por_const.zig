//! Pool-independent constant values and compact 256-action bitsets for POR.
//!
//! `ConstArena` snapshots constant values from a temporary CoreIR `ValuePool` using shared
//! `StrId`s so compiled POR guards can evaluate read-only in `Checker` and every `GeneralWorker`
//! without mutating `ValuePool` or allocating memory. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;

pub const max_const_depth: usize = 12;
pub const max_const_elems: usize = 64;

pub const ActSet = struct {
    w: [4]u64 = @splat(0),

    pub const empty: ActSet = .{};

    pub fn set(self: *ActSet, idx: u16) void {
        assert(idx < 256);
        assert(self.w.len == 4);
        self.w[idx >> 6] |= @as(u64, 1) << @intCast(idx & 63);
    }

    pub fn clear(self: *ActSet, idx: u16) void {
        assert(idx < 256);
        assert(self.w.len == 4);
        self.w[idx >> 6] &= ~(@as(u64, 1) << @intCast(idx & 63));
    }

    pub fn has(self: ActSet, idx: u16) bool {
        assert(idx < 256);
        assert(self.w.len == 4);
        return ((self.w[idx >> 6] >> @intCast(idx & 63)) & 1) != 0;
    }

    pub fn is_empty(self: ActSet) bool {
        assert(self.w.len == 4);
        const any = self.w[0] | self.w[1] | self.w[2] | self.w[3];
        assert((any != 0) or self.w[0] == 0);
        return any == 0;
    }

    pub fn count(self: ActSet) u16 {
        assert(self.w.len == 4);
        var total: u16 = 0;
        for (self.w) |word| total += @popCount(word);
        assert(total <= 256);
        return total;
    }

    pub fn union_with(self: *ActSet, other: ActSet) void {
        assert(self.w.len == 4);
        assert(other.w.len == 4);
        for (0..4) |i| self.w[i] |= other.w[i];
    }

    pub fn diff(self: ActSet, other: ActSet) ActSet {
        assert(self.w.len == 4);
        assert(other.w.len == 4);
        var out: ActSet = .{};
        for (0..4) |i| out.w[i] = self.w[i] & ~other.w[i];
        return out;
    }

    pub fn is_subset_of(self: ActSet, sup: ActSet) bool {
        assert(self.w.len == 4);
        assert(sup.w.len == 4);
        for (0..4) |i| {
            if ((self.w[i] & ~sup.w[i]) != 0) return false;
        }
        return true;
    }

    pub fn pop_first(self: *ActSet) ?u16 {
        assert(self.w.len == 4);
        for (0..4) |i| {
            const word = self.w[i];
            if (word == 0) continue;
            const bit: u6 = @intCast(@ctz(word));
            self.w[i] = word & (word - 1);
            const idx: u16 = @intCast((i << 6) | bit);
            assert(idx < 256);
            return idx;
        }
        return null;
    }
};

pub const ConstField = struct {
    name: StrId,
    val: u32,
};

pub const PorConst = union(enum) {
    bool_v: bool,
    int_v: i64,
    str_v: StrId,
    model_v: struct { name: StrId, mtype: u32 },
    interval: struct { lo: i64, hi: i64 },
    tuple: struct { start: u32, len: u16 },
    set_enum: struct { start: u32, len: u16 },
    record: struct { start: u32, len: u16 },
};

pub const ConstArena = struct {
    vals: std.ArrayList(PorConst) = .empty,
    elems: std.ArrayList(u32) = .empty,
    fields: std.ArrayList(ConstField) = .empty,

    pub const empty: ConstArena = .{};

    pub fn deinit(self: *ConstArena, gpa: Allocator) void {
        assert(self.vals.items.len <= self.vals.capacity);
        assert(self.elems.items.len <= self.elems.capacity);
        self.vals.deinit(gpa);
        self.elems.deinit(gpa);
        self.fields.deinit(gpa);
        self.* = .empty;
    }

    /// Snapshots a constant value from `pool` into this pool-independent arena.
    /// Returns `null` when the value is unsupported (lazy/infinite/too large/too deep).
    pub fn intern(
        self: *ConstArena,
        gpa: Allocator,
        pool: *ValuePool,
        root: ValueId,
    ) error{OutOfMemory}!?u32 {
        assert(root != none);
        assert(pool.consistent());
        const err_len = pool.err_msg.items.len;
        defer pool.restore_err_len(err_len);
        return try self.intern_iter(gpa, pool, root);
    }

    const InternFrame = struct {
        vid: ValueId,
        depth: u8,
        stage: u8 = 0,
        child_idx: u16 = 0,
        count: u16 = 0,
        tmp_start: u32 = 0,
    };

    fn intern_iter(
        self: *ConstArena,
        gpa: Allocator,
        pool: *ValuePool,
        root: ValueId,
    ) error{OutOfMemory}!?u32 {
        assert(root != none);
        assert(pool.consistent());
        var stack: [max_const_depth]InternFrame = undefined;
        var sp: usize = 1;
        stack[0] = .{ .vid = root, .depth = 0 };
        var res_stack: [max_const_depth * max_const_elems]u32 = undefined;
        var rsp: usize = 0;
        var steps: u32 = 0;
        while (sp > 0 and steps < 512) : (steps += 1) {
            const top = &stack[sp - 1];
            if (top.stage == 0) {
                if (!try self.open_intern_frame(gpa, pool, &stack, &sp, &res_stack, &rsp)) {
                    return null;
                }
            } else {
                const cid = try self.close_intern_frame(gpa, pool, top.*, &res_stack, &rsp);
                sp -= 1;
                if (rsp >= res_stack.len) return null;
                res_stack[rsp] = cid;
                rsp += 1;
            }
        }
        if (sp != 0 or rsp != 1) return null;
        return res_stack[0];
    }

    fn open_intern_frame(
        self: *ConstArena,
        gpa: Allocator,
        pool: *ValuePool,
        stack: *[max_const_depth]InternFrame,
        sp: *usize,
        res_stack: *[max_const_depth * max_const_elems]u32,
        rsp: *usize,
    ) error{OutOfMemory}!bool {
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        const top = &stack[sp.* - 1];
        const e = pool.get(top.vid);
        switch (e.tag) {
            .bool_v, .int_v, .str_v, .model_v, .interval => {
                if (rsp.* >= res_stack.len) return false;
                const pc: PorConst = switch (e.tag) {
                    .bool_v => .{ .bool_v = e.i != 0 },
                    .int_v => .{ .int_v = e.i },
                    .str_v => .{ .str_v = e.a },
                    .model_v => .{ .model_v = .{ .name = e.a, .mtype = e.b } },
                    .interval => .{ .interval = .{
                        .lo = e.i,
                        .hi = @bitCast(@as(u64, e.a) | (@as(u64, e.b) << 32)),
                    } },
                    else => unreachable,
                };
                const idx: u32 = @intCast(self.vals.items.len);
                try self.vals.append(gpa, pc);
                sp.* -= 1;
                res_stack[rsp.*] = idx;
                rsp.* += 1;
                return true;
            },
            .tuple, .record, .set_enum => {
                return try self.open_compound_frame(pool, stack, sp, rsp.*);
            },
            .cup, .cap, .diff, .union_set => {
                if (!e.fin) return false;
                const es = pool.elems(top.vid) catch |err|
                    return if (err == error.OutOfMemory) error.OutOfMemory else false;
                top.vid = es;
                return try self.open_compound_frame(pool, stack, sp, rsp.*);
            },
            else => return false,
        }
    }

    fn open_compound_frame(
        self: *ConstArena,
        pool: *ValuePool,
        stack: *[max_const_depth]InternFrame,
        sp: *usize,
        rsp: usize,
    ) error{OutOfMemory}!bool {
        _ = self;
        assert(sp.* > 0);
        assert(sp.* <= stack.len);
        const top = &stack[sp.* - 1];
        var vid = top.vid;
        var e = pool.get(vid);
        if (e.tag == .set_enum and e.b != 0) {
            vid = pool.elems(vid) catch |err|
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            top.vid = vid;
            e = pool.get(vid);
        }
        if (e.n > max_const_elems) return false;
        if (e.n > 0 and (top.depth + 1 >= max_const_depth or sp.* + e.n > stack.len)) {
            return false;
        }
        top.stage = 1;
        top.count = @intCast(e.n);
        top.tmp_start = @intCast(rsp);
        const base_off: u32 = if (e.tag == .record) e.n else 0;
        var k: u32 = e.n;
        while (k > 0) {
            k -= 1;
            const child = pool.kid(vid, base_off + k);
            stack[sp.*] = .{ .vid = child, .depth = top.depth + 1 };
            sp.* += 1;
        }
        return true;
    }

    fn close_intern_frame(
        self: *ConstArena,
        gpa: Allocator,
        pool: *const ValuePool,
        f: InternFrame,
        res_stack: *[max_const_depth * max_const_elems]u32,
        rsp: *usize,
    ) error{OutOfMemory}!u32 {
        assert(rsp.* == f.tmp_start + f.count);
        assert(pool.consistent());
        const e = pool.get(f.vid);
        const kids = res_stack[f.tmp_start..rsp.*];
        rsp.* = f.tmp_start;
        const idx: u32 = @intCast(self.vals.items.len);
        switch (e.tag) {
            .tuple => {
                const start: u32 = @intCast(self.elems.items.len);
                try self.elems.appendSlice(gpa, kids);
                try self.vals.append(gpa, .{ .tuple = .{ .start = start, .len = f.count } });
            },
            .set_enum => {
                const start: u32 = @intCast(self.elems.items.len);
                try self.elems.appendSlice(gpa, kids);
                try self.vals.append(gpa, .{ .set_enum = .{ .start = start, .len = f.count } });
            },
            .record => {
                const start: u32 = @intCast(self.fields.items.len);
                try self.fields.ensureUnusedCapacity(gpa, f.count);
                for (0..f.count) |i| {
                    const fname: StrId = pool.kid(f.vid, @intCast(i));
                    self.fields.appendAssumeCapacity(.{ .name = fname, .val = kids[i] });
                }
                try self.vals.append(gpa, .{ .record = .{ .start = start, .len = f.count } });
            },
            else => unreachable,
        }
        return idx;
    }

    const MatchPair = struct { v: ValueId, c: u32 };

    fn push_elem_pairs(
        self: *const ConstArena,
        pool: *const ValuePool,
        vid: ValueId,
        start: u32,
        len: u16,
        stack: *[max_const_depth * max_const_elems]MatchPair,
        sp: *usize,
    ) ?bool {
        assert(vid != none);
        assert(start + len <= self.elems.items.len);
        if (sp.* + len > stack.len) return null;
        for (0..len) |i| {
            stack[sp.*] = .{
                .v = pool.kid(vid, @intCast(i)),
                .c = self.elems.items[start + i],
            };
            sp.* += 1;
        }
        return true;
    }

    fn match_compound(
        self: *const ConstArena,
        pool: *const ValuePool,
        pair: MatchPair,
        e: value.Entry,
        stack: *[max_const_depth * max_const_elems]MatchPair,
        sp: *usize,
    ) ?bool {
        assert(pair.v != none);
        assert(pair.c < self.vals.items.len);
        const untyped_mv = e.tag == .model_v and e.b == 0;
        switch (self.vals.items[pair.c]) {
            .tuple => |tp| {
                if (e.tag != .tuple) return if (untyped_mv) false else null;
                if (e.n != tp.len) return false;
                return self.push_elem_pairs(pool, pair.v, tp.start, tp.len, stack, sp);
            },
            .record => |rc| {
                if (e.tag != .record) return if (untyped_mv) false else null;
                if (e.n != rc.len) return false;
                if (sp.* + rc.len > stack.len) return null;
                for (0..rc.len) |i| {
                    const fld = self.fields.items[rc.start + i];
                    if (pool.kid(pair.v, @intCast(i)) != fld.name) return false;
                    stack[sp.*] = .{
                        .v = pool.kid(pair.v, @intCast(rc.len + i)),
                        .c = fld.val,
                    };
                    sp.* += 1;
                }
                return true;
            },
            .set_enum => |se| {
                if (e.tag != .set_enum) return if (untyped_mv) false else null;
                if (e.b != 0) return null;
                if (e.n != se.len) return false;
                return self.push_elem_pairs(pool, pair.v, se.start, se.len, stack, sp);
            },
            else => return null,
        }
    }

    /// Read-only equality check between a runtime `ValueId` in `pool` and a snapshot `PorConst`.
    /// Returns `null` on type mismatches that can raise a TLC runtime error or on lazy values.
    pub fn matches_val(
        self: *const ConstArena,
        pool: *const ValuePool,
        val: ValueId,
        cid: u32,
    ) ?bool {
        assert(val != none);
        assert(cid < self.vals.items.len);
        var stack: [max_const_depth * max_const_elems]MatchPair = undefined;
        var sp: usize = 1;
        stack[0] = .{ .v = val, .c = cid };
        var steps: u32 = 0;
        while (sp > 0 and steps < 256) : (steps += 1) {
            sp -= 1;
            const pair = stack[sp];
            const e = pool.get(pair.v);
            const untyped_mv = e.tag == .model_v and e.b == 0;
            switch (self.vals.items[pair.c]) {
                .bool_v => |b| {
                    if (e.tag != .bool_v) return if (untyped_mv) false else null;
                    if ((e.i != 0) != b) return false;
                },
                .int_v => |iv| {
                    if (e.tag != .int_v) return if (untyped_mv) false else null;
                    if (e.i != iv) return false;
                },
                .str_v => |s| {
                    if (e.tag != .str_v) return if (untyped_mv) false else null;
                    if (e.a != s) return false;
                },
                .model_v => |m| {
                    if (e.tag != .model_v) return if (m.mtype == 0) false else null;
                    if (e.b != m.mtype) return null;
                    if (e.a != m.name) return false;
                },
                .interval => return null,
                .tuple, .record, .set_enum => {
                    const ok = self.match_compound(pool, pair, e, &stack, &sp) orelse return null;
                    if (!ok) return false;
                },
            }
        }
        return if (sp == 0) true else null;
    }

    /// Read-only `val \in const_set` membership test. Returns `null` on unknown/lazy sets.
    pub fn val_in_const_set(
        self: *const ConstArena,
        pool: *const ValuePool,
        val: ValueId,
        set_cid: u32,
    ) ?bool {
        assert(val != none);
        assert(set_cid < self.vals.items.len);
        switch (self.vals.items[set_cid]) {
            .interval => |iv| {
                const e = pool.get(val);
                if (e.tag != .int_v) return if (e.tag == .model_v and e.b == 0) false else null;
                return e.i >= iv.lo and e.i <= iv.hi;
            },
            .set_enum => |se| {
                for (0..se.len) |i| {
                    const m = self.matches_val(pool, val, self.elems.items[se.start + i]) orelse
                        return null;
                    if (m) return true;
                }
                return false;
            },
            else => return null,
        }
    }

    /// Read-only `const_elem \in set_val` membership test. Returns `null` if `set_val` is lazy.
    pub fn const_in_val_set(
        self: *const ConstArena,
        pool: *const ValuePool,
        elem_cid: u32,
        set_val: ValueId,
    ) ?bool {
        assert(set_val != none);
        assert(elem_cid < self.vals.items.len);
        const e = pool.get(set_val);
        if (e.tag == .interval) {
            const pc = self.vals.items[elem_cid];
            if (pc != .int_v) return if (pc == .model_v and pc.model_v.mtype == 0) false else null;
            const hi: i64 = @bitCast(@as(u64, e.a) | (@as(u64, e.b) << 32));
            return pc.int_v >= e.i and pc.int_v <= hi;
        }
        if (e.tag != .set_enum or e.b != 0) return null;
        for (0..e.n) |i| {
            const m = self.matches_val(pool, pool.kid(set_val, @intCast(i)), elem_cid) orelse
                return null;
            if (m) return true;
        }
        return false;
    }

    /// Read-only `fcn_val[key_cid]` lookup. Returns `null` if out-of-domain or unsupported.
    pub fn lookup_key(
        self: *const ConstArena,
        pool: *const ValuePool,
        fcn_val: ValueId,
        key_cid: u32,
    ) ?ValueId {
        assert(fcn_val != none);
        assert(key_cid < self.vals.items.len);
        const e = pool.get(fcn_val);
        switch (e.tag) {
            .tuple => {
                const pc = self.vals.items[key_cid];
                if (pc != .int_v) return null;
                if (pc.int_v < 1 or pc.int_v > e.n) return null;
                return pool.kid(fcn_val, @intCast(pc.int_v - 1));
            },
            .record => {
                const pc = self.vals.items[key_cid];
                if (pc != .str_v) return null;
                for (0..e.n) |i| {
                    if (pool.kid(fcn_val, @intCast(i)) == pc.str_v) {
                        return pool.kid(fcn_val, @intCast(e.n + i));
                    }
                }
                return null;
            },
            .fcn => {
                for (0..e.n) |i| {
                    const m = self.matches_val(pool, pool.kid(fcn_val, @intCast(i)), key_cid) orelse
                        return null;
                    if (m) return pool.kid(fcn_val, @intCast(e.n + i));
                }
                return null;
            },
            else => return null,
        }
    }
};
