//! Candidate `MODEL VALUE` set discovery for `--auto-symmetry` (see `auto_symmetry.zig`).

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;
const none = value.none;

pub const OomError = error{OutOfMemory};

pub const max_blocks: usize = 8;
pub const max_elems: usize = 64;

pub const max_val_work: usize = 4096;

pub const WalkStatus = enum(u8) { complete, budget_exceeded };

pub const Block = struct {
    elems: [max_elems]StrId = @splat(invalid),
    len: u8 = 0,
    set_val: ValueId = none,

    pub fn slice(self: *const Block) []const StrId {
        assert(self.len <= max_elems);
        assert(self.len >= 2);
        return self.elems[0..self.len];
    }
};

// ==================================================================== candidate discovery

const RawBlock = struct {
    const_name: StrId,
    block: Block,
};

pub const CandidateSet = struct {
    blocks: [max_blocks]Block = undefined,
    ok: [max_blocks]bool = @splat(false),
    count: u8 = 0,
    budget_exceeded: bool = false,
    first_reject: ?[]const u8 = null,
    elem_block: std.AutoHashMapUnmanaged(StrId, u8) = .empty,
    const_block: std.AutoHashMapUnmanaged(StrId, u8) = .empty,

    pub fn deinit(self: *CandidateSet, gpa: Allocator) void {
        assert(self.count <= max_blocks);
        assert(self.elem_block.count() <= max_elems);
        self.elem_block.deinit(gpa);
        self.const_block.deinit(gpa);
    }

    pub fn disqualify(self: *CandidateSet, b: u8, reason: []const u8) void {
        assert(b < self.count);
        assert(reason.len > 0);
        if (self.ok[b]) {
            self.ok[b] = false;
            if (self.first_reject == null) self.first_reject = reason;
        }
    }

    pub fn any_remaining(self: *const CandidateSet) bool {
        assert(self.count <= max_blocks);
        var i: u8 = 0;
        while (i < self.count) : (i += 1) {
            if (self.ok[i]) return true;
        }
        assert(i == self.count);
        return false;
    }

    pub fn discover(gpa: Allocator, env: *ModelEnv) OomError!CandidateSet {
        assert(env.frozen);
        assert(env.const_vals.count() < invalid);
        var pinned: std.AutoHashMapUnmanaged(StrId, void) = .empty;
        defer pinned.deinit(gpa);
        var raw: std.ArrayList(RawBlock) = .empty;
        defer raw.deinit(gpa);
        if ((try collect_raw_and_pinned(gpa, env, &raw, &pinned)) != .complete) {
            return .{ .budget_exceeded = true };
        }
        try pin_overlapping(gpa, raw.items, &pinned);
        return finalize_candidates(gpa, raw.items, &pinned);
    }
};

pub fn collect_env_override_vals(
    gpa: Allocator,
    env: *const ModelEnv,
    out: *std.AutoHashMapUnmanaged(StrId, void),
) OomError!WalkStatus {
    assert(env.frozen);
    assert(env.const_vals.count() < invalid);
    for (env.const_op_vals.items) |v| {
        if ((try collect_model_vals_in(gpa, &env.pool, v, out)) != .complete) {
            return .budget_exceeded;
        }
    }
    for (env.const_op_entries.items) |ent| {
        if (ent.val != none) {
            if ((try collect_model_vals_in(gpa, &env.pool, ent.val, out)) != .complete) {
                return .budget_exceeded;
            }
        }
    }
    var dit = env.def_over.iterator();
    while (dit.next()) |e| {
        if (e.value_ptr.val != none) {
            if ((try collect_model_vals_in(gpa, &env.pool, e.value_ptr.val, out)) != .complete) {
                return .budget_exceeded;
            }
        }
    }
    var bit = env.builtin_over.iterator();
    while (bit.next()) |e| {
        if (e.value_ptr.val != none) {
            if ((try collect_model_vals_in(gpa, &env.pool, e.value_ptr.val, out)) != .complete) {
                return .budget_exceeded;
            }
        }
    }
    return .complete;
}

fn collect_raw_and_pinned(
    gpa: Allocator,
    env: *ModelEnv,
    raw: *std.ArrayList(RawBlock),
    pinned: *std.AutoHashMapUnmanaged(StrId, void),
) OomError!WalkStatus {
    assert(env.frozen);
    assert(raw.items.len == 0);
    defer env.reset_scratch();
    var cit = env.const_vals.iterator();
    while (cit.next()) |entry| {
        const ov = entry.value_ptr.*;
        if (ov.val == none) continue;
        if (try extract_model_block(env, ov.val)) |blk| {
            try raw.append(gpa, .{ .const_name = entry.key_ptr.*, .block = blk });
        } else {
            if ((try collect_model_vals_in(gpa, &env.pool, ov.val, pinned)) != .complete) {
                return .budget_exceeded;
            }
        }
    }
    if ((try collect_env_override_vals(gpa, env, pinned)) != .complete) {
        return .budget_exceeded;
    }
    for (env.cfg.constants.items) |c| {
        if (c.kind == .model_val) {
            try pinned.put(gpa, c.name, {});
            if (c.str_val != invalid) try pinned.put(gpa, c.str_val, {});
        }
    }
    return .complete;
}

pub fn extract_model_block(env: *ModelEnv, val: ValueId) OomError!?Block {
    assert(val != none);
    assert(env.frozen);
    return extract_model_block_pool(&env.pool, val);
}

pub fn extract_model_block_pool(pool: *value.ValuePool, val: ValueId) OomError!?Block {
    assert(val != none);
    assert(pool.consistent());
    if (!pool.is_set(val) or !pool.get(val).fin) return null;
    const c = pool.elems(val) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    const cnt = pool.elem_count(c);
    if (cnt < 2 or cnt > max_elems) return null;
    var blk: Block = .{ .len = @intCast(cnt), .set_val = val };
    const first_v = pool.elem_at(c, 0);
    var k: u32 = 0;
    while (k < cnt) : (k += 1) {
        const el = pool.elem_at(c, k);
        if (pool.tag(el) != .model_v) return null;
        if (k > 0) {
            _ = pool.value_cmp(first_v, el) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return null,
            };
        }
        blk.elems[k] = pool.str_of(el);
    }
    std.mem.sort(StrId, blk.elems[0..cnt], {}, std.sort.asc(StrId));
    return blk;
}

/// Iteratively collects every `.model_v` StrId reachable inside `root` into `out`.
pub fn collect_model_vals_in(
    gpa: Allocator,
    pool: *const value.ValuePool,
    root: ValueId,
    out: *std.AutoHashMapUnmanaged(StrId, void),
) OomError!WalkStatus {
    assert(root != none);
    assert(pool.consistent());
    var stack: std.ArrayList(ValueId) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, root);
    var steps: usize = 0;
    while (stack.pop()) |v| {
        if (steps >= max_val_work) return .budget_exceeded;
        steps += 1;
        const e = pool.get(v);
        if (e.tag == .model_v) {
            try out.put(gpa, e.a, {});
            continue;
        }
        if ((try push_value_children(gpa, pool, v, e, &stack)) != .complete) {
            return .budget_exceeded;
        }
    }
    return .complete;
}

fn push_value_children(
    gpa: Allocator,
    pool: *const value.ValuePool,
    v: ValueId,
    e: value.Entry,
    stack: *std.ArrayList(ValueId),
) OomError!WalkStatus {
    assert(v != none);
    assert(pool.consistent());
    if (value.ValuePool.has_kids(e.tag)) {
        const start: u32 = switch (e.tag) {
            .record, .rec_set => e.n,
            else => 0,
        };
        const end: u32 = switch (e.tag) {
            .record, .rec_set, .fcn, .lazy_fcn => e.n * 2,
            else => e.n,
        };
        const has_dom = e.tag == .lazy_fcn and e.i >= 0 and e.i != none;
        const needed: usize = @as(usize, end - start) + @intFromBool(has_dom);
        if (stack.items.len + needed > max_val_work) return .budget_exceeded;
        var k: u32 = start;
        while (k < end) : (k += 1) try stack.append(gpa, pool.kid(v, k));
        if (has_dom) try stack.append(gpa, @intCast(e.i));
        return .complete;
    }
    switch (e.tag) {
        .subset, .seq_set, .k_subset, .filter_set => {
            if (stack.items.len + 1 > max_val_work) return .budget_exceeded;
            try stack.append(gpa, e.a);
        },
        .fcn_set, .cup, .cap, .diff => {
            if (stack.items.len + 2 > max_val_work) return .budget_exceeded;
            try stack.append(gpa, e.a);
            try stack.append(gpa, e.b);
        },
        else => {},
    }
    return .complete;
}

pub fn blocks_equal(a: *const Block, b: *const Block) bool {
    assert(a.len >= 2);
    assert(b.len >= 2);
    assert(a.len <= max_elems);
    assert(b.len <= max_elems);
    if (a.len != b.len) return false;
    return std.mem.eql(StrId, a.slice(), b.slice());
}

fn blocks_overlap(a: *const Block, b: *const Block) bool {
    assert(a.len >= 2);
    assert(b.len >= 2);
    assert(a.len <= max_elems);
    assert(b.len <= max_elems);
    for (a.slice()) |sa| {
        for (b.slice()) |sb| {
            if (sa == sb) return true;
        }
    }
    return false;
}

fn pin_overlapping(
    gpa: Allocator,
    raw: []const RawBlock,
    pinned: *std.AutoHashMapUnmanaged(StrId, void),
) OomError!void {
    assert(raw.len < invalid);
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        var j: usize = i + 1;
        while (j < raw.len) : (j += 1) {
            if (blocks_equal(&raw[i].block, &raw[j].block)) continue;
            if (!blocks_overlap(&raw[i].block, &raw[j].block)) continue;
            for (raw[i].block.slice()) |s| try pinned.put(gpa, s, {});
            for (raw[j].block.slice()) |s| try pinned.put(gpa, s, {});
        }
    }
    assert(i == raw.len);
}

fn raw_block_less(_: void, a: RawBlock, b: RawBlock) bool {
    assert(a.block.len >= 2);
    assert(b.block.len >= 2);
    if (a.block.elems[0] != b.block.elems[0]) return a.block.elems[0] < b.block.elems[0];
    return a.const_name < b.const_name;
}

fn finalize_candidates(
    gpa: Allocator,
    raw_in: []RawBlock,
    pinned: *const std.AutoHashMapUnmanaged(StrId, void),
) OomError!CandidateSet {
    assert(raw_in.len < invalid);
    std.mem.sort(RawBlock, raw_in, {}, raw_block_less);
    var out: CandidateSet = .{};
    errdefer out.deinit(gpa);
    var total: usize = 0;
    for (raw_in) |rb| {
        var is_pinned = false;
        for (rb.block.slice()) |s| {
            if (pinned.contains(s)) {
                is_pinned = true;
                break;
            }
        }
        if (is_pinned) continue;
        var dup: ?u8 = null;
        var k: u8 = 0;
        while (k < out.count) : (k += 1) {
            if (blocks_equal(&out.blocks[k], &rb.block)) {
                dup = k;
                break;
            }
        }
        if (dup) |bi| {
            try out.const_block.put(gpa, rb.const_name, bi);
            continue;
        }
        if (out.count >= max_blocks or total + rb.block.len > max_elems) continue;
        const bi = out.count;
        out.blocks[bi] = rb.block;
        out.ok[bi] = true;
        out.count += 1;
        total += rb.block.len;
        for (rb.block.slice()) |s| try out.elem_block.put(gpa, s, bi);
        try out.const_block.put(gpa, rb.const_name, bi);
    }
    assert(out.count <= max_blocks);
    return out;
}
