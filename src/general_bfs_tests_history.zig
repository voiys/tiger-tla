//! History proof and lazy packed orbit regression tests.
const std = @import("std");
const testing = std.testing;
const assert = std.debug.assert;
const th = @import("general_bfs_test_helpers.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const Summary = @import("general_bfs_history_summary.zig").Summary;
const lazy = @import("general_bfs_psym_lazy.zig");
const sym = @import("general_bfs_sym_util.zig");
const row = @import("packed_row.zig");
const DirectSym = @import("general_bfs_dsym.zig").DirectSym;
const Id = value.ValueId;

const source =
    \\---- MODULE Renamed ----
    \\EXTENDS Naturals, Sequences
    \\VARIABLES seq, gate, target, result, tick
    \\Event(t,x,v) == [kind |-> t, key |-> x, datum |-> v]
    \\Init == seq = <<>> /\ gate = "put" /\ target = 7 /\ result = 0 /\ tick = 0
    \\Next == /\ tick < 3 /\ tick' = tick + 1 /\ UNCHANGED target
    \\        /\ gate' = IF tick = 2 THEN "get" ELSE "put"
    \\        /\ result' = 2
    \\        /\ seq' = Append(seq,Event("get",target,IF tick = 0 THEN 1 ELSE 2))
    \\Put(i,k) == seq[i].kind = "put" /\ seq[i].key = k
    \\Found(k) == LET items == {seq[i] : i \in DOMAIN seq}
    \\            IN {e \in items : e.kind = "put" /\ e.key = k}
    \\Recent(k) == LET u == CHOOSE i \in DOMAIN seq :
    \\                   Put(i,k) /\ ~\E j \in DOMAIN seq : Put(j,k) /\ j > i
    \\             IN seq[u].datum
    \\Written == gate = "get" => LET k == target IN Found(k) # {} => Recent(k) = result
    \\Direct == (gate = "get" /\ \E i \in DOMAIN seq : Put(i,target)) => result = Recent(target)
    \\Stable == LET obj == target
    \\              Get(i,k) == seq[i].kind = "get" /\ seq[i].key = k
    \\              Live(i,k) == Get(i,k) /\ ~\E j \in i+1..Len(seq)-1 : Put(j,k)
    \\              pick == CHOOSE j \in 1..Len(seq)-1 : Live(j,obj)
    \\          IN (gate = "get" /\ \E i \in 1..Len(seq)-1 : Live(i,obj)) =>
    \\                result = seq[pick].datum
    \\Bound == tick < 7
    \\Earlier == tick # 3 \/ <<1>>[tick] = 1
    \\====
;
const config = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nINVARIANT ";
const all = config ++ "Written Direct Stable\n";

fn compare(
    spec: []const u8,
    cfg: []const u8,
    expected: types.CheckStatus,
    depth: u32,
) !void {
    assert(spec.len > 0);
    assert(cfg.len > 0);
    var m: th.Model = undefined;
    try th.open_model(&m, spec, cfg);
    defer m.deinit();
    try testing.expectEqual(3, m.env.compiled.histories.len);
    var ref = try th.run_checker(&m, .{ .workers = 1, .exact_keys = true }, 2);
    defer ref.deinit(testing.allocator);
    try testing.expectEqual(expected, ref.status);
    try testing.expectEqual(depth, ref.depth);
    for ([_]u32{ 1, 4 }) |workers| {
        var ck = try th.init_checker(&m, .{ .workers = workers });
        defer ck.deinit();
        ck.parallel_min_frontier = 2;
        var got = try ck.result(try ck.run());
        defer got.deinit(testing.allocator);
        try th.expect_results_exact(&ref, &got);
        if (workers == 1) {
            try testing.expect(ck.history.holds >= 6);
            if (expected == .invariant) try testing.expect(ck.history.misses > 0);
        }
    }
}

test "history proof retains the earliest read, rejected witness and earlier error" {
    try compare(source, all, .invariant, 4);
    try compare(source, config ++ "Earlier Written Direct Stable\n", .runtime_error, 4);
    const deep = try std.mem.replaceOwned(u8, testing.allocator, source, "tick < 3", "tick < 7");
    defer testing.allocator.free(deep);
    const spec = try std.mem.replaceOwned(u8, testing.allocator, deep, "tick = 2", "tick = 6");
    defer testing.allocator.free(spec);
    try compare(spec, all ++ "CONSTRAINT Bound\n", .invariant, 7);
}

test "history proof excludes continuation and mismatched lexical scopes" {
    var m: th.Model = undefined;
    try th.open_model(&m, source, all ++ "CONSTRAINT Stable\n");
    defer m.deinit();
    try testing.expectEqual(3, m.env.compiled.histories.len);
    try testing.expectEqual(@as(u16, 65535), m.env.compiled.constraints[0].history_idx);
    var ck = try th.init_checker(&m, .{ .continue_on_error = true });
    defer ck.deinit();
    var res = try ck.result(try ck.run());
    defer res.deinit(testing.allocator);
    try testing.expectEqual(0, ck.history.holds);
    try testing.expectEqual(0, ck.history.builds);
    const changed = try std.mem.replaceOwned(u8, testing.allocator, source, "j > i", "j > j");
    defer testing.allocator.free(changed);
    var other: th.Model = undefined;
    try th.open_model(&other, changed, all);
    defer other.deinit();
    try testing.expectEqual(1, other.env.compiled.histories.len);
    try testing.expect(other.env.compiled.histories[0].prefix);
}

test "history proof refuses edits, malformed records and overflowing key dictionaries" {
    var m: th.Model = undefined;
    try th.open_model(&m, source, all);
    defer m.deinit();
    const pool = &m.env.pool;
    const plans = m.env.compiled.histories;
    try testing.expectEqual(3, plans.len);
    const scan = plans[2].scan;
    const fields = [_]u32{ scan.tag, scan.key, scan.payload };
    const get = try pool.mk_str(@intCast(scan.read.?.data));
    const put = try pool.mk_str(@intCast(scan.write.data));
    const x = try pool.mk_int(7);
    const a = try pool.mk_int(1);
    const b = try pool.mk_int(2);
    const first = try pool.promote(try pool.mk_record(&fields, &.{ get, x, a }));
    const last = try pool.promote(try pool.mk_record(&fields, &.{ get, x, b }));
    const reset = try pool.promote(try pool.mk_record(&fields, &.{ put, x, b }));
    const bad = try pool.mk_record(fields[0..2], &.{ get, x });
    const h = try pool.promote(try pool.mk_tuple(&.{ first, last }));
    const child = try pool.mk_tuple_append(h, last);
    var s: Summary = .{};
    try testing.expect(!try s.prove(pool, &plans[2], h, child, x, b));
    try testing.expect(try s.prove(pool, &plans[2], h, child, x, a));
    try testing.expect(try s.prove(pool, &plans[0], h, child, x, b));
    try testing.expectEqual(1, s.builds);
    const write = try pool.mk_tuple_append(h, reset);
    try testing.expect(!try s.prove(pool, &plans[0], h, write, x, a));
    try testing.expect(try s.prove(pool, &plans[0], h, write, x, b));
    try testing.expect(!try s.prove(pool, &plans[2], h, write, x, b));
    const after = try pool.promote(write);
    try testing.expect(try s.prove(pool, &plans[2], after, try pool.mk_tuple_append(
        after,
        last,
    ), x, b));
    for ([_]Id{
        try pool.mk_tuple_tail(h),
        try pool.mk_tuple(&.{ first, first }),
        try pool.mk_tuple_append(child, last),
        try pool.mk_tuple(&.{ last, first, last }),
        try pool.mk_tuple_append(h, bad),
        try pool.mk_tuple_append(h, a),
    }) |other| try testing.expect(!try s.prove(pool, &plans[0], h, other, x, b));
    var rows: [17]Id = undefined;
    for (&rows, 0..) |*r, i| {
        r.* = try pool.mk_record(&fields, &.{ get, try pool.mk_int(@intCast(i)), b });
    }
    const many = try pool.promote(try pool.mk_tuple(&rows));
    const more = try pool.mk_tuple_append(many, last);
    try testing.expect(!try s.prove(pool, &plans[2], many, more, x, b));
}

const orbit_source =
    \\---- MODULE OrbitEvents ----
    \\EXTENDS Naturals, Sequences, TLC
    \\CONSTANTS Keys, Data
    \\VARIABLE log
    \\Perm == Permutations(Keys) \cup Permutations(Data)
    \\Init == log = <<>>
    \\Next == \E k \in Keys, v \in Data : log' = Append(log,[key |-> k, datum |-> v])
    \\Bound == Len(log) <= 4
    \\====
;
const orbit_config = "CONSTANTS Keys = {a,b,c} Data = {x,y,z}\n" ++
    "INIT Init\nNEXT Next\nSYMMETRY Perm\nCONSTRAINT Bound\n";
const Checker = @import("general_bfs.zig").Checker;

fn check_lanes(d: *DirectSym, src: *const lazy.Source, lid: u32) !void {
    assert(d.lazy.source == src);
    assert(d.small_m >= 2);
    const vid = src.leaves.val_of(lid);
    const pm = try lazy.premix(d, 0, lid);
    const direct = (try d.orb_eval_value(src.gpa, src.pool, vid)).?;
    for (0..d.small_m) |p| {
        const ref = DirectSym.flat_premix(d.orb_res_fp(direct, p));
        try testing.expectEqual(ref.lo, pm.lo[p]);
        try testing.expectEqual(ref.hi, pm.hi[p]);
    }
    for (d.small_m..sym.pad_group_m(d.small_m)) |p| {
        try testing.expectEqual(0, pm.lo[p]);
        try testing.expectEqual(0, pm.hi[p]);
    }
}

fn check_collision(ck: *Checker, src: *const lazy.Source, old: u32, new: u32) !void {
    assert(old != new);
    assert(DirectSym.term_cache_idx(0, old) == DirectSym.term_cache_idx(0, new));
    const d = &ck.direct_sym;
    const plan = &ck.packed_sym;
    const schema = &ck.packed_schema;
    d.begin_level();
    const delta = try d.packed_orbit_delta_fp(src, schema, plan, null, 0, &.{old}, &.{new});
    try testing.expectEqual(1, delta.changed_mask);
    try testing.expectEqual(row.SlotMask{ 1, 0, 0, 0 }, delta.dirty_mask);
    const full = try d.packed_orbit_full_fp(src, schema, plan, &.{new});
    try testing.expect(full.eql(delta.fp));
    var scratch: DirectSym.FlatAcc = undefined;
    d.lazy.source = src;
    defer d.lazy.source = null;
    try d.flat_delta_leaf_uncached(plan, null, 0, old, new, &d.orbit_parent_flat, &scratch);
    try testing.expect(DirectSym.min_orbit_acc_flat(&scratch, d.small_m).eql(full));
}

test "history proof lazy lanes match full orbits through eviction and colliding terms" {
    var m: th.Model = undefined;
    try th.open_model(&m, orbit_source, orbit_config);
    defer m.deinit();
    var ck = try th.init_checker(&m, .{ .workers = 1 });
    defer ck.deinit();
    const d = &ck.direct_sym;
    try d.lazy.allocate(ck.gpa, 1);
    const result = try ck.run();
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expect(ck.packed_sym.flat_active);
    try testing.expectEqual(36, d.small_m);
    try testing.expectEqual(1, d.lazy.keys.len);
    try testing.expect(d.lazy.hits > 0);
    const src: lazy.Source = .{ .pool = &m.env.pool, .gpa = ck.gpa, .leaves = &ck.packed_leaves };
    const pool = src.pool;
    var seen: [DirectSym.term_cache_size]u32 = @splat(row.leaf_none);
    var collided = false;
    var siblings: usize = 0;
    for (src.leaves.val_ids.items, 0..) |vid, i| {
        const lid: u32 = @intCast(i);
        const desc = DirectSym.packed_leaf_orb(&ck.packed_sym, null, lid);
        if (desc.src != .lazy) continue;
        const idx = DirectSym.term_cache_idx(0, lid);
        if (!collided and seen[idx] != row.leaf_none) {
            try check_collision(&ck, &src, seen[idx], lid);
            collided = true;
        }
        seen[idx] = lid;
        d.lazy.source = &src;
        defer d.lazy.source = null;
        const e = pool.get(vid);
        if (e.tag == .tuple and e.n > 0) {
            const parent = try pool.mk_tuple(pool.kids_slice(vid)[0 .. e.n - 1]);
            const old = (try src.leaves.lookup_frozen(pool, parent)).?;
            d.lazy.in_delta = true;
            if (d.orbit_parent_slots_len == 0 or d.orbit_parent_slots[0] != old) {
                d.lazy.prefixes.clearRetainingCapacity();
            } else siblings += 1;
            d.orbit_parent_slots_len = 1;
            d.orbit_parent_slots[0] = old;
        }
        try check_lanes(d, &src, lid);
        d.lazy.in_delta = false;
    }
    // Under T1637's bijective low-9-bit index, < 512 single-namespace leaves have 0 collisions.
    // Intern extra lazy tuples past 512 so the same-index fallback branch is still exercised.
    if (!collided) {
        const atom = try pool.mk_model(m.strings.lookup("a").?);
        var extra: i64 = 0;
        while (!collided and extra < 600) : (extra += 1) {
            const tv = try pool.mk_tuple(&.{ atom, try pool.mk_int(extra) });
            const lid = try ck.packed_leaves.intern_master(ck.gpa, pool, tv);
            try testing.expect(try ck.packed_sym.sync_global_leaves(
                ck.gpa,
                &ck.packed_leaves,
                d,
                pool,
            ));
            const idx = DirectSym.term_cache_idx(0, lid);
            if (seen[idx] != row.leaf_none) {
                try check_collision(&ck, &src, seen[idx], lid);
                collided = true;
            }
            seen[idx] = lid;
        }
    }
    try testing.expect(collided);
    try testing.expect(siblings > 0);
}

test "history proof keeps promoted leaf identities independent of ephemeral scratch reuse" {
    var m: th.Model = undefined;
    try th.open_model(&m, orbit_source, orbit_config);
    defer m.deinit();
    var ck = try th.init_checker(&m, .{});
    defer ck.deinit();
    try ck.load_symmetry();
    const d = &ck.direct_sym;
    const pool = &m.env.pool;
    const gpa = ck.gpa;
    const x = try pool.mk_model(m.strings.lookup("x").?);
    const y = try pool.mk_model(m.strings.lookup("y").?);
    var local: sym.WorkerLocalSym = .{};
    defer local.deinit(gpa);
    var worker: row.WorkerLeafBuf = .empty;
    defer worker.deinit(gpa);
    var plan = &ck.packed_sym;
    plan.active = true;
    plan.m = d.small_m;
    const src: lazy.Source = .{
        .gpa = gpa,
        .pool = pool,
        .leaves = &ck.packed_leaves,
        .worker = &worker,
    };
    d.lazy.source = &src;
    defer d.lazy.source = null;
    var scratch: Id = value.none;
    for ([_]Id{ x, y }, 0..) |atom, i| {
        m.env.reset_scratch();
        worker.clear_ephem();
        local.clear_ephem();
        const vid = try pool.mk_tuple(&.{atom});
        if (i != 0) try testing.expectEqual(scratch, vid);
        scratch = vid;
        const fp = try pool.value_fp(vid);
        const lid = try worker.append_ephem(gpa, vid, fp);
        try testing.expect(try local.append_orbit(true, gpa, d, pool, vid));
        const raw = try lazy.raw(d, plan, &local, lid);
        const pm = try lazy.premix(d, 0, lid);
        const full = (try d.orb_eval_value(gpa, pool, vid)).?;
        for (0..plan.m) |p| {
            const ref = d.orb_res_fp(full, p);
            try testing.expect(ref.eql(d.packed_orb_slice(plan, &local, raw)[p]));
            try testing.expectEqual(DirectSym.flat_premix(ref).lo, pm.lo[p]);
            try testing.expectEqual(DirectSym.flat_premix(ref).hi, pm.hi[p]);
        }
        try local.promote_ephem(gpa, 0, plan.m);
        const global = try ck.packed_leaves.intern_master(gpa, pool, vid);
        try plan.copy_from_worker(gpa, &local, i);
        try testing.expectEqual(i, global);
    }
    m.env.reset_scratch();
    local.reset();
    worker.reset();
    for (0..2) |i| try check_lanes(d, &src, @intCast(i));
    const inf = try pool.mk_seq_set(try pool.mk_interval(1, 2));
    const invalid = try pool.mk_tuple(&.{ x, inf });
    try testing.expect(!try local.append_orbit(false, gpa, d, pool, invalid));
    try testing.expectEqual(0, local.orbs.items.len);
}

test "T1637: term_cache_idx and lazy.cache_idx separate global, local, shard, and scratch IDs" {
    const pr_types = @import("packed_row_types.zig");
    // 65,536 matched (global i, local i) pairs across 16 slots: zero collisions.
    for (0..16) |si| {
        for (0..4096) |i| {
            const g: u32 = @intCast(i);
            const l: u32 = g | row.local_leaf_bit;
            try testing.expect(DirectSym.term_cache_idx(si, g) != DirectSym.term_cache_idx(si, l));
        }
    }
    // Global + all 64 shards at identical (si, slot_idx) occupy 65 distinct buckets.
    var ns_seen: [DirectSym.term_cache_size]bool = @splat(false);
    const g_idx = DirectSym.term_cache_idx(3, 42);
    ns_seen[g_idx] = true;
    for (0..pr_types.max_leaf_shards) |sid| {
        const slid = pr_types.make_shard_leaf(@intCast(sid), 42);
        const idx = DirectSym.term_cache_idx(3, slid);
        try testing.expect(!ns_seen[idx]);
        ns_seen[idx] = true;
    }
    // Single-namespace 0..511 and dual-namespace 0..255 global + 0..255 local fill all 512 slots.
    var seq_seen: [DirectSym.term_cache_size]bool = @splat(false);
    for (0..DirectSym.term_cache_size) |i| {
        const idx = DirectSym.term_cache_idx(0, @intCast(i));
        try testing.expect(!seq_seen[idx]);
        seq_seen[idx] = true;
    }
    var dual_seen: [DirectSym.term_cache_size]bool = @splat(false);
    for (0..DirectSym.term_cache_size / 2) |i| {
        const gi = DirectSym.term_cache_idx(5, @intCast(i));
        const li = DirectSym.term_cache_idx(5, @as(u32, @intCast(i)) | row.local_leaf_bit);
        try testing.expect(!dual_seen[gi]);
        dual_seen[gi] = true;
        try testing.expect(!dual_seen[li]);
        dual_seen[li] = true;
    }
    // Lazy cache: len=1 stays safe; len in {2, 64, 256, 1024, 2048} has zero matched collisions.
    try testing.expectEqual(@as(usize, 0), lazy.cache_idx(0, 1));
    try testing.expectEqual(@as(usize, 0), lazy.cache_idx(value.scratch_bit, 1));
    for ([_]usize{ 2, 64, 256, 1024, 2048 }) |cap| {
        for (0..65536) |i| {
            const p: Id = @intCast(i);
            const s: Id = p | value.scratch_bit;
            try testing.expect(lazy.cache_idx(p, cap) != lazy.cache_idx(s, cap));
        }
        var lseen: [2048]bool = @splat(false);
        for (0..cap / 2) |i| {
            const pi = lazy.cache_idx(@intCast(i), cap);
            const si = lazy.cache_idx(@as(Id, @intCast(i)) | value.scratch_bit, cap);
            try testing.expect(!lseen[pi]);
            lseen[pi] = true;
            try testing.expect(!lseen[si]);
            lseen[si] = true;
        }
    }
}

fn check_delta_vs_uncached(
    d: *DirectSym,
    plan: *const @import("general_bfs_psym.zig").PackedSymPlan,
    lsym: ?*const sym.WorkerLocalSym,
    si: usize,
    old_lid: u32,
    new_lid: u32,
    base: *const DirectSym.FlatAcc,
) !void {
    assert(plan.flat_active);
    assert(d.small_m >= 2);
    var got: DirectSym.FlatAcc = undefined;
    var ref: DirectSym.FlatAcc = undefined;
    try d.flat_delta_leaf_cached(plan, lsym, si, old_lid, new_lid, base, &got);
    try d.flat_delta_leaf_uncached(plan, lsym, si, old_lid, new_lid, base, &ref);
    const fp_got = DirectSym.min_orbit_acc_flat(&got, d.small_m);
    const fp_ref = DirectSym.min_orbit_acc_flat(&ref, d.small_m);
    try testing.expect(fp_got.eql(fp_ref));
}

test "T1637: matched global/local and perm/scratch traffic avoids conflict thrashing" {
    var m: th.Model = undefined;
    try th.open_model(&m, orbit_source, orbit_config);
    defer m.deinit();
    var ck = try th.init_checker(&m, .{ .workers = 1 });
    defer ck.deinit();
    try ck.load_symmetry();
    try testing.expect(try ck.run_initial_phase() == null);
    try testing.expect(ck.packed_sym.flat_active);
    const d = &ck.direct_sym;
    const plan = &ck.packed_sym;
    const pool = &m.env.pool;
    const gpa = ck.gpa;
    try d.ensure_term_cache(gpa, plan.m_pad);
    const a = try pool.mk_model(m.strings.lookup("a").?);
    const b = try pool.mk_model(m.strings.lookup("b").?);
    const x = try pool.mk_model(m.strings.lookup("x").?);
    const y = try pool.mk_model(m.strings.lookup("y").?);
    // Intern global leaf at index 1 and worker-local leaves at index 0, 1 (matching ID=1!).
    const g1_vid = try pool.promote(try pool.mk_tuple(&.{ a, x }));
    const g1 = try ck.packed_leaves.intern_master(gpa, pool, g1_vid);
    try testing.expectEqual(@as(u32, 1), g1);
    try testing.expect(try plan.sync_global_leaves(gpa, &ck.packed_leaves, d, pool));
    var worker: row.WorkerLeafBuf = .empty;
    defer worker.deinit(gpa);
    var lsym: sym.WorkerLocalSym = .{};
    defer lsym.deinit(gpa);
    const l0_vid = try pool.mk_tuple(&.{ b, x });
    const l1_vid = try pool.mk_tuple(&.{ a, y, b });
    const l0 = try worker.append_local(gpa, l0_vid, l0_vid, try pool.value_fp(l0_vid));
    try testing.expect(try lsym.append_orbit(false, gpa, d, pool, l0_vid));
    const l1 = try worker.append_local(gpa, l1_vid, l1_vid, try pool.value_fp(l1_vid));
    try testing.expect(try lsym.append_orbit(false, gpa, d, pool, l1_vid));
    try testing.expectEqual(row.local_leaf_bit | 1, l1);
    try testing.expect(DirectSym.term_cache_idx(0, g1) != DirectSym.term_cache_idx(0, l1));
    const ep_vid = try pool.mk_tuple(&.{ b, y, a });
    const ep_lid = try worker.append_ephem(gpa, ep_vid, try pool.value_fp(ep_vid));
    try testing.expect(try lsym.append_orbit(true, gpa, d, pool, ep_vid));
    const src: lazy.Source = .{
        .gpa = gpa,
        .pool = pool,
        .leaves = &ck.packed_leaves,
        .worker = &worker,
    };
    d.lazy.source = &src;
    defer d.lazy.source = null;
    var base: DirectSym.FlatAcc = .{};
    // Warmup global=1 <-> local=1, then repeat 32 times: zero misses after warmup!
    const m0 = d.term_cache_misses;
    const km0 = d.lazy.key_misses;
    try check_delta_vs_uncached(d, plan, &lsym, 0, g1, l1, &base);
    try testing.expectEqual(m0 + 2, d.term_cache_misses);
    try testing.expectEqual(km0 + 2, d.lazy.key_misses);
    const h0 = d.term_cache_hits;
    for (0..32) |_| {
        try check_delta_vs_uncached(d, plan, &lsym, 0, g1, l1, &base);
        try check_delta_vs_uncached(d, plan, &lsym, 0, l1, g1, &base);
    }
    try testing.expectEqual(m0 + 2, d.term_cache_misses);
    try testing.expectEqual(h0 + 128, d.term_cache_hits);
    // Ephemeral bypass must not pollute term_cache counters or evict cached entries.
    const hits_pre_ep = d.term_cache_hits;
    const miss_pre_ep = d.term_cache_misses;
    try check_delta_vs_uncached(d, plan, &lsym, 0, g1, ep_lid, &base);
    try testing.expectEqual(hits_pre_ep, d.term_cache_hits);
    try testing.expectEqual(miss_pre_ep, d.term_cache_misses);
    // Worker level bump invalidates local l1 while keeping global g1 hot.
    d.begin_level();
    try check_delta_vs_uncached(d, plan, &lsym, 0, g1, l1, &base);
    try testing.expectEqual(hits_pre_ep + 1, d.term_cache_hits);
    try testing.expectEqual(miss_pre_ep + 1, d.term_cache_misses);
    // Scratch rewind reuses scratch ValueId with a new value: lazy cache must miss & recompute.
    _ = l0;
    m.env.reset_scratch();
    worker.clear_ephem();
    lsym.clear_ephem();
    const s1 = try pool.mk_tuple(&.{ a, x });
    const e1 = try worker.append_ephem(gpa, s1, try pool.value_fp(s1));
    try testing.expect(try lsym.append_orbit(true, gpa, d, pool, s1));
    const kh_before = d.lazy.key_hits;
    const km_before = d.lazy.key_misses;
    _ = try lazy.premix(d, 0, g1);
    _ = try lazy.premix(d, 0, e1);
    try testing.expectEqual(km_before + 1, d.lazy.key_misses);
    for (0..8) |_| {
        _ = try lazy.premix(d, 0, g1);
        _ = try lazy.premix(d, 0, e1);
    }
    try testing.expectEqual(km_before + 1, d.lazy.key_misses);
    try testing.expectEqual(kh_before + 17, d.lazy.key_hits);
    // Rewind scratch and allocate a different tuple at the exact same scratch ValueId.
    m.env.reset_scratch();
    worker.clear_ephem();
    lsym.clear_ephem();
    const s2 = try pool.mk_tuple(&.{ a, y, b });
    try testing.expectEqual(s1, s2);
    const e2 = try worker.append_ephem(gpa, s2, try pool.value_fp(s2));
    try testing.expect(try lsym.append_orbit(true, gpa, d, pool, s2));
    const pm2 = try lazy.premix(d, 0, e2);
    const full2 = (try d.orb_eval_value(gpa, pool, s2)).?;
    for (0..d.small_m) |p| {
        const ref = DirectSym.flat_premix(d.orb_res_fp(full2, p));
        try testing.expectEqual(ref.lo, pm2.lo[p]);
        try testing.expectEqual(ref.hi, pm2.hi[p]);
    }
}

test "T1637: OrbitEvents S3 x S3 packed parity across 1w and 4w" {
    var m: th.Model = undefined;
    try th.open_model(&m, orbit_source, orbit_config);
    defer m.deinit();
    var ref = try m.check(.{ .exact_keys = true });
    defer ref.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, ref.status);
    for ([_]u32{ 1, 4 }) |workers| {
        var ck = try th.init_checker(&m, .{ .workers = workers });
        defer ck.deinit();
        ck.parallel_min_frontier = 1;
        var got = try ck.result(try ck.run());
        defer got.deinit(testing.allocator);
        try th.expect_results_exact(&ref, &got);
        try testing.expect(ck.packed_active);
        try testing.expect(ck.packed_sym.flat_active);
        try testing.expectEqual(@as(u8, 36), ck.direct_sym.small_m);
    }
}
