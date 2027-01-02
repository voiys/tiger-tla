//! Packed keys must preserve the observable projection of the least whole image.
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const packed_row = @import("packed_row.zig");
const th = @import("general_bfs_test_helpers.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const hash = @import("general_bfs_fast_fpset.zig");
const Direct = @import("general_bfs_dsym.zig").DirectSym;
const Checker = @import("general_bfs.zig").Checker;
const view = @import("general_bfs_psym_view.zig");

test {
    _ = @import("general_bfs_tests_sym_packed.zig");
}

const cfg = "INIT Init\nNEXT Next\nSYMMETRY Sym\nVIEW V\nCONSTANT S = {a,b,c}\n";
const header = "EXTENDS TLC, Naturals\nCONSTANT S\nSym == Permutations(S)\n";

const votes_src = "---- MODULE Votes ----\n" ++ header ++
    \\VARIABLES x,y,votes
    \\V == <<y, votes, y>>
    \\Init == x \in SUBSET S /\ y \in S /\ votes = [i \in S |-> {}]
    \\Next == \E i \in S : /\ votes' = [votes EXCEPT ![i] = x]
    \\                     /\ UNCHANGED <<x,y>>
    \\TypeOK == x \in SUBSET S /\ votes \in [S -> SUBSET S]
    \\====
;

const shadow_src = "---- MODULE Shadow ----\n" ++ header ++
    \\VARIABLES z,y,x
    \\V == <<y, <<y,y>>>>
    \\Init == x \in SUBSET S /\ y \in S /\ z = y
    \\Next == UNCHANGED <<x,y,z>>
    \\TypeOK == x \in SUBSET S
    \\====
;

fn intern_elem_lids(comptime k: usize, ck: *Checker, m: *th.Model) ![k]u32 {
    assert(ck.packed_active);
    assert(ck.direct_sym.elem_count == k);
    const ds = &ck.direct_sym;
    var lids: [k]u32 = undefined;
    for (&lids, 0..) |*lid, i| {
        const id = try m.env.pool.mk_model(ds.elem_strs[i]);
        lid.* = try ck.packed_leaves.intern_master(ck.gpa, &m.env.pool, id);
    }
    try testing.expect(try ck.packed_sym.sync_global_leaves(
        ck.gpa,
        &ck.packed_leaves,
        ds,
        &m.env.pool,
    ));
    return lids;
}

fn parity(
    src: []const u8,
    config: []const u8,
    status: types.CheckStatus,
    mode: enum { regular, bitset, escape, fallback },
) !void {
    assert(src.len > 0);
    assert(config.len > 0);
    var model: th.Model = undefined;
    try th.open_model(&model, src, config);
    defer model.deinit();
    var reference = try model.check(.{ .exact_keys = true });
    defer reference.deinit(testing.allocator);
    try testing.expectEqual(status, reference.status);
    for ([_]u32{ 1, 4 }) |workers| {
        var ck = try th.init_checker(&model, .{ .workers = workers });
        defer ck.deinit();
        ck.parallel_min_frontier = 1;
        var r = try ck.result(try ck.run());
        defer r.deinit(testing.allocator);
        try th.expect_results_exact(&reference, &r);
        switch (mode) {
            .fallback => try testing.expect(!ck.packed_active),
            .escape => try testing.expect(ck.packed_disabled or ck.packed_restarts > 0),
            .bitset, .regular => {
                try testing.expect(ck.packed_active);
                try testing.expect(ck.packed_sym.view != null);
                if (mode == .bitset) try testing.expect(ck.packed_schema.has_raw_slots);
            },
        }
    }
}

test "packed VIEW hidden moving prefix and suffix, repeated aliases, reversed order" {
    const src = "---- MODULE Nested ----\n" ++ header ++
        \\VARIABLES z,y,x
        \\Pair == <<y,y>>
        \\V == <<y, <<Pair, y>>, Pair>>
        \\Init == y \in S /\ x = <<y>> /\ z = y
        \\Next == x[1] = y /\ y' \in S \ {y} /\ UNCHANGED <<x,z>>
        \\====
    ;
    try parity(src, cfg, .deadlock, .regular);
}

test "packed VIEW hidden counter and ack map still trigger incremental invariant" {
    const src = "---- MODULE Hidden ----\n" ++ header ++
        \\VARIABLES x,y,acked,counter
        \\V == <<y,x,y>>
        \\Init == x \in S /\ y = 0 /\ acked = [i \in 1..1 |-> FALSE] /\ counter = 0
        \\Next == y' = 1 /\ counter' = counter + 1 /\ UNCHANGED x
        \\        /\ acked' = [acked EXCEPT ![1] = TRUE]
        \\LeaderHasAllAckedValues == ~acked[1]
        \\====
    ;
    try parity(src, cfg ++ "INVARIANT LeaderHasAllAckedValues\n", .invariant, .regular);
}

test "packed VIEW seen projection cannot suppress excluded invariant checks" {
    const src = "---- MODULE ViewCons ----\n" ++ header ++
        \\VARIABLES x,y
        \\V == x
        \\Init == x \in S /\ y = 0
        \\Next == x' = x /\ y' = 1
        \\C == y = 0
        \\Inv == y = 0
        \\====
    ;
    try parity(src, cfg ++ "CONSTRAINT C\nINVARIANT Inv\n", .invariant, .regular);
}

test "packed VIEW top-level bitset ordering and nested server sets" {
    try parity(votes_src, cfg ++ "INVARIANT TypeOK\n", .ok, .bitset);
}

test "packed VIEW nested function domains and record fields follow normalized order" {
    const src = "---- MODULE Maps ----\n" ++ header ++
        \\VARIABLES x,y,z
        \\V == <<z, <<y,z>>>>
        \\Init == /\ y \in S /\ z \in S
        \\        /\ x = [i \in S |-> [v |-> <<i,y>>, u |-> [j \in S |-> j = i]]]
        \\Next == /\ z' \in S /\ y' \in S
        \\        /\ x' = [x EXCEPT ![z].v = <<z,y>>]
        \\====
    ;
    try parity(src, cfg, .ok, .regular);
}

test "packed VIEW shape escape retries from initials and unsafe expressions decline" {
    const first = "---- MODULE Escape ----\n" ++ header ++
        "VARIABLES x,y\nInit == y \\in S /\\ x = <<y>>\n" ++
        "Next == x = <<y>> /\\ x' = <<y,y>> /\\ UNCHANGED y\n";
    try parity(first ++ "V == x\n====\n", cfg, .deadlock, .escape);
    try parity(first ++ "V == <<x, IF TRUE THEN y ELSE x>>\n====\n", cfg, .deadlock, .fallback);
    const open = "---- MODULE Open ----\n" ++ header ++
        "VARIABLES x,y\nInit == y \\in S /\\ x = [i \\in {y} |-> i]\n" ++
        "Next == UNCHANGED <<x,y>>\nV == y\n====\n";
    try parity(open, cfg, .ok, .fallback);
}

test "packed VIEW shadow all 72 raw three-atom set and scalar projections" {
    var m: th.Model = undefined;
    try th.open_model(&m, shadow_src, cfg ++ "INVARIANT TypeOK\n");
    defer m.deinit();
    var ck = try th.init_checker(&m, .{});
    defer ck.deinit();
    try ck.load_symmetry();
    try testing.expect(try ck.run_initial_phase() == null);
    const schema = &ck.packed_schema;
    try testing.expect(ck.packed_active and schema.has_raw_slots);
    try testing.expectEqual(3, schema.total_slots);
    try testing.expectEqual(2, schema.view_var_mask);
    try testing.expect(schema.slot_is_raw[0]);
    const ds = &ck.direct_sym;
    const lids = try intern_elem_lids(3, &ck, &m);
    for (0..8) |bits| {
        for (lids, 0..) |y, yi| {
            // The least set of size k is {0,..,k-1}. Its stabilizer sends
            // members to 0 and nonmembers to k. The suffix z cannot affect y.
            const member = (bits & (@as(usize, 1) << @intCast(yi))) != 0;
            const least = if (member) 0 else @popCount(bits);
            const pm = Direct.flat_premix(ds.elem_fps[least]);
            const expected = hash.mix128(hash.var_term128(1, pm));
            for (lids) |z| {
                const fp = try view.fingerprint(
                    &ck,
                    schema,
                    &ck.packed_leaves,
                    &ck.packed_sym,
                    null,
                    null,
                    &.{ @intCast(bits), y, z },
                );
                try testing.expect(expected.eql(fp));
            }
        }
    }
}

test "packed VIEW prefix cache matches full fingerprint across all 72 shadow states" {
    var m: th.Model = undefined;
    try th.open_model(&m, shadow_src, cfg ++ "INVARIANT TypeOK\n");
    defer m.deinit();
    var ck = try th.init_checker(&m, .{});
    defer ck.deinit();
    try ck.load_symmetry();
    try testing.expect(try ck.run_initial_phase() == null);
    const schema = &ck.packed_schema;
    const ds = &ck.direct_sym;
    const lids = try intern_elem_lids(3, &ck, &m);
    const s_row = [_]u32{ 0, lids[0], lids[0] };
    // Sweep siblings under same sid: changing z hits cached prefix for (x, y); changing x
    // invalidates early prefix. Then bump sid and level epoch to test header invalidation.
    for (0..8) |bits| {
        for (lids) |y| {
            for (lids) |z| {
                const t_row = [_]u32{ @intCast(bits), y, z };
                const full = try view.fingerprint(
                    &ck,
                    schema,
                    &ck.packed_leaves,
                    &ck.packed_sym,
                    null,
                    null,
                    &t_row,
                );
                const d = try view.fingerprint_delta(
                    &ck,
                    schema,
                    &ck.packed_leaves,
                    &ck.packed_sym,
                    null,
                    null,
                    0,
                    &s_row,
                    &t_row,
                );
                try testing.expect(full.eql(d.fp));
            }
        }
    }
    try testing.expect(ds.view_prefix_cache.hits > 40);
    const hits_before_epoch = ds.view_prefix_cache.hits;
    ds.begin_level();
    try testing.expectEqual(@as(u16, 0), ds.view_prefix_cache.valid_vars);
    const d_after = try view.fingerprint_delta(
        &ck,
        schema,
        &ck.packed_leaves,
        &ck.packed_sym,
        null,
        null,
        1,
        &s_row,
        &.{ 1, lids[2], lids[0] },
    );
    const full_after = try view.fingerprint(
        &ck,
        schema,
        &ck.packed_leaves,
        &ck.packed_sym,
        null,
        null,
        &.{ 1, lids[2], lids[0] },
    );
    try testing.expect(full_after.eql(d_after.fp));
    try testing.expectEqual(hits_before_epoch, ds.view_prefix_cache.hits);
}

test "packed VIEW prefix cache preserves hidden-tail errors and hits on Votes and Maps" {
    // Construct a VIEW spec where x=y=0 leaves all 6 perms alive so hidden variable z
    // (a non-fixed function [S -> S]) must be evaluated; passing an invalid local LeafId
    // in z must return EvalFailed without corrupting the prefix cache.
    const err_src = "---- MODULE ErrTail ----\n" ++ header ++
        \\VARIABLES x,y,z
        \\V == <<x,y>>
        \\Init == x = 0 /\ y = 0 /\ z = [i \in S |-> i]
        \\Next == UNCHANGED <<x,y,z>>
        \\====
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, err_src, cfg);
    defer m.deinit();
    var ck = try th.init_checker(&m, .{});
    defer ck.deinit();
    try ck.load_symmetry();
    try testing.expect(try ck.run_initial_phase() == null);
    const schema = &ck.packed_schema;
    const ds = &ck.direct_sym;
    var slot_buf: [packed_row.max_flat_slots]u32 = undefined;
    const base = ck.read_packed_row(0, &slot_buf);
    var bad_buf: [packed_row.max_flat_slots]u32 = undefined;
    @memcpy(bad_buf[0..base.len], base);
    bad_buf[schema.var_slot_start[2]] = packed_row.local_leaf_bit | 999;
    const bad_row = bad_buf[0..base.len];
    const good_fp = try view.fingerprint(
        &ck,
        schema,
        &ck.packed_leaves,
        &ck.packed_sym,
        null,
        null,
        base,
    );
    // Warm prefix cache with valid row first.
    const d0 = try view.fingerprint_delta(
        &ck,
        schema,
        &ck.packed_leaves,
        &ck.packed_sym,
        null,
        null,
        0,
        base,
        base,
    );
    try testing.expect(good_fp.eql(d0.fp));
    // Now force a missing-leaf error on tail variable z (moving slots in var 2).
    try testing.expectError(
        error.EvalFailed,
        view.fingerprint_delta(
            &ck,
            schema,
            &ck.packed_leaves,
            &ck.packed_sym,
            null,
            null,
            0,
            base,
            bad_row,
        ),
    );
    // Cache must still produce the exact right fingerprint on subsequent valid siblings.
    const d1 = try view.fingerprint_delta(
        &ck,
        schema,
        &ck.packed_leaves,
        &ck.packed_sym,
        null,
        null,
        0,
        base,
        base,
    );
    try testing.expect(good_fp.eql(d1.fp));
    try testing.expect(ds.view_prefix_cache.hits >= 1);

    // Also verify live prefix cache hits during full BFS on Votes at w1.
    var vm: th.Model = undefined;
    try th.open_model(&vm, votes_src, cfg ++ "INVARIANT TypeOK\n");
    defer vm.deinit();
    var vck = try th.init_checker(&vm, .{ .workers = 1 });
    defer vck.deinit();
    var vr = try vck.result(try vck.run());
    defer vr.deinit(testing.allocator);
    try testing.expect(vck.packed_active);
    try testing.expect(vck.packed_sym.view != null);
    try testing.expect(vck.direct_sym.view_prefix_cache.hits > 0);
}

fn naive_map_bitset_word(map: []const u16, src: []const u32, lmask: u32, wi: usize) u32 {
    assert(src.len >= 1);
    assert(wi < src.len);
    var out: u32 = 0;
    for (src, 0..) |raw, w| {
        var bits = if (w + 1 == src.len) raw & lmask else raw;
        while (bits != 0) : (bits &= bits - 1) {
            const dst = map[32 * w + @ctz(bits)];
            if (dst / 32 == wi) out |= @as(u32, 1) << @truncate(dst);
        }
    }
    return out;
}

fn fill_test_bijection(map: []u16, kind: usize) void {
    assert(map.len >= 1);
    assert(kind < 4);
    const n = map.len;
    switch (kind) {
        0 => for (map, 0..) |*dst, i| {
            dst.* = @intCast(i);
        },
        1 => for (map, 0..) |*dst, i| {
            dst.* = @intCast((i + 33) % n);
        },
        2 => for (map, 0..) |*dst, i| {
            dst.* = @intCast(n - 1 - i);
        },
        3 => {
            var step: usize = 7;
            while (std.math.gcd(step, n) != 1) : (step += 2) {}
            for (map, 0..) |*dst, i| {
                dst.* = @intCast((i * step + 13) % n);
            }
        },
        else => unreachable,
    }
}

fn fill_test_bitset(src: []u32, n: usize, pattern: usize) void {
    assert(src.len == (n + 31) / 32);
    assert(pattern < 6);
    @memset(src, 0);
    switch (pattern) {
        0 => {},
        1 => @memset(src, ~@as(u32, 0)),
        2 => {
            src[0] |= 1;
            src[(n - 1) >> 5] |= @as(u32, 1) << @intCast((n - 1) & 31);
            if (n > 32) {
                src[0] |= @as(u32, 1) << 31;
                src[1] |= 1;
            }
        },
        3 => for (src, 0..) |*w, i| {
            w.* = if ((i & 1) == 0) 0xAAAA_AAAA else 0x5555_5555;
        },
        4 => {
            var prng = std.Random.DefaultPrng.init(0xC0DE_1636 ^ @as(u64, n));
            const rng = prng.random();
            for (src) |*w| w.* = rng.int(u32);
        },
        5 => {
            // Deliberately set unused high bits in the final word to test masking.
            @memset(src, 0xFFFF_FFFF);
            src[0] &= ~@as(u32, 0x0001_0001);
        },
        else => unreachable,
    }
}

test "T1636: scatter_bitset matches naive per-word mapping across 31/32/33/63/64/65/512 elements" {
    const sizes = [_]usize{ 31, 32, 33, 63, 64, 65, 512 };
    var map_buf: [packed_row.max_bitset_elems]u16 = undefined;
    var src_buf: [packed_row.max_bitset_words]u32 = undefined;
    var got_buf: [packed_row.max_bitset_words]u32 = undefined;
    for (sizes) |n| {
        const words = (n + 31) / 32;
        const lmask = view.last_word_mask(n);
        const map = map_buf[0..n];
        const src = src_buf[0..words];
        const got = got_buf[0..words];
        for (0..4) |kind| {
            fill_test_bijection(map, kind);
            for (0..6) |pat| {
                fill_test_bitset(src, n, pat);
                view.scatter_bitset(map, src, lmask, got);
                try testing.expectEqual(@as(u32, 0), got[words - 1] & ~lmask);
                for (0..words) |wi| {
                    const want = naive_map_bitset_word(map, src, lmask, wi);
                    try testing.expectEqual(want, got[wi]);
                }
            }
        }
    }
}

test "T1636: multiword moving and stationary SUBSET under S4 VIEW match exact_keys at w1 and w4" {
    const cfg4z = "INIT Init\nNEXT Next\nSYMMETRY Sym\nVIEW V\nINVARIANT TypeOK\n" ++
        "CONSTANT S = {a,b,c,d}\nCONSTANT z = z\nCHECK_DEADLOCK FALSE\n";
    // 33-element moving universe (4*8 + 1 = 33, 2 words, 1 tail bit), late tie broken by mid.
    const src33 = "---- MODULE Multi33 ----\n" ++ header ++
        \\CONSTANT z
        \\U == (S \X (1..8)) \cup {<<z, 0>>}
        \\VARIABLES bits, mid, vis
        \\V == <<bits, vis>>
        \\Init == /\ \E s1, s2 \in S :
        \\            bits \in {{<<z, 0>>}, {<<s1, 1>>}, {<<s1, 8>>, <<s2, 8>>}}
        \\        /\ mid \in S
        \\        /\ vis \in S
        \\Next == /\ \E s \in S :
        \\            bits' = IF <<s, 8>> \in bits THEN bits \ {<<s, 8>>} ELSE bits \cup {<<s, 8>>}
        \\        /\ vis' = mid
        \\        /\ UNCHANGED mid
        \\TypeOK == bits \in SUBSET U /\ mid \in S /\ vis \in S
        \\====
    ;
    try parity(src33, cfg4z, .ok, .bitset);

    // 65-element moving universe (3 words, 1 tail bit) + 64-element stationary bitset (2 words).
    const src65 = "---- MODULE Multi65 ----\n" ++ header ++
        \\CONSTANT z
        \\U == (S \X (1..16)) \cup {<<z, 0>>}
        \\F == 1..64
        \\VARIABLES bits, fixed, tag
        \\V == <<fixed, bits>>
        \\Init == /\ fixed \in {{1, 32, 33, 64}, {2, 63}}
        \\        /\ \E s1, s2 \in S :
        \\            bits \in {{}, {<<z, 0>>, <<s1, 16>>}, {<<s1, 1>>, <<s2, 16>>}}
        \\        /\ tag \in S
        \\Next == /\ fixed' = IF 33 \in fixed THEN fixed \ {33} ELSE fixed \cup {33}
        \\        /\ bits' = bits \cup {<<tag, 1>>, <<tag, 16>>}
        \\        /\ UNCHANGED tag
        \\TypeOK == fixed \in SUBSET F /\ bits \in SUBSET U /\ tag \in S
        \\====
    ;
    try parity(src65, cfg4z, .ok, .bitset);

    // 512-element moving universe (4 servers x 128 tags, 16 words) under S4 SYMMETRY+VIEW.
    const cfg4 = "INIT Init\nNEXT Next\nSYMMETRY Sym\nVIEW V\nINVARIANT TypeOK\n" ++
        "CONSTANT S = {a,b,c,d}\nCHECK_DEADLOCK FALSE\n";
    const src512 = "---- MODULE Multi512 ----\n" ++ header ++
        \\U == S \X (1..128)
        \\SeedA == {<<s, t>> : s \in S, t \in 1..3}
        \\VARIABLES bits, mid, vis
        \\V == <<bits, vis>>
        \\Init == /\ \E s1, s2 \in S :
        \\            bits \in {{}, SeedA, {<<s1, 1>>, <<s2, 64>>, <<s1, 128>>}}
        \\        /\ mid \in S
        \\        /\ vis \in S
        \\Next == /\ \E s \in S :
        \\            LET e == <<s, 128>>
        \\            IN bits' = IF e \in bits THEN bits \ {e} ELSE bits \cup {e}
        \\        /\ vis' \in S
        \\        /\ UNCHANGED mid
        \\TypeOK == bits \in SUBSET U /\ mid \in S /\ vis \in S
        \\====
    ;
    try parity(src512, cfg4, .ok, .bitset);
}

fn brute_force_512_fp(ck: *const Checker, row_slots: []const u32) value.Fp128 {
    const schema = &ck.packed_schema;
    const plan = &ck.packed_sym;
    const vp = plan.view.?;
    const ds = &ck.direct_sym;
    assert(schema.total_slots == 18);
    assert(plan.m == 24);
    const ui = plan.raw_slot_ui[0];
    const n = schema.bitset_univs[ui].elems.len;
    assert(n == 512);
    const lmask = view.last_word_mask(n);
    var best_set: [16]u32 = undefined;
    var best_h: u8 = 0xFF;
    var best_y: u8 = 0xFF;
    var win_p: usize = 0;
    const h_orb = Direct.packed_leaf_orb(plan, null, row_slots[16]);
    const y_orb = Direct.packed_leaf_orb(plan, null, row_slots[17]);
    assert(h_orb.src == .sym_elem);
    assert(y_orb.src == .sym_elem);
    for (0..plan.m) |p| {
        const map = vp.bits[ui][p * n ..][0..n];
        var img: [16]u32 = undefined;
        for (0..16) |wi| img[wi] = naive_map_bitset_word(map, row_slots[0..16], lmask, wi);
        const h_img = ds.small_elem_img[h_orb.off][p];
        const y_img = ds.small_elem_img[y_orb.off][p];
        var better = p == 0;
        if (!better) {
            var ord: std.math.Order = .eq;
            for (0..16) |wi| {
                if (img[wi] != best_set[wi]) {
                    ord = std.math.order(@bitReverse(best_set[wi]), @bitReverse(img[wi]));
                    break;
                }
            }
            if (ord == .eq) ord = std.math.order(h_img, best_h);
            if (ord == .eq) ord = std.math.order(y_img, best_y);
            better = ord == .lt;
        }
        if (better) {
            best_set = img;
            best_h = h_img;
            best_y = y_img;
            win_p = p;
        }
    }
    var acc: value.Fp128 = .zero;
    for (0..16) |wi| {
        const pm = packed_row.raw_word_fp(best_set[wi]);
        acc = hash.fp128_add(acc, hash.var_term128(@intCast(wi), pm));
    }
    const vis_slot: usize = if ((schema.view_var_mask & (@as(u64, 1) << 1)) != 0) 16 else 17;
    const vis_orb = if (vis_slot == 16) h_orb else y_orb;
    const vis_pm: value.Fp128 = .{
        .lo = ds.small_elem_pm_lo[vis_orb.off][win_p],
        .hi = ds.small_elem_pm_hi[vis_orb.off][win_p],
    };
    acc = hash.fp128_add(acc, hash.var_term128(@intCast(vis_slot), vis_pm));
    return hash.mix128(acc);
}

test "T1636: 512-element S4 dense/sparse/late-tie rows match brute-force and prefix cache" {
    const src512 = "---- MODULE Dense512 ----\n" ++ header ++
        \\U == S \X (1..128)
        \\VARIABLES bits, mid, vis
        \\V == <<bits, vis>>
        \\Init == bits = {} /\ mid \in S /\ vis \in S
        \\Next == UNCHANGED <<bits, mid, vis>>
        \\TypeOK == bits \in SUBSET U /\ mid \in S /\ vis \in S
        \\====
    ;
    const cfg4 = "INIT Init\nNEXT Next\nSYMMETRY Sym\nVIEW V\nINVARIANT TypeOK\n" ++
        "CONSTANT S = {a,b,c,d}\nCHECK_DEADLOCK FALSE\n";
    var m: th.Model = undefined;
    try th.open_model(&m, src512, cfg4);
    defer m.deinit();
    var ck = try th.init_checker(&m, .{ .workers = 1, .check_deadlock = false });
    defer ck.deinit();
    try ck.load_symmetry();
    try testing.expect(try ck.run_initial_phase() == null);
    try testing.expect(ck.packed_active);
    try testing.expectEqual(@as(u16, 18), ck.packed_schema.total_slots);
    try testing.expect(ck.packed_schema.slot_is_raw[0]);
    try testing.expect(ck.packed_schema.slot_is_raw[15]);
    try testing.expect(!ck.packed_schema.slot_is_raw[16]);
    try testing.expect(!ck.packed_schema.slot_is_raw[17]);
    const ds = &ck.direct_sym;
    const lids = try intern_elem_lids(4, &ck, &m);
    var s_row: [18]u32 = @splat(0);
    s_row[16] = lids[0];
    s_row[17] = lids[0];
    const cases = [_][16]u32{
        @splat(0),
        @splat(0xFFFF_FFFF),
        .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x8000_0000 },
        .{
            0x0000_0001, 0, 0, 0,
            0x0000_0001, 0, 0, 0,
            0x8000_0000, 0, 0, 0,
            0,           0, 0, 0x0000_0001,
        },
        .{
            0xAAAA_5555, 0x1234_5678, 0xFFFF_0000, 0x0000_FFFF,
            0xDEAD_BEEF, 0xCAFE_BABE, 0x0F0F_0F0F, 0xF0F0_F0F0,
            0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888,
            0x9999_AAAA, 0xBBBB_CCCC, 0xDDDD_EEEE, 0xFFFF_FFFE,
        },
    };
    for (cases) |bits| {
        for (lids) |h| {
            for (lids) |y| {
                var t_row: [18]u32 = undefined;
                @memcpy(t_row[0..16], &bits);
                t_row[16] = h;
                t_row[17] = y;
                const want = brute_force_512_fp(&ck, &t_row);
                const full = try view.fingerprint(
                    &ck,
                    &ck.packed_schema,
                    &ck.packed_leaves,
                    &ck.packed_sym,
                    null,
                    null,
                    &t_row,
                );
                const delta = try view.fingerprint_delta(
                    &ck,
                    &ck.packed_schema,
                    &ck.packed_leaves,
                    &ck.packed_sym,
                    null,
                    null,
                    0,
                    &s_row,
                    &t_row,
                );
                try testing.expect(want.eql(full));
                try testing.expect(want.eql(delta.fp));
            }
        }
    }
    try testing.expect(ds.view_prefix_cache.hits > 0);
}
