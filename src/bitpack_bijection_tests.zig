//! Exhaustive unit proof tests for:
//!   1. `bitpack_ir.Field.encode` / `decode` bijection across boundary widths, `int_base`
//!      extremes, `max_code` boundaries, and scalar coercions (`as_int`, `int_value`, `as_bool`).
//!   2. Finite-LTS Partial-Order Reduction (C0–C3) soundness oracle comparing reduced BFS vs
//!      full BFS across generated small labeled transition systems, plus negative mutants
//!      breaking C1, C2, and C3.

const std = @import("std");
const assert = std.debug.assert;
const bitpack_ir = @import("bitpack_ir.zig");

const testing = std.testing;
const Field = bitpack_ir.Field;
const mask64 = bitpack_ir.mask64;
const int_value = bitpack_ir.int_value;
const as_int = bitpack_ir.as_int;
const as_bool = bitpack_ir.as_bool;

const boundary_widths = [_]u8{ 0, 1, 2, 7, 8, 16, 31, 32, 63, 64 };
const int_bases = [_]i32{
    std.math.minInt(i32),
    -100,
    -1,
    0,
    1,
    100,
    std.math.maxInt(i32),
};

fn check_roundtrip_pair(field: Field, raw: u64) !void {
    assert(field.width <= 64);
    assert(raw <= mask64(field.width));
    const decoded = field.decode(raw) catch return;
    const reencoded = try field.encode(decoded);
    try testing.expectEqual(raw, reencoded);
}

fn check_encode_decode(field: Field, val: u64) !void {
    assert(field.width <= 64);
    const max_m = mask64(field.width);
    const raw = field.encode(val) catch return;
    try testing.expect(raw <= max_m);
    try testing.expect(raw <= field.max_code);
    const decoded = try field.decode(raw);
    try testing.expectEqual(val, decoded);
}

fn test_unsigned_field_width(width: u8) !void {
    assert(width <= 64);
    const max_m = mask64(width);
    const max_codes = [_]u64{ 0, 1, max_m / 2, max_m, std.math.maxInt(u64) };
    for (max_codes) |mc| {
        const f: Field = .{ .offset = 0, .width = width, .max_code = mc };
        const probes = [_]u64{ 0, 1, 2, max_m / 2, max_m };
        for (probes) |p| {
            if (p <= max_m) try check_roundtrip_pair(f, p);
            try check_encode_decode(f, p);
        }
        if (mc < max_m) {
            try testing.expectError(error.Bail, f.decode(mc + 1));
            try testing.expectError(error.Bail, f.encode(mc + 1));
        }
        if (max_m < std.math.maxInt(u64)) {
            try testing.expectError(error.Bail, f.encode(max_m + 1));
        }
    }
    assert(boundary_widths.len == 10);
}

fn test_signed_field_width_base(width: u8, base: i32) !void {
    assert(width <= 64);
    const max_m = mask64(width);
    const max_codes = [_]u64{ 0, 1, max_m, std.math.maxInt(u64) };
    for (max_codes) |mc| {
        const f: Field = .{ .offset = 0, .width = width, .max_code = mc, .int_base = base };
        const raw_probes = [_]u64{
            0,
            1,
            2,
            @min(max_m, 200),
            @min(max_m, std.math.maxInt(u32)),
            max_m,
        };
        for (raw_probes) |r| {
            if (r <= max_m) try check_roundtrip_pair(f, r);
        }
        const i_probes = [_]i32{
            base,
            std.math.minInt(i32),
            -100,
            -1,
            0,
            1,
            100,
            std.math.maxInt(i32),
        };
        for (i_probes) |iv| try check_encode_decode(f, int_value(iv));
        if (base > std.math.minInt(i32)) {
            try testing.expectError(error.Bail, f.encode(int_value(base - 1)));
        }
    }
    assert(int_bases.len == 7);
}

test "bitpack_ir: exhaustive Field encode/decode bijection across widths and bases" {
    for (boundary_widths) |w| {
        try test_unsigned_field_width(w);
        for (int_bases) |b| {
            try test_signed_field_width_base(w, b);
        }
    }
    // Exhaustive scan over small width 8 (all 256 raw codes).
    const f_u8: Field = .{ .offset = 0, .width = 8, .max_code = 200 };
    var raw: u64 = 0;
    while (raw < 256) : (raw += 1) {
        if (raw <= 200) {
            const dec = try f_u8.decode(raw);
            try testing.expectEqual(raw, try f_u8.encode(dec));
        } else {
            try testing.expectError(error.Bail, f_u8.decode(raw));
        }
    }
    // Exhaustive scan over signed width 8 centered around 0.
    const f_i8: Field = .{ .offset = 0, .width = 8, .max_code = 255, .int_base = -128 };
    raw = 0;
    while (raw < 256) : (raw += 1) {
        try check_roundtrip_pair(f_i8, raw);
    }
}

test "bitpack_ir: scalar coercions int_value, as_int, and as_bool boundaries" {
    for (int_bases) |iv| {
        const enc = int_value(iv);
        const dec = try as_int(enc);
        try testing.expectEqual(iv, dec);
    }
    const min_i: i64 = std.math.minInt(i32);
    const max_i: i64 = std.math.maxInt(i32);
    try testing.expectError(error.Bail, as_int(@bitCast(min_i - 1)));
    try testing.expectError(error.Bail, as_int(@bitCast(max_i + 1)));
    try testing.expectEqual(false, try as_bool(0));
    try testing.expectEqual(true, try as_bool(1));
    try testing.expectError(error.Bail, as_bool(2));
    try testing.expectError(error.Bail, as_bool(std.math.maxInt(u64)));
}

// ============================================================ Finite-LTS POR C0-C3 Oracle

const max_lts_states: usize = 8;
const max_lts_acts: usize = 4;

const Lts = struct {
    n_states: u8,
    n_acts: u8,
    init_mask: u8,
    inv_mask: u8,
    /// `succ[a][s]` is the bitmask of successor states for action `a` from state `s`.
    succ: [max_lts_acts][max_lts_states]u8 = @splat(@splat(0)),
    /// Symmetric dependence relation (`dep[a][b]` means `a` and `b` are dependent).
    dep: [max_lts_acts][max_lts_acts]bool = @splat(@splat(false)),
};

const OracleResult = struct {
    bad_reached: bool,
    deadlock_reached: bool,
    visited: u8,
};

fn lts_enabled_mask(lts: *const Lts, s: u8) u8 {
    assert(s < lts.n_states);
    assert(lts.n_acts <= max_lts_acts);
    var m: u8 = 0;
    for (0..lts.n_acts) |a| {
        if (lts.succ[a][s] != 0) m |= @as(u8, 1) << @intCast(a);
    }
    return m;
}

fn lts_action_invisible(lts: *const Lts, a: usize) bool {
    assert(a < lts.n_acts);
    assert(lts.n_states <= max_lts_states);
    for (0..lts.n_states) |s| {
        var targets = lts.succ[a][s];
        const inv_s = (lts.inv_mask >> @intCast(s)) & 1;
        while (targets != 0) {
            const t: u3 = @intCast(@ctz(targets));
            targets &= targets - 1;
            const inv_t = (lts.inv_mask >> t) & 1;
            if (inv_s != inv_t) return false;
        }
    }
    return true;
}

/// Computes the union-find dependence component mask containing `seed`.
fn lts_dep_component(lts: *const Lts, seed: usize) u8 {
    assert(seed < lts.n_acts);
    assert(lts.n_acts <= max_lts_acts);
    var comp: u8 = @as(u8, 1) << @intCast(seed);
    var changed = true;
    while (changed) {
        changed = false;
        for (0..lts.n_acts) |a| {
            if ((comp & (@as(u8, 1) << @intCast(a))) == 0) continue;
            for (0..lts.n_acts) |b| {
                const bit = @as(u8, 1) << @intCast(b);
                if ((comp & bit) != 0) continue;
                if (lts.dep[a][b] or lts.dep[b][a]) {
                    comp |= bit;
                    changed = true;
                }
            }
        }
    }
    return comp;
}

fn lts_comp_succs(lts: *const Lts, s: u8, comp: u8) u8 {
    assert(s < lts.n_states);
    assert(lts.n_acts <= max_lts_acts);
    var out: u8 = 0;
    for (0..lts.n_acts) |a| {
        if ((comp & (@as(u8, 1) << @intCast(a))) != 0) out |= lts.succ[a][s];
    }
    return out;
}

const PorFlags = struct {
    check_c1: bool = true,
    check_c2: bool = true,
    check_c3: bool = true,
    use_por: bool = true,
};

fn lts_select_ample(lts: *const Lts, s: u8, visited_prefix: u8, flags: PorFlags) u8 {
    assert(s < lts.n_states);
    assert(lts.n_acts <= max_lts_acts);
    const enabled = lts_enabled_mask(lts, s);
    if (!flags.use_por or enabled == 0) return enabled;
    for (0..lts.n_acts) |seed| {
        const seed_bit = @as(u8, 1) << @intCast(seed);
        if ((enabled & seed_bit) == 0) continue;
        // C1: complete dependence component (mutant uses singleton {seed}).
        const comp = if (flags.check_c1) lts_dep_component(lts, seed) else seed_bit;
        if (comp == ((@as(u8, 1) << @intCast(lts.n_acts)) - 1)) continue;
        // C0: at least one action in component is enabled at s.
        const succs = lts_comp_succs(lts, s, comp);
        if (succs == 0) continue;
        // C2: every action in component is invisible to the invariant.
        if (flags.check_c2) {
            var inv_ok = true;
            for (0..lts.n_acts) |a| {
                if ((comp & (@as(u8, 1) << @intCast(a))) != 0 and !lts_action_invisible(lts, a)) {
                    inv_ok = false;
                    break;
                }
            }
            if (!inv_ok) continue;
        }
        // C3: strict BFS depth proviso (all successors absent from visited prefix).
        if (flags.check_c3 and (succs & visited_prefix) != 0) continue;
        return comp & enabled;
    }
    return enabled;
}

fn run_lts_bfs(lts: *const Lts, flags: PorFlags) OracleResult {
    assert(lts.n_states >= 1);
    assert(lts.n_states <= max_lts_states);
    assert(lts.n_acts >= 1);
    assert(lts.n_acts <= max_lts_acts);
    var visited: u8 = lts.init_mask;
    var frontier: u8 = lts.init_mask;
    var bad = false;
    var deadlock = false;
    var rounds: u8 = 0;
    while (frontier != 0 and rounds <= max_lts_states) : (rounds += 1) {
        const prefix = visited;
        var next_frontier: u8 = 0;
        var work = frontier;
        while (work != 0) {
            const s: u8 = @intCast(@ctz(work));
            work &= work - 1;
            if (((lts.inv_mask >> @intCast(s)) & 1) == 0) bad = true;
            const en = lts_enabled_mask(lts, s);
            if (en == 0) {
                deadlock = true;
                continue;
            }
            const ample = lts_select_ample(lts, s, prefix, flags);
            const succs = lts_comp_succs(lts, s, ample);
            next_frontier |= succs & ~visited;
        }
        visited |= next_frontier;
        frontier = next_frontier;
    }
    return .{ .bad_reached = bad, .deadlock_reached = deadlock, .visited = visited };
}

fn build_diamond_lts(rng: std.Random) Lts {
    assert(max_lts_states == 8);
    assert(max_lts_acts == 4);
    // 2x2x2 product state: bit0 = a_val, bit1 = b_val, bit2 = c_val.
    // Action 0 toggles bit0 and is independent of actions 1 and 2 across all states.
    const enable_a = rng.boolean();
    const enable_b = rng.boolean();
    const enable_c = rng.boolean();
    // Pick invariant depending only on bit1 and bit2 so action 0 stays invisible (or on all bits
    // to exercise C2 fallback).
    const inv_on_a = rng.boolean();
    const bad_bit: u8 = @as(u8, 1) << rng.intRangeAtMost(u3, 1, 7);
    const inv_mask: u8 = if (inv_on_a) ~bad_bit else blk: {
        var m: u8 = 0xff;
        for (0..8) |s| {
            if ((s & 6) == 6) m &= ~(@as(u8, 1) << @intCast(s));
        }
        break :blk m;
    };
    var lts: Lts = .{
        .n_states = 8,
        .n_acts = 3,
        .init_mask = 1 << 0,
        .inv_mask = inv_mask,
    };
    lts.dep[1][2] = true;
    lts.dep[2][1] = true;
    for (0..8) |s| {
        const su: u8 = @intCast(s);
        if (enable_a and (su & 1) == 0) {
            lts.succ[0][s] |= @as(u8, 1) << @intCast(su ^ 1);
        }
        if (enable_b and (su & 2) == 0) {
            lts.succ[1][s] |= @as(u8, 1) << @intCast(su ^ 2);
        }
        if (enable_c and (su & 2) != 0 and (su & 4) == 0) {
            lts.succ[2][s] |= @as(u8, 1) << @intCast(su ^ 4);
        }
    }
    return lts;
}

test "por oracle: certified C0-C3 preserves invariant reachability and deadlocks" {
    var prng = std.Random.DefaultPrng.init(0xC0C1_C2C3_440B_BEEF);
    const rng = prng.random();
    for (0..128) |_| {
        const lts = build_diamond_lts(rng);
        const full = run_lts_bfs(&lts, .{ .use_por = false });
        const red = run_lts_bfs(&lts, .{});
        try testing.expectEqual(full.bad_reached, red.bad_reached);
        try testing.expectEqual(full.deadlock_reached, red.deadlock_reached);
    }
}

test "por oracle: negative mutants breaking C1, C2, and C3 are caught" {
    // C1 mutant: action 0 and action 1 are dependent; action 0 cycles 0->1->0 (invisible),
    // action 1 reaches bad state 2 from state 0 (0->2). Dropping C1 picks {0} and misses 2.
    var lts_c1: Lts = .{
        .n_states = 3,
        .n_acts = 2,
        .init_mask = 1 << 0,
        .inv_mask = 0b011,
    };
    lts_c1.succ[0][0] = 1 << 1;
    lts_c1.succ[1][0] = 1 << 2;
    lts_c1.dep[0][1] = true;
    lts_c1.dep[1][0] = true;
    const c1_full = run_lts_bfs(&lts_c1, .{ .use_por = false });
    const c1_ok = run_lts_bfs(&lts_c1, .{});
    const c1_mut = run_lts_bfs(&lts_c1, .{ .check_c1 = false });
    try testing.expect(c1_full.bad_reached);
    try testing.expect(c1_ok.bad_reached);
    try testing.expect(!c1_mut.bad_reached);

    // C2 mutant: action 0 is visible (0 good -> 1 bad) and must be rejected as an invisible
    // ample action by C2.
    var lts_c2: Lts = .{
        .n_states = 2,
        .n_acts = 2,
        .init_mask = 1 << 0,
        .inv_mask = 0b01,
    };
    lts_c2.succ[0][0] = 1 << 1;
    lts_c2.succ[1][0] = 1 << 0;
    try testing.expect(!lts_action_invisible(&lts_c2, 0));
    try testing.expect(lts_action_invisible(&lts_c2, 1));
    // With C2 enabled, ample selects {1} (invisible), never {0} (visible).
    try testing.expectEqual(@as(u8, 0b10), lts_select_ample(&lts_c2, 0, 0, .{}));
    // Breaking C2 allows picking visible action 0 even though it changes the invariant!
    try testing.expectEqual(@as(u8, 0b01), lts_select_ample(&lts_c2, 0, 0, .{ .check_c2 = false }));

    // C3 mutant: action 0 is a pure self-loop 0->0 (invisible, independent of 1);
    // action 1 moves 0->1 (bad). Dropping C3 expands only {0} and misses bad state 1.
    var lts_c3: Lts = .{
        .n_states = 2,
        .n_acts = 2,
        .init_mask = 1 << 0,
        .inv_mask = 0b01,
    };
    lts_c3.succ[0][0] = 1 << 0;
    lts_c3.succ[1][0] = 1 << 1;
    const c3_full = run_lts_bfs(&lts_c3, .{ .use_por = false });
    const c3_ok = run_lts_bfs(&lts_c3, .{});
    const c3_mut = run_lts_bfs(&lts_c3, .{ .check_c3 = false });
    try testing.expect(c3_full.bad_reached);
    try testing.expect(c3_ok.bad_reached);
    try testing.expect(!c3_mut.bad_reached);
}

// ============================================================ Partial Function / Bag Bijection

test "bitpack_ir: PartialFcnLayout absent/present bijection and bag lifecycle holdout" {
    const dompool = @import("gpu_lower_dompool.zig");
    const obs_mod = @import("gpu_dom_infer_obs.zig");
    const value = @import("value.zig");
    const intern = @import("intern.zig");

    // (1) Exhaustive bijection for n_keys=3, 2-bit integer count in 0..3 (total = 3 + 6 = 9 bits).
    const layout: dompool.PartialFcnLayout = .{
        .n_keys = 3,
        .base_off = 0,
        .elem_field = .{ .offset = 0, .width = 2, .max_code = 3, .int_base = 0 },
    };
    try testing.expectEqual(@as(u16, 9), layout.total_bits());
    var seen_words = std.AutoHashMapUnmanaged(u64, void).empty;
    defer seen_words.deinit(testing.allocator);
    var raw_w: u64 = 0;
    while (raw_w < (@as(u64, 1) << 9)) : (raw_w += 1) {
        var vals: [3]u64 = undefined;
        const mask = layout.decode(raw_w, &vals) catch |err| {
            try testing.expectEqual(error.Bail, err);
            continue;
        };
        const reenc = try layout.encode(mask, &vals);
        try testing.expectEqual(raw_w, reenc);
        const gop = try seen_words.getOrPut(testing.allocator, reenc);
        try testing.expect(!gop.found_existing);
    }
    // Exactly (1 + 4)^3 = 125 valid canonical partial functions (absent + 4 present per key).
    try testing.expectEqual(@as(usize, 125), seen_words.count());

    // (2) Absent key never aliases key mapped to default value 0!
    const w_empty = try layout.encode(0b000, &.{ 0, 0, 0 });
    const w_zero_k0 = try layout.encode(0b001, &.{ int_value(0), 0, 0 });
    try testing.expect(w_empty != w_zero_k0);
    try testing.expectError(error.Bail, layout.apply(w_empty, 0));
    try testing.expectEqual(int_value(0), try layout.apply(w_zero_k0, 0));

    // (3) Non-canonical absent slot (present=0, slot!=0) must bail on decode.
    const bad_non_canon = @as(u64, 1) << 3;
    var tmp_vals: [3]u64 = undefined;
    try testing.expectError(error.Bail, layout.decode(bad_non_canon, &tmp_vals));

    // (4) Bag lifecycle: EmptyBag -> add k0 -> add k1 -> remove k0 -> shrink to empty -> reuse k0
    //     + out-of-universe key bail.
    var bag: u64 = w_empty;
    bag = try layout.combine_single(bag, 0, int_value(1));
    try testing.expectEqual(@as(u64, 0b001), layout.domain_mask(bag));
    bag = try layout.combine_single(bag, 1, int_value(2));
    try testing.expectEqual(@as(u64, 0b011), layout.domain_mask(bag));
    try testing.expectEqual(int_value(2), try layout.apply(bag, 1));
    bag = layout.restrict_remove(bag, 0);
    try testing.expectEqual(@as(u64, 0b010), layout.domain_mask(bag));
    try testing.expectError(error.Bail, layout.apply(bag, 0));
    bag = layout.restrict_remove(bag, 1);
    try testing.expectEqual(w_empty, bag);
    bag = try layout.combine_single(bag, 0, int_value(3));
    try testing.expectEqual(int_value(3), try layout.apply(bag, 0));
    try testing.expectError(error.Bail, layout.combine_single(bag, 3, int_value(1)));

    // (5) LiveObs observer packs EmptyBag, dynamic key growth, shrink-to-empty, and record promo.
    var sp: intern.StringPool = undefined;
    try sp.init_in_place(testing.allocator);
    defer sp.deinit(testing.allocator);
    var vp: value.ValuePool = undefined;
    try vp.init_in_place(testing.allocator, &sp);
    defer vp.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const agpa = arena.allocator();
    const sh = try obs_mod.new_obs(agpa);
    const k1 = try vp.mk_int(10);
    const k2 = try vp.mk_int(20);
    const v1 = try vp.mk_int(1);
    const v2 = try vp.mk_int(2);
    const empty_fcn = try vp.mk_fcn_pairs(&.{}, &.{});
    const f1 = try vp.mk_fcn_pairs(&.{k1}, &.{v1});
    const f12 = try vp.mk_fcn_pairs(&.{ k1, k2 }, &.{ v1, v2 });
    const f2 = try vp.mk_fcn_pairs(&.{k2}, &.{v2});
    try testing.expect(try obs_mod.observe_val(agpa, &vp, sh, empty_fcn));
    // In TLA+, EmptyBag ([x \in {} |-> ...]) is identical to <<>>, so it starts as empty sequence
    // and promotes to a partial function as soon as a non-empty .fcn value is observed.
    try testing.expect(sh.* == .sequence and sh.sequence.max_len == 0);
    try testing.expect(try obs_mod.observe_val(agpa, &vp, sh, f1));
    try testing.expect(sh.* == .function and sh.function.partial);
    try testing.expect(try obs_mod.observe_val(agpa, &vp, sh, f12));
    try testing.expect(!try obs_mod.observe_val(agpa, &vp, sh, f2));
    try testing.expect(!try obs_mod.observe_val(agpa, &vp, sh, empty_fcn));
    try testing.expectEqual(@as(usize, 2), sh.function.keys.len);
    const shapes = [_]*obs_mod.ObsShape{sh};
    try testing.expect(obs_mod.has_partial_fcn(&shapes));
    try testing.expect(obs_mod.obs_min_bits(sh) != null);
}
