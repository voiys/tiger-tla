//! Unit tests for `gpu_ir.zig`.

const std = @import("std");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");

const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const word_zero = gpu_ir.word_zero;
const word_empty = gpu_ir.word_empty;
const word_low_mask = gpu_ir.word_low_mask;
const word_eql = gpu_ir.word_eql;
const word_get_field = gpu_ir.word_get_field;
const word_set_field = gpu_ir.word_set_field;
const word_test_bit = gpu_ir.word_test_bit;
const word_set_bit = gpu_ir.word_set_bit;
const word_clear_bit = gpu_ir.word_clear_bit;
const word_popcount = gpu_ir.word_popcount;
const word_mix64 = gpu_ir.word_mix64;
const word_hash32 = gpu_ir.word_hash32;
const kind_bits = gpu_ir.kind_bits;
const dense_visited_max_bits = gpu_ir.dense_visited_max_bits;
const VisitedMode = gpu_ir.VisitedMode;
const dense_visited_eligible = gpu_ir.dense_visited_eligible;
const select_visited_mode = gpu_ir.select_visited_mode;
const dense_visited_words = gpu_ir.dense_visited_words;
const lower_env = gpu_ir.lower_env;
const LowerDiag = gpu_ir.LowerDiag;
const LoadedEnv = gpu_ir.LoadedEnv;

// =========================================================================
// Tests
// =========================================================================

test "WordVal field, bit, popcount and hash invariants hold across all widths" {
    const testing = std.testing;
    inline for (.{ .w32, .w64, .w128, .w256, .w512 }) |kind| {
        const offset: u32 = if (kind == .w32) 11 else if (kind == .w64) 29 else 58;
        const width: u32 = if (kind == .w32 or kind == .w64) 17 else 61;
        const raw: u64 = ir.mask64(width) ^ 0x5A5;

        const w = word_set_field(kind, word_zero, offset, width, raw);
        try testing.expectEqual(raw, word_get_field(kind, w, offset, width));
        try testing.expectEqual(@as(u64, 0), word_get_field(kind, w, 0, offset));
        try testing.expectEqual(@as(u32, @popCount(raw)), word_popcount(kind, w, word_empty(kind)));
        const cleared = word_set_field(kind, w, offset, width, 0);
        try testing.expect(word_eql(kind, cleared, word_zero));

        const bit = kind_bits(kind) - 2;
        const with_bit = word_set_bit(kind, w, bit);
        try testing.expect(word_test_bit(kind, with_bit, bit));
        try testing.expect(!word_test_bit(kind, w, bit));
        try testing.expect(word_eql(kind, w, word_clear_bit(kind, with_bit, bit)));
        try testing.expectEqual(@as(u32, @popCount(raw)) + 1, word_popcount(
            kind,
            with_bit,
            word_empty(kind),
        ));

        const low = word_low_mask(kind, bit + 1);
        try testing.expectEqual(bit + 1, word_popcount(kind, low, word_empty(kind)));
        try testing.expect(word_eql(kind, word_low_mask(kind, kind_bits(kind)), word_empty(kind)));

        const mixed = word_mix64(kind, w);
        try testing.expect(mixed != word_mix64(kind, with_bit));
        try testing.expectEqual(mixed, word_mix64(kind, word_clear_bit(kind, with_bit, bit)));
        const folded: u32 = @truncate(mixed ^ (mixed >> 32));
        try testing.expectEqual(folded, word_hash32(kind, w));
    }
    try testing.expectEqual(ir.mix64(0x1234), word_mix64(.w64, .{ 0x1234, 0, 0, 0, 0, 0, 0, 0 }));
    const lanes4: WordVal = .{ 1, 2, 3, 4, 0, 0, 0, 0 };
    try testing.expectEqual(ir.mix_words(&.{ 1, 2, 3, 4 }), word_mix64(.w256, lanes4));
}

test "lower_env lowers DieHard and bitpack example specs cleanly" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const diehard_tla =
        \\---- MODULE DieHard ----
        \\EXTENDS Naturals
        \\VARIABLES small, big
        \\TypeOK == small \in 0..3 /\ big \in 0..5
        \\Init == small = 0 /\ big = 0
        \\FillSmall == small' = 3 /\ big' = big
        \\FillBig == big' = 5 /\ small' = small
        \\EmptySmall == small' = 0 /\ big' = big
        \\EmptyBig == big' = 0 /\ small' = small
        \\SmallToBig ==
        \\    IF big + small <= 5
        \\    THEN /\ big' = big + small /\ small' = 0
        \\    ELSE /\ big' = 5 /\ small' = small - (5 - big)
        \\BigToSmall ==
        \\    IF small + big <= 3
        \\    THEN /\ small' = small + big /\ big' = 0
        \\    ELSE /\ small' = 3 /\ big' = big - (3 - small)
        \\Next == FillSmall \/ FillBig \/ EmptySmall \/ EmptyBig \/ SmallToBig \/ BigToSmall
        \\NotSolved == big /= 4
        \\====
    ;
    const diehard_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NotSolved\n";
    var loaded: LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, diehard_tla, diehard_cfg);
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expectEqual(WordKind.w32, prog.word_kind);
    try testing.expectEqual(@as(usize, 1), prog.init_states.len);
    try testing.expect(prog.action_count() > 0);
    try testing.expectEqual(@as(usize, 1), prog.invariants.len);
    try testing.expectEqualStrings("NotSolved", prog.invariants[0].name);
    try testing.expect(dense_visited_eligible(&prog));
    try testing.expectEqual(VisitedMode.dense_bitmap, select_visited_mode(&prog, false));
    try testing.expectEqual(VisitedMode.hash, select_visited_mode(&prog, true));
    try testing.expectEqual(@as(usize, 1), dense_visited_words(1));
    try testing.expectEqual(@as(usize, 1), dense_visited_words(5));
    try testing.expectEqual(@as(usize, 2), dense_visited_words(6));
    try testing.expectEqual(@as(usize, 1) << 23, dense_visited_words(dense_visited_max_bits));

    const specs = [_][]const u8{
        "examples/tlaplus-examples/transaction_commit/TCommit.tla",
        "examples/tlaplus-examples/transaction_commit/TwoPhase.tla",
        "examples/fast-suite/Commit/Commit.tla",
        "examples/fast-suite/Pipeline36/Pipeline36.tla",
        "examples/fast-suite/Queue/Queue.tla",
        "examples/fast-suite/GameOfLife/GameOfLife.tla",
        "examples/fast-suite/Philosophers/Philosophers.tla",
        "examples/tlaplus-examples/PaxosHowToWinATuringAward/MCVoting.tla",
        "examples/tlaplus-examples/transaction_commit/PaxosCommit.tla",
        "examples/tlaplus-examples/lamport_mutex/MCLamportMutex.tla",
    };
    for (specs) |spec_path| {
        std.Io.Dir.cwd().access(io, spec_path, .{}) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        };
        var file_env: LoadedEnv = undefined;
        try file_env.load_file(gpa, io, spec_path, null, &.{});
        defer file_env.deinit(gpa);
        var fdiag: LowerDiag = .{};
        var fprog = try lower_env(gpa, &file_env.env, .{}, &fdiag);
        defer fprog.deinit(gpa);
        try testing.expect(fprog.init_states.len > 0);
        try testing.expect(fprog.action_count() > 0);
        const dense_ok = fprog.hash_layout.strategy == .exact_u32 and
            fprog.total_bits <= dense_visited_max_bits;
        if (!dense_ok) try testing.expect(!dense_visited_eligible(&fprog));
        if (!dense_visited_eligible(&fprog)) {
            try testing.expectEqual(VisitedMode.hash, select_visited_mode(&fprog, false));
        }
    }

    // Store.tla lacks TypeOK bounds -> must decline cleanly with explicit diagnostic reason.
    const store_path = "examples/fast-suite/Store/Store.tla";
    if (std.Io.Dir.cwd().access(io, store_path, .{})) |_| {
        var senv: LoadedEnv = undefined;
        try senv.load_file(gpa, io, store_path, null, &.{});
        defer senv.deinit(gpa);
        var sdiag: LowerDiag = .{};
        try testing.expectError(error.GpuUnsupported, lower_env(gpa, &senv.env, .{}, &sdiag));
        try testing.expect(sdiag.reason.len > 0);
    } else |_| {}
}

fn expect_unsupported(tla: []const u8, cfg: []const u8, needle: ?[]const u8) !void {
    const gpa = std.testing.allocator;
    var env: LoadedEnv = undefined;
    try env.load_buffers(gpa, std.testing.io, tla, cfg);
    defer env.deinit(gpa);
    var diag: LowerDiag = .{};
    try std.testing.expectError(error.GpuUnsupported, lower_env(gpa, &env.env, .{}, &diag));
    try std.testing.expect(diag.reason.len > 0);
    if (needle) |s| try std.testing.expect(std.mem.indexOf(u8, diag.reason, s) != null);
}

test "gpu_ir: O(1) pre-decline on ACTION_CONSTRAINT, missing Next, extended VIEW/liveness" {
    const act_c_tla =
        \\---- MODULE ActConstr ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 3
        \\AC == x' /= x
        \\====
    ;
    try expect_unsupported(act_c_tla, "INIT Init\nNEXT Next\nACTION_CONSTRAINT AC\n", null);
    const no_next_tla = "---- MODULE NoNext ----\nVARIABLE x\nInit == x = 0\n====";
    try expect_unsupported(no_next_tla, "INIT Init\n", null);
    // Composite nested function with VIEW declines before invoking gpu_dom_infer.
    const view_tla =
        \\---- MODULE CompView ----
        \\EXTENDS Naturals
        \\VARIABLE f
        \\Init == f = [i \in 1..2 |-> [j \in 1..2 |-> 0]]
        \\Next == f' = [f EXCEPT ![1][1] = (@ + 1) % 3]
        \\TypeOK == f \in [1..2 -> [1..2 -> 0..2]]
        \\V == f[1][1]
        \\====
    ;
    try expect_unsupported(
        view_tla,
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nVIEW V\n",
        "symmetry/view",
    );
}
