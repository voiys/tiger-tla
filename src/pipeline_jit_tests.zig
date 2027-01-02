//! Engine-level tests for the native JIT tier (`aot`, `gpu_jit_x64`).
//!
//! These tests drive `pipeline.check_buffers` / `check_file`, so they live above the JIT
//! modules to keep `aot.zig` and `gpu_jit_x64.zig` free of `pipeline` imports.
const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const aot_handoff = @import("aot_handoff.zig");
const general_bfs = @import("general_bfs.zig");
const gpu_ir = @import("gpu_ir.zig");
const gpu_jit_a64 = @import("gpu_jit_a64.zig");
const gpu_jit_x64 = @import("gpu_jit_x64.zig");
const gpu_lower = @import("gpu_lower.zig");
const live_dom_obs = @import("live_dom_obs.zig");
const pipeline = @import("pipeline.zig");
const test_support = @import("test_support.zig");
const types = @import("types.zig");

const testing = std.testing;

test "jit and bitpack: 65+ invariants with EXCEPT still catch violation at index 65" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tla: std.Io.Writer.Allocating = .init(gpa);
    defer tla.deinit();
    var cfg_buf: std.Io.Writer.Allocating = .init(gpa);
    defer cfg_buf.deinit();
    const tw = &tla.writer;
    const cw = &cfg_buf.writer;
    try tw.writeAll(
        \\---- MODULE ManyInvExcept ----
        \\EXTENDS Naturals
        \\VARIABLES x, f
        \\TypeOK == x \in 1..2 /\ f \in [1..2 -> 0..2]
        \\Init == x = 1 /\ f = [i \in 1..2 |-> 0]
        \\Next == x' = x /\ f' = [f EXCEPT ![x] = (@ + 1) % 3]
        \\Inv0 == \A i \in 1..2 : f[i] <= 2
        \\
    );
    try cw.writeAll("INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nINVARIANTS TypeOK Inv0");
    for (1..64) |i| {
        try tw.print("InvOk{d} == f[1] <= {d}\n", .{ i, i + 2 });
        try cw.print(" InvOk{d}", .{i});
    }
    try tw.writeAll("InvBad65 == f[1] < 2\n====\n");
    try cw.writeAll(" InvBad65\n");
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    try tio.write_file("ManyInvExcept.tla", tla.written());
    try tio.write_file("ManyInvExcept.cfg", cfg_buf.written());
    const spec = try tio.join(gpa, "ManyInvExcept.tla");
    defer gpa.free(spec);
    const cfg_path = try tio.join(gpa, "ManyInvExcept.cfg");
    defer gpa.free(cfg_path);
    // Default bitpack tier must catch InvBad65.
    var bp = pipeline.check_file(gpa, io, spec, cfg_path, .{ .workers = 1 });
    defer bp.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, bp.status);
    try testing.expectEqualStrings("InvBad65", bp.violated_name.?);
    // The JIT tier must never falsely pass: either trap the violation or decline except-invariants.
    if (comptime !(gpu_jit_a64.supported or gpu_jit_x64.supported)) return;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_file(gpa, io, spec, cfg_path, &.{});
    defer loaded.deinit(gpa);
    const out = try aot.try_run_jit(gpa, &loaded.env, .{ .workers = 1 });
    try testing.expect(out == .declined);
    try testing.expect(
        std.mem.indexOf(u8, out.declined, "invariant violation") != null or
            std.mem.indexOf(u8, out.declined, "except-invariants") != null,
    );
}

fn expect_jit_parity_buf(io: std.Io, tla: []const u8, cfg_text: []const u8, workers: u32) !void {
    assert(tla.len > 0);
    assert(cfg_text.len > 0);
    assert(workers >= 1);
    assert(workers <= 8);
    const gpa = testing.allocator;
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    try tio.write_file("J.tla", tla);
    try tio.write_file("J.cfg", cfg_text);
    const spec = try tio.join(gpa, "J.tla");
    defer gpa.free(spec);
    const cfg = try tio.join(gpa, "J.cfg");
    defer gpa.free(cfg);
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_file(gpa, io, spec, cfg, &.{});
    defer loaded.deinit(gpa);
    const out = try aot.try_run_jit(gpa, &loaded.env, .{ .workers = workers });
    if (out == .declined) {
        std.debug.print("unexpected JIT decline: {s}\n", .{out.declined});
        return error.TestUnexpectedResult;
    }
    var got = out.checked;
    defer got.deinit(gpa);
    var ref = pipeline.check_file(
        gpa,
        io,
        spec,
        cfg,
        .{ .workers = 1, .tier_mode = .force_general },
    );
    defer ref.deinit(gpa);
    try testing.expectEqual(ref.status, got.status);
    try testing.expectEqual(ref.distinct, got.distinct);
    try testing.expectEqual(ref.generated, got.generated);
    try testing.expectEqual(ref.depth, got.depth);
    try testing.expectEqual(ref.init_distinct, got.init_distinct);
    try testing.expectEqual(ref.init_generated, got.init_generated);
}

test "jit: small-group symmetry parity |S|=2,3,4, non-symmetric inv, and SYMMETRY+VIEW bail" {
    if (comptime !(gpu_jit_a64.supported or gpu_jit_x64.supported)) return error.SkipZigTest;
    const io = testing.io;
    const gpa = testing.allocator;
    const sym_tla =
        \\---- MODULE J ----
        \\EXTENDS Naturals, Sequences, TLC
        \\CONSTANTS N
        \\VARIABLES ldr, seen, f, q
        \\Sym == Permutations(N)
        \\Init == ldr \in N /\ seen = {ldr} /\ f = [n \in N |-> 0] /\ q = <<>>
        \\Next ==
        \\  \/ \E n \in N : ldr' = n /\ seen' = seen \cup {n}
        \\                  /\ f' = [f EXCEPT ![n] = (@ + 1) % 2]
        \\                  /\ q' = IF Len(q) < 2 THEN Append(q, n) ELSE Tail(q)
        \\  \/ (Len(q) > 0 /\ ldr' = Head(q) /\ seen' = seen /\ f' = f /\ q' = Tail(q))
        \\TypeOK == ldr \in N /\ seen \subseteq N /\ f \in [N -> 0..1]
        \\          /\ q \in Seq(N) /\ Len(q) <= 2
        \\====
    ;
    const cfgs = [_][]const u8{
        "CONSTANTS N = {n1, n2}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nSYMMETRY Sym\n",
        "CONSTANTS N = {n1, n2, n3}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nSYMMETRY Sym\n",
        "CONSTANTS N = {n1, n2, n3, n4}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nSYMMETRY Sym\n",
    };
    for (cfgs) |c| {
        try expect_jit_parity_buf(io, sym_tla, c, 1);
        try expect_jit_parity_buf(io, sym_tla, c, 4);
    }

    // Non-symmetric invariant violated on a non-canonical initial state must be caught.
    const nonsym_tla =
        \\---- MODULE NonSymInv ----
        \\EXTENDS TLC
        \\CONSTANTS N, bad
        \\VARIABLE x
        \\Sym == Permutations(N)
        \\Init == x = bad
        \\Next == \E n \in N : x' = n
        \\TypeOK == x \in N
        \\NotBad == x /= bad
        \\====
    ;
    var loaded_ns: gpu_ir.LoadedEnv = undefined;
    try loaded_ns.load_buffers(
        gpa,
        io,
        nonsym_tla,
        "CONSTANTS N = {n1, n2, n3}\nbad = n3\nINIT Init\nNEXT Next\n" ++
            "INVARIANTS TypeOK NotBad\nSYMMETRY Sym\n",
    );
    defer loaded_ns.deinit(gpa);
    const out_ns = try aot.try_run_jit(gpa, &loaded_ns.env, .{ .workers = 1 });
    try testing.expect(out_ns == .declined);
    try testing.expect(std.mem.indexOf(u8, out_ns.declined, "invariant violation") != null);

    // SYMMETRY + VIEW must decline cleanly.
    const sv_tla =
        \\---- MODULE J ----
        \\EXTENDS Naturals, Sequences, TLC
        \\CONSTANTS N
        \\VARIABLES ldr, seen, f, q
        \\Sym == Permutations(N)
        \\V == ldr
        \\Init == ldr \in N /\ seen = {ldr} /\ f = [n \in N |-> 0] /\ q = <<>>
        \\Next == \E n \in N : ldr' = n /\ seen' = seen \cup {n}
        \\        /\ f' = [f EXCEPT ![n] = (@ + 1) % 2] /\ q' = q
        \\TypeOK == ldr \in N /\ seen \subseteq N /\ f \in [N -> 0..1]
        \\          /\ q \in Seq(N) /\ Len(q) <= 2
        \\====
    ;
    var loaded_sv: gpu_ir.LoadedEnv = undefined;
    try loaded_sv.load_buffers(
        gpa,
        io,
        sv_tla,
        "CONSTANTS N = {n1, n2}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nSYMMETRY Sym\nVIEW V\n",
    );
    defer loaded_sv.deinit(gpa);
    const out_sv = try aot.try_run_jit(gpa, &loaded_sv.env, .{ .workers = 1 });
    try testing.expect(out_sv == .declined);
    try testing.expect(std.mem.indexOf(u8, out_sv.declined, "VIEW") != null);
}

test "jit: ReadersWriters sequence and exact witness count parity vs general BFS" {
    if (comptime !(gpu_jit_a64.supported or gpu_jit_x64.supported)) return error.SkipZigTest;
    const io = testing.io;
    const rw_tla =
        \\---- MODULE J ----
        \\EXTENDS FiniteSets, Naturals, Sequences
        \\VARIABLES readers, writers, waiting
        \\Actors == 1..2
        \\ToSet(s) == { s[i] : i \in DOMAIN s }
        \\read(s) == s[1] = "read"
        \\write(s) == s[1] = "write"
        \\WaitingToRead == { p[2] : p \in ToSet(SelectSeq(waiting, read)) }
        \\WaitingToWrite == { p[2] : p \in ToSet(SelectSeq(waiting, write)) }
        \\TryRead(a) == a \notin WaitingToRead /\ waiting' = Append(waiting, <<"read", a>>)
        \\              /\ UNCHANGED <<readers, writers>>
        \\TryWrite(a) == a \notin WaitingToWrite /\ waiting' = Append(waiting, <<"write", a>>)
        \\               /\ UNCHANGED <<readers, writers>>
        \\ReadOrWrite ==
        \\  /\ waiting /= <<>> /\ writers = {}
        \\  /\ LET pair == Head(waiting)
        \\         actor == pair[2]
        \\     IN CASE pair[1] = "read" ->
        \\               (readers' = readers \cup {actor} /\ waiting' = Tail(waiting)
        \\                /\ UNCHANGED writers)
        \\          [] pair[1] = "write" ->
        \\               (readers = {} /\ writers' = writers \cup {actor}
        \\                /\ waiting' = Tail(waiting) /\ UNCHANGED readers)
        \\Stop == \E a \in readers \cup writers :
        \\  IF a \in readers THEN readers' = readers \ {a} /\ UNCHANGED <<writers, waiting>>
        \\  ELSE writers' = writers \ {a} /\ UNCHANGED <<readers, waiting>>
        \\Init == readers = {} /\ writers = {} /\ waiting = <<>>
        \\Next == (\E a \in Actors : TryRead(a)) \/ (\E a \in Actors : TryWrite(a))
        \\        \/ ReadOrWrite \/ Stop
        \\TypeOK == readers \subseteq Actors /\ writers \subseteq Actors
        \\          /\ waiting \in Seq({"read", "write"} \times Actors) /\ Len(waiting) <= 4
        \\Safety == ~(readers /= {} /\ writers /= {}) /\ Cardinality(writers) <= 1
        \\====
    ;
    try expect_jit_parity_buf(
        io,
        rw_tla,
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Safety\n",
        1,
    );
    try expect_jit_parity_buf(
        io,
        rw_tla,
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Safety\n",
        4,
    );
    // Unbounded waiting sequence runs cleanly through native flying start auto-tier.
    const gpa = testing.allocator;
    const needle = " /\\ Len(waiting) <= 4";
    const pos = std.mem.indexOf(u8, rw_tla, needle).?;
    const rw_unbounded = try std.mem.concat(
        gpa,
        u8,
        &.{ rw_tla[0..pos], rw_tla[pos + needle.len ..] },
    );
    defer gpa.free(rw_unbounded);
    const rw_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Safety\n";
    var rw_auto = try expect_auto_matches_general(rw_unbounded, rw_cfg, .ok, null);
    defer rw_auto.deinit(gpa);

    // Implied disjunction witness parity + dynamic SubSeq/cat + sentinel-safe rec.field + f[a,b].
    const ext_tla =
        \\---- MODULE J ----
        \\EXTENDS Naturals, Sequences, TLC
        \\CONSTANTS N, NoRec
        \\VARIABLES ldr, link, log, lease, c
        \\Recs == [n: N, k: 1..2]
        \\Sym == Permutations(N)
        \\Init == ldr \in N /\ link = [a, b \in N |-> TRUE]
        \\        /\ log = [n \in N |-> [i \in 1..2 |-> n]]
        \\        /\ lease = NoRec /\ c = 1
        \\Next ==
        \\  \/ /\ lease /= NoRec => (lease.k <= c \/ (link[ldr, lease.n] /\ lease.k <= 2))
        \\     /\ lease' = [n |-> ldr, k |-> c]
        \\     /\ c' = IF c < 2 THEN c + 1 ELSE 1
        \\     /\ log' = [log EXCEPT ![ldr] = SubSeq(@, 1, c - 1) \o SubSeq(@, c, Len(@))]
        \\     /\ UNCHANGED <<ldr, link>>
        \\  \/ /\ \E n \in N : ldr' = n /\ UNCHANGED <<link, log, lease, c>>
        \\TypeOK == ldr \in N /\ link \in [N \X N -> BOOLEAN]
        \\          /\ log \in [N -> UNION {{<<>>}, [1..1 -> N], [1..2 -> N]}]
        \\          /\ lease \in Recs \cup {NoRec} /\ c \in 1..2
        \\====
    ;
    const ext_cfg =
        "CONSTANTS N = {n1, n2}\nNoRec = NoRec\nINIT Init\nNEXT Next\n" ++
        "INVARIANT TypeOK\nSYMMETRY Sym\n";
    try expect_jit_parity_buf(io, ext_tla, ext_cfg, 1);
    try expect_jit_parity_buf(io, ext_tla, ext_cfg, 4);
}

test "jit: high-action host-runtime budget declines while high-action pure promotes" {
    if (comptime !(gpu_jit_a64.supported or gpu_jit_x64.supported)) return error.SkipZigTest;
    const io = testing.io;
    const gpa = testing.allocator;
    var pure_buf: std.Io.Writer.Allocating = .init(gpa);
    defer pure_buf.deinit();
    var host_buf: std.Io.Writer.Allocating = .init(gpa);
    defer host_buf.deinit();
    const header =
        \\---- MODULE J ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\RECURSIVE RecAdd(_)
        \\RecAdd(n) == IF n = 0 THEN 0 ELSE RecAdd(n - 1) + 1
        \\TypeOK == x \in 0..27 /\ y \in 0..2
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\
    ;
    try pure_buf.writer.writeAll(header);
    try host_buf.writer.writeAll(header);
    for (0..28) |i| {
        try pure_buf.writer.print(
            "  \\/ (x = {d} /\\ x' = {d} /\\ UNCHANGED y)\n",
            .{ i, (i + 1) % 28 },
        );
        if (i == 0) {
            try host_buf.writer.writeAll(
                "  \\/ (x = 0 /\\ x' = 1 /\\ y' = RecAdd(y))\n",
            );
        } else {
            try host_buf.writer.print(
                "  \\/ (x = {d} /\\ x' = {d} /\\ UNCHANGED y)\n",
                .{ i, (i + 1) % 28 },
            );
        }
    }
    try pure_buf.writer.writeAll("====\n");
    try host_buf.writer.writeAll("====\n");
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    try expect_jit_parity_buf(io, pure_buf.written(), cfg, 1);
    var loaded_h: gpu_ir.LoadedEnv = undefined;
    try loaded_h.load_buffers(gpa, io, host_buf.written(), cfg);
    defer loaded_h.deinit(gpa);
    const out_h = try aot.try_run_jit(gpa, &loaded_h.env, .{ .workers = 1 });
    try testing.expect(out_h == .declined);
    try testing.expect(std.mem.indexOf(u8, out_h.declined, "budget") != null);
}

fn check_parity(
    tla_src: []const u8,
    cfg_src: []const u8,
    expect_status: types.CheckStatus,
) !void {
    assert(tla_src.len > 0);
    assert(cfg_src.len > 0);
    const gpa = std.testing.allocator;
    var io_t: std.Io.Threaded = .init_single_threaded;
    defer io_t.deinit();
    var res_auto = pipeline.check_buffers(gpa, io_t.io(), tla_src, cfg_src, .{
        .workers = 1,
        .tier_mode = .auto,
    });
    defer res_auto.deinit(gpa);
    var res_gen = pipeline.check_buffers(gpa, io_t.io(), tla_src, cfg_src, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer res_gen.deinit(gpa);
    try std.testing.expectEqual(expect_status, res_auto.status);
    try std.testing.expectEqual(res_gen.status, res_auto.status);
    try std.testing.expectEqual(res_gen.distinct, res_auto.distinct);
    try std.testing.expectEqual(res_gen.generated, res_auto.generated);
    try std.testing.expectEqual(res_gen.depth, res_auto.depth);
}

test "gpu_jit_x64: composite witness multiplicity parity" {
    const tla =
        \\---- MODULE JitWitness ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES f, s
        \\Init == f = [k \in {1, 2} |-> 0] /\ s = {}
        \\Next ==
        \\  \/ /\ \E x \in {1, 2, 3} : x > f[1]
        \\     /\ f' = [f EXCEPT ![1] = IF f[1] < 2 THEN f[1] + 1 ELSE 0]
        \\     /\ s' = s \cup {f[1]}
        \\  \/ /\ f' = [f EXCEPT ![2] = IF f[2] < 2 THEN f[2] + 1 ELSE 0]
        \\     /\ UNCHANGED s
        \\Inv == f[1] \in 0..2 /\ f[2] \in 0..2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_parity(tla, cfg, .ok);
}

test "gpu_jit_x64: mixed-mode RECURSIVE host region parity" {
    const tla =
        \\---- MODULE JitHostRec ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES x, log
        \\RECURSIVE SumTo(_)
        \\SumTo(n) == IF n <= 0 THEN 0 ELSE n + SumTo(n - 1)
        \\Init == x = 0 /\ log = <<>>
        \\Next ==
        \\  /\ x < 4
        \\  /\ x' = x + 1
        \\  /\ log' = IF x > 1 THEN <<SumTo(x)>> ELSE log
        \\Inv == Len(log) <= 1 /\ (Len(log) = 1 => log[1] <= 6)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    try check_parity(tla, cfg, .ok);
}

test "gpu_jit_x64: invariant violation and deadlock fallback" {
    const tla_inv =
        \\---- MODULE JitInvFail ----
        \\EXTENDS Integers
        \\VARIABLES f
        \\Init == f = [k \in {1, 2} |-> 0]
        \\Next == f' = [f EXCEPT ![1] = (f[1] + 1) % 4]
        \\Bad == f[1] < 3
        \\====
    ;
    try check_parity(tla_inv, "INIT Init\nNEXT Next\nINVARIANT Bad\n", .invariant);

    const tla_dl =
        \\---- MODULE JitDeadlock ----
        \\EXTENDS Integers
        \\VARIABLES f
        \\Init == f = [k \in {1, 2} |-> 0]
        \\Next == f[1] < 2 /\ f' = [f EXCEPT ![1] = f[1] + 1]
        \\====
    ;
    try check_parity(tla_dl, "INIT Init\nNEXT Next\n", .deadlock);
}

test "gpu_jit_x64: StateConstraint filtering parity" {
    const tla =
        \\---- MODULE JitCons ----
        \\EXTENDS Integers
        \\VARIABLES f
        \\Init == f = [k \in {1, 2} |-> 0]
        \\Next == \E k \in {1, 2} : f' = [f EXCEPT ![k] = f[k] + 1]
        \\Cons == f[1] <= 3 /\ f[2] <= 3
        \\Inv == f[1] + f[2] <= 7
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCONSTRAINT Cons\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    try check_parity(tla, cfg, .ok);
}

fn run_handoff_test(
    tla: []const u8,
    cfg: []const u8,
    upgrade_at: u64,
    opts: types.CheckOptions,
) !struct { res: types.CheckResult, declined: ?[]const u8 } {
    const gpa = testing.allocator;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, testing.io, tla, cfg);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    const out = try gpu_lower.try_lower_extended_mode(gpa, &loaded.env, opts, &diag, .{
        .allow_prerun = false,
        .want_plan = true,
    });
    const plan = switch (out) {
        .needs_obs => |p| p.?,
        .ok => return error.TestUnexpectedResult,
    };
    var hctx: aot_handoff.HandoffCtx = .{ .gpa = gpa, .env = &loaded.env, .opts = opts };
    var obs = try live_dom_obs.LiveObs.init(gpa, &loaded.env, plan, .{
        .upgrade_at_steps = upgrade_at,
        .promote_ctx = &hctx,
        .promote_fn = aot_handoff.promote_callback,
    });
    defer obs.deinit();
    const res = try general_bfs.run_general_bfs_with_obs(gpa, &loaded.env, opts, null, null, &obs);
    return .{ .res = res, .declined = obs.promoted_declined };
}

fn expect_auto_matches_general(
    tla: []const u8,
    cfg: []const u8,
    want_status: types.CheckStatus,
    want_jit: ?bool,
) !types.CheckResult {
    const gpa = testing.allocator;
    const io = testing.io;
    const gen_opts: types.CheckOptions = .{ .tier_mode = .force_general };
    var ref = pipeline.check_buffers(gpa, io, tla, cfg, gen_opts);
    defer ref.deinit(gpa);
    var auto_r = pipeline.check_buffers(gpa, io, tla, cfg, .{});
    errdefer auto_r.deinit(gpa);
    try testing.expectEqual(want_status, ref.status);
    try testing.expectEqual(ref.status, auto_r.status);
    try testing.expectEqual(ref.distinct, auto_r.distinct);
    try testing.expectEqual(ref.generated, auto_r.generated);
    try testing.expectEqual(ref.depth, auto_r.depth);
    if (want_status == .invariant) {
        try testing.expectEqualStrings(ref.violated_name.?, auto_r.violated_name.?);
    }
    if (want_jit) |wj| try testing.expectEqual(wj, auto_r.used_jit);
    return auto_r;
}

test "flying start: tiny static uses JIT; tiny inferred stays general; medium promotes" {
    if (comptime !(gpu_jit_a64.supported or gpu_jit_x64.supported)) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;
    // Tiny static pure spec runs directly on JIT in auto tier.
    const tiny_static =
        \\---- MODULE TinyStatic ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 8
        \\TypeOK == x \in 0..7
        \\====
    ;
    const ts_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var r_ts = pipeline.check_buffers(gpa, io, tiny_static, ts_cfg, .{});
    defer r_ts.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r_ts.status);
    try testing.expect(r_ts.used_jit);
    try testing.expectEqual(@as(u64, 8), r_ts.distinct);

    // Tiny inferred spec finishes in general without prerun or JIT compile.
    const tiny_inf =
        \\---- MODULE TinyInf ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 10 /\ x' = x + 1
        \\====
    ;
    const cfg_ti = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var r_ti = pipeline.check_buffers(gpa, io, tiny_inf, cfg_ti, .{});
    defer r_ti.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r_ti.status);
    try testing.expect(!r_ti.used_jit);
    try testing.expectEqual(@as(u64, 11), r_ti.distinct);

    // Medium inferred spec promotes at exact BFS level boundary with full parity.
    const med_tla =
        \\---- MODULE MedInf ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c, d
        \\Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0
        \\Next ==
        \\  \/ (a < 9 /\ a' = a + 1 /\ UNCHANGED <<b, c, d>>)
        \\  \/ (b < 9 /\ b' = b + 1 /\ UNCHANGED <<a, c, d>>)
        \\  \/ (c < 9 /\ c' = c + 1 /\ UNCHANGED <<a, b, d>>)
        \\  \/ (d < 9 /\ d' = d + 1 /\ UNCHANGED <<a, b, c>>)
        \\====
    ;
    const med_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var auto_r = try expect_auto_matches_general(med_tla, med_cfg, .ok, true);
    defer auto_r.deinit(gpa);
    try testing.expect(auto_r.used_bitpack);

    var forced = try run_handoff_test(med_tla, med_cfg, 10, .{ .check_deadlock = false });
    defer forced.res.deinit(gpa);
    try testing.expect(forced.declined == null);
    try testing.expect(forced.res.used_jit);
    try testing.expectEqual(auto_r.distinct, forced.res.distinct);
    try testing.expectEqual(auto_r.generated, forced.res.generated);
    try testing.expectEqual(auto_r.depth, forced.res.depth);
    try testing.expectEqual(auto_r.outdegree.max, forced.res.outdegree.max);
    try testing.expectEqual(auto_r.outdegree.min, forced.res.outdegree.min);
}

test "flying start: speculative overflow bails without loop and shallow inv fails pre-promote" {
    if (comptime !(gpu_jit_a64.supported or gpu_jit_x64.supported)) return error.SkipZigTest;
    const gpa = testing.allocator;

    // Spec stays within `x \in 0..1` while `a` expands past promotion, then jumps to `x = 100`
    // (past `int_headroom = 16`), causing JIT `status_bail` -> clean retry in general.
    const bail_tla =
        \\---- MODULE SpecBail ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, x
        \\Init == a = 0 /\ b = 0 /\ x = 0
        \\Next ==
        \\  \/ (a < 14 /\ a' = a + 1 /\ UNCHANGED <<b, x>>)
        \\  \/ (b < 14 /\ b' = b + 1 /\ UNCHANGED <<a, x>>)
        \\  \/ (a = 14 /\ b = 14 /\ x = 0 /\ x' = 100 /\ UNCHANGED <<a, b>>)
        \\Inv == x < 50
        \\====
    ;
    const bail_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var auto_b = try expect_auto_matches_general(bail_tla, bail_cfg, .invariant, false);
    defer auto_b.deinit(gpa);

    // Direct handoff proof that `status_bail` actually fired and declined cleanly.
    var bh = try run_handoff_test(bail_tla, bail_cfg, 10, .{ .check_deadlock = false });
    defer bh.res.deinit(gpa);
    try testing.expect(bh.declined != null);

    // Shallow invariant violation caught in general_bfs before promotion.
    const shallow_tla =
        \\---- MODULE ShallowInv ----
        \\EXTENDS Naturals
        \\VARIABLES a, b
        \\Init == a = 0 /\ b = 0
        \\Next ==
        \\  \/ (a < 20 /\ a' = a + 1 /\ UNCHANGED b)
        \\  \/ (b < 20 /\ b' = b + 1 /\ UNCHANGED a)
        \\Inv == a < 2
        \\====
    ;
    const shallow_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var auto_s = try expect_auto_matches_general(shallow_tla, shallow_cfg, .invariant, false);
    defer auto_s.deinit(gpa);
}

test "flying start: SYMMETRY+CONSTRAINT handoff parity, collision bail, SYMMETRY+VIEW decline" {
    if (comptime !(gpu_jit_a64.supported or gpu_jit_x64.supported)) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;
    const sc_tla =
        \\---- MODULE SymConsHandoff ----
        \\EXTENDS Naturals, TLC
        \\CONSTANT N
        \\VARIABLES who, a, b
        \\Sym == Permutations(N)
        \\Init == who \in N /\ a = 0 /\ b = 0
        \\Next ==
        \\  \/ (who' = who /\ a' = a + 1 /\ UNCHANGED b)
        \\  \/ (who' = who /\ b' = b + 1 /\ UNCHANGED a)
        \\  \/ (\E n \in N : who' = n /\ UNCHANGED <<a, b>>)
        \\Cons == a <= 12 /\ b <= 12
        \\====
    ;
    const sc_cfg = "CONSTANT N = {n1, n2, n3}\nINIT Init\nNEXT Next\nCONSTRAINT Cons\n" ++
        "SYMMETRY Sym\nCHECK_DEADLOCK FALSE\n";
    var ref = pipeline.check_buffers(gpa, io, sc_tla, sc_cfg, .{ .tier_mode = .force_general });
    defer ref.deinit(gpa);
    var ho = try run_handoff_test(sc_tla, sc_cfg, 10, .{ .check_deadlock = false });
    defer ho.res.deinit(gpa);
    try testing.expect(ho.declined == null);
    try testing.expect(ho.res.used_jit);
    try testing.expectEqual(ref.status, ho.res.status);
    try testing.expectEqual(ref.distinct, ho.res.distinct);
    try testing.expectEqual(ref.generated, ho.res.generated);
    try testing.expectEqual(ref.depth, ho.res.depth);

    // SYMMETRY + VIEW must decline upfront without arming live_obs (orbit collision tested
    // directly in `aot_handoff.zig`).
    const sv_tla =
        \\---- MODULE SymViewDecline ----
        \\EXTENDS TLC
        \\CONSTANT N
        \\VARIABLE x
        \\Sym == Permutations(N)
        \\V == x
        \\Init == x \in N
        \\Next == \E n \in N : x' = n
        \\====
    ;
    var sv_env: gpu_ir.LoadedEnv = undefined;
    try sv_env.load_buffers(
        gpa,
        io,
        sv_tla,
        "CONSTANT N = {n1, n2}\nINIT Init\nNEXT Next\nSYMMETRY Sym\nVIEW V\n",
    );
    defer sv_env.deinit(gpa);
    const sv_out = try aot_handoff.try_run_static(gpa, &sv_env.env, .{}, true);
    try testing.expect(sv_out == .declined);
    try testing.expect(std.mem.indexOf(u8, sv_out.declined, "SYMMETRY + VIEW") != null);
}

test "flying start audit: Repro1 packed restart on last state of level" {
    const gpa = testing.allocator;
    const io = testing.io;
    const repro1_tla =
        \\---- MODULE Repro1 ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, x, ok
        \\TypeOK == x \in {[f |-> 0, h |-> 0], [g |-> 1, h |-> 0]}
        \\Init == a = 0 /\ b = 0 /\ x = [f |-> 0, h |-> 0] /\ ok = 0
        \\Next ==
        \\  \/ (a = 0 /\ a' = 1 /\ b' \in 0..300 /\ x' = x /\ ok' = 0)
        \\  \/ (a = 1 /\ b < 300 /\ (\E k \in 0..500 : k = b + 200 /\ k * 2 > 0)
        \\      /\ a' = 1 /\ b' = b /\ x' = x /\ ok' = 0)
        \\  \/ (a = 1 /\ b = 300 /\ a' = 2 /\ b' = 0 /\ x' = x /\ ok' = 0)
        \\  \/ (a = 1 /\ b = 300 /\ a' = 1 /\ b' = 300 /\ x' = [g |-> 1, h |-> 0] /\ ok' = 0)
        \\  \/ (a = 2 /\ a' = 2 /\ b' = 0 /\ x' = x /\ ok' = 1)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    var ref = pipeline.check_buffers(gpa, io, repro1_tla, cfg, .{ .tier_mode = .force_general });
    defer ref.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ref.status);
    try testing.expectEqual(@as(u64, 610), ref.generated);
    try testing.expectEqual(@as(u64, 307), ref.distinct);
    try testing.expectEqual(@as(u32, 5), ref.depth);
    var auto_r = pipeline.check_buffers(gpa, io, repro1_tla, cfg, .{ .tier_mode = .auto });
    defer auto_r.deinit(gpa);
    try testing.expectEqual(ref.status, auto_r.status);
    try testing.expectEqual(ref.generated, auto_r.generated);
    try testing.expectEqual(ref.distinct, auto_r.distinct);
    try testing.expectEqual(ref.depth, auto_r.depth);
    // Record shape changes ([f, h] -> [g, h]) on the last state of the level, so bitpack
    // must decline loudly after unpacked restart instead of promoting a broken snapshot.
    var bp_r = pipeline.check_buffers(gpa, io, repro1_tla, cfg, .{ .tier_mode = .force_bitpack });
    defer bp_r.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, bp_r.status);
    try testing.expect(std.mem.indexOf(u8, bp_r.message.?, "declined") != null);
}

test "flying start audit: Repro2, 65-field promote_obs_ids, and Repro4 Init PrintT" {
    const gpa = testing.allocator;
    const io = testing.io;
    // Repro2: --tier compare with disabled cmp_obs must not panic or read stale scratch IDs.
    const r2_tla =
        \\---- MODULE Repro2 ----
        \\EXTENDS Naturals
        \\CONSTANT NULL
        \\VARIABLE v
        \\Init == v = [a |-> 0, b |-> 1000000]
        \\Next == v = [a |-> 0, b |-> 1000000] /\ v' = [a |-> TRUE, b |-> NULL]
        \\====
    ;
    const r2_cfg = "CONSTANT NULL = NULL\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var r2_ref = pipeline.check_buffers(
        gpa,
        io,
        r2_tla,
        r2_cfg,
        .{ .tier_mode = .force_general },
    );
    defer r2_ref.deinit(gpa);
    var r2 = pipeline.check_buffers(gpa, io, r2_tla, r2_cfg, .{ .tier_mode = .compare_tiers });
    defer r2.deinit(gpa);
    try testing.expectEqual(r2_ref.status, r2.status);
    try testing.expectEqual(types.CheckStatus.runtime_error, r2.status);
    try testing.expectEqual(@as(u64, 2), r2.distinct);
    // Non-erroring variant: disabled cmp_obs skips JIT cleanly and reports .ok.
    const r2_ok_tla =
        \\---- MODULE Repro2Ok ----
        \\EXTENDS Naturals
        \\CONSTANT NULL
        \\VARIABLES step, v
        \\Init == step = 0 /\ v = [a |-> 0, b |-> 1000000]
        \\Next == step = 0 /\ step' = 1 /\ v' = [a |-> TRUE, b |-> NULL]
        \\====
    ;
    var r2_ok = pipeline.check_buffers(
        gpa,
        io,
        r2_ok_tla,
        r2_cfg,
        .{ .tier_mode = .compare_tiers },
    );
    defer r2_ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r2_ok.status);
    try testing.expectEqual(@as(u64, 2), r2_ok.distinct);

    // Repro2-65field: field f64 past 64 slots must still be promoted by promote_obs_ids.
    var b65: std.Io.Writer.Allocating = .init(gpa);
    defer b65.deinit();
    try b65.writer.writeAll(
        "---- MODULE Repro2F65 ----\nEXTENDS Naturals\nCONSTANT NULL\nVARIABLES step, r\n" ++
            "Init == step = 0 /\\ r = [",
    );
    for (0..64) |i| try b65.writer.print("f{d:0>2} |-> 0, ", .{i});
    try b65.writer.writeAll(
        "f64 |-> 1000000]\n" ++
            "Next == (step = 0 /\\ step' = 1 /\\ r' = [r EXCEPT !.f64 = NULL])\n" ++
            "     \\/ (step = 1 /\\ step' = 2 /\\ r' = [r EXCEPT !.f64 = 1000001])\n====\n",
    );
    inline for ([_]types.TierMode{ .auto, .compare_tiers }) |mode| {
        var g65 = pipeline.check_buffers(gpa, io, b65.written(), r2_cfg, .{ .tier_mode = mode });
        defer g65.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, g65.status);
        try testing.expectEqual(@as(u64, 3), g65.generated);
        try testing.expectEqual(@as(u64, 3), g65.distinct);
        try testing.expectEqual(@as(u32, 3), g65.depth);
    }
}

test "flying start audit: Repro4 impure PrintT in Init declines static and runs once" {
    const gpa = testing.allocator;
    const io = testing.io;
    const r4_tla =
        \\---- MODULE Repro4 ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == PrintT("INIT_MARKER") /\ x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\====
    ;
    const r4_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var env4: gpu_ir.LoadedEnv = undefined;
    try env4.load_buffers(gpa, io, r4_tla, r4_cfg);
    defer env4.deinit(gpa);
    env4.env.ctx.echo = false;
    const opts4: types.CheckOptions = .{ .check_deadlock = false, .tier_mode = .auto };
    const st4 = try aot_handoff.try_run_static(gpa, &env4.env, opts4, true);
    try testing.expect(st4 == .declined);
    try testing.expect(std.mem.indexOf(u8, st4.declined, "impure") != null);
    var en_map = @import("pipeline_live_lower.zig").EnabledMap.empty;
    defer en_map.deinit(gpa);
    var out4 = try @import("pipeline_search.zig").search(.{
        .gpa = gpa,
        .io = io,
        .env = &env4.env,
        .enabled = &en_map,
        .opts = opts4,
    });
    defer out4.result.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, out4.result.status);
    try testing.expectEqual(
        @as(usize, 1),
        std.mem.count(u8, env4.env.ctx.print_log.items, "INIT_MARKER"),
    );
}

test "plan: >511-bit spec declines JIT cleanly and succeeds via general hybrid compare" {
    const gpa = testing.allocator;
    const io = testing.io;
    // Two 300-bit subset variables (600 bits > 511-bit JIT word limit) toggled deterministically.
    const big_tla =
        \\---- MODULE Wide511 ----
        \\EXTENDS Naturals
        \\VARIABLES a, b
        \\Univ == 1..300
        \\TypeOK == a \in SUBSET Univ /\ b \in SUBSET Univ
        \\Init == a = {} /\ b = {}
        \\Next ==
        \\  \/ (a = {} /\ a' = {1} /\ b' = b)
        \\  \/ (a = {1} /\ b = {} /\ a' = a /\ b' = {1})
        \\  \/ (a = {1} /\ b = {1} /\ a' = {} /\ b' = {})
        \\Inv == ~(a = {1} /\ b = {2})
        \\InvBad == ~(a = {1} /\ b = {1})
        \\====
    ;
    const ok_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nINVARIANTS TypeOK Inv\n";
    const bad_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nINVARIANTS TypeOK InvBad\n";

    for ([_]types.TierMode{ .auto, .compare_tiers }) |mode| {
        var r = pipeline.check_buffers(gpa, io, big_tla, ok_cfg, .{
            .workers = 1,
            .tier_mode = mode,
        });
        defer r.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, r.status);
        try testing.expectEqual(@as(u64, 3), r.distinct);
        try testing.expectEqual(@as(u64, 4), r.generated);
        if (mode == .auto) {
            try testing.expect(!r.used_jit);
            try testing.expect(r.jit_decline_reason != null);
        } else {
            try testing.expect(!r.used_bitpack);
        }
    }

    var bad_res = pipeline.check_buffers(gpa, io, big_tla, bad_cfg, .{
        .workers = 1,
        .tier_mode = .auto,
    });
    defer bad_res.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, bad_res.status);
    try testing.expectEqualStrings("InvBad", bad_res.violated_name.?);
}
