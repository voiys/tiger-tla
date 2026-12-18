//! Engine-level tests for the native JIT tier (`aot`, `gpu_jit_x64`).
//!
//! These tests drive `pipeline.check_buffers` / `check_file`, so they live above the JIT
//! modules to keep `aot.zig` and `gpu_jit_x64.zig` free of `pipeline` imports.
const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");
const pipeline = @import("pipeline.zig");
const gpu_ir = @import("gpu_ir.zig");
const aot = @import("aot.zig");
const gpu_jit_a64 = @import("gpu_jit_a64.zig");
const gpu_jit_x64 = @import("gpu_jit_x64.zig");

const testing = std.testing;

fn tmp_join(gpa: std.mem.Allocator, tmp: *const testing.TmpDir, name: []const u8) ![]u8 {
    assert(tmp.sub_path.len > 0);
    assert(name.len > 0);
    return std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path, name });
}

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
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "ManyInvExcept.tla", .data = tla.written() });
    try tmp.dir.writeFile(io, .{ .sub_path = "ManyInvExcept.cfg", .data = cfg_buf.written() });
    const spec = try tmp_join(gpa, &tmp, "ManyInvExcept.tla");
    defer gpa.free(spec);
    const cfg_path = try tmp_join(gpa, &tmp, "ManyInvExcept.cfg");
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
    assert(tla.len > 0 and cfg_text.len > 0);
    assert(workers >= 1 and workers <= 8);
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "J.tla", .data = tla });
    try tmp.dir.writeFile(io, .{ .sub_path = "J.cfg", .data = cfg_text });
    const spec = try tmp_join(gpa, &tmp, "J.tla");
    defer gpa.free(spec);
    const cfg = try tmp_join(gpa, &tmp, "J.cfg");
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
        \\          /\ waiting \in Seq({"read", "write"} \times Actors)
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
