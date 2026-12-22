//! Unit and lowering tests for `gpu_lower.zig` (part B: CASE bail, witness, symmetry, budgets).

const gpu_ir = @import("gpu_ir.zig");
const gpu_sim = @import("gpu_sim.zig");
const jrt = @import("gpu_jit_rt.zig");
const lower = @import("gpu_lower.zig");
const std = @import("std");

const LowerDiag = gpu_ir.LowerDiag;
const DomPool = lower.DomPool;
const VarLayoutInfo = lower.VarLayoutInfo;
const record_seq_cap = lower.record_seq_cap;
const try_lower_extended = lower.try_lower_extended;
const try_lower_extended_with_sym = lower.try_lower_extended_with_sym;

test "gpu_lower: CASE without OTHER emits immediate bail, seq cap >64 bails, has_at in CASE/LET" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    var diag: LowerDiag = .{};

    // P0 #4a: `(CASE x = 1 -> x' = 1) /\ (y = 2)` at `x=0, y=0` must runtime_bail.
    const c1_tla =
        \\---- MODULE CaseBailBeforeLaterGuard ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == (CASE x = 1 -> x' = 1) /\ (y = 2) /\ UNCHANGED y
        \\TypeOK == x \in 0..1 /\ y \in 0..2
        \\====
    ;
    var env_c1: gpu_ir.LoadedEnv = undefined;
    try env_c1.load_buffers(gpa, io, c1_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_c1.deinit(gpa);
    var prog_c1 = try try_lower_extended(gpa, &env_c1.env, .{}, &diag);
    defer prog_c1.deinit(gpa);
    const res_c1 = try gpu_sim.run_sim(gpa, &prog_c1, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, res_c1.violation);

    // P0 #4b: `(CASE x = 1 -> x' = 1) /\ (x = 1)` at `x=0` must NOT be hoisted/pruned away!
    const c2_tla =
        \\---- MODULE CaseBailNotHoistPruned ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (CASE x = 1 -> x' = 1) /\ (x = 1)
        \\TypeOK == x \in 0..1
        \\====
    ;
    var env_c2: gpu_ir.LoadedEnv = undefined;
    try env_c2.load_buffers(gpa, io, c2_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_c2.deinit(gpa);
    var prog_c2 = try try_lower_extended(gpa, &env_c2.env, .{}, &diag);
    defer prog_c2.deinit(gpa);
    const res_c2 = try gpu_sim.run_sim(gpa, &prog_c2, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, res_c2.violation);

    // P0 #4c: `(y = 2) /\ (CASE x = 1 -> x' = 1)` at `x=0, y=0` short-circuits FALSE (deadlock).
    const c3_tla =
        \\---- MODULE GuardBeforeCaseShortCircuits ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == (y = 2) /\ (CASE x = 1 -> x' = 1) /\ UNCHANGED y
        \\TypeOK == x \in 0..1 /\ y \in 0..2
        \\====
    ;
    var env_c3: gpu_ir.LoadedEnv = undefined;
    try env_c3.load_buffers(gpa, io, c3_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_c3.deinit(gpa);
    var prog_c3 = try try_lower_extended(gpa, &env_c3.env, .{}, &diag);
    defer prog_c3.deinit(gpa);
    const res_c3 = try gpu_sim.run_sim(gpa, &prog_c3, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.deadlock, res_c3.violation);

    // P0 #4d: primed guard in CASE without OTHER bails cleanly at lowering time.
    const c4_tla =
        \\---- MODULE CasePrimedGuardNoOther ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == x' = 0 /\ CASE x' = 1 -> y' = 1
        \\TypeOK == x \in 0..1 /\ y \in 0..1
        \\====
    ;
    var env_c4: gpu_ir.LoadedEnv = undefined;
    try env_c4.load_buffers(gpa, io, c4_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_c4.deinit(gpa);
    try testing.expectError(error.GpuUnsupported, try_lower_extended(gpa, &env_c4.env, .{}, &diag));

    // P1 #3: capacity > 64 rejects in compute_bits, record_seq_cap, and Len(q) <= 64 invariant.
    {
        var dp: DomPool = .{ .gpa = gpa };
        defer dp.nodes.deinit(gpa);
        const elem_id = try dp.add(.boolean);
        _ = try dp.add(.{ .sequence = .{ .elem = elem_id, .capacity = 65 } });
        try testing.expectError(error.Bail, dp.compute_bits());

        var vinfo = [_]VarLayoutInfo{.{}};
        record_seq_cap(&vinfo, 0, 64, true);
        try testing.expectEqual(@as(u16, 0), vinfo[0].seq_cap);
        record_seq_cap(&vinfo, 0, 65, false);
        try testing.expectEqual(@as(u16, 0), vinfo[0].seq_cap);
        record_seq_cap(&vinfo, 0, 63, true);
        try testing.expectEqual(@as(u16, 64), vinfo[0].seq_cap);
    }

    const len64_tla =
        \\---- MODULE SeqLen64Inv ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE q
        \\Init == q = <<>>
        \\Next == IF Len(q) < 2 THEN q' = Append(q, 0) ELSE q' = <<>>
        \\TypeOK == q \in Seq(0..1) /\ Len(q) <= 64
        \\====
    ;
    var env_64: gpu_ir.LoadedEnv = undefined;
    try env_64.load_buffers(gpa, io, len64_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_64.deinit(gpa);
    try testing.expectError(error.GpuUnsupported, try_lower_extended(gpa, &env_64.env, .{}, &diag));

    // P1 #5: `has_at_in_term` detects `@` inside CASE and LET defs in dynamic EXCEPT!
    const at_tla =
        \\---- MODULE AtInCaseAndLet ----
        \\EXTENDS Naturals
        \\VARIABLES f, idx
        \\Init == f = [i \in 1..2 |-> 0] /\ idx = 1
        \\Next ==
        \\  \/ (idx = 1 /\ idx' = 2 /\ f' = [f EXCEPT ![idx] = CASE @ = 0 -> 1 [] OTHER -> 0])
        \\  \/ (idx = 2 /\ idx' = 1 /\ f' = [f EXCEPT ![idx] = LET v == @ + 1 IN v % 2])
        \\TypeOK == f \in [1..2 -> 0..1] /\ idx \in 1..2
        \\====
    ;
    var env_at: gpu_ir.LoadedEnv = undefined;
    try env_at.load_buffers(gpa, io, at_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_at.deinit(gpa);
    var prog_at = try try_lower_extended(gpa, &env_at.env, .{}, &diag);
    defer prog_at.deinit(gpa);
    const res_at = try gpu_sim.run_sim(gpa, &prog_at, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res_at.violation);
    try testing.expectEqual(@as(u64, 4), res_at.distinct);
}

test "gpu_lower: exact witness count through LET, nested filter, forall, and short-circuit" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE WitnessExact ----
        \\EXTENDS Integers
        \\VARIABLES msgs, val
        \\Msgs == [t: {"1b"}, b: 0..2, mb: -1..1]
        \\Init == msgs = {[t |-> "1b", b |-> 0, mb |-> 0],
        \\                [t |-> "1b", b |-> 1, mb |-> 1],
        \\                [t |-> "1b", b |-> 2, mb |-> -1]} /\ val = 0
        \\Next ==
        \\  \/ /\ LET Q == {m \in msgs : m.t = "1b"}
        \\            Qv == {m \in Q : m.mb >= 0}
        \\        IN  \E m \in Qv : val' = m.mb + 1
        \\     /\ UNCHANGED msgs
        \\  \/ /\ (\A k \in 0..1 : \E m \in msgs : m.b >= k)
        \\     /\ val' = 2
        \\     /\ UNCHANGED msgs
        \\  \/ /\ (val = 9 /\ \E m \in msgs : m.b >= 0)
        \\     /\ val' = 0
        \\     /\ UNCHANGED msgs
        \\TypeOK == msgs \subseteq Msgs /\ val \in 0..2
        \\====
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expect(prog.exact_generated);
    try testing.expectEqual(@as(usize, 0), prog.host_regions.len);
    const res = try gpu_sim.run_sim(gpa, &prog, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res.violation);
    try testing.expectEqual(@as(u64, 3), res.distinct);
    try testing.expectEqual(@as(u64, 10), res.generated);
}

test "gpu_lower: ReadersWriters sequence SelectSeq/ToSet/Head-tuple/bitset-union lowers pure" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE RWSmall ----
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
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(
        gpa,
        io,
        tla,
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Safety\n",
    );
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expect(prog.exact_generated);
    try testing.expectEqual(@as(usize, 0), prog.host_regions.len);
    const res = try gpu_sim.run_sim(gpa, &prog, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res.violation);
    try testing.expect(res.distinct > 50);
}

test "gpu_lower: small-group symmetry lowering and >24 / SYMMETRY+VIEW declines" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla_ok =
        \\---- MODULE SymSmall ----
        \\EXTENDS Naturals, Sequences, TLC
        \\CONSTANTS N
        \\VARIABLES ldr, seen, f, q
        \\Sym == Permutations(N)
        \\Init == ldr \in N /\ seen = {ldr} /\ f = [n \in N |-> 0] /\ q = <<>>
        \\Next == \E n \in N :
        \\  /\ ldr' = n /\ seen' = seen \cup {n}
        \\  /\ f' = [f EXCEPT ![n] = (@ + 1) % 2]
        \\  /\ q' = IF Len(q) < 2 THEN Append(q, n) ELSE Tail(q)
        \\TypeOK == ldr \in N /\ seen \subseteq N /\ f \in [N -> 0..1]
        \\          /\ q \in Seq(N) /\ Len(q) <= 2
        \\====
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(
        gpa,
        io,
        tla_ok,
        "CONSTANTS N = {n1, n2, n3, n4}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nSYMMETRY Sym\n",
    );
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var sym: ?jrt.JitSym = null;
    defer if (sym) |*s| s.deinit(gpa);
    var prog = try try_lower_extended_with_sym(gpa, &loaded.env, .{}, &diag, &sym);
    defer prog.deinit(gpa);
    try testing.expect(sym != null);
    try testing.expectEqual(@as(u8, 23), sym.?.perm_count);

    // |G| = 120 > 24 must decline cleanly.
    var loaded5: gpu_ir.LoadedEnv = undefined;
    try loaded5.load_buffers(
        gpa,
        io,
        tla_ok,
        "CONSTANTS N = {n1,n2,n3,n4,n5}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nSYMMETRY Sym\n",
    );
    defer loaded5.deinit(gpa);
    var diag5: LowerDiag = .{};
    var sym5: ?jrt.JitSym = null;
    defer if (sym5) |*s| s.deinit(gpa);
    try testing.expectError(
        error.GpuUnsupported,
        try_lower_extended_with_sym(gpa, &loaded5.env, .{}, &diag5, &sym5),
    );
    try testing.expect(std.mem.indexOf(u8, diag5.reason, "|G| <= 24") != null);

    // SYMMETRY + VIEW must decline cleanly.
    const tla_v =
        \\---- MODULE SymSmall ----
        \\EXTENDS Naturals, Sequences, TLC
        \\CONSTANTS N
        \\VARIABLES ldr, seen, f, q
        \\Sym == Permutations(N)
        \\V == ldr
        \\Init == ldr \in N /\ seen = {ldr} /\ f = [n \in N |-> 0] /\ q = <<>>
        \\Next == \E n \in N :
        \\  /\ ldr' = n /\ seen' = seen \cup {n}
        \\  /\ f' = [f EXCEPT ![n] = (@ + 1) % 2]
        \\  /\ q' = IF Len(q) < 2 THEN Append(q, n) ELSE Tail(q)
        \\TypeOK == ldr \in N /\ seen \subseteq N /\ f \in [N -> 0..1]
        \\          /\ q \in Seq(N) /\ Len(q) <= 2
        \\====
    ;
    var loaded_v: gpu_ir.LoadedEnv = undefined;
    try loaded_v.load_buffers(
        gpa,
        io,
        tla_v,
        "CONSTANTS N = {n1,n2}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nSYMMETRY Sym\nVIEW V\n",
    );
    defer loaded_v.deinit(gpa);
    var diag_v: LowerDiag = .{};
    var sym_v: ?jrt.JitSym = null;
    defer if (sym_v) |*s| s.deinit(gpa);
    try testing.expectError(
        error.GpuUnsupported,
        try_lower_extended_with_sym(gpa, &loaded_v.env, .{}, &diag_v, &sym_v),
    );
    try testing.expect(std.mem.indexOf(u8, diag_v.reason, "VIEW") != null);
}

test "gpu_lower: high-action host-region budget declines early while pure high-action lowers" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    var pure_buf: std.Io.Writer.Allocating = .init(gpa);
    defer pure_buf.deinit();
    var host_buf: std.Io.Writer.Allocating = .init(gpa);
    defer host_buf.deinit();
    const header =
        \\---- MODULE ManyActs ----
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
            try host_buf.writer.writeAll("  \\/ (x = 0 /\\ x' = 1 /\\ y' = RecAdd(y))\n");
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

    var env_pure: gpu_ir.LoadedEnv = undefined;
    try env_pure.load_buffers(gpa, io, pure_buf.written(), cfg);
    defer env_pure.deinit(gpa);
    var diag_p: LowerDiag = .{};
    var prog_p = try try_lower_extended(gpa, &env_pure.env, .{}, &diag_p);
    defer prog_p.deinit(gpa);
    try testing.expectEqual(@as(usize, 0), prog_p.host_regions.len);
    try testing.expectEqual(@as(usize, 28), prog_p.action_count());

    var env_host: gpu_ir.LoadedEnv = undefined;
    try env_host.load_buffers(gpa, io, host_buf.written(), cfg);
    defer env_host.deinit(gpa);
    var diag_h: LowerDiag = .{};
    try testing.expectError(
        error.GpuUnsupported,
        try_lower_extended(gpa, &env_host.env, .{}, &diag_h),
    );
    try testing.expect(std.mem.indexOf(u8, diag_h.reason, "budget") != null);
}

test "gpu_lower: quantifier over empty-exit set filter lowers without tripping quant_end assert" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    var diag: LowerDiag = .{};
    const tla =
        \\---- MODULE QuantEndEmptyExits ----
        \\EXTENDS Naturals
        \\VARIABLES s, c
        \\Init == s = {1} /\ c = 1
        \\Next == s' = s /\ c' = c
        \\TypeOK == s \in SUBSET {1, 2} /\ c \in 1..2
        \\Inv == \A x \in {y \in s : y = c} : x < 10
        \\====
    ;
    var env: gpu_ir.LoadedEnv = undefined;
    try env.load_buffers(gpa, io, tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n");
    defer env.deinit(gpa);
    var prog = try try_lower_extended(gpa, &env.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expect(prog.action_count() >= 1);
}

test "gpu_lower: nested set-diff quantifier lowers pure with exact semantics" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    var diag: LowerDiag = .{};
    const tla =
        \\---- MODULE NestedSetDiffQuant ----
        \\EXTENDS Naturals
        \\VARIABLES s, x
        \\D == 1..3
        \\Init == s = [i \in D |-> IF i = 1 THEN {2} ELSE {}] /\ x = 1
        \\Next == \E i \in D :
        \\  /\ x' = i
        \\  /\ s' = [s EXCEPT ![i] = IF i \in @ THEN @ \ {i} ELSE @ \cup {i}]
        \\TypeOK == s \in [D -> SUBSET D] /\ x \in D
        \\InvOk ==
        \\  /\ \A i \in D : \A j \in (D \ s[i]) \ {i} : j \notin s[i] /\ j /= i
        \\  /\ \A i \in D, j \in (D \ s[1]) \ {1} : j \in D
        \\  /\ \A i \in D : \A j \in ((D \ s[i]) \ {i}) \ D : FALSE
        \\InvBad == \A i \in D : \A j \in (D \ s[i]) \ {i} : j = 1
        \\====
    ;
    const cfg_ok = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT InvOk\n";
    var env_ok: gpu_ir.LoadedEnv = undefined;
    try env_ok.load_buffers(gpa, io, tla, cfg_ok);
    defer env_ok.deinit(gpa);
    var prog_ok = try try_lower_extended(gpa, &env_ok.env, .{}, &diag);
    defer prog_ok.deinit(gpa);
    try testing.expectEqual(@as(usize, 0), prog_ok.host_regions.len);
    const res_ok = try gpu_sim.run_sim(gpa, &prog_ok, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res_ok.violation);

    const cfg_bad = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT InvBad\n";
    var env_bad: gpu_ir.LoadedEnv = undefined;
    try env_bad.load_buffers(gpa, io, tla, cfg_bad);
    defer env_bad.deinit(gpa);
    var prog_bad = try try_lower_extended(gpa, &env_bad.env, .{}, &diag);
    defer prog_bad.deinit(gpa);
    try testing.expectEqual(@as(usize, 0), prog_bad.host_regions.len);
    const res_bad = try gpu_sim.run_sim(gpa, &prog_bad, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.invariant, res_bad.violation);
}

fn word_lt(kind: gpu_ir.WordKind, a: gpu_ir.WordVal, b: gpu_ir.WordVal) bool {
    std.debug.assert(gpu_ir.kind_bits(kind) >= 32);
    std.debug.assert(!gpu_ir.word_eql(kind, a, gpu_ir.word_empty(kind)));
    return gpu_ir.word_less_than(kind, a, b);
}

fn pack_eval_inits_sorted(
    gpa: std.mem.Allocator,
    sc: std.mem.Allocator,
    ctx: lower.ExtCtx,
    env: *@import("eval.zig").ModelEnv,
    pool: *const DomPool,
    vars: []const VarLayoutInfo,
    wk: gpu_ir.WordKind,
) ![]gpu_ir.WordVal {
    const layout_mod = @import("gpu_lower_layout.zig");
    const id_t = @import("value.zig").ValueId;
    std.debug.assert(vars.len > 0);
    std.debug.assert(vars.len == env.var_count());
    var rows: std.ArrayList(id_t) = .empty;
    defer rows.deinit(gpa);
    try env.eval_init(&rows);
    const n_init = rows.items.len / vars.len;
    const out = try sc.alloc(gpu_ir.WordVal, n_init);
    var pwork: std.ArrayList(layout_mod.PackTask) = .empty;
    defer pwork.deinit(sc);
    for (0..n_init) |ri| {
        var w = gpu_ir.word_zero;
        for (vars, 0..) |v, vi| {
            const vid = try ctx.import_val(&env.pool, rows.items[ri * vars.len + vi]);
            try layout_mod.pack_val_into_word_buf(
                ctx,
                pool,
                wk,
                v.dom,
                v.offset,
                vid,
                &w,
                sc,
                &pwork,
            );
        }
        out[ri] = w;
    }
    std.mem.sort(gpu_ir.WordVal, out, wk, word_lt);
    return out;
}

fn check_synth_matches_eval(
    gpa: std.mem.Allocator,
    io: std.Io,
    tla: []const u8,
    cfg: []const u8,
    expect_synth: bool,
) !void {
    const testing = std.testing;
    const core_desugar = @import("core_desugar.zig");
    const init_mod = @import("gpu_lower_init.zig");
    const ir = @import("bitpack_ir.zig");
    std.debug.assert(tla.len > 0);
    std.debug.assert(cfg.len > 0);
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, cfg);
    defer loaded.deinit(gpa);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const sc = arena.allocator();
    var model = try core_desugar.desugar_model(sc, &loaded.env);
    var ctx = try lower.ExtCtx.init(sc, sc, &model, loaded.env.strings, &.{});
    defer ctx.deinit(sc);
    var pool: DomPool = .{ .gpa = sc };
    const vars = try sc.alloc(VarLayoutInfo, loaded.env.var_count());
    @memset(vars, .{});
    for (model.groups) |g| if (g.kind == .invariant) {
        const tm: lower.Term = .{ .node = g.root, .env = 0 };
        try lower.scan_term_for_domains(ctx, &pool, vars, tm, true);
    };
    try pool.compute_bits();
    var total_bits: u32 = 0;
    for (vars) |*v| {
        v.offset = @intCast(total_bits);
        v.width = pool.nodes.items[v.dom].bits;
        total_bits += v.width;
    }
    const wk = try ir.WordKind.from_bits(total_bits);
    var tables: lower.LayoutTables = .{};
    for (vars) |v| try tables.register_var(sc, &pool, ctx.pool, v.dom, v.offset);
    const synth = try init_mod.try_synthesize_inits(.{
        .gpa = gpa,
        .scratch = sc,
        .ctx = ctx,
        .pool = &pool,
        .vars = vars,
        .tables = &tables,
        .word_kind = wk,
        .total_bits = total_bits,
        .state_mask = gpu_ir.word_low_mask(wk, total_bits),
    });
    if (!expect_synth) {
        try testing.expect(synth == null);
        return;
    }
    try testing.expect(synth != null);
    const expected = try pack_eval_inits_sorted(gpa, sc, ctx, &loaded.env, &pool, vars, wk);
    const got = try sc.dupe(gpu_ir.WordVal, synth.?);
    std.mem.sort(gpu_ir.WordVal, got, wk, word_lt);
    try testing.expectEqualSlices(gpu_ir.WordVal, expected, got);
}

test "gpu_lower: bit-space init synthesis matches eval_init on product, filtered, and fallback" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const cart_tla =
        \\---- MODULE CartInit ----
        \\EXTENDS Naturals
        \\VARIABLES g, m
        \\Pos == (1..2) \X (1..2)
        \\Init == g \in [Pos -> BOOLEAN] /\ m \in 0..1
        \\Next == UNCHANGED <<g, m>>
        \\TypeOK == g \in [Pos -> BOOLEAN] /\ m \in 0..1
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    try check_synth_matches_eval(gpa, io, cart_tla, cfg, true);

    const filt_tla =
        \\---- MODULE FiltInit ----
        \\EXTENDS Naturals
        \\VARIABLES pc, flag, num, rem
        \\P == 1..2
        \\TypeOK ==
        \\  /\ pc \in [P -> {"a", "b", "c"}]
        \\  /\ flag \in [P -> BOOLEAN]
        \\  /\ num \in [P -> 0..2]
        \\  /\ rem \in [P -> SUBSET P]
        \\Init ==
        \\  /\ TypeOK
        \\  /\ \A i \in P : (pc[i] = "a" => num[i] = 0 /\ ~flag[i])
        \\  /\ \A i \in P : (pc[i] = "c" => i \notin rem[i])
        \\Next == UNCHANGED <<pc, flag, num, rem>>
        \\====
    ;
    try check_synth_matches_eval(gpa, io, filt_tla, cfg, true);

    const fb_tla =
        \\---- MODULE DisjFallback ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == (x = 0 /\ y = 1) \/ (x = 1 /\ y = 0)
        \\Next == x' = y /\ y' = x
        \\TypeOK == x \in 0..1 /\ y \in 0..1
        \\====
    ;
    try check_synth_matches_eval(gpa, io, fb_tla, cfg, false);
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, fb_tla, cfg);
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expectEqual(@as(usize, 2), prog.init_states.len);
}

fn check_a5_case(
    tla: []const u8,
    cfg: []const u8,
    want: ?gpu_sim.GpuViolationKind,
) !void {
    const gpa = std.testing.allocator;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, std.testing.io, tla, cfg);
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try_lower_extended(gpa, &loaded.env, .{}, &diag) catch |err| {
        if (want == null and err == error.GpuUnsupported) return;
        return err;
    };
    defer prog.deinit(gpa);
    const res = try gpu_sim.run_sim(gpa, &prog, .{});
    try std.testing.expectEqual(want orelse .runtime_bail, res.violation);
}

test "gpu_lower: A5 regressions (fold op, primed bitsets, static DOMAIN, empty fold)" {
    const cf = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const ci = cf ++ "INVARIANT Inv\n";
    const fm = "---- MODULE A5F ----\nEXTENDS Integers, Functions\nVARIABLES f, s\n" ++
        "TypeOK == f \\in [1..2 -> 1..2] /\\ s \\in 0..20\n" ++
        "Init == f = [i \\in 1..2 |-> i] /\\ s = 0\n";
    const sm = "---- MODULE A5S ----\nEXTENDS Integers\nVARIABLES x, S\n" ++
        "TypeOK == x \\in 0..1 /\\ S \\in SUBSET {0}\nInit == x = 0 /\\ S = {}\n";
    const dm = "---- MODULE A5D ----\nEXTENDS Integers\nVARIABLE f\n" ++
        "TypeOK == f \\in [{1} -> 0..1]\nInit == f = [i \\in {1} |-> 0]\nNext == UNCHANGED f\n";
    const fold_bails = [_][]const u8{
        "Next == s' = FoldFunctionOnSet(1 + 2, 0, f, 1..2) /\\ UNCHANGED f\n====\n",
        "Next == s' = FoldFunctionOnSet(1 * 2, 0, f, 1..2) /\\ UNCHANGED f\n====\n",
        "Bad == 1 + 2\nNext == s' = FoldFunctionOnSet(Bad, 0, f, 1..2) /\\ UNCHANGED f\n====\n",
        "Next == s' = FoldFunctionOnSet(+, 0, f', {}) /\\ f' = [i \\in 1..2 |-> i]\n====\n",
        "Next == s' = FoldFunctionOnSet(+, 0, f', {i \\in 1..2 : FALSE})" ++
            " /\\ f' = [i \\in 1..2 |-> i]\n====\n",
    };
    inline for (fold_bails) |tail| try check_a5_case(fm ++ tail, cf, null);
    const set_bails = [_][]const u8{
        "Next == (\\A a \\in {}, b \\in S' : a = b) /\\ x' = 1 /\\ S' = {0}\n====\n",
        "Next == (\\A a \\in {0}, b \\in S' : a = b) /\\ x' = 1 /\\ S' = {0}\n====\n",
        "Next == ((\\A a \\in {}, b \\in S : a = b)') /\\ x' = 1 /\\ S' = {0}\n====\n",
        "Next == (\\A b \\in S' : b = 1) /\\ x' = 1 /\\ S' = {0}\n====\n",
        "Next == ({} \\subseteq S') /\\ x' = 1 /\\ S' = {0}\n====\n",
        "Next == (9 \\in {y \\in S' : y = 1}) /\\ x' = 1 /\\ S' = {0}\n====\n",
        "Next == (9 \\in S') /\\ x' = 1 /\\ S' = {0}\n====\n",
        "Next == S' = {0} /\\ (\\E b \\in S' : x' = b + 1)\nInv == x = 0\n====\n",
        "Next == S' = {0} /\\ (\\E T \\in SUBSET S' : T = {0} /\\ x' = 1)\nInv == x = 0\n====\n",
    };
    inline for (set_bails) |tail| try check_a5_case(sm ++ tail, cf, null);
    const sub_ok = "Next == x' = 1 /\\ S' = {0} /\\ ({0} \\subseteq S')\nInv == x = 0\n====\n";
    const flt_ok = "Next == x' = 1 /\\ S' = {0} /\\ (0 \\in {y \\in S' : y = x})\n" ++
        "Inv == x = 0\n====\n";
    const flt_bail = "Next == (0 \\in {y \\in S' : y = 1}) /\\ x' = 1 /\\ S' = {0}\n====\n";
    try check_a5_case(sm ++ sub_ok, ci, .invariant);
    try check_a5_case(sm ++ flt_ok, ci, .invariant);
    try check_a5_case(sm ++ flt_bail, cf, .runtime_bail);
    const empty_sub = "---- MODULE A5E ----\nEXTENDS Integers\nVARIABLES x, S\n" ++
        "TypeOK == x \\in 0..1 /\\ S \\in SUBSET {}\nInit == x = 0 /\\ S = {}\n" ++
        "Next == (\\E b \\in S' : b = 0) /\\ x' = 1 /\\ S' = {}\n====\n";
    try check_a5_case(empty_sub, cf, null);
    const dom_bails = [_][]const u8{
        "Inv == \\A k \\in DOMAIN [a |-> 1 \\div 0] : k = \"a\"\n====\n",
        "Inv == \\A k \\in DOMAIN [i \\in {1} |-> 1 \\div 0] : k = 1\n====\n",
        "Inv == \\A k \\in DOMAIN [f EXCEPT ![1] = 1 \\div 0] : k = 1\n====\n",
        "Inv == \\A k \\in DOMAIN [f EXCEPT ![1 \\div 0] = 1] : k = 1\n====\n",
        "Inv == \\A k \\in DOMAIN [f EXCEPT ![1][2] = 0] : k = 1\n====\n",
        "Inv == ([a |-> 1 \\div 0] # [b |-> 0])\n====\n",
    };
    inline for (dom_bails) |tail| try check_a5_case(dm ++ tail, ci, null);
    const a6_diff = "---- MODULE A6D ----\nEXTENDS Integers\nVARIABLES x, S\n" ++
        "TypeOK == x \\in 0..1 /\\ S \\in SUBSET {1}\nInit == x = 0 /\\ S = {}\n" ++
        "Next == ((\\A b \\in ({0, 1} \\ S) : b = 1)') /\\ x' = 1 /\\ S' = {1}\n====\n";
    try check_a5_case(a6_diff, cf, null);
    const a6_domp = "---- MODULE A6P ----\nEXTENDS Integers\nVARIABLES f, x\n" ++
        "TypeOK == f \\in [{1} -> 0..1] /\\ x \\in 0..1\n" ++
        "Init == f = [i \\in {1} |-> 0] /\\ x = 0\n" ++
        "Next == (\\A k \\in DOMAIN f' : k = 1) /\\ f' = f /\\ x' = 1\n====\n";
    try check_a5_case(a6_domp, cf, null);
    const a6_fold = "---- MODULE A6F ----\nEXTENDS Integers, Functions\nVARIABLES f, s\n" ++
        "TypeOK == f \\in [1..2 -> {1}] /\\ s \\in 0..5\n" ++
        "Init == f = [i \\in 1..2 |-> 1] /\\ s = 0\n" ++
        "Next == s' = FoldFunctionOnSet(+, 0, f', 1..2) /\\ f' = [i \\in 1..2 |-> 1]\n====\n";
    try check_a5_case(a6_fold, cf, null);
}

test "gpu_lower: A-T438-4a regressions (primed host origin, lambda bail, Len totality)" {
    const prime_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n";
    const prime_foo =
        "---- MODULE PrimeHostFoo ----\nEXTENDS Naturals\nVARIABLES x, y\n" ++
        "TypeOK == x \\in 0..2 /\\ y \\in 0..2\nInit == x = 0 /\\ y = 0\n" ++
        "Foo == [a |-> y].a + 1\nNext == x' = Foo' /\\ y' = (y + 1) % 3\n" ++
        "Inv == x # 2\n====\n";
    const prime_rec =
        "---- MODULE PrimeHostRec ----\nEXTENDS Naturals\nVARIABLES x, y\n" ++
        "TypeOK == x \\in 0..2 /\\ y \\in 0..2\nInit == x = 0 /\\ y = 0\n" ++
        "MakeRec(z) == [a |-> z + 1]\nNext == x' = MakeRec(y)'.a /\\ y' = (y + 1) % 3\n" ++
        "Inv == x # 2\n====\n";
    try check_a5_case(prime_foo, prime_cfg, null);
    try check_a5_case(prime_rec, prime_cfg, null);

    const lambda_tla =
        "---- MODULE LambdaHost ----\nEXTENDS Naturals\nVARIABLE x\n" ++
        "TypeOK == x \\in 0..3\nInit == x = 0\n" ++
        "Apply(F(_), v) == F(v)\n" ++
        "Next == x' = Apply(LAMBDA z : z + 1, x) /\\ x < 3\n====\n";
    try check_a5_case(lambda_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n", null);

    const len_tup =
        "---- MODULE LenTupErr ----\nEXTENDS Naturals, Sequences\nVARIABLE x\n" ++
        "TypeOK == x \\in 0..2\nInit == x = 0\n" ++
        "Next == Len(<<1 \\div 0>>) = 1 /\\ x' = 1\n====\n";
    const len_app =
        "---- MODULE LenAppErr ----\nEXTENDS Naturals, Sequences\nVARIABLE s\n" ++
        "TypeOK == s \\in Seq(0..1)\nInit == s = <<>>\n" ++
        "Next == Len(Append(s, 1 \\div 0)) = 1 /\\ s' = s\n====\n";
    try check_a5_case(len_tup, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n", null);
    try check_a5_case(len_app, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n", null);
}
