//! Adversarial tests for cross-phase reuse and ordered product specialization.
const std = @import("std");
const testing = std.testing;
const gpa = testing.allocator;
const support = @import("test_support.zig");
const Model = support.TestModel;
const value = @import("value.zig");
const Rows = std.ArrayList(value.ValueId);

fn assumptions(src: []const u8, fails: bool) !void {
    var tm: Model = undefined;
    try tm.init_in_place(gpa, src, "");
    defer tm.deinit(gpa);
    tm.env.assume_vm = false;
    const failure = try tm.env.check_assumptions();
    if (failure) |f| try testing.expect(f.errored);
    try testing.expectEqual(fails, failure != null);
}

test "init opt frozen instances retain distinct memo keys and Init is read only" {
    const base =
        \\---- MODULE Base ----
        \\EXTENDS Naturals
        \\VARIABLE a
        \\Plus(n) == LET Inc(x) == x + a IN Inc(n)
        \\====
    ;
    const src =
        \\---- MODULE Dual ----
        \\EXTENDS Naturals
        \\VARIABLE v
        \\A == INSTANCE Base WITH a <- 1
        \\B == INSTANCE Base WITH a <- 9
        \\Prepared == A!Plus(1) = 2 /\ B!Plus(1) = 10
        \\Init == v = A!Plus(1) /\ B!Plus(2) = 11
        \\Next == UNCHANGED v
        \\====
    ;
    var tm: Model = undefined;
    try tm.init_stubbed_in_place(
        gpa,
        &.{base},
        src,
        support.cfg_init_next ++ "INVARIANT Prepared\n",
    );
    defer tm.deinit(gpa);
    const m = &tm.env;
    m.assume_vm = false;
    try testing.expect(try m.eval_pred(m.invariants.items[0], null, null));
    try testing.expectEqual(2, m.perm_op_memo.count());
    var rows: Rows = .empty;
    defer rows.deinit(gpa);
    try m.eval_init(&rows);
    try testing.expectEqual(1, rows.items.len);
    try testing.expectEqual(2, m.pool.int_of(rows.items[0]));
    try testing.expectEqual(2, m.perm_op_memo.count());
    var hits: usize = 0;
    for (m.op_memo_stats.items) |st| hits += st.hits;
    try testing.expectEqual(1, hits);
}

test "init opt effects and unused actuals never become cache probes" {
    const src =
        \\---- MODULE Effects ----
        \\EXTENDS TLC, Naturals
        \\Log(n) == PrintT(n)
        \\Pick(n) == RandomElement({n})
        \\Write(n) == TLCSet(1, n)
        \\Ignore(a,b) == b
        \\ASSUME Log(1) /\ Log(1) /\ Pick(2) = 2 /\ Write(1) /\ Write(1)
        \\ASSUME Ignore(1 \div 0, TRUE)
        \\====
    ;
    var tm: Model = undefined;
    try tm.init_in_place(gpa, src, "");
    defer tm.deinit(gpa);
    tm.env.assume_vm = false;
    try testing.expect(try tm.env.check_assumptions() == null);
    try testing.expectEqual(0, tm.env.perm_op_memo.count());
}

const filter =
    \\---- MODULE Selection ----
    \\EXTENDS Naturals, FiniteSets
    \\VARIABLE x
    \\D == {i : i \in 1..137}
    \\ASSUME Cardinality(D) = 137
    \\Accept(t) == t % 64 = 1
    \\ASSUME Cardinality({t \in D : Accept(t)}) = 3
    \\Next == UNCHANGED x
    \\
;

test "init opt bitmap survives scratch, skips across words and rolls back with pool" {
    const src = filter ++ "Init == x \\in D /\\ Accept(x)\n====";
    var tm: Model = undefined;
    try tm.init_in_place(gpa, src, support.cfg_init_next);
    defer tm.deinit(gpa);
    const m = &tm.env;
    m.assume_vm = false;
    var snapshot = try m.capture_reuse_snapshot(gpa);
    defer snapshot.deinit(gpa);
    try testing.expect(try m.check_assumptions() == null);
    try testing.expectEqual(1, m.selections.items.len);
    try testing.expectEqualSlices(u64, &.{ 1, 1, 1 }, m.selection_bits.items);
    var rows: Rows = .empty;
    defer rows.deinit(gpa);
    try m.eval_init(&rows);
    try testing.expectEqual(3, rows.items.len);
    for (rows.items, 0..) |v, i| {
        try testing.expectEqual(@as(i64, @intCast(1 + i * 64)), m.pool.int_of(v));
    }
    m.restore_reuse_snapshot(&snapshot);
    try testing.expectEqual(0, m.selections.items.len);
    try testing.expectEqual(0, m.selection_bits.items.len);
}

test "init opt failed assumption discards completed selections" {
    const src = filter ++ "ASSUME FALSE\nInit == x \\in D\n====";
    var tm: Model = undefined;
    try tm.init_in_place(gpa, src, support.cfg_init_next);
    defer tm.deinit(gpa);
    tm.env.assume_vm = false;
    try testing.expect(try tm.env.check_assumptions() != null);
    try testing.expectEqual(0, tm.env.selections.items.len);
}

test "init opt filter declines local shadow and additional state dependencies" {
    const src = filter ++
        \\VARIABLE y
        \\Init == /\ y = 7
        \\        /\ LET Other(z) == z = y IN x \in D /\ Other(x)
        \\====
    ;
    try expect_rows(src, &.{ 7, 7 });
}

fn expect_rows(src: []const u8, expected: []const i64) !void {
    var tm: Model = undefined;
    try tm.init_in_place(gpa, src, support.cfg_init_next);
    defer tm.deinit(gpa);
    tm.env.assume_vm = false;
    try testing.expect(try tm.env.check_assumptions() == null);
    var rows: Rows = .empty;
    defer rows.deinit(gpa);
    try tm.env.eval_init(&rows);
    try testing.expectEqual(expected.len, rows.items.len);
    for (rows.items, expected) |v, x| try testing.expectEqual(x, tm.env.pool.int_of(v));
}

test "init opt keyed products preserve empty products, residuals and cross-cell tests" {
    try assumptions(
        \\---- MODULE Products ----
        \\EXTENDS Naturals, FiniteSets
        \\ASSUME Cardinality({f \in [{} -> {}] : \A k \in {} : FALSE}) = 1
        \\ASSUME {f \in [1..2 -> {}] : \A k \in 1..2 : TRUE} = {}
        \\ASSUME {f \in [1..2 -> 0..1] : \A k \in 1..2 : f[k] >= k} = {}
        \\ASSUME Cardinality({f \in [1..2 -> 0..2] :
        \\    /\ \A k \in 1..2 : f[k] >= k
        \\    /\ f[1] = 2}) = 1
        \\ASSUME Cardinality({f \in [1..2 -> 0..2] : \A k \in 1..2 : f[k] = f[1]}) = 3
        \\====
    , false);
}

test "init opt throwing per-key test is invisible until demanded" {
    try assumptions(
        \\---- MODULE Unreachable ----
        \\EXTENDS Naturals
        \\ASSUME {f \in [1..2 -> 0..1] : \A k \in 1..2 :
        \\    IF k = 1 THEN FALSE ELSE 1 \div f[k] = 1} = {}
        \\====
    , false);
    try assumptions(
        \\---- MODULE Reachable ----
        \\EXTENDS Naturals
        \\ASSUME {f \in [1..2 -> 0..1] : \A k \in 1..2 :
        \\    IF k = 1 THEN TRUE ELSE 1 \div f[k] = 1} = {}
        \\====
    , true);
}

test "init opt record bounds preserve field order and overflow" {
    try assumptions(
        \\---- MODULE Records ----
        \\EXTENDS Naturals, FiniteSets
        \\ASSUME Cardinality({r \in [z: 0..3, a: 0..3] :
        \\    1 <= r.z + r.a /\ r.a + r.z <= 3 /\ r.z < r.a}) = 4
        \\====
    , false);
    try assumptions(
        \\---- MODULE Overflow ----
        \\EXTENDS Naturals
        \\ASSUME {r \in [a: 2147483646..2147483647, b: 2147483646..2147483647] :
        \\    r.a + r.b \in 0..1} = {}
        \\====
    , true);
}

test "init opt signed image, non-linear image and early hits" {
    try assumptions(
        \\---- MODULE Images ----
        \\EXTENDS Integers, Sequences
        \\RECURSIVE Total(_)
        \\Total(xs) == IF Len(xs) = 0 THEN 0 ELSE Head(xs) + Total(Tail(xs))
        \\Has(p,t) == \E z \in [1..3 -> -1..1] :
        \\    t = Total([j \in 1..3 |-> z[j]*p[j]])
        \\ASSUME \E p \in {<<-1,0,3>>} : \A t \in -4..4 : Has(p,t)
        \\ASSUME \A t \in -4..4 : \E z \in [1..3 -> -1..1] : z[1]*3+z[2]*0+z[3]*(-1)=t
        \\ASSUME \A t \in {1,4,9} : \E z \in 1..3 : t = z*z
        \\ASSUME \A t \in {} : \E z \in 1..(1 \div 0) : z = t
        \\ASSUME \A t \in {1} : \E z \in 1..2 : 1 \div (2-z) = t
        \\ASSUME ~(\A t \in 1..2 : \E z \in 1..t : z+1=t)
        \\====
    , false);
}
test "init opt overflow and demanded image errors remain visible" {
    try assumptions(
        \\---- MODULE ProductOverflow ----
        \\EXTENDS Integers
        \\ASSUME \A t \in 1..2 : \E z \in [1..2 -> 1..2] : z[1]*2147483647+z[2]*1=t
        \\====
    , true);
    try assumptions(
        \\---- MODULE Throw ----
        \\EXTENDS Integers
        \\ASSUME \A t \in 1..2 : \E z \in 1..2 : 1 \div (2-z) = t
        \\====
    , true);
}

test "init opt multiword image and early hits before product overflow" {
    try assumptions(
        \\---- MODULE MultiWord ----
        \\EXTENDS Integers
        \\ASSUME \A t \in {-130,-65,0,65,130} : \E z \in [1..2 -> -1..1] :
        \\    z[1]*65+z[2]*65 = t
        \\ASSUME \A t \in {0} : \E z \in [1..2 -> 0..2] : z[1]*2147483647+z[2]*1=t
        \\ASSUME \A t \in {1,4,9} : LET Check == \E z \in 1..3 : z*z=t IN Check
        \\ASSUME ~(\A t \in 1..3 : \E z \in 1..3 : z+t=t)
        \\====
    , false);
}

test "init opt unequal record intervals and nested residuals" {
    try assumptions(
        \\---- MODULE Intervals ----
        \\EXTENDS Integers, FiniteSets
        \\ASSUME Cardinality({r \in [x: -1..1, y: 1..4] : r.x + r.y \in 1..2}) = 5
        \\ASSUME Cardinality({f \in [1..2 -> 0..3] :
        \\    ((\A k \in 1..2 : f[k] >= k) /\ f[1] = 2) /\ f[2] # 3}) = 1
        \\====
    , false);
}

test "init opt selection can precede another variable without reordering" {
    const src = filter ++
        \\VARIABLE y
        \\Init == x \in D /\ Accept(x) /\ y \in 1..2
        \\====
    ;
    try expect_rows(src, &.{ 1, 1, 1, 2, 65, 1, 65, 2, 129, 1, 129, 2 });
}

test {
    _ = @import("eval_w2c_tests.zig");
    _ = @import("eval_init_stream_tests.zig");
}
