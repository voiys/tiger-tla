---- MODULE SortSeqRuntime ----
\* SortSeq on sequences the states hold, against the insertion sort TLC runs, so a stable
\* or unstable order, a strict or a reflexive comparison, all agree with TLC
EXTENDS Integers, Sequences, FiniteSets, TLC
VARIABLES s, x

Ins(q, e, Op(_, _)) ==
  LET RECURSIVE P(_)
      P(j) == IF j > 0 /\ Op(e, q[j]) THEN P(j - 1) ELSE j
      p == P(Len(q))
  IN SubSeq(q, 1, p) \o <<e>> \o SubSeq(q, p + 1, Len(q))
Ref(q, Op(_, _)) == LET f[i \in 0 .. Len(q)] == IF i = 0 THEN <<>> ELSE Ins(f[i - 1], q[i], Op) IN f[Len(q)]

Init == s = <<>> /\ x \in 0 .. 2
Next == /\ Len(s) < 4
        /\ \E k \in 0 .. 2, t \in {"a", "b"} : s' = Append(s, [k |-> k, t |-> t])
        /\ x' = x
TypeOK == Len(s) <= 4
Inv ==
  /\ SortSeq(s, LAMBDA a, b : a.k <= b.k) = Ref(s, LAMBDA a, b : a.k <= b.k)
  /\ SortSeq(s, LAMBDA a, b : a.k < b.k) = Ref(s, LAMBDA a, b : a.k < b.k)
  /\ SortSeq(s, LAMBDA a, b : a.t = "a" /\ b.t = "b") = Ref(s, LAMBDA a, b : a.t = "a" /\ b.t = "b")
  /\ SortSeq(<<x, 1, 2 - x>>, >) = Ref(<<x, 1, 2 - x>>, >)
  /\ SortSeq([i \in 1 .. Len(s) |-> s[i].k], >=) = Ref([i \in 1 .. Len(s) |-> s[i].k], >=)
====
