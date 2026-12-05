---- MODULE InternModelNat ----
\* an untyped model value is in no set of integers, without an error
EXTENDS Naturals, Sequences
CONSTANT m
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 1 /\ q' = Append(q, <<m>>)
TypeOK == q \in Seq(Seq({m, 0}))
Bad == Len(q) = 0 \/ q[1][1] \notin Nat
====
