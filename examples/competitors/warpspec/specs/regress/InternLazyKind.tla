---- MODULE InternLazyKind ----
\* an integer tested against Seq(Nat) is an evaluation error, not FALSE
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 1 /\ q' = Append(q, <<1>>)
TypeOK == q \in Seq(Seq(Nat))
Bad == Len(q) = 0 \/ q[1][1] \notin Seq(Nat)
====
