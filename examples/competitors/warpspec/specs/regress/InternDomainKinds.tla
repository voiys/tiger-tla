---- MODULE InternDomainKinds ----
\* a function set compares a function's domain with TLC's equality, which fails on 1 and "bad"
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 1 /\ q' = Append(q, <<1>>)
TypeOK == q \in Seq(Seq(Nat))
Bad == Len(q) = 0 \/ q[1] \notin [{"bad"} -> Nat]
====
