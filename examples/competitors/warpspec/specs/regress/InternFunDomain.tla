---- MODULE InternFunDomain ----
\* a finite function set is listed to compare it with a function's domain
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 1 /\ q' = Append(q, <<[k \in [{1} -> {2}] |-> 0]>>)
TypeOK == q \in Seq(Seq([[{1} -> {2}] -> Nat]))
====
