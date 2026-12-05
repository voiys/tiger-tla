---- MODULE InternRecFieldOrderRev ----
\* a record set checks fields in TLC's order of names: z before a, so 1 \in {0} is FALSE first
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 1 /\ q' = Append(q, <<[z |-> 1, a |-> 2, ts |-> <<>>]>>)
TypeOK == q \in Seq(Seq([z : Nat, a : Nat, ts : Seq(Nat)]))
Bad == Len(q) = 0 \/ q[1][1] \notin [z : {0}, a : STRING, ts : Seq(Nat)]
====
