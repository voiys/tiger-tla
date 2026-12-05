---- MODULE InternLazyProduct ----
\* membership in a function set whose domain is a product, tested without listing it
EXTENDS Naturals, Sequences
VARIABLE q
Init == q = << >>
Next == /\ Len(q) < 1
        /\ q' = Append(q, [s \in {1,2} \X {2} |-> <<0>>])
TypeOK == q \in Seq([({1,2} \X {2}) -> Seq(Nat)])
Bad == \A i \in DOMAIN q : q[i] \in [({1,2} \X {2}) -> Seq(Nat)]
====
