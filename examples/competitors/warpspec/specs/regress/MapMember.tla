---------------------------- MODULE MapMember ----------------------------
\* membership of functions whose domain varies in products, record sets and function sets,
\* where a key outside the set's domain only makes it no member, and in Seq(S) for those
\* that are sequences
EXTENDS Naturals, Sequences
VARIABLES f, d
Init == /\ f \in {[i \in 0..2 |-> i], [i \in 1..2 |-> i], [i \in 1..3 |-> 0]}
        /\ d \in {{}, {"a"}, {"b"}, {"a", "b"}}
Next == \/ /\ f' = [i \in DOMAIN f \ {0} |-> f[i]]
           /\ d' = d
        \/ /\ d' = d \ {"a"}
           /\ f' = f
Inv == /\ (f \in (Nat \X Nat)) <=> (DOMAIN f = 1..2)
       /\ 0 \notin DOMAIN f => f \in Seq(Nat)
       /\ (f \in [1..2 -> Nat]) <=> (DOMAIN f = 1..2)
       /\ ([k \in d |-> 1] \in [a : Nat]) <=> (d = {"a"})
       /\ ([k \in d |-> 1] \in [a : Nat, b : Nat]) <=> (d = {"a", "b"})
=============================================================================
