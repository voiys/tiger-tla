---- MODULE BagSparse ----
EXTENDS Naturals, Bags, FiniteSets
VARIABLE S
Init == S \in {{1}, {2}}
Next == UNCHANGED S
TypeOK == S \subseteq 1..10000 /\ Cardinality(S) <= 2
Inv == IsABag([i \in S |-> i])
====
