---- MODULE Randomized ----
\* RandomSubset of module Randomization: k elements of the set, all of them
\* when it has fewer.
EXTENDS Naturals, FiniteSets, Randomization, TLC
VARIABLE x
Init == x \in RandomSubset(3, 1..10)
Next == UNCHANGED x
Ok == x \in 1..10
Sz == Cardinality(RandomSubset(3, 1..10)) = 3 /\ RandomSubset(0, {1}) = {} /\ RandomSubset(5, {1, 2}) = {1, 2}
====
