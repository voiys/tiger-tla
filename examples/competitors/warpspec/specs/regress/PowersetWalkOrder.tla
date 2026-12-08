---- MODULE PowersetWalkOrder ----
\* An action's \E over SUBSET of a runtime set whose members are not consecutive in its
\* universe prints the subsets in TLC's order: by size, then member by member
EXTENDS Naturals, TLC
VARIABLES s, x
Init == s = 1..8 /\ x = 0
Next == \/ x = 0 /\ s' = s \ {2, 5} /\ x' = 1
        \/ /\ x = 1
           /\ UNCHANGED s
           /\ \E a \in SUBSET s : PrintT(a) /\ x' = 2
====
