---------------------------- MODULE FamilySeqErr ----------------------------
\* An absent element in [i \in 1..k |-> Item[i]] inside a family loop must not fail valid iterations
EXTENDS Integers, Sequences
VARIABLE n
Item == <<0>>
TypeOK == n \in 1..9
Init == n = 1
Next == n = 1 /\ (\E k \in 1..n : n' = Len([i \in 1..k |-> Item[i]]))
=============================================================================
