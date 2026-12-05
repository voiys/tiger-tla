---- MODULE RuntimeFalseBranchWrite ----
\* The first disjunct sets register 1 before its FALSE, so the second, which reads it, holds
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == (x = 0 /\ TLCSet(1, 1) /\ FALSE) \/ (x = 0 /\ TLCGet(1) = 1 /\ x' = 1)
====
