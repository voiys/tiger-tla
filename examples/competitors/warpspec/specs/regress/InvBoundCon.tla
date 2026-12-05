---- MODULE InvBoundCon ----
\* An invariant bound under a looser CONSTRAINT: TLC checks invariants on a successor
\* before pruning it, so x = 3, past both, is reported as violating Inv rather than
\* pruned or stopped as an encoding overflow
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 3 \/ (x < 1 /\ x' = x + 1)
Inv == x <= 1
Limit == x <= 2
====
