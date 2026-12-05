---- MODULE TraceInvDepths ----
\* Inv1, first in the cfg, fails three steps from the start and Inv2 one step from it; the
\* run stops at the shallower failure, and its trace leads there
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x < 5 /\ x' = x + 1
Inv1 == x # 3
Inv2 == x # 1
====
