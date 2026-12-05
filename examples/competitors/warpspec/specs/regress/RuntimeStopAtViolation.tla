---- MODULE RuntimeStopAtViolation ----
\* The search stops at the first violation: B, after A's x = 1 fails Inv, and the expansion of
\* the other initial state, print nothing
EXTENDS Naturals, TLC
VARIABLE x
Init == x \in {0, 10}
A == x' = x + 1
B == PrintT(<<"B", x>>) /\ x' = x + 2
Next == A \/ B
Inv == PrintT(<<"inv", x>>) /\ x # 1
====
