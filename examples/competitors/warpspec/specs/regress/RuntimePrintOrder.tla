---- MODULE RuntimePrintOrder ----
\* The order TLC prints in: each successor's CONSTRAINT and invariants as Next generates it,
\* the invariants on a successor seen before skipped, and on one the CONSTRAINT prunes checked
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
A == PrintT(<<"A", x>>) /\ x < 2 /\ x' = x + 1
B == PrintT(<<"B", x>>) /\ x < 2 /\ x' = x + 2
Next == A \/ B
Con == PrintT(<<"con", x>>) /\ x < 3
Inv == PrintT(<<"inv", x>>)
====
