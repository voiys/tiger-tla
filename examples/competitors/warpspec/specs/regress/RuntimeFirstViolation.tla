---- MODULE RuntimeFirstViolation ----
\* A's x = 1 fails IB first; TLC stops there, so B neither prints nor reports IA on x = 2
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
A == x = 0 /\ x' = 1
B == x = 0 /\ PrintT("B") /\ x' = 2
Next == A \/ B
IA == x # 2
IB == x # 1
====
