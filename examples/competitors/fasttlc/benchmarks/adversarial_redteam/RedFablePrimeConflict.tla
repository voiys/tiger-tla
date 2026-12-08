---- MODULE RedFablePrimeConflict ----
EXTENDS Integers
VARIABLES x, y
A == x < 3 /\ x' = x + 1 /\ x' = x + 1 /\ UNCHANGED <<y, y>>
B == x < 3 /\ x' = x + 1 /\ y' = y
C == x' = 1 /\ x' = 2 /\ y' = y
D == x = 3 /\ UNCHANGED <<x, y, x>>
E == y' = 1 - y /\ y' = 1 /\ x' = x
F == x' \in {0, 1} /\ x' > x /\ y' = y
Init == x = 0 /\ y = 0
Next == A \/ B \/ C \/ D \/ E \/ F
Inv == x \in 0..3 /\ y \in 0..1
====
