---- MODULE RedFableConstraint ----
EXTENDS Integers
VARIABLES x, y
Init == x = 0 /\ y = 0
Up == x' = x + 1 /\ y' = y
Tog == y' = 1 - y /\ x' = x
Next == Up \/ Tog
Bound == x <= 3
NoBack == ~(y = 1 /\ y' = 0)
Inv == x <= 4 /\ y \in 0..1
====
