---- MODULE PrimedEnabled ----
\* (ENABLED A)' is ENABLED A in the next state: x counts up only to where
\* A is still enabled, so the model deadlocks at x = 1.
EXTENDS Naturals
VARIABLE x
A == x < 2 /\ x' = x + 1
Init == x = 0
Next == x' = x + 1 /\ (ENABLED A)'
U == [x : 0..3]
====
