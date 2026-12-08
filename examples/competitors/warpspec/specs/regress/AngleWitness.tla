---- MODULE AngleWitness ----
\* ENABLED <<A>>_x walks A's \E, which assigns x', before it tests that x changed
EXTENDS Naturals
VARIABLES x, n
Init == x = 0 /\ n \in {10, 11}
Next == UNCHANGED <<x, n>>
A == \E i \in 1..n : x' = i /\ UNCHANGED n
Inv == ENABLED <<A>>_x
====
