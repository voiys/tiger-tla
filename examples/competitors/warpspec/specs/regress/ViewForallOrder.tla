---- MODULE ViewForallOrder ----
\* TLC walks \A i \in 1..n as the first member, then the rest last first (1, 3, 2), so
\* member 3's y' forks outside member 2's x', and (x, y) = (1, 0) comes before (0, 1)
EXTENDS Naturals
VARIABLES x, y, phase, n
vars == <<x, y, phase, n>>
Init == x = 0 /\ y = 0 /\ phase = 0 /\ n = 3
Step == /\ phase = 0
        /\ phase' = 1
        /\ UNCHANGED n
        /\ \A i \in 1..n:
             CASE i = 2 -> x' \in 0..1
               [] i = 3 -> y' \in 0..1
               [] OTHER -> TRUE
Next == Step \/ (phase = 1 /\ UNCHANGED vars)
V == <<phase, x+y>>
P == <>[](phase = 0 \/ x+y # 1 \/ y = 1)
TypeOK == n \in 3..4 /\ x \in 0..1 /\ y \in 0..1 /\ phase \in 0..1
BadSum == phase = 0 \/ x+y # 1
====
