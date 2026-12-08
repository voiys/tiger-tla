---- MODULE ViewBoundsOrder ----
\* Multi-bound action \E varies the first bound fastest in TLC: (x, y) = (1, 0) comes before
\* (0, 1). Under VIEW V both map to <<1, 1>>, so TLC keeps (1, 0) and violates P.
EXTENDS Naturals
VARIABLES x, y, phase
vars == <<x, y, phase>>
Init == x = 0 /\ y = 0 /\ phase = 0
Step == /\ phase = 0
        /\ phase' = 1
        /\ \E i \in 0..1, j \in 0..1:
             /\ x' = i
             /\ y' = j
Hold == phase = 1 /\ UNCHANGED vars
Next == Step \/ Hold
V == <<phase, x + y>>
P == <>[](phase = 0 \/ x + y # 1 \/ y = 1)
BadSum == phase = 0 \/ x + y # 1
====
