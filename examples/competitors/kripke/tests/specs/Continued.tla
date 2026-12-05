------------------------------ MODULE Continued ------------------------------
\* -continue: six states violate an invariant, (2, 2) both; TLC reports each
\* state once, under the first invariant it violates, and goes on.
EXTENDS Naturals
VARIABLE x, y
Init == x = 0 /\ y = 0
Next == \/ x < 3 /\ x' = x + 1 /\ UNCHANGED y
        \/ y < 2 /\ y' = y + 1 /\ UNCHANGED x
NotTwo == x # 2
NoY == y # 2
=============================================================================
