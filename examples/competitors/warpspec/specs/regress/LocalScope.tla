------------------------------ MODULE LocalScope ------------------------------
\* Step and Cap here are not LocalScopeLib's LOCAL ones, which only Bump sees: x steps by 2
\* up to 6 and y by 1 up to 3
EXTENDS Naturals, LocalScopeLib

VARIABLES x, y

Step(n) == n + 1
Cap == 3

Init == x = 0 /\ y = 0

Next ==
    \/ x' = Bump(x) /\ y' = y
    \/ y' = (IF Step(y) > Cap THEN 0 ELSE Step(y)) /\ x' = x

Inv == x \in {0, 2, 4, 6} /\ y \in 0..Cap
=============================================================================
