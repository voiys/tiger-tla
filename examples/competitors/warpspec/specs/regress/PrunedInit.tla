---------------------------- MODULE PrunedInit ----------------------------
\* TLC checks invariants on initial states the CONSTRAINT then prunes, and the
\* Bitwise operators on negative integers follow TLC's 32-bit Java overrides
EXTENDS Integers, Bitwise
VARIABLE x
Init == x \in -3..3
Next == x < 2 /\ x' = x + 1
Small == x < 2
Inv == x < 4 /\ (x & (-2)) <= x /\ (x | (-8)) < 0 /\ ((x ^^ (-1)) = -x - 1)
=============================================================================
