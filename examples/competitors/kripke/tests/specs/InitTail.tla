------------------------------ MODULE InitTail ------------------------------
\* Once the initial predicate has given every variable its value, the rest
\* is evaluated, not walked, as TLC's: the disjunction below, with both
\* sides true for x = 2, gives that state once.
EXTENDS Naturals
VARIABLE x
Init == x \in {1, 2} /\ (x > 0 \/ x > 1) /\ \E y \in {1, 2} : y <= x
Next == UNCHANGED x
=============================================================================
