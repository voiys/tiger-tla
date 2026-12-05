-------------------------- MODULE ConstraintErrorOrder --------------------------
\* TLC evaluates Bound's conjuncts in order, so dividing by x = 0 is its error before
\* y <= 3 would prune the successor
EXTENDS Integers
VARIABLES x, y
Init == x = 1 /\ y = 0
Next == x' = 0 /\ y' = 5
Bound == 10 \div x > 0 /\ y <= 3
==============================================================================
