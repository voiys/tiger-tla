---------------------------- MODULE GuardErr ----------------------------
\* TLC evaluates an action's conjuncts in order, so the division by zero in the
\* second disjunct stops the run at x = 2 although the guard after it never
\* holds there
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == \/ x < 3 /\ x' = x + 1
        \/ 10 \div (2 - x) > 0 /\ x > 5 /\ x' = x
=============================================================================
