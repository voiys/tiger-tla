---------------------------- MODULE DeadErr ----------------------------
\* a branch that ends at FALSE still raises the error TLC meets before it, at x = 2
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == \/ x < 3 /\ x' = x + 1
        \/ 10 \div (2 - x) > 0 /\ FALSE /\ x' = x
=============================================================================
