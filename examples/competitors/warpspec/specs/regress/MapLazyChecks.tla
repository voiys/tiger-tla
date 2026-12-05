---------------------------- MODULE MapLazyChecks ---------------------------
\* a function TLC never builds, applied to a key of more than 64 values: e at every other
\* key would divide by zero for some x, which TLC never evaluates
EXTENDS Integers
VARIABLES k, x
TypeOK == k \in 0..64
Init == /\ k = 0
        /\ x \in 1..2
Next == UNCHANGED <<k, x>>
Inv == [i \in 0..64 |-> 1 \div (x - i)][k] = 1 \div x
=============================================================================
