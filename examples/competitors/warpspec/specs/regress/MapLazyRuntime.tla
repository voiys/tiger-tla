--------------------------- MODULE MapLazyRuntime ---------------------------
\* a function TLC never builds, applied to a runtime key: e is evaluated at that key alone,
\* though another key's value needs code before one fails
EXTENDS Integers
VARIABLES k, x
TypeOK == k \in 0..64
Init == /\ k = 0
        /\ x \in 41..42
Next == UNCHANGED <<k, x>>
Inv == [i \in 0..64 |-> IF i = 0 THEN x ELSE 1 \div (1 - i)][k] = x
=============================================================================
