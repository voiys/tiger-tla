---- MODULE VarTupleEq ----
EXTENDS Integers
CONSTANT NULL
VARIABLE x

Init == x = NULL
Next == \E k \in 0..64 : x' = [f |-> k]
Inv == x /= <<>>
====
