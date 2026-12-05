---- MODULE VarMixedField ----
EXTENDS Integers
CONSTANT NULL
VARIABLE x

Init == x = NULL
Next == \/ \E k \in 0..64 : x' = [f |-> k]
        \/ x' = [f |-> TRUE]
Inv == x = NULL \/ x /= NULL
====
