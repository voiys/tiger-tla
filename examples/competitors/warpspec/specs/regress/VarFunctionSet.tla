---- MODULE VarFunctionSet ----
EXTENDS Integers
CONSTANT NULL
VARIABLE x

Init == x = NULL
Next == \E k \in 0..64 : x' = [f |-> k]
Inv == (x \in [{"f"} -> 0..64]) = (x /= NULL)
====
