---- MODULE VarRuntimeTupleEqRight ----
EXTENDS Integers, TLC
CONSTANT NULL
VARIABLES x, k
Init == x = NULL /\ k \in {1, 2}
Next == UNCHANGED k /\ \E v \in 0..64 : x' = [f |-> v]
Inv == ~(x = <<k, k>>)
====
