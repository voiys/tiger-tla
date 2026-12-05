---- MODULE VarPackedTupleRight ----
EXTENDS Integers, Sequences
CONSTANT NULL
VARIABLES x, s
Init == x = NULL /\ s = <<0, 0>>
Next == s' = <<>> /\ \E v \in 0..64 : x' = [f |-> v]
Inv == IF Len(s) = 0 THEN x /= s ELSE TRUE
====
