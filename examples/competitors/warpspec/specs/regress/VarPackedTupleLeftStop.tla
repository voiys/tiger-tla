---- MODULE VarPackedTupleLeftStop ----
EXTENDS Integers, Sequences
CONSTANT NULL
VARIABLES x, s
Init == x = NULL /\ s = <<0, 0>>
Next == s' = <<0, 0, 0>> /\ \E v \in 0..2 : x' = [f |-> v]
Inv == x /= s
====
