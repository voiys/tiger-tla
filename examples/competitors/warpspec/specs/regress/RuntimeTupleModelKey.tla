---- MODULE RuntimeTupleModelKey ----
EXTENDS Integers, Sequences
CONSTANTS A, B
VARIABLES s, k
Init == s = <<0>> /\ k \in {A, B}
Next == s' = <<0, 1>> /\ UNCHANGED k
Inv == [s EXCEPT ![k] = @] = s
====
