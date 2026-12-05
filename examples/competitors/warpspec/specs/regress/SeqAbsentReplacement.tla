---- MODULE SeqAbsentReplacement ----
EXTENDS Integers, Sequences
VARIABLES s, k
Init == s = <<TRUE>> /\ k = 2
Next == s' = <<TRUE, TRUE>> /\ k' = 3
Inv == [s EXCEPT ![k] = @ + 1] = s
====
