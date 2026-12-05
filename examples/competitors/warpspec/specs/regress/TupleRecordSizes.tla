---- MODULE TupleRecordSizes ----
EXTENDS TLC
\* A tuple is unequal to a record or function of another size or of indices alone, which
\* TLC finds without comparing their domains
VARIABLE x
Init == x = 0
Next == UNCHANGED x
Inv == <<x, 1>> # [a |-> 1] /\ (2 :> x) # <<1>>
====
