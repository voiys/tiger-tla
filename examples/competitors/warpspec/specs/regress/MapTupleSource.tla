--------------------------- MODULE MapTupleSource ---------------------------
\* a function TLC builds on an interval keeps it as its domain and tests each key of the
\* other domain an integer, so the model value m stops it; one built on the set {1} finds
\* m only unequal, while the run holds both as functions on 1..1 and stops there
EXTENDS Integers
CONSTANT m
VARIABLES d, x
Init == /\ d \in {{m}, {m, 0}}
        /\ x = 0
Next == UNCHANGED <<d, x>>
Interval == [k \in d |-> 0] /= [i \in 1..1 |-> x]
OnSet == [k \in d |-> 0] /= [i \in {1} |-> x]
=============================================================================
