---- MODULE CupRuntimeIntoEnum ----
\* a field holding a model value or a set takes the union of a set and a runtime k, whose
\* stated range bounds the sets the field may hold
EXTENDS Naturals
CONSTANT None
VARIABLES r, k
Init == r = [s |-> None] /\ k = 0
TypeOK == k \in 0..1
Next == /\ k' \in 0..1
        /\ r' = [r EXCEPT !.s = IF @ = None THEN {} ELSE @ \cup {k}]
====
