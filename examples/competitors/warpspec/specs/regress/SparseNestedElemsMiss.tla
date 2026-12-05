---- MODULE SparseNestedElemsMiss ----
\* Set literals of runtime values TLC stops comparing before a clash: an inner set of
\* another size, and a record that differs before its set
EXTENDS Naturals
VARIABLES s, b
Init == s = {} /\ b = TRUE
Next == s' = {[a |-> 1, v |-> {{1}}]} /\ UNCHANGED b
TypeOK == /\ s \subseteq [a : 1..1000, v : SUBSET SUBSET (1..2)]
          /\ b \in BOOLEAN
Inv == /\ [a |-> 1, v |-> {{b, ~b}}] \notin s
       /\ [a |-> 2, v |-> {{b}}] \notin s
====
