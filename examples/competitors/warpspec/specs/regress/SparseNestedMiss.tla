---- MODULE SparseNestedMiss ----
\* Sets of sets TLC stops comparing before a clash: an inner set of another size, an
\* outer set of another size, and a first pair that is unequal
EXTENDS Naturals
VARIABLE s
Init == s = {}
Next == s' = {[a |-> 1, v |-> {{1}}], [a |-> 2, v |-> {{}, {1}}]}
TypeOK == s \subseteq [a : 1..1000, v : SUBSET SUBSET (1..2)]
Inv == /\ [a |-> 1, v |-> {{TRUE, FALSE}}] \notin s
       /\ [a |-> 1, v |-> {{}, {TRUE}}] \notin s
       /\ [a |-> 2, v |-> {{TRUE}, {TRUE, FALSE}}] \notin s
====
