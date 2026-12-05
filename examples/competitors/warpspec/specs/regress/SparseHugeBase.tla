---- MODULE SparseHugeBase ----
\* A subset of 25 million records is a sparse set typed from the record set's description
\* rather than by listing it
EXTENDS Naturals, FiniteSets
VARIABLE s
Init == s = {[a |-> 1, b |-> 1]}
Next == s' = IF Cardinality(s) < 3 THEN s \cup {[a |-> 5000, b |-> Cardinality(s)]} ELSE s
TypeOK == s \subseteq [a : 1..5000, b : 1..5000]
Inv == [a |-> 1, b |-> 1] \in s
====
