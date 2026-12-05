---- MODULE SparseNestedCap ----
\* More records than s has room for still stop TLC comparing {TRUE} inside the first
\* with {1} inside s's member
EXTENDS Naturals, FiniteSets
VARIABLE s
Init == s = {}
Next == s' = {[a |-> 1, v |-> {{1}}]}
TypeOK == /\ s \subseteq [a : 1..1000, v : SUBSET SUBSET (1..2)]
          /\ Cardinality(s) <= 1
Inv == ~({[a |-> 1, v |-> {{TRUE}}], [a |-> 2, v |-> {{TRUE}}]} \subseteq s)
====
