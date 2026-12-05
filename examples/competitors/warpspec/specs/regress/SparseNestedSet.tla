---- MODULE SparseNestedSet ----
\* TLC compares sets of sets pair by pair in order: {} with {}, then {TRUE} with {1},
\* which is its evaluation error
EXTENDS Naturals
VARIABLE s
Init == s = {}
Next == s' = {[a |-> 1, v |-> {{1}}], [a |-> 2, v |-> {{}, {1}}]}
TypeOK == s \subseteq [a : 1..1000, v : SUBSET SUBSET (1..2)]
Inv == [a |-> 2, v |-> {{}, {TRUE}}] \notin s
====
