---- MODULE SparseSetField ----
\* TLC compares a set-valued field by size and then member by member, so {TRUE} against a
\* member's {1} is its evaluation error
EXTENDS Naturals
VARIABLE s
Init == s = {}
Next == s' = {[a |-> 1, v |-> {1}]}
TypeOK == s \subseteq [a : 1..1000, v : SUBSET (1..3)]
Inv == [a |-> 1, v |-> {TRUE}] \notin s
====
