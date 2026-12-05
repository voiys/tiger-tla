---- MODULE SparseEqClash ----
\* TLC compares two sets of one size member by member, so a sparse set of integers equal
\* in size to a set of Booleans is an evaluation error
EXTENDS Naturals
VARIABLE s
Init == s = {}
Next == s' = IF s = {} THEN {1} ELSE s
TypeOK == s \subseteq 0..9999
Inv == s # {TRUE}
====
