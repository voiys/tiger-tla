---- MODULE SparseMemKind ----
\* TLC stops on comparing a Boolean with an integer, so testing TRUE against a nonempty
\* sparse set of integers is an evaluation error, while against the empty set it is FALSE
EXTENDS Naturals
VARIABLE s
Init == s = {}
Next == s' = IF s = {} THEN {4999} ELSE s
TypeOK == s \subseteq 1..5000
Inv == TRUE \notin s
====
