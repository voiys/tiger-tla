---- MODULE SparseTupClash ----
\* TLC compares tuples element by element, so a tuple equal to a member of a sparse set up
\* to an element of another kind is an evaluation error
EXTENDS Naturals
VARIABLE s
Init == s = {}
Next == s' = IF s = {} THEN {<<1, 1>>} ELSE s
TypeOK == s \subseteq (1..100) \X (1..100)
Inv == <<1, TRUE>> \notin s
====
