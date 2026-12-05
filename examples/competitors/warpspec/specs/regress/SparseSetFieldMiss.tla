---- MODULE SparseSetFieldMiss ----
\* Set-valued fields TLC never compares member by member: sets of another size than the
\* member's, and a record that differs before its set
EXTENDS Naturals
VARIABLE s
Init == s = {}
Next == s' = {[a |-> 1, v |-> {1}]}
TypeOK == s \subseteq [a : 1..1000, v : SUBSET (1..3)]
Inv == /\ [a |-> 1, v |-> {TRUE, FALSE}] \notin s
       /\ [a |-> 1, v |-> {}] \notin s
       /\ [a |-> 2, v |-> {TRUE}] \notin s
====
