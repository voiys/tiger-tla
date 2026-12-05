---- MODULE SparseClashMiss ----
\* Values of another kind that TLC never compares with a member: a record or tuple that
\* differs from every member before its Boolean field, and a set of another size
EXTENDS Naturals
VARIABLES r, t, s
Init == r = {} /\ t = {} /\ s = {}
Next == /\ r' = IF r = {} THEN {[a |-> 1, b |-> 1]} ELSE r
        /\ t' = IF t = {} THEN {<<1, 1>>} ELSE t
        /\ s' = IF s = {} THEN {1} ELSE s
TypeOK == /\ r \subseteq [a : 1..100, b : 1..100]
          /\ t \subseteq (1..100) \X (1..100)
          /\ s \subseteq 0..9999
Inv == /\ [a |-> 2, b |-> TRUE] \notin r
       /\ <<2, TRUE>> \notin t
       /\ s # {TRUE, FALSE}
====
