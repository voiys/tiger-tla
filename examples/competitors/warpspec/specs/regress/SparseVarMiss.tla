---- MODULE SparseVarMiss ----
\* A variant record TLC never compares field by field with a sparse set's members: one of
\* another field set, or one that differs before its Boolean field; a variant record of the
\* members' field set is found among them
EXTENDS Naturals
VARIABLES s, p, q
Init == s = {} /\ p = [a |-> 1] /\ q = [a |-> 1]
Next == /\ s' = {[a |-> 1, b |-> 1]}
        /\ p' = IF s = {} THEN p ELSE [a |-> 2, b |-> TRUE]
        /\ q' = IF s = {} THEN q ELSE [a |-> 1, b |-> 1]
TypeOK == /\ s \subseteq [a : 1..100, b : 1..100]
          /\ p \in [a : 1..2] \cup [a : 1..2, b : BOOLEAN]
          /\ q \in [a : 1..2] \cup [a : 1..2, b : 1..2]
Inv == /\ p \notin s
       /\ (q \in s) = (s # {} /\ q = [a |-> 1, b |-> 1])
====
