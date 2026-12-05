---- MODULE SparseVarClash ----
\* A variant record is compared with a sparse set's members as the record it holds: once it
\* holds one that matches a member up to a Boolean field the member holds as an integer,
\* TLC stops with an evaluation error
EXTENDS Naturals
VARIABLES s, p
Init == s = {} /\ p = [a |-> 1]
Next == /\ s' = {[a |-> 1, b |-> 1]}
        /\ p' = IF s = {} THEN p ELSE [a |-> 1, b |-> TRUE]
TypeOK == /\ s \subseteq [a : 1..100, b : 1..100]
          /\ p \in [a : 1..2] \cup [a : 1..2, b : BOOLEAN]
Inv == p \notin s
====
