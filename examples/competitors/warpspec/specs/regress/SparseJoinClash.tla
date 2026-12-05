---- MODULE SparseJoinClash ----
\* Records whose set field holds integers on one side and Booleans on the other share a
\* member type, yet TLC comparing {2} with {TRUE} is its evaluation error
EXTENDS Naturals
VARIABLES p, q
Init == p = {[a |-> 1, c |-> {2}]} /\ q = {[a |-> 1, c |-> {TRUE}]}
Next == UNCHANGED <<p, q>>
TypeOK == /\ p \subseteq [a : 0..9999, c : SUBSET {1, 2}]
          /\ q \subseteq [a : 0..9999, c : SUBSET BOOLEAN]
Inv == p # q
====
