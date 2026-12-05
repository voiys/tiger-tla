---- MODULE SparseJoinMiss ----
\* Such records TLC stops comparing before their sets clash: a field before it that
\* differs, sets of different sizes, or sets of sets of different sizes
EXTENDS Naturals
VARIABLES p, q, r, t
Init == /\ p = {[a |-> 1, c |-> {2}]}
        /\ q = {[a |-> 2, c |-> {TRUE}]}
        /\ r = {[a |-> 1, c |-> {TRUE, FALSE}]}
        /\ t = {[a |-> 1, c |-> {TRUE}], [a |-> 2, c |-> {TRUE}]}
Next == UNCHANGED <<p, q, r, t>>
TypeOK == /\ p \subseteq [a : 0..9999, c : SUBSET {1, 2}]
          /\ q \subseteq [a : 0..9999, c : SUBSET BOOLEAN]
          /\ r \subseteq [a : 0..9999, c : SUBSET BOOLEAN]
          /\ t \subseteq [a : 0..9999, c : SUBSET BOOLEAN]
Inv == p # q /\ p # r /\ p # t
====
