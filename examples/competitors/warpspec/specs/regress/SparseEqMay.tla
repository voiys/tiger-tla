---- MODULE SparseEqMay ----
\* A union widens the set field to integers and Booleans, so {1} may clash with a member
\* {TRUE}; TLC never compares the two, and the sets are equal
EXTENDS Naturals
VARIABLE s
Init == s = {[a |-> 1, v |-> {1}]}
Next == UNCHANGED s
TypeOK == s \subseteq [a : 1..1000, v : SUBSET (1..3)]
Inv == s \cup {[a |-> 2, v |-> {TRUE}]} = {[a |-> 1, v |-> {1}], [a |-> 2, v |-> {TRUE}]}
====
