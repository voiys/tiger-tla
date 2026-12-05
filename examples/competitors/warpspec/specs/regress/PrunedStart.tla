---- MODULE PrunedStart ----
\* TLC checks invariants and a PROPERTY's state predicates on the initial states CONSTRAINT
\* prunes, so x = 3 fails Low though the search never keeps it
EXTENDS Naturals
VARIABLE x

Init == x \in 0..3
Next == x < 2 /\ x' = x + 1
Spec == Init /\ [][Next]_x

Small == x < 3
Low == x < 3
====
