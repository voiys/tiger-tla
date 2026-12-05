---- MODULE ShapeRecFields ----
EXTENDS Integers, Sequences
VARIABLE x
Init == x = [a |-> 1]
Next == x' = [a |-> 1, b |-> 2]
Spec == Init /\ [][Next]_x
Inv == TRUE
====
