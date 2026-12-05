---- MODULE PropConst ----
EXTENDS Naturals
CONSTANT Hold
VARIABLE x
Init == x = 0
Next == x' = 1 - x
Spec == Init /\ [][Next]_x
====
