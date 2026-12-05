---- MODULE ActionInvErr ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1 - x
Spec == Init /\ [][Next]_x
BadInv == x' = 1
====
