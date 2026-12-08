---- MODULE OneViewComponent ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Left == x = 0 /\ x' = 1
Right == x = 0 /\ x' = 2
Return == x \in 1..2 /\ x' = 0
Next == Left \/ Right \/ Return
Spec == Init /\ [][Next]_x /\ WF_x(Next)
V == x
TypeOK == x \in 0..2
P == <>(x = 9)
====
