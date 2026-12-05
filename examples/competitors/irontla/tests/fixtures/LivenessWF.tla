---- MODULE LivenessWF ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1 - x
Spec == Init /\ [][Next]_x /\ WF_x(Next)
Live == []<>(x = 1)
LeadsTo == (x = 0) ~> (x = 1)
====
