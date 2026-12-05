---- MODULE StutterEventually ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x = 0 /\ x' = 1
Spec == Init /\ [][Next]_x
FairSpec == Spec /\ WF_x(Next)
Stable == <>[](x = 1)
====
