---- MODULE NestedTemporal ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x = 0 /\ x' = 1
Spec == Init /\ [][Next]_x
FairSpec == Spec /\ WF_x(Next)
Property == \A a \in {1, 2}: \A b \in 1..a: (x = 0) ~> (x = 1 /\ b <= a)
Bad == \A a \in {1, 2}: \A b \in 1..a: (x = 0) ~> (x = 1 /\ b = 1)
====
