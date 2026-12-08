---- MODULE ViewSiblingsReverse ----
\* Two sibling sinks under an identity VIEW: TLC prints 0 -> 2 under -fp 0 and 0 -> 1 under
\* -fp 34; neither sink has a step whose replay can fail
EXTENDS Naturals
VARIABLE x
Init == x = 0
Left == x = 0 /\ x' = 1
Right == x = 0 /\ x' = 2
Hold == x \in 1..2 /\ UNCHANGED x
Next == Right \/ Left \/ Hold
Spec == Init /\ [][Next]_x /\ WF_x(Next)
V == x
P == []<>(x = 0)
====
