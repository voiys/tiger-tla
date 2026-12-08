---- MODULE ViewReplayTrap ----
\* V(2) = V(4) = 2: the accepting component {view 2, view 3} is entered at view 3 (0 -> 3),
\* whose step CtoOtherB lands on x = 4, which has no step back to view 3. TLC stops with
\* exit 1 ("Failed to recover the next state from its fingerprint").
EXTENDS Naturals
VARIABLE x
Init == x = 0
ToA == x = 0 /\ x' = 1
ToC == x = 0 /\ x' = 3
AtoB == x = 1 /\ x' = 2
BtoC == x = 2 /\ x' = 3
BtoA == x = 2 /\ x' = 1
CtoOtherB == x = 3 /\ x' = 4
OtherBtoB == x = 4 /\ x' = 2
OtherBtoA == x = 4 /\ x' = 1
Next == ToA \/ ToC \/ AtoB \/ BtoC \/ BtoA \/ CtoOtherB \/ OtherBtoB \/ OtherBtoA
Spec == Init /\ [][Next]_x /\ WF_x(Next)
V == IF x = 4 THEN 2 ELSE x
P == []<>(x = 1)
====
