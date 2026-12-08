---- MODULE ViewSiblingReplay8 ----
\* Two fair accepting components under VIEW V: the sink x = 1, and the views of x = 2, 3, 4,
\* whose every step goes to a concrete alias in 5..7 that can only hold. TLC's search
\* completes the second first under every -fp tried and stops with "Failed to recover the
\* next state from its fingerprint"
EXTENDS Naturals
VARIABLE x
Init == x = 0
Good == x = 0 /\ x' = 1
A == x = 0 /\ x' = 2
B == x = 0 /\ x' = 3
C == x = 0 /\ x' = 4
AtoAltB == x = 2 /\ x' = 6
BtoAltC == x = 3 /\ x' = 7
CtoAltA == x = 4 /\ x' = 5
Hold == x \in {1,5,6,7} /\ UNCHANGED x
Next == Good \/ A \/ B \/ C \/ AtoAltB \/ BtoAltC \/ CtoAltA \/ Hold
Spec == Init /\ [][Next]_x /\ WF_x(Next)
V == IF x = 1 THEN 8 ELSE IF x \in 5..7 THEN x - 3 ELSE x
P == []<>(x = 0)
====
