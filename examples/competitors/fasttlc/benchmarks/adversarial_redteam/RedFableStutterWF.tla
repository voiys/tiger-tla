---- MODULE RedFableStutterWF ----
EXTENDS Integers
VARIABLE x
A == x = 0 /\ x' = 0
B == x = 0 /\ x' = 1
C == x = 1 /\ x' = 1
Init == x = 0
Next == A \/ B \/ C
Spec == Init /\ [][Next]_x /\ WF_x(A) /\ WF_x(C)
Live == <>(x = 1)
====
