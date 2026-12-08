---- MODULE RedAstraFairAngle ----
EXTENDS Naturals
VARIABLES x, y
vars == <<x,y>>
Init == /\ x = 0 /\ y = 0
A == \E n \in 0..1 : /\ x' = n /\ y' = 1 - y
Reset == /\ x' = 0 /\ UNCHANGED y
Next == A \/ Reset
Spec == Init /\ [][Next]_vars /\ WF_x(A)
Hit == <>(x = 1)
====
