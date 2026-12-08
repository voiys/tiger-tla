---- MODULE Live ----
\* A lasso TLC prints with "Back to state".
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 3
Spec == Init /\ [][Next]_x /\ WF_x(Next)
U == [x : 0..2]
P == <>(x = 5)
====
