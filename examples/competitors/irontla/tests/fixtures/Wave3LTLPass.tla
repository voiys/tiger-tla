---- MODULE Wave3LTLPass ----
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = 1 - x
Spec == Init /\ [][Next]_x /\ WF_x(Next)
P1 == <>(x = 0 /\ <>(x = 1))
P2 == []<>(x = 0 /\ []<>(x = 1))
====
