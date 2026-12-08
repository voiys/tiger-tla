---- MODULE Fair ----
\* Weak fairness on lassos: stuttering at 0 is unfair, the cycle is fair.
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 3
Spec == Init /\ [][Next]_x /\ WF_x(Next)
U == [x : 0..2]
P == []<>(x = 2)
====
