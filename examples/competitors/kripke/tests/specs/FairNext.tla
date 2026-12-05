------------------------------ MODULE FairNext ------------------------------
\* Weak fairness of the whole next-state action, with a constraint that
\* cuts the only step out of x = 2: ENABLED takes no constraint.
EXTENDS Naturals

VARIABLE x

Init == x = 0
Next == (x < 3 /\ x' = x + 1) \/ (x = 3 /\ UNCHANGED x)
Spec == Init /\ [][Next]_x /\ WF_x(Next)

Reaches == <>(x = 2)
Ends == <>(x = 3)
Recurs == []<>(x = 0)
Cut == x < 3
=============================================================================
