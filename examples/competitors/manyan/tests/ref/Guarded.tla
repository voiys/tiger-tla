---- MODULE Guarded ----
\* A condition on x' before x' is given: TLC cannot enumerate it, so
\* neither ENABLED; ref keeps it for when x' is given, and decides the
\* fairness without a universe as with one.
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' >= 0 /\ x' = (x + 1) % 3
Spec == Init /\ [][Next]_x /\ WF_x(Next)
U == [x : 0..2]
P == []<>(x = 2)
====
