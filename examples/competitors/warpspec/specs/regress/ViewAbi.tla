---- MODULE ViewAbi ----
\* Under a VIEW of x \div 2, x = 0 and its successor x = 1 are one view, so Reach holds only
\* where the tableau reads the successor Next generated (host/tests/fixtures/view_live.c)
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x = 0 /\ x' = 1
Spec == Init /\ [][Next]_x /\ WF_x(Next)
V == x \div 2
Reach == <>(x = 1)
====
