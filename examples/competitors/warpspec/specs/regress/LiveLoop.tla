---- MODULE LiveLoop ----
\* a lasso whose cycle starts after the first state: 0 -> 1 -> 2 -> 1 -> ...
EXTENDS Naturals
VARIABLE x
TypeOK == x \in 0..2
Init == x = 0
Step == x' = IF x = 2 THEN 1 ELSE x + 1
Spec == Init /\ [][Step]_x /\ WF_x(Step)
BackHome == []<>(x = 0)
====
