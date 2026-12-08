---- MODULE ViewLasso ----
\* View 2 stands for x = 2 and holds x = 3 too: a lasso entering the cycle of views 1 and 2 at
\* view 1 steps to x = 3, which cannot close it, so TLC's enters through x = 2
EXTENDS Naturals
VARIABLE x
Init == x = 0
ToA == x = 0 /\ x' = 1
ToB == x = 0 /\ x' = 2
AtoB == x = 1 /\ x' = 3
BtoA == x = 2 /\ x' = 1
Hold == x = 3 /\ UNCHANGED x
Next == ToA \/ ToB \/ AtoB \/ BtoA \/ Hold
Spec == Init /\ [][Next]_x /\ WF_x(Next)
V == IF x = 3 THEN 2 ELSE x
P == []<>(x = 4)
====
