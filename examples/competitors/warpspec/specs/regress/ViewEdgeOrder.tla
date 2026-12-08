---- MODULE ViewEdgeOrder ----
\* Under a VIEW, Wrong and Right both step from x = 2 to the view of x = 0; TLC keeps the
\* first of them Next generates, so strong fairness on Right is met only where Right comes
\* first, and the lasso closes with Right
EXTENDS Naturals
VARIABLE x
Init == x = 0
Go == x = 0 /\ x' = 2
Wrong == x = 2 /\ x' = 0
Right == x = 2 /\ x' = 1
WrongFirst == Init /\ [][Go \/ Wrong \/ Right]_x /\ WF_x(Go) /\ SF_x(Right)
RightFirst == Init /\ [][Go \/ Right \/ Wrong]_x /\ WF_x(Go) /\ SF_x(Right)
View == x \div 2
Live == <>(x = 3)
====
