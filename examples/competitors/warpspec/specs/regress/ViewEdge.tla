---- MODULE ViewEdge ----
\* Under a VIEW, the step from x = 0 to x = 1 and the stutter at x = 0 reach one view; only
\* the step satisfies <<Next>>_x, so the graph of views keeps both edges, and weak fairness
\* is met by the step that never reaches x = 2
EXTENDS Naturals
VARIABLE x
Init == x = 0
Left == x = 0 /\ x' = 1
Right == x = 0 /\ x' = 2
Stop == x = 2 /\ UNCHANGED x
Next == Left \/ Right \/ Stop
Spec == Init /\ [][Next]_x /\ WF_x(Next)
View == x \div 2
ReachesTwo == <>(x = 2)
====
