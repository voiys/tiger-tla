---- MODULE ViewSinkScc ----
\* Both {1} (sink) and {0, 5, 3} (upstream) are fair accepting components under VIEW V.
\* TLC completes Tarjan's sink component {1} first and prints 0 -> 1 stuttering.
EXTENDS Naturals
VARIABLE x
Init == x = 0
Edge0to1 == x = 0 /\ x' = 1
Edge0to5 == x = 0 /\ x' = 5
Edge0to0 == x = 0 /\ x' = 0
Edge1to1 == x = 1 /\ x' = 1
Edge2to4 == x = 2 /\ x' = 4
Edge2to1 == x = 2 /\ x' = 1
Edge3to5 == x = 3 /\ x' = 5
Edge3to0 == x = 3 /\ x' = 0
Edge3to3 == x = 3 /\ x' = 3
Edge4to3 == x = 4 /\ x' = 3
Edge4to5 == x = 4 /\ x' = 5
Edge4to4 == x = 4 /\ x' = 4
Edge5to3 == x = 5 /\ x' = 3
Edge5to0 == x = 5 /\ x' = 0
Next == Edge0to1 \/ Edge0to5 \/ Edge0to0 \/ Edge1to1 \/ Edge2to4 \/ Edge2to1 \/ Edge3to5 \/ Edge3to0 \/ Edge3to3 \/ Edge4to3 \/ Edge4to5 \/ Edge4to4 \/ Edge5to3 \/ Edge5to0
Spec == Init /\ [][Next]_x /\ WF_x(Next)
V == CASE x = 0 -> 0 [] x = 1 -> 1 [] x = 2 -> 2 [] x = 3 -> 3 [] x = 4 -> 1 [] x = 5 -> 2 [] OTHER -> x
TypeOK == x \in 0..5
P == []<>(x = 4)
====
