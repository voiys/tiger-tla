---- MODULE ViewLive ----
\* Liveness under a VIEW, checked as TLC does on the graph of views: each view's node is the
\* first state found with it, and its successors are that state's
EXTENDS Naturals
VARIABLES x, n
vars == <<x, n>>
Init == x = 0 /\ n = 0
Next == x' = 1 - x /\ n' = (n + 1) % 4
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
View == x
Live == []<>(x = 1)
Settles == <>[](x = 0)
====
