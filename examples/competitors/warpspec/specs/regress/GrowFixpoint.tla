---- MODULE GrowFixpoint ----
\* Reachability fixpoint over a runtime set, used in an invariant.
EXTENDS Naturals, FiniteSets
Nodes == 1..3
VARIABLES kids
TypeOK == kids \in [Nodes -> SUBSET Nodes]
RECURSIVE Grow(_)
Grow(S) == LET S2 == S \cup UNION { kids[n] : n \in S }
           IN  IF S2 = S THEN S ELSE Grow(S2)
Init == kids = [n \in Nodes |-> {}]
Next == \E n, c \in Nodes : /\ c \notin kids[n]
                             /\ Cardinality(kids[n]) < 1
                             /\ kids' = [kids EXCEPT ![n] = @ \cup {c}]
Reach == Grow({1}) \subseteq Nodes
====
