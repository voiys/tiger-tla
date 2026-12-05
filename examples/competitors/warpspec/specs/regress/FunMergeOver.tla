---- MODULE FunMergeOver ----
EXTENDS Naturals, TLC
CONSTANT Nodes
VARIABLE L, lvl
Init == L = [n \in {} |-> 0] /\ lvl = 0
Add == /\ lvl < 2
       /\ lvl' = lvl + 1
       /\ \E n \in Nodes \ DOMAIN L : L' = (n :> lvl) @@ L
Overwrite == /\ lvl = 2
             /\ \E n \in DOMAIN L : L' = L @@ (n :> 9) /\ L[n] = 1
             /\ UNCHANGED lvl
Next == Add \/ Overwrite
Inv == \A n \in DOMAIN L : L[n] <= 3
====
