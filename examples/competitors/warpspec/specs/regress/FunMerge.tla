---- MODULE FunMerge ----
EXTENDS Naturals, TLC
CONSTANT Nodes
VARIABLE L, lvl
Init == L = [n \in {} |-> 0] /\ lvl = 0
Next == /\ lvl < 3
        /\ lvl' = lvl + 1
        /\ \E n \in Nodes \ DOMAIN L : L' = (n :> lvl) @@ L
Overwrite == \E n \in DOMAIN L : L' = L @@ (n :> 9) /\ UNCHANGED lvl
Inv == \A n \in DOMAIN L : L[n] <= 3
====
