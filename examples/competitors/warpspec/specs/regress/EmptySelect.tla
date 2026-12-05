---- MODULE EmptySelect ----
EXTENDS Naturals
CONSTANT Procs
VARIABLES g, x
Init == g = [p \in Procs |-> 0] /\ x = 0
Next == x < 2 /\ x' = x + 1 /\ g' = [p \in DOMAIN g |-> g[p] + 1]
====
