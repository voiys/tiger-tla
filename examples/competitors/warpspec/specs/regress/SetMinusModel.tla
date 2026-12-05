---- MODULE SetMinusModel ----
EXTENDS Naturals, Sequences
CONSTANT Nodes
VARIABLE q, lvl
Init == q = <<>> /\ lvl = 0
Next == lvl < 2 /\ lvl' = lvl + 1 /\ ((\E n \in Nodes \ DOMAIN q : q' = q) \/ (\E n \in Nodes \cap DOMAIN q : q' = <<>>) \/ q' = Append(q, lvl))

Inv == Len(q) <= 3
====
