---- MODULE Pointwise ----
\* Operators given point by point in the configuration (F(a) = v): a
\* declared constant and a definition, each a table of its points.
EXTENDS Naturals
CONSTANT F(_), G(_, _), m
D(a) == a + 100
VARIABLE x
Init == x = 0
Next == x < 2 /\ x' = x + 1
Inv == F(x) \in {7, 8, 9} /\ G(x, "s") = x /\ D(x) = 5 /\ F(m) = {1}
Missing == G(x + 3, "s") = 0
====
