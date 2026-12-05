---- MODULE InvBoundConViol ----
\* An invariant bound under a looser CONSTRAINT that Next steps past inside the
\* constraint: x = 2 is reported as violating Inv
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = x + 1
Inv == x < 2
Limit == x <= 5
====
