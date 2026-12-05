---- MODULE PrunedUnshown ----
\* Inv first fails on y = 2, which CONSTRAINT prunes, so the run must report it; the trace
\* cannot print that successor's vals, a set literal over x's full range, but that costs
\* only the trace, not the check
EXTENDS Naturals
VARIABLES x, y, vals

Init == x = 0 /\ y = 0 /\ vals = {0, 1}
Next == UNCHANGED x /\ y' = y + 1 /\ vals' = {x}

Bound == y <= 1
TypeOK == x \in 0..10000
Inv == y < 2
====
