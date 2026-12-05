---- MODULE PrunedChecks ----
\* TLC checks invariants and [][A]_v properties on the states and steps CONSTRAINT and
\* ACTION_CONSTRAINT prune, so each failure below happens only on a pruned state
EXTENDS Naturals, FiniteSets
VARIABLES x, seen
vars == <<x, seen>>

Init == x = 0 /\ seen = {}
Inc == x' = x + 1 /\ seen' = seen \cup {x}
Reset == x > 1 /\ x' = 0 /\ UNCHANGED seen
Next == Inc \/ Reset
Spec == Init /\ [][Next]_vars

Bound == x <= 2
Residual == x + Cardinality(seen) < 5
StepOk == x' <= 2

Inv == x <= 2
SumInv == x + Cardinality(seen) < 6
TypeOK == x \in 0..3 /\ seen \subseteq 0..2
NoBigStep == [][x' <= 2]_vars
NoHugeStep == [][x' <= 3]_vars
====
