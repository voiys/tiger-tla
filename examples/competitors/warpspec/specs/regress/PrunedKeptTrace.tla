---- MODULE PrunedKeptTrace ----
\* Inv first fails on x = 3, a successor CONSTRAINT prunes, and only later on the kept x = 2:
\* a run that checks pruned states, as TLC does, stops at depth 1, and one that does not
\* (a GPU build without the pruned checks) at depth 2, so each trace must end where its run
\* stopped
EXTENDS Naturals
VARIABLE x

Init == x = 0
Jump == x = 0 /\ x' = 3
Step == x < 2 /\ x' = x + 1
Next == Jump \/ Step

Bound == x <= 2
Inv == x # 2 /\ x # 3
====
