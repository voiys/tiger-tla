---- MODULE InvBoundKept ----
\* An invariant bound Next provably stays inside, so it is not widened: 4 distinct states
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 4
TypeOK == x \in 0..3
====
