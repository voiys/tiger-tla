---- MODULE InvBoundLe ----
\* An invariant bound that a nondeterministic Next jumps past
EXTENDS Naturals
VARIABLE x
Init == x = 0
Next == x' \in 0..3
Inv == x <= 1
====
