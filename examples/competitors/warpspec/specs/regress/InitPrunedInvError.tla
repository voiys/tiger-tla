---- MODULE InitPrunedInvError ----
EXTENDS Naturals, Sequences
VARIABLE x
Init == x \in 0..1
Next == UNCHANGED x
Limit == x < 0
Inv == Len((<<>>)[x]) = 0
====
