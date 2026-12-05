---- MODULE InitInvariantError ----
EXTENDS Naturals, Sequences
VARIABLE x
Init == x \in 0..1
Next == UNCHANGED x
Inv == Len((<<>>)[x]) = 0
====
