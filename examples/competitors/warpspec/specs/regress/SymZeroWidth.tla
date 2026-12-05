---- MODULE SymZeroWidth ----
\* A sequence of up to 64 functions whose values take no bits: only its length is stored, and
\* its length codes need more than a 64-bit mask
EXTENDS TLC, Naturals, Sequences
CONSTANTS a, b
VARIABLE q
P == {a,b}
F == [p \in P |-> 0]
Init == q = <<>>
TypeOK == q \in Seq([P -> 0..0]) /\ Len(q) <= 64
Add == q = <<>> /\ q' = <<F>>
Clear == q # <<>> /\ q' = <<>>
Next == Clear \/ Add
Perms == Permutations(P)
====
