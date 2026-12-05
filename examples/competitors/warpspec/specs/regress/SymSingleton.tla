---- MODULE SymSingleton ----
\* The marker field holds only a, so swapping a and b takes a record outside its type: refused,
\* as every image outside the type is, though the field takes no bits
EXTENDS TLC, Naturals, Sequences
CONSTANTS a, b
VARIABLE q
P == {a,b}
Init == q = <<>>
TypeOK == q \in Seq([id : P, marker : {a}]) /\ Len(q) <= 1
Add(p) == q = <<>> /\ q' = <<[id |-> p, marker |-> a]>>
Clear == q # <<>> /\ q' = <<>>
Next == Clear \/ \E p \in P : Add(p)
Perms == Permutations(P)
====
