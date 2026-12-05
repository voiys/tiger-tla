---- MODULE SparseSubsetStop ----
\* TLC stops a \subseteq b at the first member b lacks, so a later member whose field
\* would clash with a member of b is never compared
EXTENDS Naturals
VARIABLE y
Init == y = {}
Next == y' = {[a |-> 1, c |-> 1]}
TypeOK == y \subseteq [a : 0..100, c : 0..100]
Inv == ~({[a |-> 0, c |-> 1], [a |-> 1, c |-> TRUE]} \subseteq y)
====
