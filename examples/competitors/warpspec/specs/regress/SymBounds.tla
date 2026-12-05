---- MODULE SymBounds ----
\* the invariant gives f[a] and f[b] different bounds, so their encodings differ; SYMMETRY
\* over them must be refused rather than copy bits between the two
EXTENDS Naturals, TLC
CONSTANTS a, b
S == {a, b}
VARIABLE f
Init == f \in [S -> 1..2]
Inv == /\ f \in [S -> 0..3]
       /\ f[a] <= 2
       /\ f[b] >= 1
Next == UNCHANGED f
Perms == Permutations(S)
====
