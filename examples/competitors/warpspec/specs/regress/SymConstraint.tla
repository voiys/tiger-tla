---- MODULE SymConstraint ----
\* the CONSTRAINT marks f[a]'s upper bound as constrained and f[b]'s not; both are stored the
\* same way, so SYMMETRY applies
EXTENDS Naturals, TLC
CONSTANTS a, b
S == {a, b}
VARIABLE f
Init == f \in [S -> 0..1]
Inv == f \in [S -> 0..1]
C == f[a] <= 1
Next == UNCHANGED f
Perms == Permutations(S)
====
