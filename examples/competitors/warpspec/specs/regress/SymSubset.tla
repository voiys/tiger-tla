---- MODULE SymSubset ----
\* SYMMETRY must permute model values inside described sets: SUBSET {a} and SUBSET {b} are
\* one orbit, so TLC finds one distinct state
EXTENDS TLC
CONSTANTS a, b
VARIABLE f
Init == f \in {SUBSET {a}, SUBSET {b}}
Inv == f \in {SUBSET {a}, SUBSET {b}}
Next == UNCHANGED f
Perms == Permutations({a, b})
====
