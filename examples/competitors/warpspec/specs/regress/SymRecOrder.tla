---- MODULE SymRecOrder ----
\* a record set written with its fields in either order is one set, so the two initial
\* values are one orbit under SYMMETRY
EXTENDS TLC
CONSTANTS a, b
VARIABLE f
Init == f \in {[x : {a}, y : BOOLEAN], [y : BOOLEAN, x : {b}]}
Inv == f \in {[x : {a}, y : BOOLEAN], [y : BOOLEAN, x : {b}]}
Next == UNCHANGED f
Perms == Permutations({a, b})
====
