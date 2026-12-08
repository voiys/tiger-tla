---- MODULE Lazy ----
\* A universe with a value kept unevaluated, the set of all naturals: the
\* search tells states apart by their keys, which such a value has not,
\* so ref answers unknown rather than search.
EXTENDS Naturals
VARIABLE x
Init == x = Nat
Next == UNCHANGED x
U == {[x |-> Nat]}
====
