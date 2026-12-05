---- MODULE ScopedBoth ----
\* A cfg that gives one definition both a scoped value and a scoped substitution, which TLC
\* resolves to the substitution, and names a section keyword as a model value
EXTENDS Naturals, FiniteSets
CONSTANT Tag
VARIABLE x
One == 1
I == INSTANCE ScopedBothLib
Init == x = I!Val + 10 * I!Other
Next == x' = x
Inv == x = 21 /\ Cardinality(Tag) = 2
====
