--------------------------- MODULE SubsetFilterEqual ---------------------------
\* F is SUBSET {1}, which is the set {{}, {1}}, so the set of the two has one member and
\* s takes one value
EXTENDS Integers, FiniteSets
VARIABLE s
F == {E \in SUBSET (1..21) : \A e \in E : e = 1}
Init == s \in 1..Cardinality({F, {{}, {1}}})
Next == UNCHANGED s
==============================================================================
