--------------------------- MODULE SubsetFilterForms ---------------------------
\* F, SUBSET {1} and {{}, {1}} are one value whichever way each is written, so the set of
\* the three has one member and s takes one value; SUBSET {1} is a member of SUBSET G
EXTENDS Integers, FiniteSets
VARIABLE s
F == {E \in SUBSET (1..21) : \A e \in E : e = 1}
G == {E \in SUBSET (1..21) : \A e \in E : e <= 2}
Init == s \in 1..Cardinality({F, SUBSET {1}, {{}, {1}}})
Next == UNCHANGED s
Inv == (SUBSET {1}) \in SUBSET G /\ F \in SUBSET SUBSET {1}
==============================================================================
