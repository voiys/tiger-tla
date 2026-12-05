----------------------------- MODULE SubsetFilter -----------------------------
\* Init filters SUBSET of 21 elements, too many to list, by a predicate on each member, which
\* is SUBSET {7, 14, 21}
EXTENDS Naturals, FiniteSets

VARIABLE s

Init == s \in {E \in SUBSET (1..21) : \A e \in E : e % 7 = 0}

Next == \E x \in s : s' = s \ {x}

Inv == s \subseteq {7, 14, 21} /\ Cardinality(s) <= 3
=============================================================================
