---- MODULE StaticMemo ----
\* A set filter over 65536 subsets that names nothing bound around it, inside an operator
\* called with 12 arguments and inside loops, is staged once rather than once per use
EXTENDS Naturals, FiniteSets
S == 1..4
Pairs == {<<a, b>> : a \in S, b \in S}
W(i) == i + Cardinality({p \in SUBSET Pairs : Cardinality(p) = 2})
VARIABLE x
Init == x = 0
Next == \E i \in S : x' = (x + i + W(i) + Cardinality({p \in SUBSET Pairs : Cardinality(p) = 2})) % 5
Inv == \A i \in 1..8 : LET c == Cardinality({p \in SUBSET Pairs : Cardinality(p) = 2}) IN x # W(i) + c
====
