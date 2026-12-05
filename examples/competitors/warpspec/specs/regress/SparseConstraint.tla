---- MODULE SparseConstraint ----
\* A CONSTRAINT bound on a sparse set's size leaves room for one member more: a successor
\* that grows past the bound is generated and checked like any other, then pruned by the
\* CONSTRAINT, as TLC prunes it
EXTENDS Naturals, FiniteSets
VARIABLES s, n
Init == s = {} /\ n = 0
Next == \E x \in {10, 2000, 4999, 9998} :
          /\ x \notin s
          /\ s' = s \cup {x}
          /\ n' = n + 1
TypeOK == s \subseteq 0..9999 /\ n \in 0..9
Sized == Cardinality(s) = n
Bound == Cardinality(s) <= 2
====
