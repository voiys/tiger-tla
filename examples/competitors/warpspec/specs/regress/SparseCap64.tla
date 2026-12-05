---- MODULE SparseCap64 ----
\* The largest Cardinality bound a sparse set takes, 64, with the slot for the one member
\* past it that a successor reaches, so the violation is reported rather than an overflow
EXTENDS Naturals, FiniteSets
VARIABLE s
Init == s = {}
Next == s' = s \cup {Cardinality(s) * 100}
TypeOK == s \subseteq 0..9999
Inv == Cardinality(s) <= 64
====
