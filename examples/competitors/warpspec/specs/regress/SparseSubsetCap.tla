---- MODULE SparseSubsetCap ----
\* TLC tests a \subseteq b member by member, so a set of strings larger than b's room
\* still stops it comparing its first string with b's integers once b holds one
EXTENDS Naturals, FiniteSets
VARIABLE b
Init == b = {}
Next == b' = {1}
TypeOK == /\ b \subseteq 0..9999
          /\ Cardinality(b) <= 1
Inv == ~({"a", "b", "c"} \subseteq b)
====
