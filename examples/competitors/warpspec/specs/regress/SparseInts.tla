---- MODULE SparseInts ----
\* Sparse sets of integers from 0..9999 and of pairs from (1..100) \X (1..100): no
\* Cardinality bound, so each holds up to 16 members; members added from runtime
\* integers, removed, and mapped between the two
EXTENDS Naturals, FiniteSets
VARIABLES ids, pairs, k
TypeOK == /\ ids \subseteq 0..9999
          /\ pairs \subseteq (1..100) \X (1..100)
          /\ k \in 0..5
Init == /\ ids = {7}
        /\ pairs = {}
        /\ k = 0
Grow == /\ k < 5
        /\ k' = k + 1
        /\ \E i \in ids : ids' = ids \cup {(i * 37 + k) % 10000, 9999 - i}
        /\ pairs' = {<<(i % 100) + 1, (i \div 100) + 1>> : i \in ids}
Trim == /\ Cardinality(ids) > 2
        /\ ids' = ids \ {CHOOSE i \in ids : \A j \in ids : i <= j}
        /\ pairs' = {p \in pairs : p[1] # p[2]}
        /\ UNCHANGED k
Next == Grow \/ Trim
Inv == /\ \A p \in pairs : <<p[1], p[2]>> \in (1..100) \X (1..100)
       /\ \A <<a, b>> \in pairs : a + b >= 2
       /\ Cardinality(pairs) <= 11 /\ Cardinality(ids) <= 11
       /\ {i + 1 : i \in ids} \subseteq 1..10000
       /\ ids \cap {7, 9992} \subseteq {7, 9992}
====
