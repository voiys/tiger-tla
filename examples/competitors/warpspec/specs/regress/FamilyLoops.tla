---- MODULE FamilyLoops ----
\* An action-level \E over a large runtime domain is walked by a loop inside one slot: a
\* SUBSET of a runtime set, a runtime integer range, a product of ranges, and an \E in each
\* instance of an \A (one looped, one unrolled). Guards and Asserts on the walked value see
\* only values in the domain, an empty range yields nothing, and a primeless \E inside the
\* loop counts one generated successor per witness
EXTENDS Naturals, FiniteSets, TLC
VARIABLES s, n, m
TypeOK == s \in SUBSET (1..9) /\ n \in 0..9 /\ m \in 0..4
Init == s = {} /\ n = 0 /\ m = 0
Grow == /\ n < 9
        /\ n' = n + 1
        /\ s' = s \cup {n + 1}
        /\ UNCHANGED m
Pick == \E sub \in SUBSET s :
          /\ Cardinality(sub) = 2
          /\ Assert(sub \subseteq s, "picked outside s")
          /\ \E y \in sub : y > 1
          /\ m' = (m + Cardinality(sub) + n) % 5
          /\ UNCHANGED <<s, n>>
Range == \E k \in 0..n :
           /\ Assert(k <= n, "k past n")
           /\ k % 3 = 0
           /\ m' = k % 5
           /\ UNCHANGED <<s, n>>
Grid == \E t \in (0..n) \X (1..m) :
          /\ Assert(t[2] >= 1, "t[2] below 1")
          /\ t[1] + t[2] = 4
          /\ m' = t[1] % 5
          /\ UNCHANGED <<s, n>>
Both == /\ \A i \in {1, 2} : \E k \in i..n : m' = (k * i) % 5
        /\ UNCHANGED <<s, n>>
Next == Grow \/ Pick \/ Range \/ Grid \/ Both
====
