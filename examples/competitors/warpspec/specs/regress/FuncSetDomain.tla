---- MODULE FuncSetDomain ----
\* Function sets over a runtime domain, split into the few constant domains it
\* can be, and a filter over a set of runtime elements
EXTENDS Naturals, FiniteSets
VARIABLES D, k, r

Init == /\ D \in SUBSET {1, 2, 3}
        /\ k = 0
        /\ r \in [1..2 -> 0..2]

Pick == /\ \E g \in {h \in [D -> {0, 1}] : \A x \in D : x = 1 => h[x] = 1} :
             k' = Cardinality({x \in D : g[x] = 1})
        /\ D' = D
        /\ r' = r

Grow == /\ k < 3
        /\ D' = D \cup {k + 1}
        /\ k' = k + 1
        /\ r' = r

Shift == /\ \E t \in {y \in {r[i] : i \in 1..2} : y > 0} :
              r' = [r EXCEPT ![1] = t - 1]
         /\ UNCHANGED <<D, k>>

Next == Pick \/ Grow \/ Shift

Inv == /\ \A g \in [D -> {0, 1}] : g \in [D -> {0, 1}] /\ Cardinality(DOMAIN g) = Cardinality(D)
       /\ k \in 0..3
====
