---- MODULE MemFilter ----
\* Membership in a named filter over SUBSET SUBSET of a runtime interval, tested
\* as TLC tests it: in the base set, then the predicate for that element alone
EXTENDS Naturals
VARIABLES n, P

Parts == {DP \in SUBSET SUBSET (1..n) :
            /\ UNION DP = 1..n
            /\ \A I, J \in DP : I # J => I \cap J = {}}

Init == n \in 1..3 /\ P = {1..n}

Split == /\ \E I \in P, m \in 1..3 :
              /\ m \in I
              /\ m + 1 \in I
              /\ P' = (P \ {I}) \cup {{x \in I : x <= m}, {x \in I : x > m}}
         /\ n' = n

Next == Split

Inv == P \in Parts /\ P \notin {DP \in SUBSET SUBSET (1..n) : {} \in DP}
====
