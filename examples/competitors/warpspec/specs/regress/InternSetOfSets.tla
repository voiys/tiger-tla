---- MODULE InternSetOfSets ----
\* A set of sets over a universe too wide for a bitset, which packs statically as a sparse
\* set rather than as handles into the interned arena
EXTENDS Naturals, FiniteSets

N == 13
VARIABLES s, n

Init == s = {} /\ n = 0

Next == /\ n < 3
        /\ \E x \in 1..N : s' = s \cup {(1..N) \ {x, (x % N) + 1}}
        /\ n' = n + 1

TypeOK == /\ s \subseteq SUBSET (1..N)
          /\ \A t \in s : Cardinality(t) = N - 2

Small == Cardinality(s) < 3
====
