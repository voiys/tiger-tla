---- MODULE InternTemps ----
\* An invariant builds a set of runtime sequences of sequences, too many values to list
\* as a bitset; no variable stores it, so only the invariant computes it in the arena
EXTENDS Naturals, Sequences, FiniteSets

VARIABLE q

Init == q = << >>

Next == /\ Len(q) < 4
        /\ \E i \in 0..2 : q' = Append(q, <<i, Len(q)>>)

Pairs == {q, Tail(<<<<0, 0>>>> \o q), << >>} \ {<< >>}

TypeOK == /\ Len(q) <= 4
          /\ \A i \in DOMAIN q : Len(q[i]) = 2
          /\ \A t \in Pairs : Len(t) >= 1 /\ t[1][2] = 0
          /\ \A sub \in SUBSET Pairs : Cardinality(sub) <= 2
====
