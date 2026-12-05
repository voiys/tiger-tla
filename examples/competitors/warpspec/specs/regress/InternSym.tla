---- MODULE InternSym ----
\* SYMMETRY over model values inside a set of sets too wide for a bitset. A sparse set,
\* whose slots SYMMETRY cannot permute, would pack it, so the variable is held as
\* interned handles and canonicalized by permuting them
EXTENDS Naturals, FiniteSets, TLC

CONSTANT P
VARIABLE groups

Cells == P \X (1..5)

Init == groups = {}

Next == /\ Cardinality(groups) < 2
        /\ \E p \in P, k \in 1..5 :
              LET S == Cells \ {<<p, k>>, <<p, (k % 5) + 1>>}
              IN /\ S \notin groups
                 /\ groups' = groups \cup {S}

TypeOK == groups \subseteq SUBSET Cells

Perms == Permutations(P)

Small == Cardinality(groups) < 2
====
