---- MODULE InternSymSeqs ----
\* SYMMETRY over model values inside a sequence of sequences that Prune filters with
\* SelectSeq, which no length bound packs, so the variable is held as interned handles
\* and canonicalized by permuting the arena's values
EXTENDS Naturals, Sequences, TLC
CONSTANT P
VARIABLE q
Init == q = << >>
Grow == /\ Len(q) < 3
        /\ \E p \in P, i \in 1..2 : q' = Append(q, [j \in 1..(i + Len(q)) |-> p])
Prune == /\ q # << >>
         /\ q' = SelectSeq(Tail(q), LAMBDA x : Len(x) > 1)
Next == Grow \/ Prune
Perms == Permutations(P)
TypeOK == q \in Seq(Seq(P))
Short == \A i \in DOMAIN q : Len(q[i]) < 4
====
