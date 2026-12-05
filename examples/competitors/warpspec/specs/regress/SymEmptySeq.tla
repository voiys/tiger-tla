---- MODULE SymEmptySeq ----
\* SYMMETRY beside a sequence that stays empty: its elements may only be a, whose image b
\* it can never hold, but every permutation fixes <<>>, so the SYMMETRY still applies
EXTENDS Naturals, Sequences, TLC
CONSTANTS a, b
Procs == {a, b}
VARIABLES q, owner
TypeOK == /\ q \in Seq({a})
          /\ Len(q) <= 0
          /\ owner \in Procs
Init == q = <<>> /\ owner \in Procs
Next == \E p \in Procs : owner' = p /\ UNCHANGED q
Perms == Permutations(Procs)
====
