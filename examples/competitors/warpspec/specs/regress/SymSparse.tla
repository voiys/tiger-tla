---- MODULE SymSparse ----
EXTENDS Naturals, FiniteSets, TLC
CONSTANT Procs
VARIABLE msgs
Init == msgs = {}
Next == \E p \in Procs, k \in {0, 4999} : Cardinality(msgs) < 2 /\ msgs' = msgs \cup {<<p, k>>}
TypeOK == /\ msgs \subseteq (Procs \X (0..4999))
          /\ Cardinality(msgs) <= 64
Sym == Permutations(Procs)
====
