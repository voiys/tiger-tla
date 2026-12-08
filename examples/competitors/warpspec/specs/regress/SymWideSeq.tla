---- MODULE SymWideSeq ----
EXTENDS Naturals, Sequences, TLC
CONSTANT Procs
VARIABLE q
Init == q = <<>>
Next == Len(q) < 2 /\ \E p \in Procs : q' = Append(q, [who |-> p, v |-> 200])
TypeOK == q \in Seq([who : Procs, v : 0..255])
Sym == Permutations(Procs)
====
