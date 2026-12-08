---- MODULE SymWideSplit ----
\* A sequence wider than a word under SYMMETRY: with 5 length bits and 6-bit elements, the
\* 10th element's model value field takes the top bit of the first word and the low bit of
\* the second
EXTENDS Naturals, Sequences, TLC
CONSTANT Procs
VARIABLE q
Init == q = <<>>
Next == Len(q) < 16 /\ \E p \in Procs :
          /\ Len(q) \notin {0, 9} => p = q[Len(q)].who
          /\ q' = Append(q, [who |-> p, v |-> Len(q) % 16])
TypeOK == q \in Seq([who : Procs, v : 0..15]) /\ Len(q) <= 16
Sym == Permutations(Procs)
====
