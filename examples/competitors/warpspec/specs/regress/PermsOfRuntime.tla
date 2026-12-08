---- MODULE PermsOfRuntime ----
\* The permutations of a runtime sequence as Quicksort's PermsOf takes them: a filter of the
\* functions from the sequence's runtime domain to itself, mapped over the sequence, then
\* filtered again as its Partitions are
EXTENDS Naturals, Sequences
CONSTANTS Values, MaxLen
VARIABLE seq
LimitedSeq(S) == UNION {[1..n -> S] : n \in 1..MaxLen}
Automorphisms(S) == {f \in [S -> S] : \A y \in S : \E x \in S : f[x] = y}
f ** g == [x \in DOMAIN g |-> f[g[x]]]
PermsOf(s) == {s ** f : f \in Automorphisms(DOMAIN s)}
TypeOK == seq \in Seq(Values) \ {<<>>}
Init == seq \in Seq(Values) \ {<<>>}
Next == \E t \in {p \in PermsOf(seq) : p[1] <= p[Len(p)]} : seq' = t
Inv == seq \in PermsOf(seq)
====
