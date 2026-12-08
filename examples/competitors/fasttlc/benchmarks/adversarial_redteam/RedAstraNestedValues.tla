---- MODULE RedAstraNestedValues ----
EXTENDS Naturals, Sequences
VARIABLE r
S == {1,2}
Pick(T) == CHOOSE k \in T : TRUE
K == Pick(S)
L == Pick(UNION {t \in SUBSET S : t # S})
Init == r = [f |-> [i \in S |-> 0], s |-> <<>>]
Next == IF r.s = <<>> THEN r' = [r EXCEPT !.f[K] = @ + 1, !.s = Append(@, L)] ELSE r' = [r EXCEPT !.f[K] = @ - 1, !.s = Tail(@) \o SubSeq(@, 1, 0)]
Inv == /\ K = L
       /\ r.f[L] = Len(r.s)
       /\ \A i \in S \ {K} : r.f[i] = 0
====
