---- MODULE SetMapCard ----
\* The set map over ks, a subset of two keys, holds at most two of its eight possible images,
\* so the functions [1..n -> S] range over n of at most two, each domain a run 1..n
EXTENDS Naturals, FiniteSets
VARIABLES ks, c, out
SetToSeq(S) == CHOOSE f \in [1..Cardinality(S) -> S] :
                 \A i, j \in DOMAIN f : i # j => f[i] # f[j]
TypeOK == c \in 1..4
Init == ks = {} /\ c = 1 /\ out = <<>>
Next == \E k \in SUBSET {1, 2}, d \in 1..4 :
          /\ ks' = k
          /\ c' = d
          /\ out' = SetToSeq({<<x, c>> : x \in ks})
====
