---- MODULE Forms ----
\* Binders over tuples and products, a function of two arguments, and an
\* infix operator the module defines.
EXTENDS Naturals
VARIABLE p
a ++ b == a * 10 + b
h[i \in 0..2, j \in 0..2] == IF i = 0 THEN j ELSE h[i - 1, j] + 1
Pairs == {<<i, j>> : i \in 0..2, j \in 0..2}
Init == \E <<i, j>> \in Pairs : i = j /\ p = <<i, j>>
Next == \E <<i, j>> \in Pairs, k \in {1} :
          /\ p[1] ++ p[2] < i ++ j
          /\ \A x, y \in {i, j} : x + y >= 0
          /\ p' = <<i, j>>
Inv == 1 ++ 2 = 12 /\ h[p[1], p[2]] = p[1] + p[2] /\ {a ++ b : <<a, b>> \in {p}} = {p[1] ++ p[2]}
Small == {q \in Pairs : q[1] ++ q[2] <= 11} # {}
====
