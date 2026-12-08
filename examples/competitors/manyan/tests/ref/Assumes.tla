---- MODULE Assumes ----
\* No behavior named: the assumptions are all there is to check.
EXTENDS Naturals
a ++ b == <<a, b>>
ASSUME ++(1, 2) = <<1, 2>>
ASSUME \A n \in 1..3 : n ++ n = <<n, n>>
ASSUME Pairs == 1 ++ 1 = <<1, 1>>
ASSUME Pairs /\ ~~Pairs
====
