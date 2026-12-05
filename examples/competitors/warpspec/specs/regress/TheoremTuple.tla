---- MODULE TheoremTuple ----
\* A model with no behavior, whose ASSUMEs name a THEOREM, filter with a tuple
\* bound and apply a recursive function of two arguments over the infinite Nat
EXTENDS Naturals
THEOREM T1 == \A x \in 0..5 : (x + x) % 2 = 0
ASSUME T1

R == {<<1, 2>>, <<2, 3>>, <<3, 3>>}
ASSUME {<<a, b>> \in R : a < b} = {<<1, 2>>, <<2, 3>>}

Reach[n \in Nat, v \in {1, 2, 3}] ==
  IF n = 0 THEN <<1, v>> \in R
  ELSE Reach[n - 1, v] \/ \E u \in {1, 2, 3} : Reach[n - 1, u] /\ <<u, v>> \in R
ASSUME Reach[2, 3] /\ ~Reach[2, 1]
====
