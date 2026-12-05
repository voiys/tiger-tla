---- MODULE LazyApplyOut ----
\* A function applied outside its domain is TLC's error, even when every value it holds
\* evaluates
EXTENDS Naturals
VARIABLES s, i
F(S) == [k \in S |-> k + 1]
Init == s = {1, 2} /\ i = 1
Next == /\ s' = s
        /\ i' = IF i < 3 THEN i + 1 ELSE i
TypeOK == s \subseteq 0..5 /\ i \in 0..3
Inv == F(s)[i] > 0
====
