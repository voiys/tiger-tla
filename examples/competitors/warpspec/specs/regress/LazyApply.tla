---- MODULE LazyApply ----
\* Applying a function TLC evaluates only the value applied: F(s)[i] never divides by the
\* member 0 of the domain, whether the domain is a runtime set, a written constructor or a
\* constant set
EXTENDS Naturals
VARIABLES s, i
F(S) == [k \in S |-> 10 \div k]
Init == s = {0, 1, 2} /\ i \in {1, 2}
Next == /\ s' = IF i = 1 THEN {0, 1, 2} ELSE {0, 1, 2, 5}
        /\ i' \in {1, 2}
TypeOK == s \subseteq 0..5 /\ i \in 0..2
Inv == /\ F(s)[i] \in {5, 10}
       /\ [k \in s |-> 6 \div k][i] \in {3, 6}
       /\ F({0, 1, 2})[i] > 0
       /\ F(s \cup {7})[i] = 10 \div i
====
