---- MODULE AssumeOnly ----
\* No variables and no behavior: TLC checks only the ASSUMEs, so a false one exits 10 and
\* names where it is
EXTENDS Integers, FiniteSets
CONSTANTS N, S
ASSUME Positive == N \in Nat \ {0}
ASSUME S \subseteq 1..10 /\ Cardinality(S) = N
Sq(k) == k * k
ASSUME \A x \in S : Sq(x) >= x
====
