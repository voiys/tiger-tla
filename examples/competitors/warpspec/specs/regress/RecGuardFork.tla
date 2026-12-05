---- MODULE RecGuardFork ----
\* A recursive predicate on a runtime value guarding an action, whose base arm forks:
\* TLC walks both disjuncts as an action, so the second divides by zero though the first
\* holds
EXTENDS Naturals
VARIABLE x
RECURSIVE P(_)
P(n) == IF n <= 0 THEN (TRUE \/ (1 \div (x - x) = 0)) ELSE P(n - 1)
Init == x = 0
Next == P(x) /\ x' = 1 - x
====
