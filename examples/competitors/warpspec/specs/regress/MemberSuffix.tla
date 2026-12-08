---- MODULE MemberSuffix ----
\* A conjunct after an \E over a 257-member runtime set forks: TLC tries both disjuncts for
\* each member before moving to the next, so i = 1 yields (x = 1, y = 1) before i = 2 yields
\* (x = 2, y = 2), violating Inv on (1, 1)
EXTENDS Naturals
VARIABLES s, x, y
Init == s = 1..257 /\ x = 0 /\ y = 0
Pick == \E i \in s : x' = i
Next == /\ x = 0
        /\ Pick
        /\ ((x' = 2 /\ y' = 2) \/ (x' = 1 /\ y' = 1))
        /\ UNCHANGED s
Inv == y = 0
====
