---- MODULE MemberSuffixView ----
\* Under VIEW V, (x = 1, y = 1) and (x = 2, y = 2) share view 1; TLC tries both disjuncts at
\* i = 1 before i = 2, so it keeps y = 1 and Inv holds (3 generated, 2 distinct, depth 2)
EXTENDS Naturals
VARIABLES s, x, y
Init == s = 1..257 /\ x = 0 /\ y = 0
Pick == \E i \in s : x' = i
Next == /\ x = 0
        /\ Pick
        /\ ((x' = 2 /\ y' = 2) \/ (x' = 1 /\ y' = 1))
        /\ UNCHANGED s
Inv == y # 2
V == IF y = 0 THEN 0 ELSE 1
====
