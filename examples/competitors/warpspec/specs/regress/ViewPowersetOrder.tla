---- MODULE ViewPowersetOrder ----
\* TLC walks SUBSET s by size, then member by member (SubsetValue.elementsNormalized): {3}
\* before {1, 2}. Under VIEW V the two share a view, so TLC keeps x = 1 and P fails; without
\* the VIEW, BothGood first fails on x = 1
EXTENDS Naturals
VARIABLES s, x, phase
vars == <<s, x, phase>>
Init == s = 1..5 /\ x = 0 /\ phase = 0
Step == /\ phase = 0
        /\ phase' = 1
        /\ UNCHANGED s
        /\ \E a \in SUBSET s:
              x' = IF a = {3} THEN 1 ELSE IF a = {1,2} THEN 2 ELSE 0
Hold == phase = 1 /\ UNCHANGED vars
Next == Step \/ Hold
TypeOK == s \subseteq 1..5 /\ x \in 0..2 /\ phase \in 0..1
V == <<phase, x # 0>>
P == []<>(x # 1)
BothGood == x = 0
====
