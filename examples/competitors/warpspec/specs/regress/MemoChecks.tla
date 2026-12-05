---- MODULE MemoChecks ----
\* A definition staged once and reused must raise its checks at every use: Wrap reuses Bad
\* staged under x = 1, and Bad2 is referenced twice under x = 1 before its use under x = 0,
\* which must not make it a check-free constant. x is never 1, so each Assert fails only
\* through the use under x = 0
EXTENDS Naturals, TLC
VARIABLE x
TypeOK == x \in 0..2
Init == x = 2
Next == x = 2 /\ x' = 0
Bad == Assert(x # 0, "x is 0")
Wrap == Bad
Inv == /\ (x = 1) => (Bad /\ Wrap)
       /\ (x = 0) => Wrap
Bad2 == Assert(IF TRUE THEN FALSE ELSE x = 1, "Bad2 evaluated")
Inv2 == /\ IF x = 1 THEN Bad2 ELSE TRUE
        /\ IF x = 1 THEN Bad2 ELSE TRUE
        /\ IF x = 0 THEN Bad2 ELSE TRUE
====
