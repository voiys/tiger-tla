---- MODULE ForallRegister ----
\* Action-level \A over a runtime domain walks member 1, then the rest last first (3, 2),
\* so TLCSet(1, i) leaves 2 in register 1 rather than 3 and Inv fails.
EXTENDS Naturals, TLC
VARIABLES x, n
Init == x = 0 /\ n = 3 /\ TLCSet(1, 0)
Step == /\ x = 0
        /\ UNCHANGED n
        /\ \A i \in 1..n:
              /\ TLCSet(1, i)
              /\ IF i = 2 THEN x' = 1 ELSE TRUE
StepBefore == /\ x = 0
              /\ UNCHANGED n
              /\ (\A i \in 1..n: TLCSet(1, i) /\ PrintT(i))
              /\ x' = 1
Hold == x = 1 /\ UNCHANGED <<x, n>>
Next == Step \/ Hold
NextBefore == StepBefore \/ Hold
TypeOK == x \in 0..1 /\ n \in 3..4
Inv == x = 0 \/ TLCGet(1) = 3
====
