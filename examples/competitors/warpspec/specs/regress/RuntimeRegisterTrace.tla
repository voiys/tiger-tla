---- MODULE RuntimeRegisterTrace ----
\* A register each expansion adds to fails an invariant at the state TLC checks after the third
\* expansion, and the trace leads to that state
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0 /\ TLCSet(1, 0)
A == x < 6 /\ TLCSet(1, TLCGet(1) + 1) /\ x' = x + 1
B == x < 6 /\ x' = x + 2
Next == A \/ B
Inv == TLCGet(1) < 3
====
