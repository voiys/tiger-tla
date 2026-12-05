---- MODULE RuntimeTraceSibling ----
\* B is enabled by the register A writes before its false guard, so naming the trace's steps
\* builds the slots in order with the register writes on
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0 /\ TLCSet(0, 100)
A == TLCSet(0, x) /\ x > 50 /\ x' = x
B == TLCGet(0) = x /\ x' = x + 1
Next == A \/ B
Inv == x < 3
====
