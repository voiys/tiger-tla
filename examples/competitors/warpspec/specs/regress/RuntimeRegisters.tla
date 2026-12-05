---- MODULE RuntimeRegisters ----
\* TLCSet(i, v) and TLCGet(i): Init sets a register, which each step adds to
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0 /\ TLCSet(1, 10)
Next == x < 3 /\ x' = x + 1 /\ TLCSet(1, TLCGet(1) + x) /\ PrintT(<<x, TLCGet(1)>>)
Inv == TLCGet(1) < 100
====
