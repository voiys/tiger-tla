---- MODULE RuntimeInitFalseWrite ----
\* A branch of Init sets a register and is then false: no state, but the register stays set
EXTENDS Naturals, TLC
VARIABLE x
Init == (x = 0 /\ TLCSet(0, x + 1) /\ FALSE) \/ x = 1
Next == (x < 3 /\ x' = x + TLCGet(0)) \/ (x = 3 /\ x' = x)
====
