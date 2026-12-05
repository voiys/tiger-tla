---- MODULE RuntimeConstraintOrder ----
\* The CONSTRAINT's TLCSet runs before the TLCGet after it, in the order TLC evaluates them, so
\* the read finds the register set
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x < 3 /\ x' = x + 1
Con == (x = 0) \/ (TLCSet(1, x) /\ TLCGet(1) = x)
====
