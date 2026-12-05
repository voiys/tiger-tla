---- MODULE RuntimeErrorLevel ----
\* An Assert fails expanding the state at level 2: naming the failing action reads that level
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x < 3 /\ Assert(TLCGet("level") # 2, "level 2") /\ x' = x + 1
====
