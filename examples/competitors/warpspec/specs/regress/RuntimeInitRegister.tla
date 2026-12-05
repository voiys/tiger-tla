---- MODULE RuntimeInitRegister ----
\* Init sets a register per initial state, and the CONSTRAINT reads it as TLC checks that state
EXTENDS Naturals, TLC
VARIABLE x
Init == x \in 0..2 /\ TLCSet(1, x)
Next == x' = x
Con == PrintT(<<"con", x, TLCGet(1)>>) /\ TLCGet(1) = x
====
