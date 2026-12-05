---- MODULE RuntimeConstraintGuard ----
\* A CONSTRAINT's TLCSet runs only where the conjuncts before it hold: the pruned x = 1,
\* generated after x = 2, leaves the register at 2 for x = 2's expansion
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0 /\ TLCSet(0, 100)
Next == x < 3 /\ (x' = x + 2 \/ x' = x + 1) /\ PrintT(<<"next", x, TLCGet(0)>>)
Con == x % 2 = 0 /\ TLCSet(0, x)
====
