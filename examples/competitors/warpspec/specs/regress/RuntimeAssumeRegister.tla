---- MODULE RuntimeAssumeRegister ----
\* A register an ASSUME sets is where Init and the search start from
EXTENDS Naturals, TLC
ASSUME TLCSet(1, 5)
VARIABLE x
Init == x = TLCGet(1)
Next == x < 7 /\ x' = x + 1 /\ PrintT(<<x, TLCGet(1)>>)
Inv == TLCGet(1) = 5
====
