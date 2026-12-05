---- MODULE RuntimeEffectBeforeFalse ----
\* A's TLCSet runs before its FALSE guard, so B reads what it wrote
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0 /\ TLCSet(0, 0)
A == TLCSet(0, 1) /\ FALSE /\ UNCHANGED x
B == x < 2 /\ x' = x + 1 /\ PrintT(<<x, TLCGet(0)>>)
Next == A \/ B
====
