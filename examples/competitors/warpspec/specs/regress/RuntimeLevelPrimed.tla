---- MODULE RuntimeLevelPrimed ----
\* TLCGet("level") primed is the successor's level, one more than the state Next leaves
EXTENDS Naturals, TLC
VARIABLES x, y
Init == x = 0 /\ y = 0
Next == x < 3 /\ x' = x + 1 /\ y' = TLCGet("level")' * 10 + TLCGet("level")
TypeOK == x \in 0..3 /\ y \in 0..50
Inv == PrintT(<<x, y>>)
====
