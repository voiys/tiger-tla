---- MODULE RuntimeCounter ----
\* TLCGet("distinct") as TLC evaluates it on each state, which warpspec refuses
EXTENDS Naturals, TLC
VARIABLE x
Init == x = 0
Next == x < 3 /\ x' = x + 1
Con == TLCGet("distinct") < 10
====
