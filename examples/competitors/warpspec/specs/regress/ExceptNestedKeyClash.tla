---- MODULE ExceptNestedKeyClash ----
EXTENDS Integers, TLC
VARIABLE b
Init == b = FALSE
Next == b' = ~b
F == [d \in {<<1>>} |-> 0]
Inv == [F EXCEPT ![<<b>>] = 1] = F
====
