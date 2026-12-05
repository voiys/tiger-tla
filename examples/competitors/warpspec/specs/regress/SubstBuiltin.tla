---- MODULE SubstBuiltin ----
EXTENDS Naturals
CONSTANT Flag, S
VARIABLE x
Init == x \in S
Next == x' = x
Inv == Flag \/ x \in BOOLEAN
====
