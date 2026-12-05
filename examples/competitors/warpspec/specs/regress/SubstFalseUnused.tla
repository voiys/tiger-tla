---- MODULE SubstFalseUnused ----
EXTENDS Naturals
Debug == TRUE
VARIABLE x
Init == x = 0
Next == x' = 1 - x
====
